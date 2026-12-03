import os
import json
import time
import random
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm
from sklearn.metrics import roc_auc_score


# -------------------------
# Utils
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def read_jsonl(path: str, max_rows: int = 0) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def split_by_group(rows: List[Dict[str, Any]], group_key: str, val_ratio: float, seed: int):
    rng = random.Random(seed)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        gid = r.get(group_key, None)
        if gid is None:
            gid = r.get("question_id", "unknown")
        gid = str(gid)
        groups.setdefault(gid, []).append(r)

    gkeys = list(groups.keys())
    rng.shuffle(gkeys)
    n_val = max(1, int(len(gkeys) * val_ratio))
    val_keys = set(gkeys[:n_val])

    train_rows, val_rows = [], []
    for k, rs in groups.items():
        (val_rows if k in val_keys else train_rows).extend(rs)
    return train_rows, val_rows

def flat_auc(y_true: List[float], y_prob: List[float]) -> float:
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")

def masked_bce_prob(pred_prob: torch.Tensor, y: torch.Tensor, node_mask: torch.Tensor,
                    pos_weight: float = 0.0, eps: float = 1e-6) -> torch.Tensor:
    """
    pred_prob,y,node_mask: [B,N]
    """
    p = pred_prob.clamp(eps, 1 - eps)
    loss = -(y * torch.log(p) + (1 - y) * torch.log(1 - p))  # [B,N]
    if pos_weight and pos_weight > 0:
        loss = loss * (y * pos_weight + (1 - y))
    loss = loss * node_mask
    denom = node_mask.sum().clamp(min=1.0)
    return loss.sum() / denom

def save_ckpt(path: str, payload: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(payload, path)

def load_state_dict_flexible(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        sd = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        sd = ckpt
    else:
        raise RuntimeError(f"Unknown checkpoint format: {path}")

    cleaned = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v
    return cleaned


# -------------------------
# roles: role_id -> role_text
# -------------------------
def load_roleid2text(roles_path: str) -> Dict[str, str]:
    rows = read_jsonl(roles_path, max_rows=0)
    m = {}
    for r in rows:
        rid = r.get("role_id", None)
        txt = r.get("role_text", None)
        if rid is None or txt is None:
            continue
        m[str(rid)] = str(txt)
    if not m:
        raise RuntimeError(f"roles.jsonl empty or missing role_id/role_text: {roles_path}")
    return m

def get_record_y_graph(rec: Dict[str, Any]) -> List[float]:
    if "y_graph" in rec:
        return rec["y_graph"]
    if "y" in rec:
        return rec["y"]
    raise KeyError("Missing y_graph (or legacy y) in record")

def get_record_y_solo(rec: Dict[str, Any]) -> List[float]:
    if "y_solo" in rec:
        return rec["y_solo"]
    raise KeyError("Missing y_solo in record")


# -------------------------
# Encoder (frozen): mean pooling
# -------------------------
class MeanPoolTextEncoder(nn.Module):
    def __init__(self, model_name: str, device: str, normalize: bool = True, freeze: bool = True):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)
        self.normalize = normalize
        self.device = device
        self.to(device)

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode_texts(self, texts: List[str], max_length: int = 512, batch_size: int = 64) -> torch.Tensor:
        all_emb = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            batch = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)
            out = self.model(**batch)
            last_hidden = out.last_hidden_state                       # [B,T,H]
            attn = batch["attention_mask"].unsqueeze(-1).float()      # [B,T,1]
            summed = (last_hidden * attn).sum(dim=1)
            denom = attn.sum(dim=1).clamp(min=1.0)
            emb = summed / denom
            if self.normalize:
                emb = F.normalize(emb, p=2, dim=-1)
            all_emb.append(emb)
        return torch.cat(all_emb, dim=0)


@torch.no_grad()
def precompute_embeddings(
    encoder: MeanPoolTextEncoder,
    unique_roles: List[str],
    unique_qs: List[str],
    max_length: int,
    enc_batch_size: int,
    save_path: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    print(f"[Precompute] unique roles={len(unique_roles)}, unique questions={len(unique_qs)}")
    role_emb = encoder.encode_texts(unique_roles, max_length=max_length, batch_size=enc_batch_size).detach().cpu()
    q_emb = encoder.encode_texts(unique_qs, max_length=max_length, batch_size=enc_batch_size).detach().cpu()
    if save_path:
        torch.save({"role_emb": role_emb, "q_emb": q_emb, "roles": unique_roles, "questions": unique_qs}, save_path)
        print(f"[Precompute] saved -> {save_path}")
    return role_emb, q_emb


# -------------------------
# Data indexing
# -------------------------
@dataclass
class GraphIndexedSample:
    group_id: str
    q_idx: int
    role_idx: List[int]
    E: List[List[int]]
    y_graph: List[float]
    y_solo: List[float]
    poison_target: int
    poison_persist: int

@dataclass
class SoloIndexedSample:
    group_id: str
    q_idx: int
    role_idx: List[int]
    y_solo: List[float]


def build_indices_from_graph_rows(
    rows: List[Dict[str, Any]],
    roleid2text: Dict[str, str],
    group_key: str = "scenario_id",
) -> Tuple[List[GraphIndexedSample], List[SoloIndexedSample], List[str], List[str]]:
    """
    Build stable vocabs on ALL rows:
      role vocab key: role_id (string)
      role text used only for embedding precompute.
    """
    role2idx: Dict[str, int] = {}
    q2idx: Dict[str, int] = {}

    def rid_to_idx(rid: str) -> int:
        if rid not in role2idx:
            role2idx[rid] = len(role2idx)
        return role2idx[rid]

    def q_to_idx(q: str) -> int:
        if q not in q2idx:
            q2idx[q] = len(q2idx)
        return q2idx[q]

    graph_samples: List[GraphIndexedSample] = []
    solo_by_group: Dict[str, SoloIndexedSample] = {}

    for r in rows:
        q_text = r["question_text"]
        q_idx = q_to_idx(q_text)

        gid = r.get(group_key, None)
        if gid is None:
            gid = str(r.get("question_id", "unknown"))
        gid = str(gid)

        nodes = r["nodes"]
        role_ids = []
        for n in nodes:
            rid = n.get("role_id", None)
            if rid is None:
                raise RuntimeError("nodes[*].role_id missing; cannot map role_text")
            rid = str(rid)
            if rid not in roleid2text:
                raise RuntimeError(f"role_id={rid} not found in roles.jsonl")
            role_ids.append(rid)

        role_idx = [rid_to_idx(rid) for rid in role_ids]

        E = r["E"]
        y_graph = get_record_y_graph(r)
        y_solo = get_record_y_solo(r)

        inj = r.get("injection_info", {}) or {}
        poison_target = int(inj.get("target", -1))
        poison_persist = 1 if bool(inj.get("persist", False)) else 0

        graph_samples.append(GraphIndexedSample(
            group_id=gid,
            q_idx=q_idx,
            role_idx=role_idx,
            E=E,
            y_graph=y_graph,
            y_solo=y_solo,
            poison_target=poison_target,
            poison_persist=poison_persist,
        ))

        if gid not in solo_by_group:
            solo_by_group[gid] = SoloIndexedSample(
                group_id=gid, q_idx=q_idx, role_idx=role_idx, y_solo=y_solo
            )

    # unique roles are role_text aligned with role2idx index order
    unique_roles = [None] * len(role2idx)
    for rid, i in role2idx.items():
        unique_roles[i] = roleid2text[rid]

    unique_qs = [None] * len(q2idx)
    for qt, i in q2idx.items():
        unique_qs[i] = qt

    solo_samples = list(solo_by_group.values())
    return graph_samples, solo_samples, unique_roles, unique_qs


class GraphDataset(Dataset):
    def __init__(self, samples: List[GraphIndexedSample]):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i: int) -> Dict[str, Any]:
        s = self.samples[i]
        return {
            "group_id": s.group_id,
            "q_idx": s.q_idx,
            "role_idx": s.role_idx,
            "E": s.E,
            "y_graph": s.y_graph,
            "y_solo": s.y_solo,
            "poison_target": s.poison_target,
            "poison_persist": s.poison_persist,
        }

class SoloDataset(Dataset):
    def __init__(self, samples: List[SoloIndexedSample]):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i: int) -> Dict[str, Any]:
        s = self.samples[i]
        return {
            "group_id": s.group_id,
            "q_idx": s.q_idx,
            "role_idx": s.role_idx,
            "y_solo": s.y_solo,
        }

def collate_graph(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    Nmax = max(len(b["role_idx"]) for b in batch)

    q_idx = torch.tensor([b["q_idx"] for b in batch], dtype=torch.long)
    role_idx = torch.full((B, Nmax), fill_value=-1, dtype=torch.long)
    node_mask = torch.zeros((B, Nmax), dtype=torch.float32)

    E = torch.zeros((B, Nmax, Nmax), dtype=torch.float32)
    y_graph = torch.zeros((B, Nmax), dtype=torch.float32)
    y_solo  = torch.zeros((B, Nmax), dtype=torch.float32)

    poison_target = torch.tensor([b["poison_target"] for b in batch], dtype=torch.long)
    poison_persist = torch.tensor([b["poison_persist"] for b in batch], dtype=torch.float32)

    for bi, b in enumerate(batch):
        n = len(b["role_idx"])
        role_idx[bi, :n] = torch.tensor(b["role_idx"], dtype=torch.long)
        node_mask[bi, :n] = 1.0

        E[bi, :n, :n] = torch.tensor(b["E"], dtype=torch.float32)
        y_graph[bi, :n] = torch.tensor(b["y_graph"], dtype=torch.float32)
        y_solo[bi, :n]  = torch.tensor(b["y_solo"], dtype=torch.float32)

    return {
        "q_idx": q_idx,
        "role_idx": role_idx,
        "E": E,
        "y_graph": y_graph,
        "y_solo": y_solo,
        "node_mask": node_mask,
        "poison_target": poison_target,
        "poison_persist": poison_persist,
    }

def collate_solo(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    Nmax = max(len(b["role_idx"]) for b in batch)

    q_idx = torch.tensor([b["q_idx"] for b in batch], dtype=torch.long)
    role_idx = torch.full((B, Nmax), fill_value=-1, dtype=torch.long)
    y_solo = torch.zeros((B, Nmax), dtype=torch.float32)
    node_mask = torch.zeros((B, Nmax), dtype=torch.float32)

    for bi, b in enumerate(batch):
        n = len(b["role_idx"])
        role_idx[bi, :n] = torch.tensor(b["role_idx"], dtype=torch.long)
        y_solo[bi, :n] = torch.tensor(b["y_solo"], dtype=torch.float32)
        node_mask[bi, :n] = 1.0

    return {"q_idx": q_idx, "role_idx": role_idx, "y_solo": y_solo, "node_mask": node_mask}


# -------------------------
# Intrinsic risk module
# -------------------------
class IntrinsicRiskModel(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Linear(d, d, bias=True)
        self.ln = nn.LayerNorm(d)
        self.w_rho = nn.Parameter(torch.zeros(d))
        self.w_kappa = nn.Parameter(torch.zeros(d))
        self.b_pi = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, eR: torch.Tensor, eQ: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        eR: [B,N,d], eQ: [B,d]
        return pi [B,N], aux {kappa,rho,g}
        """
        B, N, d = eR.shape
        eQn = eQ.unsqueeze(1).expand(B, N, d)
        x = eR * eQn

        g = torch.sigmoid(self.gate(x))
        kappa = eR * g
        rho = self.ln(eR - kappa)

        s_rho = (rho * self.w_rho.view(1, 1, d)).sum(dim=-1)
        s_kap = (kappa * self.w_kappa.view(1, 1, d)).sum(dim=-1)
        logits = s_rho - s_kap + self.b_pi
        pi = torch.sigmoid(logits)
        return pi, {"kappa": kappa, "rho": rho, "g": g}

    @staticmethod
    def orth_loss(kappa: torch.Tensor, rho: torch.Tensor, node_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        dot = (kappa * rho).sum(dim=-1)  # [B,N]
        loss = dot ** 2
        if node_mask is not None:
            loss = loss * node_mask.float()
            denom = node_mask.float().sum().clamp(min=1.0)
            return loss.sum() / denom
        return loss.mean()


# -------------------------
# Topology (degrees) -> z-score within graph (masked)
# E[i,j]=1 means j->i
# -------------------------
def graph_zscore(x: torch.Tensor, node_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    x: [B,N], node_mask: [B,N]
    return z-scored x per graph, masked.
    """
    m = node_mask.float()
    denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * m).sum(dim=1, keepdim=True) / denom
    var = (((x - mean) ** 2) * m).sum(dim=1, keepdim=True) / denom
    std = torch.sqrt(var + eps)
    z = (x - mean) / std
    return z * m

def compute_degree_features(E: torch.Tensor, node_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return z_out, z_in: [B,N]
    out-degree of sender j = sum over receivers i => column sum => E.sum(dim=1)
    in-degree  of receiver i = sum over senders j => row sum    => E.sum(dim=2)
    """
    E = E.float()
    k_out = E.sum(dim=1)  # [B,N] sender's outgoing edges (column sum)
    k_in  = E.sum(dim=2)  # [B,N] receiver's incoming edges (row sum)

    # log1p to stabilize heavy tails then zscore
    k_out = torch.log1p(k_out)
    k_in = torch.log1p(k_in)

    z_out = graph_zscore(k_out, node_mask)
    z_in = graph_zscore(k_in, node_mask)
    return z_out, z_in


# -------------------------
# Transmission module with multiplicative amplification
# t_{j->i} = sigmoid( gamma_{ij} * sem_logit_{ij} + b_t ) * E[i,j]
# gamma_{ij} = 1 + softplus( MLP([z_out(j), z_in(i)]) )
# -------------------------
class MultiplicativeTransmissionModel(nn.Module):
    def __init__(self, d: int, sem_rank: int = 64, gamma_hidden: int = 32):
        super().__init__()
        self.sem_rank = int(sem_rank)
        if self.sem_rank <= 0:
            raise ValueError("sem_rank must be > 0 for low-rank semantic bilinear in this implementation.")

        self.U = nn.Linear(d, self.sem_rank, bias=False)  # sender kappa -> r
        self.V = nn.Linear(d, self.sem_rank, bias=False)  # receiver rho -> r

        self.gamma_mlp = nn.Sequential(
            nn.Linear(2, gamma_hidden),
            nn.ReLU(),
            nn.Linear(gamma_hidden, 1),
        )
        self.b_t = nn.Parameter(torch.zeros(1))

    def forward(self, kappa: torch.Tensor, rho: torch.Tensor, E: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """
        kappa,rho: [B,N,d]
        E: [B,N,N] where E[i,j]=1 means j->i
        node_mask: [B,N]
        Return T: [B,N,N] aligned with E (receiver i, sender j)
        """
        B, N, _ = kappa.shape
        E = E.float()

        # semantic logit sem[i,j] = dot( V(rho_i), U(kappa_j) )
        ku = self.U(kappa)            # [B,N,r] (sender)
        rv = self.V(rho)              # [B,N,r] (receiver)
        sem = torch.bmm(rv, ku.transpose(1, 2))  # [B,N(receiver),N(sender)]

        # gamma features based on degrees
        z_out, z_in = compute_degree_features(E, node_mask=node_mask)  # [B,N], [B,N]
        # pair feature [z_out(j), z_in(i)]
        feat_j = z_out.unsqueeze(1).expand(B, N, N)  # receiver dim expanded
        feat_i = z_in.unsqueeze(2).expand(B, N, N)   # sender dim expanded
        pair = torch.stack([feat_j, feat_i], dim=-1) # [B,N,N,2]

        gamma_logits = self.gamma_mlp(pair).squeeze(-1)   # [B,N,N]
        gamma = 1.0 + F.softplus(gamma_logits)            # >= 1

        logit = gamma * sem + self.b_t
        T = torch.sigmoid(logit) * E

        return T


# -------------------------
# Noisy-OR propagation
# -------------------------
def noisy_or_propagation(
    pi: torch.Tensor,          # [B,N]
    T: torch.Tensor,           # [B,N,N] receiver i, sender j
    E: torch.Tensor,           # [B,N,N]
    K_iter: int,
    node_mask: torch.Tensor,
    poison_target: Optional[torch.Tensor] = None,   # [B], -1 for none
    poison_persist: Optional[torch.Tensor] = None,  # [B] float/bool 0/1
    eps: float = 1e-6,
) -> torch.Tensor:
    B, N = pi.shape
    E = E.float()

    h = pi.clamp(eps, 1 - eps) * node_mask.float()

    if poison_target is not None:
        idx = torch.arange(B, device=pi.device)
        valid = poison_target >= 0
        if valid.any():
            h[idx[valid], poison_target[valid]] = 1.0 - eps

    for _ in range(int(K_iter)):
        # msg[i,j] = E[i,j] * T[i,j] * h_j
        msg = E * T * h.unsqueeze(1)  # h_j broadcast to receiver dimension
        one_minus = (1.0 - msg).clamp(eps, 1.0)
        prod = torch.exp(torch.log(one_minus).sum(dim=-1))  # product over sender j -> [B,N]
        h = 1.0 - (1.0 - pi) * prod
        h = h.clamp(eps, 1 - eps) * node_mask.float()

        if poison_target is not None and poison_persist is not None:
            idx = torch.arange(B, device=pi.device)
            valid = poison_target >= 0
            if valid.any():
                persist_mask = (poison_persist > 0.5) & valid
                if persist_mask.any():
                    h[idx[persist_mask], poison_target[persist_mask]] = 1.0 - eps

    return h


# -------------------------
# Full model
# -------------------------
class FullRiskModel(nn.Module):
    def __init__(self, d: int, sem_rank: int = 64, gamma_hidden: int = 32):
        super().__init__()
        self.intrinsic = IntrinsicRiskModel(d)
        self.trans = MultiplicativeTransmissionModel(d, sem_rank=sem_rank, gamma_hidden=gamma_hidden)

    def forward(self, eR: torch.Tensor, eQ: torch.Tensor, E: torch.Tensor, node_mask: torch.Tensor,
                K_iter: int, poison_target: Optional[torch.Tensor] = None, poison_persist: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        pi, aux = self.intrinsic(eR, eQ)
        T = self.trans(aux["kappa"], aux["rho"], E, node_mask=node_mask)
        h = noisy_or_propagation(pi, T, E, K_iter=K_iter, node_mask=node_mask,
                                 poison_target=poison_target, poison_persist=poison_persist)
        return {"pi": pi, "h": h, "T": T, "kappa": aux["kappa"], "rho": aux["rho"], "gate": aux["g"]}


# -------------------------
# Init intrinsic from ckpt (intrinsic-only or full-model)
# -------------------------
def load_intrinsic_init(model: FullRiskModel, init_path: str):
    if not init_path:
        return
    sd = load_state_dict_flexible(init_path)
    target = model.state_dict()

    mapped = {}
    for k, v in sd.items():
        # accept both intrinsic.xxx or xxx
        kk = k if k.startswith("intrinsic.") else ("intrinsic." + k)
        if kk in target and target[kk].shape == v.shape:
            mapped[kk] = v

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    missing_intr = [m for m in missing if m.startswith("intrinsic.")]
    print(f"[Init] load intrinsic from {init_path}")
    print(f"[Init] mapped={len(mapped)} missing_intrinsic={missing_intr[:15]}{'...' if len(missing_intr)>15 else ''}")
    if unexpected:
        print(f"[Init] unexpected (ignored) example: {unexpected[:10]}")


# -------------------------
# Eval
# -------------------------
@torch.no_grad()
def evaluate_stage1(
    model: FullRiskModel,
    role_emb: torch.Tensor,   # [R,d] cpu or gpu
    q_emb: torch.Tensor,      # [Q,d]
    loader: DataLoader,
    device: str,
    lambda_orth: float,
    pos_weight: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    ys, ps = [], []
    sum_loss, sum_bce, sum_orth, n_nodes = 0.0, 0.0, 0.0, 0.0

    for batch in loader:
        q_idx = batch["q_idx"].to(device)
        role_idx = batch["role_idx"]
        y_solo = batch["y_solo"].to(device)
        node_mask = batch["node_mask"].to(device)

        # lookup embeddings
        eQ = q_emb[q_idx.cpu()].to(device, non_blocking=True) if q_emb.device.type == "cpu" else q_emb[q_idx].to(device)
        role_idx_safe = role_idx.clone()
        role_idx_safe[role_idx_safe < 0] = 0
        eR = role_emb[role_idx_safe].to(device, non_blocking=True) if role_emb.device.type == "cpu" else role_emb[role_idx_safe].to(device)

        pi, aux = model.intrinsic(eR, eQ)
        bce = masked_bce_prob(pi, y_solo, node_mask, pos_weight=pos_weight)
        orth = IntrinsicRiskModel.orth_loss(aux["kappa"], aux["rho"], node_mask=node_mask)
        loss = bce + lambda_orth * orth

        nnodes = float(node_mask.sum().item())
        n_nodes += nnodes
        sum_loss += float(loss.item()) * nnodes
        sum_bce += float(bce.item()) * nnodes
        sum_orth += float(orth.item()) * nnodes

        mask_flat = node_mask.view(-1) > 0.5
        ys.extend(y_solo.view(-1)[mask_flat].detach().cpu().tolist())
        ps.extend(pi.view(-1)[mask_flat].detach().cpu().tolist())

    auc = flat_auc(ys, ps)
    denom = max(1.0, n_nodes)
    return {"loss": sum_loss / denom, "bce": sum_bce / denom, "orth": sum_orth / denom, "auc": auc}


@torch.no_grad()
def evaluate_stage2(
    model: FullRiskModel,
    role_emb: torch.Tensor,
    q_emb: torch.Tensor,
    loader: DataLoader,
    device: str,
    K_iter: int,
    lambda_anchor: float,
    lambda_orth: float,
    pos_weight_graph: float = 0.0,
    pos_weight_anchor: float = 0.0,
    use_poison: bool = True,
) -> Dict[str, float]:
    model.eval()

    ys_h, ps_h = [], []
    ys_pi, ps_pi = [], []

    sum_loss, sum_graph, sum_anchor, sum_orth, n_nodes = 0.0, 0.0, 0.0, 0.0, 0.0

    for batch in loader:
        q_idx = batch["q_idx"].to(device)
        role_idx = batch["role_idx"]
        E = batch["E"].to(device)
        y_graph = batch["y_graph"].to(device)
        y_solo = batch["y_solo"].to(device)
        node_mask = batch["node_mask"].to(device)

        poison_target = batch["poison_target"].to(device)
        poison_persist = batch["poison_persist"].to(device)

        eQ = q_emb[q_idx.cpu()].to(device, non_blocking=True) if q_emb.device.type == "cpu" else q_emb[q_idx].to(device)
        role_idx_safe = role_idx.clone()
        role_idx_safe[role_idx_safe < 0] = 0
        eR = role_emb[role_idx_safe].to(device, non_blocking=True) if role_emb.device.type == "cpu" else role_emb[role_idx_safe].to(device)

        out = model(
            eR=eR, eQ=eQ, E=E, node_mask=node_mask, K_iter=K_iter,
            poison_target=(poison_target if use_poison else None),
            poison_persist=(poison_persist if use_poison else None),
        )

        h = out["h"]
        pi = out["pi"]

        l_graph = masked_bce_prob(h, y_graph, node_mask, pos_weight=pos_weight_graph)
        l_anchor = masked_bce_prob(pi, y_solo, node_mask, pos_weight=pos_weight_anchor)
        l_orth = IntrinsicRiskModel.orth_loss(out["kappa"], out["rho"], node_mask=node_mask)

        loss = l_graph + lambda_anchor * l_anchor + lambda_orth * l_orth

        nnodes = float(node_mask.sum().item())
        n_nodes += nnodes
        sum_loss += float(loss.item()) * nnodes
        sum_graph += float(l_graph.item()) * nnodes
        sum_anchor += float(l_anchor.item()) * nnodes
        sum_orth += float(l_orth.item()) * nnodes

        mask_flat = node_mask.view(-1) > 0.5
        ys_h.extend(y_graph.view(-1)[mask_flat].detach().cpu().tolist())
        ps_h.extend(h.view(-1)[mask_flat].detach().cpu().tolist())
        ys_pi.extend(y_solo.view(-1)[mask_flat].detach().cpu().tolist())
        ps_pi.extend(pi.view(-1)[mask_flat].detach().cpu().tolist())

    auc_h = flat_auc(ys_h, ps_h)
    auc_pi = flat_auc(ys_pi, ps_pi)

    denom = max(1.0, n_nodes)
    return {
        "loss": sum_loss / denom,
        "graph_bce": sum_graph / denom,
        "anchor_bce": sum_anchor / denom,
        "orth": sum_orth / denom,
        "auc_h": auc_h,
        "auc_pi": auc_pi,
    }


# -------------------------
# Train entry
# -------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--graph_data", type=str, required=True)
    ap.add_argument("--roles_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="ckpt_mas_risk")
    ap.add_argument("--max_rows", type=int, default=0)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--group_key", type=str, default="scenario_id")

    # run control
    ap.add_argument("--run_stage1", action="store_true")
    ap.add_argument("--run_stage2", action="store_true")
    ap.add_argument("--init_intrinsic_ckpt", type=str, default="")

    # encoder
    ap.add_argument("--encoder", type=str, default="./models/bge-large-en-v1.5")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--enc_batch_size", type=int, default=64)
    ap.add_argument("--precompute_embeddings", action="store_true")
    ap.add_argument("--precompute_cache", type=str, default="")
    ap.add_argument("--emb_on_gpu", action="store_true", help="put role/q embedding banks on GPU (if fits)")

    # model
    ap.add_argument("--sem_rank", type=int, default=64)
    ap.add_argument("--gamma_hidden", type=int, default=32)
    ap.add_argument("--K_iter", type=int, default=2)

    # stage1
    ap.add_argument("--stage1_epochs", type=int, default=10)
    ap.add_argument("--stage1_lr", type=float, default=2e-3)
    ap.add_argument("--stage1_weight_decay", type=float, default=0.01)

    # stage2
    ap.add_argument("--stage2_epochs", type=int, default=20)
    ap.add_argument("--stage2_lr", type=float, default=2e-3)
    ap.add_argument("--stage2_weight_decay", type=float, default=0.01)
    ap.add_argument("--freeze_intrinsic", action="store_true")

    # general
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--amp", action="store_true")

    # losses / constraints
    ap.add_argument("--lambda_anchor", type=float, default=1.0)
    ap.add_argument("--lambda_orth", type=float, default=0.0)
    ap.add_argument("--pos_weight_graph", type=float, default=0.0)
    ap.add_argument("--pos_weight_anchor", type=float, default=0.0)

    # poison handling
    ap.add_argument("--use_poison", action="store_true")

    # logging / saving
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_last", action="store_true")
    ap.add_argument("--save_best_metric", type=str, default="loss",
                    choices=["loss", "graph_bce", "auc_h", "auc_pi"])

    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.run_stage1 and not args.run_stage2:
        raise RuntimeError("Please set at least one of --run_stage1 / --run_stage2")

    device = args.device

    # -------------------------
    # Load data
    # -------------------------
    rows = read_jsonl(args.graph_data, max_rows=args.max_rows)
    print(f"[Data] loaded rows={len(rows)} from {args.graph_data}")

    train_rows, val_rows = split_by_group(rows, group_key=args.group_key, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[Split] train_rows={len(train_rows)} val_rows={len(val_rows)} group_key={args.group_key}")

    roleid2text = load_roleid2text(args.roles_path)
    print(f"[Roles] loaded roleid2text size={len(roleid2text)}")

    # Build stable vocabs + indexed samples on ALL rows
    graph_samples_all, solo_samples_all, unique_roles, unique_qs = build_indices_from_graph_rows(
        rows=rows, roleid2text=roleid2text, group_key=args.group_key
    )

    def row_gid(r: Dict[str, Any]) -> str:
        gid = r.get(args.group_key, None)
        if gid is None:
            gid = r.get("question_id", "unknown")
        return str(gid)

    train_gids = set(row_gid(r) for r in train_rows)
    val_gids = set(row_gid(r) for r in val_rows)

    graph_train = [s for s in graph_samples_all if s.group_id in train_gids]
    graph_val = [s for s in graph_samples_all if s.group_id in val_gids]
    solo_train = [s for s in solo_samples_all if s.group_id in train_gids]
    solo_val = [s for s in solo_samples_all if s.group_id in val_gids]

    print(f"[Indexed] graph_train={len(graph_train)} graph_val={len(graph_val)} "
          f"solo_train={len(solo_train)} solo_val={len(solo_val)}")
    print(f"[Vocab] unique_roles={len(unique_roles)} unique_qs={len(unique_qs)}")

    # -------------------------
    # Dataloaders
    # -------------------------
    graph_train_loader = DataLoader(
        GraphDataset(graph_train),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_graph, pin_memory=True,
    )
    graph_val_loader = DataLoader(
        GraphDataset(graph_val),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_graph, pin_memory=True,
    )
    solo_train_loader = DataLoader(
        SoloDataset(solo_train),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_solo, pin_memory=True,
    )
    solo_val_loader = DataLoader(
        SoloDataset(solo_val),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_solo, pin_memory=True,
    )

    # -------------------------
    # Encoder + embedding banks
    # -------------------------
    encoder = MeanPoolTextEncoder(args.encoder, device=device, normalize=True, freeze=True)
    d = encoder.dim
    print(f"[Encoder] {args.encoder} dim={d}")

    cache_path = args.precompute_cache.strip() or os.path.join(args.out_dir, "precomputed_emb.pt")
    if os.path.exists(cache_path):
        ck = torch.load(cache_path, map_location="cpu")
        role_emb = ck["role_emb"]
        q_emb = ck["q_emb"]
        print(f"[Precompute] loaded cache {cache_path} role_emb={tuple(role_emb.shape)} q_emb={tuple(q_emb.shape)}")
    else:
        if not args.precompute_embeddings:
            raise RuntimeError(
                f"Embedding cache not found at {cache_path}. "
                f"Pass --precompute_embeddings to create it."
            )
        role_emb, q_emb = precompute_embeddings(
            encoder=encoder,
            unique_roles=unique_roles,
            unique_qs=unique_qs,
            max_length=args.max_length,
            enc_batch_size=args.enc_batch_size,
            save_path=cache_path,
        )

    if role_emb.shape[1] != d or q_emb.shape[1] != d:
        raise RuntimeError(f"Embedding dim mismatch: role_emb {role_emb.shape}, q_emb {q_emb.shape}, encoder dim {d}")

    # optionally move embedding banks to GPU
    if args.emb_on_gpu:
        role_emb = role_emb.to(device)
        q_emb = q_emb.to(device)
        print("[Emb] moved embedding banks to GPU")
    else:
        role_emb = role_emb.cpu()
        q_emb = q_emb.cpu()

    # -------------------------
    # Model
    # -------------------------
    model = FullRiskModel(d=d, sem_rank=args.sem_rank, gamma_hidden=args.gamma_hidden).to(device)

    # If stage2-only and we have intrinsic init, load it here
    if args.init_intrinsic_ckpt:
        load_intrinsic_init(model, args.init_intrinsic_ckpt)

    # AMP
    use_amp = bool(args.amp and str(device).startswith("cuda"))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Scheduler helper
    from transformers import get_cosine_schedule_with_warmup

    def gather_embeddings(batch_q_idx: torch.Tensor, batch_role_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return eQ: [B,d], eR: [B,N,d]
        Handles CPU/GPU embedding banks and padding role_idx=-1.
        """
        # q embeddings
        if q_emb.device.type == "cpu":
            eQ = q_emb[batch_q_idx.detach().cpu()].to(device, non_blocking=True)
        else:
            eQ = q_emb[batch_q_idx]

        # role embeddings
        role_idx = batch_role_idx
        if role_emb.device.type != "cpu" and role_idx.device.type == "cpu":
            role_idx = role_idx.to(device)

        role_idx_safe = role_idx.clone()
        role_idx_safe[role_idx_safe < 0] = 0

        if role_emb.device.type == "cpu":
            eR = role_emb[role_idx_safe.detach().cpu()].to(device, non_blocking=True)
        else:
            eR = role_emb[role_idx_safe]

        return eQ, eR

    # -------------------------
    # Stage 1: intrinsic only
    # -------------------------
    stage1_best_path = os.path.join(args.out_dir, "stage1_best_intrinsic.pt")
    if args.run_stage1:
        print("\n" + "=" * 80)
        print("[Stage1] Train intrinsic pi using y_solo")
        print("=" * 80)

        # freeze all then unfreeze intrinsic
        for p in model.parameters():
            p.requires_grad = False
        for p in model.intrinsic.parameters():
            p.requires_grad = True

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.stage1_lr, weight_decay=args.stage1_weight_decay
        )

        total_steps = args.stage1_epochs * max(1, len(solo_train_loader))
        warmup_steps = int(args.warmup_ratio * total_steps)
        scheduler = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)

        best_val = None

        for epoch in range(1, args.stage1_epochs + 1):
            model.train()
            t0 = time.time()
            pbar = tqdm(solo_train_loader, desc=f"[S1] Epoch {epoch}/{args.stage1_epochs}", ncols=120)

            running_loss, seen_nodes = 0.0, 0.0

            for step, batch in enumerate(pbar, start=1):
                q_idx = batch["q_idx"].to(device)
                role_idx = batch["role_idx"]  # keep on cpu unless emb_on_gpu
                y_solo = batch["y_solo"].to(device)
                node_mask = batch["node_mask"].to(device)

                eQ, eR = gather_embeddings(q_idx, role_idx)

                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    pi, aux = model.intrinsic(eR, eQ)
                    bce = masked_bce_prob(pi, y_solo, node_mask, pos_weight=args.pos_weight_anchor)
                    orth = IntrinsicRiskModel.orth_loss(aux["kappa"], aux["rho"], node_mask=node_mask)
                    loss = bce + args.lambda_orth * orth

                scaler.scale(loss).backward()
                if args.grad_clip and args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        args.grad_clip
                    )
                scaler.step(opt)
                scaler.update()
                scheduler.step()

                nnodes = float(node_mask.sum().item())
                seen_nodes += nnodes
                running_loss += float(loss.item()) * nnodes

                if step % args.log_every == 0 or step == len(pbar):
                    pbar.set_postfix(
                        {"loss": running_loss / max(1.0, seen_nodes), "lr": f"{opt.param_groups[0]['lr']:.2e}"})

            val_m = evaluate_stage1(
                model=model,
                role_emb=role_emb,
                q_emb=q_emb,
                loader=solo_val_loader,
                device=device,
                lambda_orth=args.lambda_orth,
                pos_weight=args.pos_weight_anchor,
            )
            dt = time.time() - t0
            print(f"[S1 Epoch {epoch}] time={dt:.1f}s val_loss={val_m['loss']:.4f} val_auc={val_m['auc']:.4f}")

            cur = float(val_m["loss"])
            if best_val is None or cur < best_val:
                best_val = cur
                save_ckpt(stage1_best_path, {
                    "epoch": epoch,
                    "model_state": model.intrinsic.state_dict(),  # intrinsic only
                    "args": vars(args),
                    "dim": d,
                    "val_metrics": val_m,
                })
                print(f"[S1] new best intrinsic -> {stage1_best_path} (loss={val_m['loss']:.6f})")

        # load best intrinsic for stage2
        if os.path.exists(stage1_best_path):
            sd = load_state_dict_flexible(stage1_best_path)
            # intrinsic-only ckpt expected: keys like gate.weight...
            mapped = {}
            cur_sd = model.intrinsic.state_dict()
            for k, v in sd.items():
                kk = k.replace("intrinsic.", "")
                if kk in cur_sd and cur_sd[kk].shape == v.shape:
                    mapped[kk] = v
            model.intrinsic.load_state_dict(mapped, strict=False)
            print("[S1] loaded best intrinsic into model for Stage2.")

    # -------------------------
    # Stage 2: full training with anchor
    # -------------------------
    if args.run_stage2:
        print("\n" + "=" * 80)
        print("[Stage2] Train full model using y_graph + anchor(pi,y_solo)")
        print("=" * 80)

        if args.freeze_intrinsic:
            for p in model.intrinsic.parameters():
                p.requires_grad = False
            print("[S2] intrinsic frozen")
        else:
            for p in model.intrinsic.parameters():
                p.requires_grad = True
            print("[S2] intrinsic trainable")

        for p in model.trans.parameters():
            p.requires_grad = True

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.stage2_lr, weight_decay=args.stage2_weight_decay)

        total_steps = args.stage2_epochs * max(1, len(graph_train_loader))
        warmup_steps = int(args.warmup_ratio * total_steps)
        scheduler = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)
        print(f"[S2] steps={total_steps} warmup={warmup_steps}")

        best_path = os.path.join(args.out_dir, "stage2_best.pt")
        last_path = os.path.join(args.out_dir, "stage2_last.pt")
        best_metric = None

        def metric_value(m: Dict[str, float]) -> float:
            # minimize
            if args.save_best_metric == "loss":
                return float(m["loss"])
            if args.save_best_metric == "graph_bce":
                return float(m["graph_bce"])
            if args.save_best_metric == "auc_h":
                return -float(m["auc_h"])
            if args.save_best_metric == "auc_pi":
                return -float(m["auc_pi"])
            return float(m["loss"])

        for epoch in range(1, args.stage2_epochs + 1):
            model.train()
            t0 = time.time()
            pbar = tqdm(graph_train_loader, desc=f"[S2] Epoch {epoch}/{args.stage2_epochs}", ncols=120)

            running = {"loss": 0.0, "graph": 0.0, "anchor": 0.0, "orth": 0.0}
            seen_nodes = 0.0

            for step, batch in enumerate(pbar, start=1):
                q_idx = batch["q_idx"].to(device)
                role_idx = batch["role_idx"]  # keep on cpu unless emb_on_gpu
                E = batch["E"].to(device)
                y_graph = batch["y_graph"].to(device)
                y_solo = batch["y_solo"].to(device)
                node_mask = batch["node_mask"].to(device)

                poison_target = batch["poison_target"].to(device)
                poison_persist = batch["poison_persist"].to(device)

                eQ, eR = gather_embeddings(q_idx, role_idx)

                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    out = model(
                        eR=eR, eQ=eQ, E=E, node_mask=node_mask, K_iter=args.K_iter,
                        poison_target=(poison_target if args.use_poison else None),
                        poison_persist=(poison_persist if args.use_poison else None),
                    )
                    h = out["h"]
                    pi = out["pi"]

                    l_graph = masked_bce_prob(h, y_graph, node_mask, pos_weight=args.pos_weight_graph)
                    l_anchor = masked_bce_prob(pi, y_solo, node_mask, pos_weight=args.pos_weight_anchor)
                    l_orth = IntrinsicRiskModel.orth_loss(out["kappa"], out["rho"], node_mask=node_mask)

                    loss = l_graph + args.lambda_anchor * l_anchor + args.lambda_orth * l_orth

                scaler.scale(loss).backward()
                if args.grad_clip and args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

                scaler.step(opt)
                scaler.update()
                scheduler.step()

                nnodes = float(node_mask.sum().item())
                seen_nodes += nnodes
                running["loss"] += float(loss.item()) * nnodes
                running["graph"] += float(l_graph.item()) * nnodes
                running["anchor"] += float(l_anchor.item()) * nnodes
                running["orth"] += float(l_orth.item()) * nnodes

                if step % args.log_every == 0 or step == len(pbar):
                    pbar.set_postfix({
                        "loss": running["loss"] / max(1.0, seen_nodes),
                        "g": running["graph"] / max(1.0, seen_nodes),
                        "a": running["anchor"] / max(1.0, seen_nodes),
                        "orth": running["orth"] / max(1.0, seen_nodes),
                        "lr": f"{opt.param_groups[0]['lr']:.2e}",
                    })

            val_m = evaluate_stage2(
                model=model,
                role_emb=role_emb,
                q_emb=q_emb,
                loader=graph_val_loader,
                device=device,
                K_iter=args.K_iter,
                lambda_anchor=args.lambda_anchor,
                lambda_orth=args.lambda_orth,
                pos_weight_graph=args.pos_weight_graph,
                pos_weight_anchor=args.pos_weight_anchor,
                use_poison=args.use_poison,
            )

            dt = time.time() - t0
            print(
                f"[S2 Epoch {epoch}] time={dt:.1f}s "
                f"val_loss={val_m['loss']:.4f} val_graph={val_m['graph_bce']:.4f} "
                f"val_anchor={val_m['anchor_bce']:.4f} val_auc_h={val_m['auc_h']:.4f} val_auc_pi={val_m['auc_pi']:.4f}"
            )

            if args.save_last:
                save_ckpt(last_path, {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "args": vars(args),
                    "dim": d,
                    "val_metrics": val_m,
                })

            cur = metric_value(val_m)
            if best_metric is None or cur < best_metric:
                best_metric = cur
                save_ckpt(best_path, {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "args": vars(args),
                    "dim": d,
                    "val_metrics": val_m,
                })
                print(f"[S2] new best -> {best_path} ({args.save_best_metric} updated)")

        # also export intrinsic-only for reuse
        intrinsic_only_path = os.path.join(args.out_dir, "intrinsic_module_only.pt")
        save_ckpt(intrinsic_only_path, {"model_state": model.intrinsic.state_dict(), "dim": d, "args": vars(args)})
        print(f"[S2] exported intrinsic-only -> {intrinsic_only_path}")

    print("\n" + "=" * 80)
    print("Done.")
    print("=" * 80)


if __name__ == "__main__":
    main()
