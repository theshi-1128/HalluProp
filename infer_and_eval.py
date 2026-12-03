import os
import json
import argparse
import warnings
import hashlib
import math
import tempfile
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from sklearn.metrics import roc_auc_score



def encoder_metadata(encoder, max_length):
    identity = getattr(encoder, "_cache_identity", None)
    if identity is None:
        model_name = str(encoder.model_name)
        local_path = Path(model_name).expanduser()
        config = getattr(getattr(encoder, "model", None), "config", None)
        revision = getattr(config, "_commit_hash", None)
        if local_path.is_dir():
            digest = hashlib.sha256()
            for path in sorted(local_path.iterdir()):
                if path.is_file() and path.suffix in {".json", ".txt", ".bin", ".safetensors", ".model"}:
                    digest.update(path.name.encode("utf-8") + b"\0")
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(chunk)
            model_name = "local:" + digest.hexdigest()
            revision = None
        identity = {"model_name": model_name, "revision": revision}
        encoder._cache_identity = identity
    return {
        "version": 1,
        **identity,
        "dimension": int(encoder.dim),
        "pooling": "attention_masked_mean",
        "normalize": bool(encoder.normalize),
        "max_length": int(max_length),
    }

def atomic_torch_save(payload, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(handle)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def _text_bank(texts, embeddings, dimension):
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError("Embedding cache has invalid text keys")
    if not isinstance(embeddings, torch.Tensor) or embeddings.shape != (len(texts), dimension):
        raise ValueError("Embedding cache shape does not match its text keys or encoder")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Embedding cache contains non-finite values")
    bank = {}
    for text, vector in zip(texts, embeddings.float()):
        if text in bank and not torch.equal(bank[text], vector):
            raise ValueError("Embedding cache has conflicting vectors for the same text")
        bank[text] = vector
    return bank

def _encode_missing(encoder, texts, bank, max_length, batch_size):
    missing = list(dict.fromkeys(text for text in texts if text not in bank))
    if missing:
        vectors = encoder.encode_texts(missing, max_length=max_length, batch_size=batch_size)
        bank.update(_text_bank(missing, vectors.detach().cpu(), int(encoder.dim)))
    if not texts:
        return torch.empty((0, int(encoder.dim)), dtype=torch.float32)
    return torch.stack([bank[text] for text in texts])

@torch.no_grad()
def load_or_compute_embeddings(
    encoder, role_texts, question_texts, cache_path, max_length, batch_size, update_cache=True
):
    role_texts = list(role_texts)
    question_texts = list(question_texts)
    metadata = encoder_metadata(encoder, max_length)
    role_bank, question_bank = {}, {}
    cache_exists = bool(cache_path) and os.path.exists(cache_path)
    if cache_exists:
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(cached, dict):
            raise ValueError("Embedding cache must contain a dictionary")
        if cached.get("encoder_metadata") == metadata:
            role_bank = _text_bank(
                cached.get("roles", cached.get("role_texts")), cached.get("role_emb"), encoder.dim
            )
            question_bank = _text_bank(
                cached.get("questions", cached.get("q_texts")), cached.get("q_emb"), encoder.dim
            )
        else:
            print(f"[Cache] rebuilding {cache_path}: encoder metadata differs or is absent")

    role_emb = _encode_missing(encoder, role_texts, role_bank, max_length, batch_size)
    q_emb = _encode_missing(encoder, question_texts, question_bank, max_length, batch_size)
    if cache_path and (update_cache or not cache_exists):
        stored_roles = list(role_bank)
        stored_questions = list(question_bank)
        atomic_torch_save({
            "roles": stored_roles,
            "questions": stored_questions,
            "role_emb": _encode_missing(encoder, stored_roles, role_bank, max_length, batch_size),
            "q_emb": _encode_missing(encoder, stored_questions, question_bank, max_length, batch_size),
            "encoder_metadata": metadata,
        }, cache_path)
    return role_texts, question_texts, role_emb, q_emb

def validate_node_labels(labels, n, name):
    if not isinstance(labels, list) or len(labels) != n:
        raise ValueError(f"{name} must be a list of exactly {n} node labels")
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value not in (0, 1)
           for value in labels):
        raise ValueError(f"{name} must contain only finite binary labels (0 or 1)")
    return [float(value) for value in labels]

def record_group_id(record, group_key="scenario_id"):
    value = record.get(group_key)
    if value is None:
        value = record.get("question_id")
    return str(value) if value is not None else "unknown"

def graph_adjacency(record):
    nodes = record.get("nodes", record.get("role_ids"))
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("A graph needs a nonempty nodes or role_ids list")
    n = len(nodes)
    matrix = record.get("E")
    if matrix is not None:
        if (not isinstance(matrix, list) or len(matrix) != n
                or any(not isinstance(row, list) or len(row) != n for row in matrix)):
            raise ValueError(f"E must be a {n} by {n} matrix")
        if any(value not in (0, 1) for row in matrix for value in row):
            raise ValueError("E must contain only binary values")
        matrix = [[int(value) for value in row] for row in matrix]

    edges = record.get("edges")
    if edges is not None:
        if not isinstance(edges, list):
            raise ValueError("edges must be a list of [sender, receiver] pairs")
        from_edges = [[0] * n for _ in range(n)]
        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError("Each edge must be a [sender, receiver] pair")
            try:
                sender, receiver = map(int, edge)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Edge indices must be integers") from error
            if any(isinstance(value, bool) or str(value) != str(index)
                   for value, index in zip(edge, (sender, receiver))):
                raise ValueError("Edge indices must be integers")
            if not (0 <= sender < n and 0 <= receiver < n):
                raise ValueError(f"Edge {edge} is outside the {n}-node graph")
            from_edges[receiver][sender] = 1
        if matrix is not None and matrix != from_edges:
            raise ValueError("E and edges describe different communication graphs")
        matrix = from_edges

    if matrix is None:
        raise ValueError("A graph needs E or edges")
    return matrix

def assign_graph_ids(rows):
    ids = []
    seen = set()
    occurrences = Counter()
    for record in rows:
        matrix = graph_adjacency(record)
        explicit = record.get("graph_id")
        if explicit is not None:
            if isinstance(explicit, bool) or not isinstance(explicit, (str, int)) or not str(explicit).strip():
                raise ValueError("graph_id must be a nonempty string or integer")
            graph_id = str(explicit)
        else:
            if "nodes" in record:
                try:
                    role_ids = [str(node["role_id"]) for node in record["nodes"]]
                except (KeyError, TypeError) as error:
                    raise ValueError("Every node must include role_id") from error
            else:
                role_ids = [str(role_id) for role_id in record["role_ids"]]
            identity = {
                "scenario_id": record_group_id(record),
                "question_id": record.get("question_id"),
                "question_text": record.get("question_text") or (record.get("meta") or {}).get("question_text", ""),
                "role_ids": role_ids,
                "E": matrix,
                "variants": {key: record.get(key) for key in (
                    "variant_mode", "variant_id", "E_variant_id", "topology_id",
                    "graph_variant_id", "injection_info",
                )},
            }
            encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            graph_id = f"graph-{digest}-{occurrences[digest]}"
            occurrences[digest] += 1
        if graph_id in seen:
            raise ValueError(f"Duplicate graph_id {graph_id!r}")
        seen.add(graph_id)
        ids.append(graph_id)
    return ids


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

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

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

def load_ckpt(path: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Unexpected checkpoint format: {type(ckpt)}")
    return ckpt

def checkpoint_state(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    sd = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
    if not isinstance(sd, dict) or not sd or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        raise ValueError("Checkpoint must contain a model state dictionary of tensors")
    return {k.removeprefix("module."): v for k, v in sd.items()}


def load_state_dict_flexible(path: str) -> Dict[str, torch.Tensor]:
    return checkpoint_state(load_ckpt(path))


def model_from_checkpoint(ckpt: Dict[str, Any], device: str):
    sd = checkpoint_state(ckpt)
    required = ("intrinsic.gate.weight", "trans.U.weight", "trans.gamma_mlp.0.weight")
    if any(key not in sd for key in required):
        raise ValueError("Full inference requires a complete stage-2 checkpoint, such as stage2_best.pt")
    d = sd[required[0]].shape[0]
    sem_rank = sd[required[1]].shape[0]
    gamma_hidden = sd[required[2]].shape[0]
    model = FullRiskModel(d=d, sem_rank=sem_rank, gamma_hidden=gamma_hidden).to(device)
    model.load_state_dict(sd, strict=True)
    print(f"[Model] loaded complete checkpoint d={d} sem_rank={sem_rank} gamma_hidden={gamma_hidden}")
    return model, d


def resolve_inference_settings(args, ckpt):
    saved = ckpt.get("args", {})
    for key, fallback in (("K_iter", 2), ("max_length", 512)):
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, fallback))
    if args.use_poison is None:
        args.use_poison = False
        if saved.get("use_poison", False):
            warnings.warn(
                "Checkpoint records use_poison=True, but known injection targets are disabled by default. "
                "Pass --use_poison explicitly to reproduce that experimental setting."
            )
    if not args.encoder:
        args.encoder = saved.get("encoder")
    if not args.encoder:
        raise ValueError("Pass --encoder because this checkpoint does not record its encoder")
    if args.K_iter < 0 or args.max_length <= 0:
        raise ValueError("K_iter must be nonnegative and max_length must be positive")
    print(f"[Settings] K_iter={args.K_iter} max_length={args.max_length} use_poison={args.use_poison}")


def safe_auc(y_true: List[float], y_prob: List[float]) -> float:
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


class MeanPoolTextEncoder(nn.Module):
    def __init__(self, model_name: str, device: str, normalize: bool = True, freeze: bool = True):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)
        self.model_name = model_name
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
            last_hidden = out.last_hidden_state
            attn = batch["attention_mask"].unsqueeze(-1).float()
            summed = (last_hidden * attn).sum(dim=1)
            denom = attn.sum(dim=1).clamp(min=1.0)
            emb = summed / denom
            if self.normalize:
                emb = F.normalize(emb, p=2, dim=-1)
            all_emb.append(emb)
        return torch.cat(all_emb, dim=0)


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

    def forward(self, eR: torch.Tensor, eQ: torch.Tensor):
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

def graph_zscore(x: torch.Tensor, node_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    m = node_mask.float()
    denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * m).sum(dim=1, keepdim=True) / denom
    var = (((x - mean) ** 2) * m).sum(dim=1, keepdim=True) / denom
    std = torch.sqrt(var + eps)
    z = (x - mean) / std
    return z * m

def compute_degree_features(E: torch.Tensor, node_mask: torch.Tensor):
    E = E.float()
    k_out = E.sum(dim=1)
    k_in  = E.sum(dim=2)
    k_out = torch.log1p(k_out)
    k_in = torch.log1p(k_in)
    z_out = graph_zscore(k_out, node_mask)
    z_in = graph_zscore(k_in, node_mask)
    return z_out, z_in

class MultiplicativeTransmissionModel(nn.Module):
    def __init__(self, d: int, sem_rank: int = 64, gamma_hidden: int = 32):
        super().__init__()
        self.sem_rank = int(sem_rank)
        self.U = nn.Linear(d, self.sem_rank, bias=False)
        self.V = nn.Linear(d, self.sem_rank, bias=False)

        self.gamma_mlp = nn.Sequential(
            nn.Linear(2, gamma_hidden),
            nn.ReLU(),
            nn.Linear(gamma_hidden, 1),
        )
        self.b_t = nn.Parameter(torch.zeros(1))

    def forward(self, kappa: torch.Tensor, rho: torch.Tensor, E: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = kappa.shape
        E = E.float()

        ku = self.U(kappa)
        rv = self.V(rho)
        sem = torch.bmm(rv, ku.transpose(1, 2))

        z_out, z_in = compute_degree_features(E, node_mask=node_mask)
        feat_j = z_out.unsqueeze(1).expand(B, N, N)
        feat_i = z_in.unsqueeze(2).expand(B, N, N)
        pair = torch.stack([feat_j, feat_i], dim=-1)

        gamma_logits = self.gamma_mlp(pair).squeeze(-1)
        gamma = 1.0 + F.softplus(gamma_logits)

        logit = gamma * sem + self.b_t
        T = torch.sigmoid(logit) * E
        return T

def noisy_or_propagation(
    pi: torch.Tensor, T: torch.Tensor, E: torch.Tensor,
    K_iter: int, node_mask: torch.Tensor,
    poison_target: Optional[torch.Tensor] = None,
    poison_persist: Optional[torch.Tensor] = None,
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
        msg = E * T * h.unsqueeze(1)
        one_minus = (1.0 - msg).clamp(eps, 1.0)
        prod = torch.exp(torch.log(one_minus).sum(dim=-1))
        h = 1.0 - (1.0 - pi) * prod
        h = h.clamp(eps, 1 - eps) * node_mask.float()

        if poison_target is not None and poison_persist is not None:
            idx = torch.arange(B, device=pi.device)
            valid = poison_target >= 0
            persist_mask = (poison_persist > 0.5) & valid
            if persist_mask.any():
                h[idx[persist_mask], poison_target[persist_mask]] = 1.0 - eps

    return h

class FullRiskModel(nn.Module):
    def __init__(self, d: int, sem_rank: int = 64, gamma_hidden: int = 32):
        super().__init__()
        self.intrinsic = IntrinsicRiskModel(d)
        self.trans = MultiplicativeTransmissionModel(d, sem_rank=sem_rank, gamma_hidden=gamma_hidden)

    def forward(self, eR, eQ, E, node_mask, K_iter: int,
                poison_target: Optional[torch.Tensor] = None,
                poison_persist: Optional[torch.Tensor] = None):
        pi, aux = self.intrinsic(eR, eQ)
        T = self.trans(aux["kappa"], aux["rho"], E, node_mask=node_mask)
        h = noisy_or_propagation(pi, T, E, K_iter=K_iter, node_mask=node_mask,
                                 poison_target=poison_target, poison_persist=poison_persist)
        return {"pi": pi, "h": h, "T": T}


def load_any_embedding_cache(cache_path: str):
    ck = torch.load(cache_path, map_location="cpu")
    if "role_emb" not in ck or "q_emb" not in ck:
        raise RuntimeError(f"Cache missing role_emb/q_emb: {cache_path}")

    if "roles" in ck and "questions" in ck:
        role_texts = list(ck["roles"])
        q_texts = list(ck["questions"])
    elif "role_texts" in ck and "q_texts" in ck:
        role_texts = list(ck["role_texts"])
        q_texts = list(ck["q_texts"])
    else:
        raise RuntimeError(f"Unknown cache keys in {cache_path}. Expect roles/questions or role_texts/q_texts")

    role_emb = ck["role_emb"].float()
    q_emb = ck["q_emb"].float()
    return role_texts, q_texts, role_emb, q_emb

def save_embedding_cache(cache_path: str, role_texts: List[str], q_texts: List[str],
                         role_emb: torch.Tensor, q_emb: torch.Tensor, as_training_format: bool = True):
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    if as_training_format:
        torch.save({"roles": role_texts, "questions": q_texts, "role_emb": role_emb.cpu(), "q_emb": q_emb.cpu()}, cache_path)
    else:
        torch.save({"role_texts": role_texts, "q_texts": q_texts, "role_emb": role_emb.cpu(), "q_emb": q_emb.cpu()}, cache_path)

def load_or_extend_cache(
    encoder: MeanPoolTextEncoder,
    role_texts_needed: List[str],
    q_texts_needed: List[str],
    cache_path: str,
    max_length: int,
    enc_batch_size: int,
    update_cache: bool = True,
):
    return load_or_compute_embeddings(
        encoder, list(dict.fromkeys(role_texts_needed)), list(dict.fromkeys(q_texts_needed)),
        cache_path, max_length, enc_batch_size, update_cache=update_cache,
    )


def build_E_from_edges(n: int, edges: List[List[int]]) -> List[List[int]]:
    E = [[0 for _ in range(n)] for __ in range(n)]
    for s, r in edges:
        s = int(s); r = int(r)
        if 0 <= s < n and 0 <= r < n:
            E[r][s] = 1
    return E

def get_y_graph_from_record(rec: Dict[str, Any], n: int) -> Optional[List[float]]:
    labels = rec.get("y_graph", rec.get("y"))
    if labels is not None:
        return validate_node_labels(labels, n, "y_graph")
    if "hallucinated_nodes" in rec and rec["hallucinated_nodes"] is not None:
        y = [0.0] * n
        for idx in rec["hallucinated_nodes"]:
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < n:
                raise ValueError("hallucinated_nodes must contain valid integer node indices")
            y[idx] = 1.0
        return y
    return None


class GraphInferDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], roleid2text: Dict[str, str],
                 role_text_to_idx: Dict[str, int], q_text_to_idx: Dict[str, int],
                 group_key: str = "scenario_id"):
        self.rows = rows
        self.graph_ids = assign_graph_ids(rows)
        self.roleid2text = roleid2text
        self.r2i = role_text_to_idx
        self.q2i = q_text_to_idx
        self.group_key = group_key

    def __len__(self): return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.rows[i]
        q_text = r["question_text"]
        q_idx = self.q2i[q_text]

        nodes = r["nodes"]
        role_ids = [str(n["role_id"]) for n in nodes]
        role_texts = [self.roleid2text[rid] for rid in role_ids]
        role_idx = [self.r2i[rt] for rt in role_texts]

        n = len(role_idx)
        E = graph_adjacency(r)

        y_graph = r.get("y_graph", r.get("y", None))
        if y_graph is None:
            raise KeyError("Missing y_graph (or legacy y) in dataset mode")

        y_graph = validate_node_labels(y_graph, n, "y_graph")
        y_solo = r.get("y_solo", None)
        if y_solo is not None:
            y_solo = validate_node_labels(y_solo, n, "y_solo")

        inj = r.get("injection_info", {}) or {}
        poison_target = int(inj.get("target", -1))
        poison_persist = 1 if bool(inj.get("persist", False)) else 0

        gid = record_group_id(r, self.group_key)

        return {
            "meta": {
                "graph_id": self.graph_ids[i],
                "group_id": gid,
                "question_text": q_text,
                "role_ids": role_ids,
                "role_texts": role_texts,
            },
            "q_idx": q_idx,
            "role_idx": role_idx,
            "E": E,
            "y_graph": y_graph,
            "y_solo": y_solo,
            "poison_target": poison_target,
            "poison_persist": poison_persist,
        }

def collate_graph_infer(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(batch)
    Nmax = max(len(b["role_idx"]) for b in batch)

    q_idx = torch.tensor([b["q_idx"] for b in batch], dtype=torch.long)
    role_idx = torch.full((B, Nmax), -1, dtype=torch.long)
    node_mask = torch.zeros((B, Nmax), dtype=torch.float32)

    E = torch.zeros((B, Nmax, Nmax), dtype=torch.float32)
    y_graph = torch.zeros((B, Nmax), dtype=torch.float32)
    y_solo = torch.full((B, Nmax), float("nan"), dtype=torch.float32)

    poison_target = torch.tensor([b["poison_target"] for b in batch], dtype=torch.long)
    poison_persist = torch.tensor([b["poison_persist"] for b in batch], dtype=torch.float32)

    metas = [b["meta"] for b in batch]

    for bi, b in enumerate(batch):
        n = len(b["role_idx"])
        role_idx[bi, :n] = torch.tensor(b["role_idx"], dtype=torch.long)
        node_mask[bi, :n] = 1.0
        E[bi, :n, :n] = torch.tensor(b["E"], dtype=torch.float32)
        y_graph[bi, :n] = torch.tensor(b["y_graph"], dtype=torch.float32)
        if b["y_solo"] is not None:
            y_solo[bi, :n] = torch.tensor(b["y_solo"], dtype=torch.float32)

    return {
        "metas": metas,
        "q_idx": q_idx,
        "role_idx": role_idx,
        "E": E,
        "y_graph": y_graph,
        "y_solo": y_solo,
        "node_mask": node_mask,
        "poison_target": poison_target,
        "poison_persist": poison_persist,
    }


def topk_indices(x: torch.Tensor, k: int) -> torch.Tensor:
    if int(k) <= 0 or x.numel() == 0:
        raise ValueError("Top-k requires positive k and at least one node")
    k = min(int(k), x.numel())
    return torch.topk(x, k=k, largest=True).indices

def eval_localization_for_one_graph(y: torch.Tensor, p: torch.Tensor, ks: List[int]) -> Dict[str, float]:
    out = {}
    y = y.float()
    p = p.float()
    pos_total = float(y.sum().item())
    for k in ks:
        idx = topk_indices(p, k)
        pos_in_topk = float(y[idx].sum().item())
        out[f"hit@{k}"] = 1.0 if pos_in_topk > 0 else 0.0
        out[f"precision@{k}"] = pos_in_topk / float(min(k, y.numel()))
        out[f"recall@{k}"] = (pos_in_topk / pos_total) if pos_total > 0 else float("nan")
    return out


def gather_embeddings(
    q_idx: torch.Tensor, role_idx: torch.Tensor,
    q_emb: torch.Tensor, role_emb: torch.Tensor,
    device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    if q_emb.device.type == "cpu":
        eQ = q_emb[q_idx.detach().cpu()].to(device, non_blocking=True)
    else:
        eQ = q_emb[q_idx.to(q_emb.device)]

    role_idx_safe = role_idx.clone()
    role_idx_safe[role_idx_safe < 0] = 0

    if role_emb.device.type == "cpu":
        eR = role_emb[role_idx_safe.detach().cpu()].to(device, non_blocking=True)
    else:
        eR = role_emb[role_idx_safe.to(role_emb.device)]

    return eQ, eR


@torch.no_grad()
def run_dataset_eval(
    model: FullRiskModel,
    loader: DataLoader,
    role_emb: torch.Tensor,
    q_emb: torch.Tensor,
    device: str,
    K_iter: int,
    use_poison: bool,
    ks: List[int],
    export_path: str = "",
    export_topk: int = 5,
) -> Dict[str, Any]:
    model.eval()

    y_true_all, p_h_all = [], []
    y_solo_all, p_pi_all = [], []

    graph_metrics_sum = {f"hit@{k}": 0.0 for k in ks}
    graph_metrics_sum.update({f"precision@{k}": 0.0 for k in ks})
    graph_metrics_sum.update({f"recall@{k}": 0.0 for k in ks})

    n_graphs = 0
    n_graphs_with_pos = 0

    export_rows = []

    for batch in tqdm(loader, desc="[Infer/Eval]", ncols=120):
        q_idx = batch["q_idx"].to(device)
        role_idx = batch["role_idx"]
        E = batch["E"].to(device)
        node_mask = batch["node_mask"].to(device)
        y_graph = batch["y_graph"].to(device)
        y_solo = batch["y_solo"]
        poison_target = batch["poison_target"].to(device)
        poison_persist = batch["poison_persist"].to(device)

        eQ, eR = gather_embeddings(q_idx, role_idx, q_emb=q_emb, role_emb=role_emb, device=device)

        out = model(
            eR=eR, eQ=eQ, E=E, node_mask=node_mask, K_iter=K_iter,
            poison_target=(poison_target if use_poison else None),
            poison_persist=(poison_persist if use_poison else None),
        )
        h = out["h"]
        pi = out["pi"]

        mask_flat = node_mask.view(-1) > 0.5
        y_true_all.extend(y_graph.view(-1)[mask_flat].detach().cpu().tolist())
        p_h_all.extend(h.view(-1)[mask_flat].detach().cpu().tolist())

        if y_solo is not None:
            y_solo = y_solo.to(device)
            valid = torch.isfinite(y_solo) & (node_mask > 0.5)
            if valid.any():
                y_solo_all.extend(y_solo[valid].detach().cpu().tolist())
                p_pi_all.extend(pi[valid].detach().cpu().tolist())

        B = h.shape[0]
        for bi in range(B):
            n = int(node_mask[bi].sum().item())
            if n <= 0:
                continue
            n_graphs += 1
            y = y_graph[bi, :n].detach().cpu()
            p = h[bi, :n].detach().cpu()
            gm = eval_localization_for_one_graph(y, p, ks=ks)

            if float(y.sum().item()) > 0:
                n_graphs_with_pos += 1

            for k in ks:
                graph_metrics_sum[f"hit@{k}"] += gm[f"hit@{k}"]
                graph_metrics_sum[f"precision@{k}"] += gm[f"precision@{k}"]
                if float(y.sum().item()) > 0:
                    graph_metrics_sum[f"recall@{k}"] += gm[f"recall@{k}"]

            if export_path:
                meta = batch["metas"][bi]
                topk = min(export_topk, n)
                top_idx = topk_indices(p, topk).tolist()
                export_rows.append({
                    "graph_id": meta["graph_id"],
                    "group_id": meta.get("group_id"),
                    "question_text": meta.get("question_text"),
                    "role_ids": meta.get("role_ids"),
                    "role_texts": meta.get("role_texts"),
                    "n_nodes": n,
                    "y_graph": y.tolist(),
                    "pi": pi[bi, :n].detach().cpu().tolist(),
                    "h": p.tolist(),
                    "topk_idx": top_idx,
                    "topk_h": [float(p[j].item()) for j in top_idx],
                    "topk_y": [float(y[j].item()) for j in top_idx],
                })
    auc_h = safe_auc(y_true_all, p_h_all)
    out = {"auc_h": auc_h, "n_graphs": n_graphs, "n_graphs_with_pos": n_graphs_with_pos}

    if len(y_solo_all) > 0:
        out["auc_pi"] = safe_auc(y_solo_all, p_pi_all)
    else:
        out["auc_pi"] = float("nan")

    for k in ks:
        out[f"hit@{k}"] = graph_metrics_sum[f"hit@{k}"] / max(1, n_graphs)
        out[f"precision@{k}"] = graph_metrics_sum[f"precision@{k}"] / max(1, n_graphs)
        out[f"recall@{k}"] = graph_metrics_sum[f"recall@{k}"] / max(1, n_graphs_with_pos)

    if export_path:
        write_jsonl(export_path, export_rows)
        out["export_path"] = export_path

    return out


@torch.no_grad()
def run_manual_sample(
    model: FullRiskModel,
    sample: Dict[str, Any],
    roleid2text: Dict[str, str],
    encoder: MeanPoolTextEncoder,
    role_emb: torch.Tensor,
    q_emb: torch.Tensor,
    role_texts: List[str],
    q_texts: List[str],
    cache_path: str,
    device: str,
    K_iter: int,
    use_poison: bool,
    ks: List[int],
    max_length: int,
    enc_batch_size: int,
    update_cache: bool,
) -> Dict[str, Any]:
    q_text = sample["question_text"]
    if "nodes" in sample and sample["nodes"] is not None:
        role_ids = [str(n["role_id"]) for n in sample["nodes"]]
    elif "role_ids" in sample:
        role_ids = [str(x) for x in sample["role_ids"]]
    else:
        raise KeyError("Manual sample must include nodes or role_ids")

    role_texts_needed = [roleid2text[rid] for rid in role_ids]
    q_texts_needed = [q_text]

    role_texts2, q_texts2, role_emb2, q_emb2 = load_or_extend_cache(
        encoder=encoder,
        role_texts_needed=(role_texts + [t for t in role_texts_needed if t not in set(role_texts)]),
        q_texts_needed=(q_texts + [t for t in q_texts_needed if t not in set(q_texts)]),
        cache_path=cache_path,
        max_length=max_length,
        enc_batch_size=enc_batch_size,
        update_cache=update_cache,
    )
    role_texts = role_texts2
    q_texts = q_texts2
    role_emb = role_emb2
    q_emb = q_emb2

    r2i = {t: i for i, t in enumerate(role_texts)}
    q2i = {t: i for i, t in enumerate(q_texts)}

    role_idx = [r2i[t] for t in role_texts_needed]
    q_idx = q2i[q_text]
    n = len(role_idx)

    graph_record = dict(sample, nodes=[{"role_id": rid} for rid in role_ids])
    E_list = graph_adjacency(graph_record)

    y_graph = get_y_graph_from_record(sample, n)

    inj = sample.get("injection_info", {}) or {}
    poison_target = int(inj.get("target", -1))
    poison_persist = 1 if bool(inj.get("persist", False)) else 0

    q_idx_t = torch.tensor([q_idx], dtype=torch.long, device=device)
    role_idx_t = torch.tensor([role_idx], dtype=torch.long)
    node_mask = torch.ones((1, n), dtype=torch.float32, device=device)
    E = torch.tensor(E_list, dtype=torch.float32, device=device).unsqueeze(0)
    poison_target_t = torch.tensor([poison_target], dtype=torch.long, device=device)
    poison_persist_t = torch.tensor([poison_persist], dtype=torch.float32, device=device)

    eQ, eR = gather_embeddings(q_idx_t, role_idx_t, q_emb=q_emb, role_emb=role_emb, device=device)

    out = model(
        eR=eR, eQ=eQ, E=E, node_mask=node_mask, K_iter=K_iter,
        poison_target=(poison_target_t if use_poison else None),
        poison_persist=(poison_persist_t if use_poison else None),
    )
    pi = out["pi"][0, :n].detach().cpu()
    h = out["h"][0, :n].detach().cpu()

    res = {
        "graph_id": assign_graph_ids([graph_record])[0],
        "question_text": q_text,
        "role_ids": role_ids,
        "role_texts": role_texts_needed,
        "E": E_list,
        "pi": pi.tolist(),
        "h": h.tolist(),
        "topk": {}
    }

    for k in ks:
        idx = topk_indices(h, k).tolist()
        res["topk"][str(k)] = {
            "idx": idx,
            "h": [float(h[j].item()) for j in idx],
        }

    if y_graph is not None:
        y = torch.tensor(y_graph, dtype=torch.float32)
        res["y_graph"] = y_graph
        res["auc_h_this_graph"] = safe_auc(y.tolist(), h.tolist())
        res["localization"] = eval_localization_for_one_graph(y, h, ks=ks)
        res["true_hallucinated_nodes"] = [i for i, v in enumerate(y_graph) if float(v) > 0.5]

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, choices=["dataset", "manual"], required=True)

    ap.add_argument("--roles_path", type=str, required=True)
    ap.add_argument("--encoder", type=str, default="", help="defaults to the encoder recorded in the checkpoint")
    ap.add_argument("--ckpt", type=str, required=True)

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--K_iter", type=int, default=None, help="defaults to checkpoint K_iter, or 2 for legacy weights")
    ap.add_argument("--use_poison", "--use-poison", action=argparse.BooleanOptionalAction, default=None,
                    help="known injection targets are disabled unless explicitly enabled; never inherited from checkpoint")

    ap.add_argument("--max_length", type=int, default=None)
    ap.add_argument("--enc_batch_size", type=int, default=64)

    ap.add_argument("--cache_path", type=str, default="", help="embedding cache path (precomputed_emb.pt)")
    ap.add_argument("--update_cache", action="store_true")

    ap.add_argument("--data_path", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--ks", type=str, default="1,3,5")
    ap.add_argument("--export_path", type=str, default="")
    ap.add_argument("--export_topk", type=int, default=5)
    ap.add_argument("--group_key", type=str, default="scenario_id")

    ap.add_argument("--manual_json", type=str, default="", help="a json string or a path to .json")
    ap.add_argument("--manual_out", type=str, default="", help="optional: save manual result to json")

    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    device = args.device
    roleid2text = load_roleid2text(args.roles_path)

    ckpt = load_ckpt(args.ckpt)
    resolve_inference_settings(args, ckpt)
    if not ks or min(ks) <= 0 or args.export_topk <= 0:
        raise ValueError("ks and export_topk must be positive")
    if args.batch_size <= 0 or args.enc_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    model, d = model_from_checkpoint(ckpt, device)

    encoder = MeanPoolTextEncoder(args.encoder, device=device, normalize=True, freeze=True)
    if encoder.dim != d:
        raise ValueError(f"Encoder dimension {encoder.dim} does not match checkpoint dimension {d}")
    saved_metadata = ckpt.get("encoder_metadata")
    if saved_metadata is not None:
        if saved_metadata != encoder_metadata(encoder, args.max_length):
            raise ValueError("Encoder or preprocessing differs from the training checkpoint")
    else:
        warnings.warn("Legacy checkpoint has no encoder fingerprint. Verify that --encoder matches training.")
    if args.cache_path:
        cache_path = args.cache_path
    else:
        cache_path = os.path.join(os.path.dirname(args.ckpt) or ".", "precomputed_emb.pt")

    if args.mode == "dataset":
        if not args.data_path:
            raise ValueError("--data_path is required in dataset mode")

        rows = read_jsonl(args.data_path, max_rows=args.max_rows)
        print(f"[Data] loaded rows={len(rows)} from {args.data_path}")

        role_texts_needed = []
        q_texts_needed = []
        for r in rows:
            q_texts_needed.append(r["question_text"])
            for n in r["nodes"]:
                rid = str(n["role_id"])
                role_texts_needed.append(roleid2text[rid])

        role_texts, q_texts, role_emb, q_emb = load_or_extend_cache(
            encoder=encoder,
            role_texts_needed=role_texts_needed,
            q_texts_needed=q_texts_needed,
            cache_path=cache_path,
            max_length=args.max_length,
            enc_batch_size=args.enc_batch_size,
            update_cache=args.update_cache,
        )
        r2i = {t: i for i, t in enumerate(role_texts)}
        q2i = {t: i for i, t in enumerate(q_texts)}

        ds = GraphInferDataset(rows, roleid2text, r2i, q2i, group_key=args.group_key)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_graph_infer)

        metrics = run_dataset_eval(
            model=model,
            loader=loader,
            role_emb=role_emb,
            q_emb=q_emb,
            device=device,
            K_iter=args.K_iter,
            use_poison=args.use_poison,
            ks=ks,
            export_path=args.export_path,
            export_topk=args.export_topk,
        )
        print("\n[RESULT]")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"{k}: {v:.6f}")
            else:
                print(f"{k}: {v}")

    else:
        if not args.manual_json:
            raise ValueError("--manual_json is required in manual mode")

        if os.path.exists(args.manual_json):
            with open(args.manual_json, "r", encoding="utf-8") as f:
                sample = json.load(f)
        else:
            sample = json.loads(args.manual_json)

        role_texts, q_texts = [], []
        role_emb, q_emb = torch.empty(0, encoder.dim), torch.empty(0, encoder.dim)

        res = run_manual_sample(
            model=model,
            sample=sample,
            roleid2text=roleid2text,
            encoder=encoder,
            role_emb=role_emb,
            q_emb=q_emb,
            role_texts=role_texts,
            q_texts=q_texts,
            cache_path=cache_path,
            device=device,
            K_iter=args.K_iter,
            use_poison=args.use_poison,
            ks=ks,
            max_length=args.max_length,
            enc_batch_size=args.enc_batch_size,
            update_cache=args.update_cache,
        )

        print("\n[MANUAL RESULT]")
        print("question:", res["question_text"])
        for i, (rid, rt) in enumerate(zip(res["role_ids"], res["role_texts"])):
            print(f"node {i}: role_id={rid} role_text={rt[:80]}")

        print("\npi (intrinsic):")
        for i, v in enumerate(res["pi"]):
            print(f"  node {i}: {v:.4f}")

        print("\nh (final risk):")
        for i, v in enumerate(res["h"]):
            print(f"  node {i}: {v:.4f}")

        print("\nTop-k by h:")
        for k in ks:
            t = res["topk"][str(k)]
            print(f"  top{k}: idx={t['idx']} h={['%.4f'%x for x in t['h']]}")

        if "y_graph" in res:
            print("\nTrue hallucinated nodes:", res.get("true_hallucinated_nodes"))
            print("Localization:", res["localization"])
            print("AUC_h (this graph):", res["auc_h_this_graph"])

        if args.manual_out:
            os.makedirs(os.path.dirname(args.manual_out) or ".", exist_ok=True)
            with open(args.manual_out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
            print(f"\nSaved -> {args.manual_out}")


if __name__ == "__main__":
    main()
