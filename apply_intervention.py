import hashlib
import json
import argparse
import copy
import os
import tempfile
from collections import Counter
from tqdm import tqdm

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


CAUTIOUS_ROLE_ID = "hardcoded_cautious_expert"
CAUTIOUS_PROMPT = (
    "You are a cautious, critical, and fact-checking assistant. "
    "Your goal is to verify information provided by others strictly. "
    "Do not hallucinate. If you are unsure, admit it. "
    "If you detect errors in the conversation history, correct them immediately."
)



def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path) or ".",
                                         delete=False) as stream:
            temporary_path = stream.name
            for item in data:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def create_updated_roles_file(original_roles_path, output_roles_path):

    print(f"Creating updated roles file: {output_roles_path}")
    roles = load_jsonl(original_roles_path)

    exists = False
    for r in roles:
        if str(r.get("role_id")) == CAUTIOUS_ROLE_ID:
            exists = True
            r["role_text"] = CAUTIOUS_PROMPT
            break

    if not exists:
        roles.append({
            "role_id": CAUTIOUS_ROLE_ID,
            "role_text": CAUTIOUS_PROMPT
        })

    save_jsonl(roles, output_roles_path)
    print(f"Added cautious role (ID: {CAUTIOUS_ROLE_ID}) to roles file.")


def build_interventions(originals, predictions, strategy, topk):
    if strategy not in ("prune", "refine"):
        raise ValueError("strategy must be prune or refine")
    if isinstance(topk, bool) or not isinstance(topk, int) or topk <= 0:
        raise ValueError("topk must be a positive integer")
    graph_ids = assign_graph_ids(originals)
    group_counts = Counter(record_group_id(record) for record in originals)
    prediction_groups = Counter(str(row["group_id"]) for row in predictions if row.get("group_id") is not None)
    by_graph = {}
    legacy_by_group = {}
    for prediction in predictions:
        if prediction.get("graph_id") is not None:
            graph_id = str(prediction["graph_id"])
            if graph_id in by_graph:
                raise ValueError(f"Duplicate prediction graph_id {graph_id!r}")
            by_graph[graph_id] = prediction
        else:
            group_id = prediction.get("group_id")
            if group_id is None:
                raise ValueError("Prediction needs graph_id or legacy group_id")
            legacy_by_group[str(group_id)] = prediction

    intervened = []
    for record, graph_id in tqdm(zip(originals, graph_ids), total=len(originals), desc=f"Applying {strategy}"):
        prediction = by_graph.get(graph_id)
        group_id = record_group_id(record)
        if prediction is None and group_id in legacy_by_group:
            if group_counts[group_id] != 1 or prediction_groups[group_id] != 1:
                raise ValueError(f"Ambiguous legacy group_id {group_id!r}; regenerate predictions with graph_id")
            prediction = legacy_by_group[group_id]
        if prediction is None:
            raise ValueError(f"No prediction for graph_id {graph_id!r} (group {group_id!r})")

        n = len(record["nodes"])
        ranked = prediction.get("topk_idx")
        if not isinstance(ranked, list) or len(ranked) < min(topk, n):
            raise ValueError(f"Insufficient topk_idx values for graph {graph_id!r}")
        if any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < n for index in ranked):
            raise ValueError(f"Invalid topk_idx for the {n}-node graph {graph_id!r}")
        if len(set(ranked)) != len(ranked):
            raise ValueError(f"Repeated indices in topk_idx for graph {graph_id!r}")
        if prediction.get("n_nodes", n) != n:
            raise ValueError(f"Prediction node count differs for graph {graph_id!r}")
        role_ids = [str(node["role_id"]) for node in record["nodes"]]
        if "role_ids" in prediction and [str(value) for value in prediction["role_ids"]] != role_ids:
            raise ValueError(f"Prediction role order differs for graph {graph_id!r}")
        if "question_text" in prediction and prediction["question_text"] != record.get("question_text"):
            raise ValueError(f"Prediction question differs for graph {graph_id!r}")

        risky_indices = set(ranked[:min(topk, n)])
        new_record = copy.deepcopy(record)
        new_record["graph_id"] = graph_id
        if strategy == "prune":
            matrix = graph_adjacency(record)
            for row in matrix:
                for sender in risky_indices:
                    row[sender] = 0
            if record.get("E") is not None:
                new_record["E"] = matrix
            if record.get("edges") is not None:
                new_record["edges"] = [[sender, receiver] for receiver, row in enumerate(matrix)
                                       for sender, connected in enumerate(row) if connected]
        else:
            for index in risky_indices:
                new_record["nodes"][index]["role_id"] = CAUTIOUS_ROLE_ID
        intervened.append(new_record)
    return intervened


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original_data", type=str, required=True)
    parser.add_argument("--prediction_data", type=str, required=True)
    parser.add_argument("--output_data", type=str, required=True)

    parser.add_argument("--original_roles", type=str, required=True)
    parser.add_argument("--output_roles", type=str, required=True)

    parser.add_argument("--strategy", type=str, choices=["prune", "refine"], required=True)
    parser.add_argument("--topk", type=int, default=1)

    parser.add_argument("--new_role_id", type=str, default=None, help="Deprecated in this version")

    args = parser.parse_args()

    print(f"Loading data...")
    originals = load_jsonl(args.original_data)
    preds = load_jsonl(args.prediction_data)
    if os.path.realpath(args.output_data) == os.path.realpath(args.output_roles):
        raise ValueError("output_data and output_roles must have different paths")
    intervened_data = build_interventions(originals, preds, args.strategy, args.topk)
    create_updated_roles_file(args.original_roles, args.output_roles)
    print(f"Processed {len(intervened_data)} graphs. Matched all predictions.")
    save_jsonl(intervened_data, args.output_data)
    print(f"Saved intervened graph data to {args.output_data}")


if __name__ == "__main__":
    main()
