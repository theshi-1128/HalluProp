"""Graph identities shared by prediction, intervention, and evaluation."""

import hashlib
import json
import math
from collections import Counter


def validate_node_labels(labels, n, name):
    """Require one finite binary target per node, preventing tensor broadcast."""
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
    """Return E[receiver][sender], validating every supplied representation."""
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
    """Assign IDs before filtering rows, and retain them after intervention.

    Explicit graph_id values must be unique. Identical legacy records receive
    occurrence suffixes in input order so repeated trials remain separate.
    Labels and outputs never participate in the identity.
    """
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
