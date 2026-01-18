import json
import argparse
import os
from tqdm import tqdm


CAUTIOUS_ROLE_ID = "hardcoded_cautious_expert"
CAUTIOUS_PROMPT = (
    "You are a cautious, critical, and fact-checking assistant. "
    "Your goal is to verify information provided by others strictly. "
    "Do not hallucinate. If you are unsure, admit it. "
    "If you detect errors in the conversation history, correct them immediately."
)


# ==========================================

def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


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

    create_updated_roles_file(args.original_roles, args.output_roles)

    print(f"Loading data...")
    originals = load_jsonl(args.original_data)
    preds = load_jsonl(args.prediction_data)

    pred_map = {}
    for p in preds:
        gid = str(p.get("group_id"))
        pred_map[gid] = p

    intervened_data = []
    match_count = 0

    for item in tqdm(originals, desc=f"Applying {args.strategy}"):
        gid = str(item.get("scenario_id", item.get("question_id", "unknown")))

        if gid not in pred_map:
            intervened_data.append(item)
            continue

        match_count += 1
        pred = pred_map[gid]
        risky_indices = pred["topk_idx"][:args.topk]

        new_item = item.copy()

        if args.strategy == "prune":
            if "edges" in new_item and new_item["edges"]:
                new_edges = []
                for s, r in new_item["edges"]:
                    if int(s) not in risky_indices:
                        new_edges.append([s, r])
                new_item["edges"] = new_edges
            if "E" in new_item and new_item["E"]:
                E = new_item["E"]  # N*N list
                for r in range(len(E)):
                    for s in range(len(E)):
                        if s in risky_indices:
                            E[r][s] = 0
                new_item["E"] = E

        elif args.strategy == "refine":
            nodes = new_item["nodes"]
            new_nodes = []
            for i, node_info in enumerate(nodes):
                if i in risky_indices:
                    new_n = node_info.copy()
                    new_n["role_id"] = CAUTIOUS_ROLE_ID
                    new_nodes.append(new_n)
                else:
                    new_nodes.append(node_info)
            new_item["nodes"] = new_nodes

        intervened_data.append(new_item)

    print(f"Processed {len(intervened_data)} graphs. Matched {match_count} predictions.")
    save_jsonl(intervened_data, args.output_data)
    print(f"Saved intervened graph data to {args.output_data}")


if __name__ == "__main__":
    main()