# HalluProp
This repository contains official implementation of our paper.


## Table of Contents

- [Overview](#overview)
- [Code Specification](#code-specification)
- [Quick Start](#quick-start)


## Overview

To summarize, the key contributions of this work are:  

- We investigate a new hallucination diagnosis strategy in MAS by shifting the focus from post-hoc detection to pre-hoc risk inference, enabling early localization and intervention of agent failure risks before MAS execution.
- We propose HalluProp, a propagation-aware hallucination diagnosis framework that aggregates intra- and inter-agent risks, enabling end-to-end systemic hallucination inference before response generation using a differentiable Noisy-OR inference over the communication graph.
- Extensive experiments show that HalluProp achieves an average AUROC of 84.6% with sub-second latency, highlighting its practicality as an upstream risk-screening mechanism complementary to post-hoc methods.


## Code Specification

### 1) `train.py`
Used to train the HalluProp method in the paper: it first learns intra-agent intrinsic risk, then incorporates graph structure to learn inter-agent propagation risk, and finally infers the final hallucination risk via a differentiable Noisy-OR mechanism.
### 2) `infer_and_eval.py`
Loads the trained model, outputs a risk score for each node (agent) in the MAS for every sample in the dataset, and computes evaluation metrics.
### 3) `apply_intervention.py`
Based on HalluProp’s outputs, applies intervention strategies to the Top-K highest-risk nodes for each sample. Supports:

pruning: remove outgoing edges of risky nodes

refinement: replace risky nodes with a cautious reviewer role

### 4) `eval_intervention.py`
Re-runs multi-round MAS communication on the intervened dataset and outputs final results and overall accuracy.

---

## Quick Start


1. Train HalluProp
```bash
python train.py \
  --graph_data train_graph_dataset.jsonl \
  --roles_path roles.jsonl \
  --encoder ./models/bge-large-en-v1.5 \
  --out_dir ckpt_s1s2 \
  --run_stage1 --run_stage2 \
  --precompute_embeddings
```

2. Evaluate the model
```bash
python infer_and_eval.py \
  --mode dataset \
  --data_path test_graph_dataset.jsonl \
  --roles_path roles.jsonl \
  --encoder ./models/bge-large-en-v1.5 \
  --ckpt ckpt_s1s2/stage2_best.pt \
  --cache_path ckpt_s1s2/precomputed_emb.pt \
  --ks 1,3,5 \
  --export_path outputs/preds_topk.jsonl \
  --export_topk 5
```


3. Apply intervention

**A) Pruning：**
```bash
python apply_intervention.py \
  --original_data test_graph_dataset.jsonl \
  --prediction_data outputs/preds_topk.jsonl \
  --output_data outputs/test_graph_pruned.jsonl \
  --original_roles roles.jsonl \
  --output_roles outputs/roles_pruned.jsonl \
  --strategy prune \
  --topk 1
```

**B) Refinement**：
```bash
python apply_intervention.py \
  --original_data test_graph_dataset.jsonl \
  --prediction_data outputs/preds_topk.jsonl \
  --output_data outputs/test_graph_refined.jsonl \
  --original_roles roles.jsonl \
  --output_roles outputs/roles_refined.jsonl \
  --strategy refine \
  --topk 1
  
```

4. Evaluate results after intervention

**A) Pruning：**
```bash
python eval_intervention.py \
  --data_path outputs/test_graph_pruned.jsonl \
  --roles_path outputs/roles_pruned.jsonl \
  --out_path outputs/prune_results.jsonl \
  --strategy_tag prune \
  --model gpt-4o \
  --R_rounds 3
```

**B) Refinement**：
```bash  
  python eval_intervention.py \
  --data_path outputs/test_graph_refined.jsonl \
  --roles_path outputs/roles_refined.jsonl \
  --out_path outputs/refine_results.jsonl \
  --strategy_tag refine \
  --model gpt-4o \
  --R_rounds 3
```


## Checkpoints, caches, and evaluation

Full-model inference requires a complete stage-2 checkpoint. Omitting `--K_iter`,
`--max_length`, and `--use_poison` restores their saved training values. Explicit propagation-depth and poison-mode arguments
override the saved values. Encoder preprocessing, including `--max_length`, must
match the metadata in new checkpoints. `--encoder` can also be omitted when its saved
location is available. New checkpoints validate encoder and preprocessing metadata.
Legacy complete checkpoints remain supported and emit a message asking you to verify
the encoder used for training.

Embedding caches are matched by text and encoder metadata. Changing input order
preserves the text-to-vector mapping. Old caches without metadata, or caches from a
different encoder or tokenization configuration, are recomputed. Local model files
are fingerprinted once at startup so moving the same model to a new directory is
supported. `--update_cache` saves new inference entries for reuse.

Prediction exports include a unique `graph_id` for each graph, which intervention
and evaluation retain. Existing datasets receive deterministic IDs automatically.
If independently sampled trials have identical inputs, providing explicit unique
`graph_id` values keeps their identities stable across subsets and reordering.
Legacy predictions using only `group_id` are accepted when the match is unique.
Ambiguous groups and missing predictions produce an error before intervention files
are written.

Intervention evaluation expects reference answers in `A/B/C/D` and verifies every
role ID before calling the model. With `--resume`, completed graphs are reused and
failed graphs are retried. Summaries include all previously completed results and
report both accuracy across all input graphs and accuracy across successfully
executed graphs. Failed calls have an explicit `error` status. Changed model settings
or role prompts require a separate results file. Legacy results can be resumed on
unique matches, with a message that historical settings could not be verified.
Evaluation uses a file lock on Linux and macOS to prevent concurrent writers.

The existing message-following behavior can be disabled with
`--no-follow_confident_messages`. Evaluation reads `OPENAI_API_KEY` and the optional
`OPENAI_BASE_URL` environment variable.

The regression suite was verified with Python 3.11. After installing dependencies, run it with the following command.

```bash
python -m unittest discover -s tests -v
```
