# HalluProp
This repository contains official implementation of our paper.


## Table of Contents

- [Overview](#overview)
- [Code Specification](#code-specification)
- [Quick Start](#quick-start)


## Overview

To summarize, the key contributions of this work are:  

- We investigate a new hallucination diagnosis paradigm in MAS by shifting the focus from post-hoc detection to pre-hoc inference, revealing the impact of agent roles and communication topology on hallucination diffusion.
- We present HalluProp, a propagation-aware hallucination inference framework that collectively models intra- and inter-agent risks, enabling end-to-end differentiable graph-based inference via a Noisy-OR formulation.
- Extensive experiments show that HalluProp detects potential hallucinations without multi-round execution, achieving state-of-the-art performance.

<p align="center">
  <img src="HalluProp.pdf" width="900"/>
</p>

## Code Specification

### 1) `train_HalluProp.py`）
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
python train_mas_risk_final.py \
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
  --K_iter 2 \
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
  --data_path outputs/test_graph_pruned.jsonl \
  --roles_path outputs/roles_refined.jsonl \
  --out_path outputs/refine_results.jsonl \
  --strategy_tag refine \
  --model gpt-4o \
  --R_rounds 3
```