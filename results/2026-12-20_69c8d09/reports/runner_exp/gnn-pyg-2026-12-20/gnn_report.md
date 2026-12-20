# PyTorch Geometric GNN vs Embedder Classification (A2179)

- Generated UTC: 2026-12-20T20:15:24Z
- Dataset: 430 listings (48 pos, 382 neg)
- Graph: k-NN cosine similarity (k=8), 430 nodes, 4698 directed edges (2349 undirected), avg degree 10.93
- Node features: 109 dims (64 SVD char n-gram TF-IDF + TF-IDF proto + 8 embedder proto scores + domain features)
- Protocol: 5-fold stratified grouped CV x 3 repeats (near-duplicate titles grouped together)
- Runtime: Python 3.11.18, PyTorch 2.2.2, PyG 2.8.1, device=cpu, machine=x86_64

## Comparison Table (pooled over all test folds)

| Model | ROC-AUC | PR-AUC | Best-F1 | Prec | Rec | Macro-F1 | Acc | TP/FP/FN/TN | Repeat F1 (mean +/- sd) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| embed_minilm_pure | 0.8477 | 0.3568 | 0.4397 | 0.3581 | 0.5694 | 0.6725 | 0.8380 | 82/147/62/999 | 0.4400 +/- 0.0200 |
| embed_minilm_gated | 0.9082 | 0.4695 | 0.4952 | 0.3768 | 0.7222 | 0.6985 | 0.8357 | 104/172/40/974 | 0.4949 +/- 0.0120 |
| embed_best_single_gated | 0.9337 | 0.7044 | 0.6209 | 0.6466 | 0.5972 | 0.7877 | 0.9186 | 86/47/58/1099 | 0.6210 +/- 0.0163 |
| mlp_baseline | 0.9914 | 0.9506 | 0.8366 | 0.7901 | 0.8889 | 0.9073 | 0.9612 | 128/34/16/1112 | 0.8376 +/- 0.0249 |
| pyg_gcn | 0.9556 | 0.7052 | 0.6949 | 0.6150 | 0.7986 | 0.8250 | 0.9217 | 115/72/29/1074 | 0.6952 +/- 0.0196 |
| pyg_sage | 0.9923 | 0.9513 | 0.8571 | 0.8824 | 0.8333 | 0.9199 | 0.9690 | 120/16/24/1130 | 0.8569 +/- 0.0341 |
| pyg_gat | 0.9133 | 0.6239 | 0.5964 | 0.5266 | 0.6875 | 0.7684 | 0.8961 | 99/89/45/1057 | 0.5962 +/- 0.0285 |

## High-Recall Operating Point (train/val recall >= 0.95)

| Model | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| embed_minilm_pure | 0.1581 | 0.9583 | 0.2714 | 735 | 6 |
| embed_minilm_gated | 0.2438 | 0.9583 | 0.3887 | 428 | 6 |
| embed_best_single_gated | 0.2909 | 0.9514 | 0.4455 | 334 | 7 |
| mlp_baseline | 0.7486 | 0.9097 | 0.8213 | 44 | 13 |
| pyg_gcn | 0.5000 | 0.9167 | 0.6471 | 132 | 12 |
| pyg_sage | 0.8205 | 0.8889 | 0.8533 | 28 | 16 |
| pyg_gat | 0.4214 | 0.8194 | 0.5566 | 162 | 26 |
