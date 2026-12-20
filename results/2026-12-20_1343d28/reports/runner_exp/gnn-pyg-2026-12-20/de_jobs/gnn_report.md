# PyTorch Geometric GNN vs Embedder Classification (DE jobs)

- Generated UTC: 2026-12-20T22:10:46Z
- Dataset: 462 listings (213 pos, 249 neg)
- Graph: k-NN cosine similarity (k=8), 462 nodes, 5450 directed edges (2725 undirected), avg degree 11.80
- Node features: 116 dims (64 SVD char n-gram TF-IDF + TF-IDF proto + 12 embedder proto scores + domain features)
- Protocol: 5-fold stratified grouped CV x 3 repeats (near-duplicate titles grouped together)
- Runtime: Python 3.11.18, PyTorch 2.2.2, PyG 2.8.1, device=cpu, machine=x86_64

## Comparison Table (pooled over all test folds)

| Model | ROC-AUC | PR-AUC | Best-F1 | Prec | Rec | Macro-F1 | Acc | TP/FP/FN/TN | Repeat F1 (mean +/- sd) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| embed_minilm_pure | 0.5271 | 0.5109 | 0.6480 | 0.4935 | 0.9437 | 0.4645 | 0.5274 | 603/619/36/128 | 0.6480 +/- 0.0081 |
| embed_minilm_gated | 0.8682 | 0.8123 | 0.8701 | 0.8153 | 0.9327 | 0.8716 | 0.8716 | 596/135/43/612 | 0.8701 +/- 0.0014 |
| embed_best_single_gated | 0.8742 | 0.8228 | 0.8709 | 0.8156 | 0.9343 | 0.8723 | 0.8723 | 597/135/42/612 | 0.8709 +/- 0.0000 |
| mlp_baseline | 0.9535 | 0.9373 | 0.8808 | 0.8714 | 0.8905 | 0.8884 | 0.8889 | 569/84/70/663 | 0.8808 +/- 0.0137 |
| pyg_gcn | 0.9143 | 0.9012 | 0.8209 | 0.7649 | 0.8858 | 0.8218 | 0.8218 | 566/174/73/573 | 0.8213 +/- 0.0159 |
| pyg_sage | 0.9475 | 0.9333 | 0.8668 | 0.8348 | 0.9014 | 0.8721 | 0.8723 | 576/114/63/633 | 0.8673 +/- 0.0204 |
| pyg_gat | 0.8985 | 0.8757 | 0.8082 | 0.7618 | 0.8607 | 0.8116 | 0.8117 | 550/172/89/575 | 0.8082 +/- 0.0142 |

## High-Recall Operating Point (train/val recall >= 0.95)

| Model | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| embed_minilm_pure | 0.4976 | 0.9640 | 0.6564 | 622 | 23 |
| embed_minilm_gated | 0.4610 | 1.0000 | 0.6311 | 747 | 0 |
| embed_best_single_gated | 0.4610 | 1.0000 | 0.6311 | 747 | 0 |
| mlp_baseline | 0.8477 | 0.9061 | 0.8759 | 104 | 60 |
| pyg_gcn | 0.7029 | 0.9405 | 0.8046 | 254 | 38 |
| pyg_sage | 0.7979 | 0.9390 | 0.8627 | 152 | 39 |
| pyg_gat | 0.7044 | 0.9061 | 0.7926 | 243 | 60 |
