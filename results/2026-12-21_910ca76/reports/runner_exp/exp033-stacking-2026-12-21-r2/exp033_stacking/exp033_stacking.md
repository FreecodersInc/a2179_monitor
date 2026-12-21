# EXP-033: Error Diversity, OOF Stacking (H-53), MoE Gating (H-54), Label-Noise Audit (H-55)

Protocol: 5-fold grouped CV x 3 repeats (seed=42, leak-free OOF) | device=cpu | elapsed=80.5s

## Case: a2179_screen (430 rows, pos=48, neg=382)

### 1. Error Diversity (pooled OOF)
- mean Yule Q = **0.9729**, mean disagreement = **0.0225**, mean error corr = **0.4681**, double-fault = **0.0097**, oracle F1 = **0.9795** (unsolved errors: 6/1290)

| Pair | Err Corr | Disagreement | Yule Q | Double Fault |
|---|---:|---:|---:|---:|
| supcon_mlp vs hetero_conv | 0.4959 | 0.0256 | 0.9751 | 0.0132 |
| supcon_mlp vs mlp_baseline | 0.6281 | 0.0186 | 0.9893 | 0.0163 |
| supcon_mlp vs tfidf_feat | 0.5210 | 0.0178 | 0.9914 | 0.0085 |
| supcon_mlp vs regex_rule | 0.4010 | 0.0233 | 0.9702 | 0.0078 |
| hetero_conv vs mlp_baseline | 0.5511 | 0.0240 | 0.9808 | 0.0155 |
| hetero_conv vs tfidf_feat | 0.4365 | 0.0233 | 0.9835 | 0.0078 |
| hetero_conv vs regex_rule | 0.2137 | 0.0333 | 0.9005 | 0.0047 |
| mlp_baseline vs tfidf_feat | 0.4891 | 0.0209 | 0.9896 | 0.0085 |
| mlp_baseline vs regex_rule | 0.3361 | 0.0279 | 0.9546 | 0.0070 |
| tfidf_feat vs regex_rule | 0.6083 | 0.0101 | 0.9943 | 0.0078 |

### 2 & 3. Members vs Static Stacking vs Input-Dependent MoE Gating
| Model | best-F1 | delta vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |
|---|---:|---:|---:|---:|---:|
| supcon_mlp | 0.8963 | -0.0547 | 0.9474 | 0.9867 | 0.8963±0.0171 |
| hetero_conv | 0.8792 | -0.0718 | 0.9425 | 0.9897 | 0.8784±0.0261 |
| mlp_baseline | 0.8805 | -0.0705 | 0.9466 | 0.9910 | 0.8803±0.0151 |
| tfidf_feat *(best single)* | 0.9510 | +0.0000 | 0.9861 | 0.9980 | 0.9510±0.0179 |
| regex_rule | 0.9333 | -0.0177 | 0.9735 | 0.9951 | 0.9332±0.0139 |
| **stack_logreg** | **0.9273** | **-0.0237** | **0.9641** | 0.9941 | 0.9273±0.0085 |
| **stack_convex** | **0.9448** | **-0.0062** | **0.9819** | 0.9973 | 0.9448±0.0052 |
| **moe_gating** | **0.9236** | **-0.0274** | **0.9701** | 0.9962 | 0.9233±0.0146 |

- stack_logreg weights: {'supcon_mlp': -0.06, 'hetero_conv': 0.1219, 'mlp_baseline': 0.0815, 'tfidf_feat': 0.9165, 'regex_rule': 0.4054}
- stack_convex weights: {'supcon_mlp': 0.1273, 'hetero_conv': 0.1071, 'mlp_baseline': 0.0, 'tfidf_feat': 0.3672, 'regex_rule': 0.3985}
- moe_gating mean weights: {'supcon_mlp': 0.2944, 'hetero_conv': 0.2251, 'mlp_baseline': 0.105, 'tfidf_feat': 0.1865, 'regex_rule': 0.189}

### 4. Label-Noise Audit (Duck Test)
- Cleanlab confident suspects: **2** (y=0 models say pos: 1, y=1 models say neg: 1)
- Majority disagreement (>= 3/5 + gap>=0.60): **4** (y=0->1: 2, y=1->0: 2)
- Strong consensus (>= 4/5): **3** (y=0->1: 1, y=1->0: 2)

## Case: de_jobs (462 rows, pos=213, neg=249)
Note: TinyBERT not cached for de_jobs 462 rows in datasets/de_jobs/dense_scores/; used cv_score + hetero_conv instead.

### 1. Error Diversity (pooled OOF)
- mean Yule Q = **0.9086**, mean disagreement = **0.09**, mean error corr = **0.5246**, double-fault = **0.0603**, oracle F1 = **0.9703** (unsolved errors: 38/1386)

| Pair | Err Corr | Disagreement | Yule Q | Double Fault |
|---|---:|---:|---:|---:|
| supcon_mlp vs hetero_conv | 0.5292 | 0.0880 | 0.9310 | 0.0592 |
| supcon_mlp vs mlp_baseline | 0.6473 | 0.0707 | 0.9703 | 0.0736 |
| supcon_mlp vs tfidf_feat | 0.7000 | 0.0512 | 0.9787 | 0.0685 |
| supcon_mlp vs cv_score | 0.4523 | 0.0938 | 0.8983 | 0.0476 |
| hetero_conv vs mlp_baseline | 0.6811 | 0.0678 | 0.9700 | 0.0866 |
| hetero_conv vs tfidf_feat | 0.4721 | 0.1003 | 0.9014 | 0.0556 |
| hetero_conv vs cv_score | 0.2864 | 0.1356 | 0.7494 | 0.0382 |
| mlp_baseline vs tfidf_feat | 0.6401 | 0.0729 | 0.9659 | 0.0750 |
| mlp_baseline vs cv_score | 0.3440 | 0.1313 | 0.8050 | 0.0462 |
| tfidf_feat vs cv_score | 0.4936 | 0.0887 | 0.9166 | 0.0527 |

### 2 & 3. Members vs Static Stacking vs Input-Dependent MoE Gating
| Model | best-F1 | delta vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |
|---|---:|---:|---:|---:|---:|
| supcon_mlp *(best single)* | 0.9005 | +0.0000 | 0.9106 | 0.9494 | 0.9005±0.0068 |
| hetero_conv | 0.8785 | -0.0220 | 0.9286 | 0.9485 | 0.8789±0.0172 |
| mlp_baseline | 0.8659 | -0.0346 | 0.9306 | 0.9485 | 0.8658±0.0049 |
| tfidf_feat | 0.8961 | -0.0044 | 0.9642 | 0.9680 | 0.8962±0.0102 |
| cv_score | 0.8954 | -0.0051 | 0.9363 | 0.9336 | 0.8954±0.0026 |
| **stack_logreg** | **0.8938** | **-0.0067** | **0.9631** | 0.9673 | 0.8938±0.0091 |
| **stack_convex** | **0.8981** | **-0.0024** | **0.9690** | 0.9712 | 0.8980±0.0100 |
| **moe_gating** | **0.8880** | **-0.0125** | **0.9627** | 0.9685 | 0.8880±0.0109 |

- stack_logreg weights: {'supcon_mlp': 0.0326, 'hetero_conv': 0.2156, 'mlp_baseline': -0.1476, 'tfidf_feat': 0.5671, 'cv_score': 0.2823}
- stack_convex weights: {'supcon_mlp': 0.1443, 'hetero_conv': 0.2172, 'mlp_baseline': 0.0551, 'tfidf_feat': 0.4237, 'cv_score': 0.1598}
- moe_gating mean weights: {'supcon_mlp': 0.3072, 'hetero_conv': 0.1787, 'mlp_baseline': 0.1527, 'tfidf_feat': 0.2186, 'cv_score': 0.1427}

### 4. Label-Noise Audit (Duck Test)
- Cleanlab confident suspects: **10** (y=0 models say pos: 5, y=1 models say neg: 5)
- Majority disagreement (>= 3/5 + gap>=0.60): **29** (y=0->1: 16, y=1->0: 13)
- Strong consensus (>= 4/5): **26** (y=0->1: 14, y=1->0: 12)

