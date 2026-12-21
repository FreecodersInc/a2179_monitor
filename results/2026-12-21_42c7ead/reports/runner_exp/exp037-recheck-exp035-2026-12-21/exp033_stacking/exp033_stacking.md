# EXP-033: Error Diversity, OOF Stacking (H-53), MoE Gating (H-54), Label-Noise Audit (H-55)

Protocol: 5-fold grouped CV x 3 repeats (seed=42, leak-free OOF) | device=cpu | elapsed=79.69s

## Case: a2179_screen (430 rows, pos=48, neg=382)

### 1. Error Diversity (pooled OOF)
- mean Yule Q = **0.9778**, mean disagreement = **0.0217**, mean error corr = **0.4817**, double-fault = **0.0099**, oracle F1 = **0.9759** (unsolved errors: 7/1290)

| Pair | Err Corr | Disagreement | Yule Q | Double Fault |
|---|---:|---:|---:|---:|
| supcon_mlp vs hetero_conv | 0.5346 | 0.0233 | 0.9804 | 0.0140 |
| supcon_mlp vs mlp_baseline | 0.6281 | 0.0186 | 0.9893 | 0.0163 |
| supcon_mlp vs tfidf_feat | 0.5210 | 0.0178 | 0.9914 | 0.0085 |
| supcon_mlp vs regex_rule | 0.4010 | 0.0233 | 0.9702 | 0.0078 |
| hetero_conv vs mlp_baseline | 0.5595 | 0.0233 | 0.9820 | 0.0155 |
| hetero_conv vs tfidf_feat | 0.4430 | 0.0225 | 0.9841 | 0.0078 |
| hetero_conv vs regex_rule | 0.2964 | 0.0295 | 0.9420 | 0.0062 |
| mlp_baseline vs tfidf_feat | 0.4891 | 0.0209 | 0.9896 | 0.0085 |
| mlp_baseline vs regex_rule | 0.3361 | 0.0279 | 0.9546 | 0.0070 |
| tfidf_feat vs regex_rule | 0.6083 | 0.0101 | 0.9943 | 0.0078 |

### 2 & 3. Members vs Static Stacking vs Input-Dependent MoE Gating
| Model | best-F1 | delta vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |
|---|---:|---:|---:|---:|---:|
| supcon_mlp | 0.8963 | -0.0547 | 0.9474 | 0.9867 | 0.8963±0.0171 |
| hetero_conv | 0.8822 | -0.0688 | 0.9481 | 0.9910 | 0.8821±0.0123 |
| mlp_baseline | 0.8805 | -0.0705 | 0.9466 | 0.9910 | 0.8803±0.0151 |
| tfidf_feat *(best single)* | 0.9510 | +0.0000 | 0.9861 | 0.9980 | 0.9510±0.0179 |
| regex_rule | 0.9333 | -0.0177 | 0.9735 | 0.9951 | 0.9332±0.0139 |
| **stack_logreg** | **0.9375** | **-0.0135** | **0.9694** | 0.9949 | 0.9376±0.0080 |
| **stack_convex** | **0.9352** | **-0.0158** | **0.9833** | 0.9976 | 0.9352±0.0094 |
| **moe_gating** | **0.9273** | **-0.0237** | **0.9669** | 0.9946 | 0.9273±0.0151 |

- stack_logreg weights: {'supcon_mlp': -0.0667, 'hetero_conv': 0.0972, 'mlp_baseline': 0.1159, 'tfidf_feat': 0.9386, 'regex_rule': 0.3693}
- stack_convex weights: {'supcon_mlp': 0.1118, 'hetero_conv': 0.1242, 'mlp_baseline': 0.0042, 'tfidf_feat': 0.3695, 'regex_rule': 0.3902}
- moe_gating mean weights: {'supcon_mlp': 0.2934, 'hetero_conv': 0.2237, 'mlp_baseline': 0.1126, 'tfidf_feat': 0.1878, 'regex_rule': 0.1826}

### 4. Label-Noise Audit (Duck Test)
- Cleanlab confident suspects: **2** (y=0 models say pos: 1, y=1 models say neg: 1)
- Majority disagreement (>= 3/5 + gap>=0.60): **4** (y=0->1: 2, y=1->0: 2)
- Strong consensus (>= 4/5): **4** (y=0->1: 2, y=1->0: 2)

## Case: de_jobs (462 rows, pos=218, neg=244)
Note: TinyBERT not cached for de_jobs 462 rows in datasets/de_jobs/dense_scores/; used cv_score + hetero_conv instead.

### 1. Error Diversity (pooled OOF)
- mean Yule Q = **0.849**, mean disagreement = **0.0678**, mean error corr = **0.3759**, double-fault = **0.0253**, oracle F1 = **0.9962** (unsolved errors: 5/1386)

| Pair | Err Corr | Disagreement | Yule Q | Double Fault |
|---|---:|---:|---:|---:|
| supcon_mlp vs hetero_conv | 0.3548 | 0.0714 | 0.8851 | 0.0231 |
| supcon_mlp vs mlp_baseline | 0.5815 | 0.0548 | 0.9655 | 0.0418 |
| supcon_mlp vs tfidf_feat | 0.6994 | 0.0346 | 0.9854 | 0.0440 |
| supcon_mlp vs cv_score | 0.1768 | 0.0765 | 0.7482 | 0.0101 |
| hetero_conv vs mlp_baseline | 0.4794 | 0.0671 | 0.9367 | 0.0346 |
| hetero_conv vs tfidf_feat | 0.3569 | 0.0729 | 0.8843 | 0.0238 |
| hetero_conv vs cv_score | 0.0831 | 0.0830 | 0.5309 | 0.0058 |
| mlp_baseline vs tfidf_feat | 0.5764 | 0.0563 | 0.9627 | 0.0426 |
| mlp_baseline vs cv_score | 0.1849 | 0.0909 | 0.7421 | 0.0123 |
| tfidf_feat vs cv_score | 0.2654 | 0.0707 | 0.8486 | 0.0144 |

### 2 & 3. Members vs Static Stacking vs Input-Dependent MoE Gating
| Model | best-F1 | delta vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |
|---|---:|---:|---:|---:|---:|
| supcon_mlp | 0.9379 | -0.0230 | 0.9538 | 0.9710 | 0.9379±0.0032 |
| hetero_conv | 0.9401 | -0.0208 | 0.9828 | 0.9861 | 0.9400±0.0094 |
| mlp_baseline | 0.9186 | -0.0423 | 0.9797 | 0.9825 | 0.9186±0.0151 |
| tfidf_feat | 0.9351 | -0.0258 | 0.9881 | 0.9890 | 0.9352±0.0028 |
| cv_score *(best single)* | 0.9609 | +0.0000 | 0.9923 | 0.9909 | 0.9610±0.0095 |
| **stack_logreg** | **0.9762** | **+0.0153** | **0.9969** | 0.9964 | 0.9762±0.0047 |
| **stack_convex** | **0.9753** | **+0.0144** | **0.9962** | 0.9957 | 0.9754±0.0076 |
| **moe_gating** | **0.9735** | **+0.0126** | **0.9976** | 0.9973 | 0.9736±0.0089 |

- stack_logreg weights: {'supcon_mlp': -0.0453, 'hetero_conv': 0.4166, 'mlp_baseline': -0.0655, 'tfidf_feat': 0.5936, 'cv_score': 1.1402}
- stack_convex weights: {'supcon_mlp': 0.0609, 'hetero_conv': 0.3059, 'mlp_baseline': 0.0202, 'tfidf_feat': 0.0, 'cv_score': 0.6129}
- moe_gating mean weights: {'supcon_mlp': 0.4451, 'hetero_conv': 0.2207, 'mlp_baseline': 0.0591, 'tfidf_feat': 0.0489, 'cv_score': 0.2261}

### 4. Label-Noise Audit (Duck Test)
- Cleanlab confident suspects: **0** (y=0 models say pos: 0, y=1 models say neg: 0)
- Majority disagreement (>= 3/5 + gap>=0.60): **5** (y=0->1: 1, y=1->0: 4)
- Strong consensus (>= 4/5): **10** (y=0->1: 5, y=1->0: 5)

