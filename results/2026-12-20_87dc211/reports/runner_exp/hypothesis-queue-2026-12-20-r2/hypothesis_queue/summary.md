# Sequential Hypothesis Queue Results

- Generated UTC: 2026-12-20T23:34:07Z
- Protocol: 5-fold grouped CV x 3 repeats, epochs=120, device=cpu
- Totals: 12 ok, 0 failed, 0 skipped (of 12)
- Queue wall time: 463.0 s of 9000 s budget
- Reference EXP-031 baselines: A2179 mlp_baseline 0.8366 / pyg_sage 0.8571; de_jobs mlp_baseline 0.8808 / pyg_sage 0.8668

| ID | Status | Time (s) | Timeout (s) | A2179 summary | de_jobs summary | Note / Error |
|---|---|---:|---:|---|---|---|
| H-26 | ok | 156.1 | 600 | pure w* in [0.4, 0.9] (spread 0.5) | pure w* in [0.0, 0.2] (spread 0.2) | Fusion weight w* shift (pure vs gated, across 12 dense models) |
| H-28 | ok | 9.7 | 600 | rho(P@R1)=-0.219, rho(PR)=-0.030 | rho(P@R1)=-0.067, rho(PR)=0.442 | MTEB Retrieval rank correlation vs task P@R1 / PR-AUC / best-F1 |
| H-36 | ok | 11.2 | 600 | F1 0.6343 (PR 0.7346, dMLP -0.2023, dG -0.2228) | F1 0.8676 (PR 0.8022, dMLP -0.0132, dG +0.0008) | Nested-CV embedder ensemble (min-max avg of 2-3 models) vs best single |
| H-21 | ok | 0.6 | 600 | raw shift 0.0000 vs cal 0.3028 | - | Platt calibration threshold stability across 99 -> 430 growth |
| H-29 | ok | 2.2 | 600 | AL 26.74% vs rnd 94.30% | AL 62.34% vs rnd 94.94% | Continuous Active Learning vs random ordering to 95% recall |
| H-10 | ok | 0.5 | 600 | cyr dR=+0.0000 (n=13) | - | Script normalization (Cyrillic->Latin) ablation on TF-IDF |
| H-47 | ok | 32.7 | 2400 | F1 0.8669 (PR 0.9442, dMLP +0.0303, dG +0.0098) | F1 0.8894 (PR 0.9310, dMLP +0.0086, dG +0.0226) | SupCon projection -> MLP |
| H-48 | ok | 31.5 | 2400 | F1 0.8571 (PR 0.9275, dMLP +0.0205, dG +0.0000) | F1 0.8612 (PR 0.9412, dMLP -0.0196, dG -0.0056) | In-fold hard-negative mining (Triplet + hard InfoNCE) -> MLP |
| H-49 | ok | 71.8 | 2400 | F1 0.8396 (PR 0.8695, dMLP +0.0030, dG -0.0175) | F1 0.8539 (PR 0.9278, dMLP -0.0269, dG -0.0129) | APPNP & SGC propagation over MLP on kNN k=8 graph |
| H-50 | ok | 47.1 | 2400 | F1 0.8704 (PR 0.9512, dMLP +0.0338, dG +0.0133) | F1 0.8734 (PR 0.9374, dMLP -0.0074, dG +0.0066) | Heterogeneous bipartite item-attribute graph (HeteroConv) |
| H-51 | ok | 63.9 | 2400 | F1 0.7508 (PR 0.8395, dMLP -0.0858, dG -0.1063) | F1 0.8328 (PR 0.9176, dMLP -0.0480, dG -0.0340) | Learned graph structure (edge gating + L1 pruning) + DropEdge |
| H-52 | ok | 29.2 | 2400 | F1 0.8627 (PR 0.9382, dMLP +0.0261, dG +0.0056) | F1 0.8576 (PR 0.9355, dMLP -0.0232, dG -0.0092) | Unsupervised pretraining (SimCSE-style dropout + DGI) -> MLP |
