# Sequential Hypothesis Queue Results

- Generated UTC: 2026-12-21T13:51:11Z
- Protocol: 5-fold grouped CV x 3 repeats, epochs=120, device=cpu
- Totals: 2 ok, 0 failed, 0 skipped (of 2)
- Queue wall time: 189.9 s of 9000 s budget
- Reference EXP-031 baselines: A2179 mlp_baseline 0.8366 / pyg_sage 0.8571; de_jobs mlp_baseline 0.8808 / pyg_sage 0.8668

| ID | Status | Time (s) | Timeout (s) | A2179 summary | de_jobs summary | Note / Error |
|---|---|---:|---:|---|---|---|
| H-47 | ok | 33.2 | 2400 | F1 0.8669 (PR 0.9442, dMLP +0.0303, dG +0.0098) | F1 0.9360 (PR 0.9510, dMLP +0.0552, dG +0.0692) | SupCon projection -> MLP |
| H-26 | ok | 155.5 | 600 | pure w* in [0.4, 0.9] (spread 0.5) | pure w* in [0.0, 0.2] (spread 0.2) | Fusion weight w* shift (pure vs gated, across 12 dense models) |
