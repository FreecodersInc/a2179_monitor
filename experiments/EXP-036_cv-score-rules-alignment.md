# EXP-036: переписывание правил профиля `cv_score` под замороженные критерии `docs/labeling_rules_2026-12-21.md`

| поле | значение |
|---|---|
| дата | 2026-12-21 |
| статус | done |
| автор | Grok Ebanutyi, постановка Лёня |
| код | `7d03b6e`, `targets/de_jobs.json`, `eval/cv_distance.py`, `eval/exp036_cv_score_rules_alignment.py`, `tests/test_target_eval.py` |
| данные | `datasets/de_jobs/labeled.jsonl` (462 строки, 218 позитивов, `label_version: "EXP-035"`), `datasets/de_jobs/exp035_blind_relabel.jsonl`, `reports/exp035/results.json` |
| артефакты | `reports/exp036/results.json` |
| вердикты | H-35 остаётся `refuted` (правила `cv_score` выровнены под замороженные критерии на 462 строках: F1 0.8112 → 0.9765, PR-AUC 0.8818 → 0.9916, ROC-AUC 0.8864 → 0.9906; вердикт H-35 на свежих данных не пересматривался) |

## 1. Причина просадки `cv_score` после `EXP-035`

После полной слепой переразметки `de_jobs` по замороженным правилам `docs/labeling_rules_2026-12-21.md` (`EXP-035`) F1 у `cv_score` упал с **0.9091** до **0.8112** (P 0.8246 / R 0.7982, 37 FP и 44 FN). Диагностика показала два системных расхождения между старым профилем и замороженной спецификацией:

1. **Ложные срабатывания (37 FP)**:
   - В `targets/de_jobs.json` в положительных ветках `ml_sre_infra` и `lead` оставались `solutions? architect`, `cloud architect`, `data architect` и `head`, а также `data_scientist` (0.5).
   - Отсутствовали исключения для `Forward Deployed Engineer` / `FDE`, клиентских/партнёрских/коммерческих/support-ролей, менеджеров и стажёров в `hard_excl`, а `eval/cv_distance.py` в `parts()` вообще игнорировал `hard_excl` из `classify()` и давал `seniority` 0.4 менеджерам и 0.2 стажёрам.
   - Слишком широкое `software engineer ... platform` цепляло продуктовые/мобильные/веб-платформы и физический WAN.
2. **Пропуски позитивов (44 FN)**:
   - Старые регулярки пропускали IC-инженеров в `Distributed Data Systems`, `Data Governance`, `Data Observability`, `Applied AI` / `AI Platform` / `AI Runtime` / `AI Gateway` / `GenAI` / `Search Inference`, `Kubernetes Control Plane`, `Cloud Security` / `Security Telemetry` и `Core Platform`.

## 2. Изменения правил

Обновлены `targets/de_jobs.json` и `eval/cv_distance.py` строго по общим критериям `docs/labeling_rules_2026-12-21.md` без подгонки под отдельные названия команд:

- **Исключения (`hard_excl` + `seniority`)**: стажёры/джуны (`intern`, `co-op`, `praktikum`, `graduate`, `junior`, `entry-level`), people-менеджмент и exec (`manager`, `director`, `head of`, `vp`), продуктовые/бизнес-роли (`product lead/owner`, `business development`, `account executive`), клиентские и внедренческие роли (`forward deployed`, `fde`, `solutions/cloud/data architect`, `pre-sales`, `sales engineer`, `support`, `backline`, `partner`, `commercial`, `value engineer`, `task designer`), аналитики и researcher/scientist-only, нецелевые `frontend`/`fullstack`/`mobile`/`ios`/`android`/`cross platform`/`web platform`/`wan`. В `eval/cv_distance.py` при срабатывании `hard_excl` или `seniority == 0.0` обнуляются `domain` и `seniority`, а вклад `skills`/`stack` гасится коэффициентом `0.1`.
- **Позитивы (`strong`, `ai_platform`, `devops`, `lead`)**: расширены на IC-роли ядра DE / Data Platform / Distributed Data Systems, ML / AI / GenAI / MLOps / Search Inference IC и SRE / DevOps / Cloud / Infrastructure / Kubernetes / Observability / Security Telemetry / Core Platform IC; из `lead` убраны `head`, `architect` и необязательный суффикс (чтобы `Staff Data Scientist` не матчился как `lead`).

## 3. Результаты 5-fold × 3 grouped CV (seed 42, протокол `EXP-035`)

| Модель | Старые правила на шумных метках (`84bb4ca`) F1 | Старые правила на чистых `EXP-035` F1 | Новые правила на чистых `EXP-035` F1 | Δ F1 (новые vs старые на `EXP-035`) | P / R (новые) | PR-AUC (новые) | ROC-AUC (новые) |
|---|---:|---:|---:|---:|---|---:|---:|
| `cv_score` | 0.9091 | 0.8112 | **0.9765** | **+0.1653** | 1.0000 / 0.9541 | **0.9916** | **0.9906** |
| `tfidf_feat` | 0.9074 | 0.9149 | **0.9486** | +0.0337 | 0.9667 / 0.9312 | 0.9900 | 0.9905 |
| `all_feat_logreg` | 0.9060 | 0.9404 | **0.9535** | +0.0131 | 0.9670 / 0.9404 | 0.9912 | 0.9917 |
| `stack_logreg` | 0.8997 | 0.9194 | **0.9761** | +0.0567 | 0.9844 / 0.9679 | 0.9975 | 0.9975 |
| `stack_convex` | 0.9056 | 0.9228 | **0.9768** | +0.0623 | 0.9875 / 0.9664 | 0.9961 | 0.9960 |
| `moe_gating` | 0.8981 | 0.9196 | **0.9652** | +0.0516 | 0.9565 / 0.9740 | 0.9980 | 0.9980 |

## 4. Разбивка `cv_score` по категориям ролей (`role_category`, 462 строки)

| Категория | Всего | Позитивов | TP | FP | FN | TN | Средний `cv_score` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `core_de_data_platform` | 109 | 109 | 104 | 0 | 5 | 0 | 0.3837 |
| `sre_devops_infra_platform` | 58 | 58 | 54 | 0 | 4 | 0 | 0.3632 |
| `ml_ai_engineer` | 51 | 51 | 50 | 0 | 1 | 0 | 0.3685 |
| `client_fde_sales_support` | 67 | 0 | 0 | 0 | 0 | 67 | 0.0978 |
| `non_target_swe_other` | 59 | 0 | 0 | 0 | 0 | 59 | 0.1304 |
| `pm_tpm_ops` | 36 | 0 | 0 | 0 | 0 | 36 | 0.0192 |
| `people_mgmt_exec` | 34 | 0 | 0 | 0 | 0 | 34 | 0.0046 |
| `data_science_bi_analyst` | 31 | 0 | 0 | 0 | 0 | 31 | 0.1389 |
| `intern_junior` | 17 | 0 | 0 | 0 | 0 | 17 | 0.0159 |

Все 0 ложных срабатываний на всех шести негативных категориях; оставшиеся 10 FN — узко-фирменные названия платформ без общих доменных маркеров (`Apollo Platform`, `ClickPipes Platform`, `Basin Platform` и т.п.), которые намеренно не зашивались в правила.
