# EXP-039 — Слепая переразметка de_jobs holdout, замороженная оценка EXP-036, закрытие дыр cv_score и финализация H-55

| поле | значение |
|---|---|
| статус | done |
| дата | 2026-12-21 |
| цель | Проверить замороженный `EXP-036` `cv_score` на слепо переразмеченном `datasets/de_jobs/holdout.jsonl` по `docs/labeling_rules_2026-12-21.md`, затем (post-hoc) закрыть дыры правил из `EXP-038`, финализировать `H-55` и исправить вводящую в заблуждение причину `dense` в `ci/run_experiments.py` |
| гипотезы | H-35, H-55 |
| код | `eval/exp039_blind_holdout_and_fixes.py`, `targets/de_jobs.json`, `eval/cv_distance.py`, `eval/dataset_sync.py`, `ci/run_experiments.py` (`5035b9b`) |
| данные | `datasets/de_jobs/holdout.jsonl` (150 строк, 87 позитивов / 63 негатива, `label_version: "EXP-039"`), `datasets/de_jobs/holdout_pre_exp039.jsonl` (архив старой ESCI-разметки), `datasets/de_jobs/exp039_blind_holdout.jsonl` (аудит-лог), `datasets/de_jobs/labeled.jsonl` (462 строки, `label_version: "EXP-035"`) |
| артефакты | `reports/exp039/results.json` |
| вердикты | H-35 остаётся `refuted` (замороженный `EXP-036` `cv_score` на чистом слепом holdout: F1 `0.8864`, PR-AUC `0.9188`, ROC-AUC `0.9052` против `0.9765` CV и `0.8729` на старом `esci`); H-55 финализирована как `partial` (закрыта: A2179 `0/40`, `de_jobs` `79/462` в `EXP-035`, Cleanlab на чистых метках `EXP-035` даёт `0` подозреваемых в Air `121cfdb`, `holdout.jsonl` переразмечен `13/150` в `EXP-039`) |

## 1. Шаг 1 — Слепая переразметка holdout и замороженная оценка EXP-036 (без подгонки)

- Все 150 строк `datasets/de_jobs/holdout.jsonl` (перемешаны с `seed=20261221`, без видимых старых меток и скоров) заново размечены вслепую строго по `docs/labeling_rules_2026-12-21.md`.
- Старая версия сохранена в `datasets/de_jobs/holdout_pre_exp039.jsonl`, полный аудит-лог — в `datasets/de_jobs/exp039_blind_holdout.jsonl`, все три файла зарегистрированы в `datasets/manifest.json` с SHA-256.
- Итог переразметки: **87 позитивов / 63 негатива** (в старом `esci` было 92 позитива).
- Расхождение со старым `esci`: **13/150 (8.7%)** — **4** `0 → 1` и **9** `1 → 0`:
  - Все 6 FDE / Applied AI Architect ролей (`b3-028`, `b3-084`, `b3-085`, `b3-086`, `b3-098`, `b3-136`) + `b3-094` (Applied AI Engineer, Startups) + 2 продуктовые SWE (`b3-140`, `b3-147`) ушли `1 → 0`.
  - `b3-090` / `b3-138` (Infrastructure Security SWE), `b3-121` (BI Platform SWE) и `b3-122` (Release Engineer — Data Plane) ушли `0 → 1`.

### Метрики замороженного EXP-036 (коммит `3db0065`, порог с train, без подгонки)

| Модель | Порог (train) | F1 | Precision | Recall | TP / FP / FN / TN | PR-AUC | ROC-AUC | Spearman |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `cv_score` (замороженный `EXP-036`) | `0.260` | **0.8864** | 0.8764 | 0.8966 | 78 / 11 / 9 / 52 | **0.9188** | **0.9052** | 0.7191 |
| `cv_score` calibrated (замороженный `EXP-036`) | `0.630` | **0.8864** | 0.8764 | 0.8966 | 78 / 11 / 9 / 52 | **0.9188** | **0.9052** | 0.7191 |
| `tfidf_feat` zero-shot (train `EXP-035`) | `0.460` | **0.8827** | 0.8587 | 0.9080 | 79 / 13 / 8 / 50 | **0.9072** | **0.9033** | 0.6896 |

Сравнение:
- Против старого `esci` в `EXP-038` (`F1 0.8729`, `PR-AUC 0.9115`, `ROC-AUC 0.8754`): после приведения разметки holdout к тем же правилам `docs/labeling_rules_2026-12-21.md` замороженный `EXP-036` вырос на **+0.0135 F1** (`0.8864`) и **+0.0298 ROC-AUC** (`0.9052`).
- Против `EXP-036` CV (`0.9765`): честный разрыв обобщения составляет **−0.0901 F1** (20 ошибок: 11 FP, 9 FN).

## 2. Шаг 2 — Post-hoc исправление дыр правил cv_score (holdout ЗАГРЯЗНЁН)

После фиксации Шага 1 в `targets/de_jobs.json` и `eval/cv_distance.py` внесены общие (без хардкода заголовков) правки для дыр, вскрытых в `EXP-038`:
1. Исключены роли корпоративного IT / Client / Endpoint / ChromeOS / Enterprise Desktop Platform (`hard_excl`).
2. Сокращение `jr` / `jr.` добавлено в `LOW` seniority (`eval/cv_distance.py`) и `hard_excl` (`targets/de_jobs.json`).
3. Добавлены 7 редких IC-формулировок: `data lakes`, `ai/genai application engineer`, `agentic platform/systems/infra`, `security platform`, `platform engineering`, а также `developers` и `principal/staff/senior/lead engineer` перед инфраструктурными доменами.

### Проверка на EXP-035 CV (5-fold × 3, seed 42, `datasets/de_jobs/labeled.jsonl`)

| Модель | F1 (EXP-039) | ΔF1 vs EXP-036 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| `cv_score` | **0.9765** | `0.0000` | 0.9916 | 0.9906 |
| `tfidf_feat` | 0.9486 | `0.0000` | 0.9900 | 0.9905 |
| `all_feat_logreg` | 0.9535 | `0.0000` | 0.9912 | 0.9917 |
| `stack_logreg` | 0.9761 | `0.0000` | 0.9975 | 0.9975 |
| `stack_convex` | 0.9768 | `0.0000` | 0.9961 | 0.9960 |
| `moe_gating` | 0.9652 | `0.0000` | 0.9980 | 0.9980 |

Регрессии на `EXP-035` CV нет ни по одной модели (`0.0000` по F1, PR-AUC и ROC-AUC).

### Оценка на слепо переразмеченном holdout (ЗАГРЯЗНЕНО — post-hoc!)

- При замороженном пороге `0.260`: **F1 = 0.9659** (`P = 0.9551`, `R = 0.9770`, `TP=85, FP=4, FN=2, TN=59`), **PR-AUC = 0.9889**, **ROC-AUC = 0.9765**, **Spearman = 0.8478** (ошибок стало 6 вместо 20).
- **Явное предупреждение о загрязнении:** поскольку правки Шага 2 делались по анализу ошибок на `datasets/de_jobs/holdout.jsonl`, этот holdout **загрязнён** для оценки Шага 2. Для чистой оценки обобщения обновлённых правил нужен свежий невидимый набор вакансий.

## 3. Финализация H-55 и правка ci/run_experiments.py

- **H-55 закрыта как финальный `partial`**: на A2179 шума разметки нет (`0/40`), на `de_jobs` полная слепая переразметка выявила `79/462` (`17.1%`) в `EXP-035`, повторный прогон Cleanlab на чистых метках `EXP-035` (Air `121cfdb`) дал **0** уверенных подозреваемых, а `holdout.jsonl` переразмечен вслепую (`13/150`, `8.7%`) в `EXP-039`.
- **`ci/run_experiments.py`**: функция `dense_decision()` теперь различает явный `A2179_CI_DENSE=off` (`disabled (A2179_CI_DENSE=off)`) и авто-отключение в targeted-режиме без шагов `eval/sweep/targets` (`auto-off in targeted mode (no eval/sweep/targets step selected)`). Добавлены юнит-тесты в `tests/test_ci.py` и `tests/test_cv_distance.py`.
