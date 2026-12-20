# Датасеты проекта: инвентарь и план генерализации

Этот файл описывает, где сейчас лежат данные проекта `a2179_monitor`, почему копятся дубли и как предлагается привести раскладку к единому виду без поломки CI и тестов.

## 1. Текущий инвентарь (состояние на 2026-12-20)

| Цель (`target`) | Роль | Путь | Строк | Позитивов | Разметчик / статус |
|---|---|---|---:|---:|---|
| `a2179_screen` | основной train/eval | `eval/labeled.jsonl` | 430 | 48 (17 реальных + 31 синт.) | `labeler: bot` + ручная сверка |
| `a2179_screen` | holdout (свежие лоты) | `eval/holdout/fresh_2026-11-20.jsonl` | 13 | — | свежие KP после заморозки (вместе с wide и 11-21: 85 лотов, 6 pos) |
| `a2179_screen` | holdout (wide) | `eval/holdout/fresh_2026-11-20_wide.jsonl` | 64 | — | см. `EXP-015` / `T-023` |
| `a2179_screen` | holdout (11-21) | `eval/holdout/fresh_2026-11-21.jsonl` | 8 | 0 | 8 лотов, все негативы |
| `a2179_screen` | сырые кандидаты 2026-11-19 | `eval/candidates_2026-11-19.jsonl` | 331 | — | используется как дефолт в `eval/review_run.py` |
| `a2179_screen` | свежие сборы KP (CI) | `results/*/reports/kp_daily/<date>/candidates.jsonl` | — | не размечены | 4 даты: `2026-11-20`, `11-21`, `11-22`, `12-20` (28 кандидатов, 22 новых к holdout) |
| `a2179_screen` | кэш dense-скоров (fallback) | `eval/dense_scores{,_e5-small,_mpnet}.jsonl` | 430 × 3 | — | fallback для `eval/sweep.py` и `eval/gnn_experiment.py` |
| `de_jobs` | основной train/eval | `eval/de_jobs/labeled.jsonl` | 462 | 213 (91 E + 122 S) | `labeler: bot` (ADR-0024) |
| `de_jobs` | свежий holdout (batch 3) | `eval/de_jobs/batch3.jsonl` | 150 | — | `EXP-011` / `EXP-022` / `EXP-030` |
| `de_jobs` | промежуточная разметка | `eval/de_jobs/{to_label.csv,to_label_strata.json,uncertain*.md}` | 350 | — | артефакты пачек 1–2 (ADR-0024, `EXP-005`) |

## 2. Где сейчас копятся повторы и мусор

1. **Свежие сборы A2179 размазаны по `eval/holdout/` и `results/*/reports/{kp_daily,fresh_a2179}/`**:
   - каждый ежедневный сбор KP кладёт `candidates.jsonl` в папку конкретного CI-коммита под `results/<date>_<sha>/reports/kp_daily/<date>/`;
   - без единого дедуплицированного пула одни и те же объявления (по `key` / `url`) пересчитываются и сравниваются вручную при каждой проверке `T-023` / `H-31`.
2. **Дублирование `results/` (46 папок, ~139 MB в git)**:
   - на каждый пуш CI коммитил полный набор PNG-графиков и `dense_scores*.jsonl` (~2–4 MB на запуск), даже если сами датасеты и эмбеддеры не менялись;
   - `eval/gnn_experiment.py` ищет `dense_scores*.jsonl` сканированием всех `results/*/`, а `ci/run_experiments.py` проверяет выполненные запросы через `results/*/reports/...`, поэтому просто удалить старые папки нельзя без правки этих путей.
3. **Несимметричная структура целей**:
   - `a2179_screen` лежит прямо в корне `eval/` (`eval/labeled.jsonl`, `eval/holdout/`), а `de_jobs` — в подпапке `eval/de_jobs/`.

## 3. Предлагаемый план генерализации (на согласование)

Чтобы не ломать текущие скрипты, CI и 372 теста вслепую, рефакторинг лучше сделать в 3 небольших шага после согласования:

1. **Единая раскладка `datasets/<target>/` + реестр `datasets/manifest.json`**:
   - `datasets/a2179_screen/labeled.jsonl` (из `eval/labeled.jsonl`)
   - `datasets/a2179_screen/holdout.jsonl` (единый дедуплицированный по `key`/`url` файл из `eval/holdout/*.jsonl` + свежих `kp_daily` с полем `batch`)
   - `datasets/de_jobs/labeled.jsonl` (из `eval/de_jobs/labeled.jsonl`)
   - `datasets/de_jobs/holdout.jsonl` (из `eval/de_jobs/batch3.jsonl`)
   - `datasets/manifest.json` с путями, версиями и счётчиками строк/позитивов; в `eval/` на переходный период оставить тонкий резолвер путей (или симлинки/алиасы), чтобы старые команды не сломались.
2. **Утилита дедупликации свежих сборов (`eval/dataset_sync.py` или команда в `eval/enrich.py`)**:
   - принимает `kp_daily/*/candidates.jsonl`, отбрасывает уже известные `key`/`url` из `labeled.jsonl` и `holdout.jsonl`, и дописывает только реально новые объявления в `datasets/a2179_screen/unlabeled_pool.jsonl` (вместо накопления дублей по разным коммитам `results/`).
3. **Чистка `results/` и вынос кэша эмбеддеров**:
   - вынести канонические `dense_scores*.jsonl` в `datasets/<target>/dense_scores/` (1 копия на модель вместо ~45 копий в `results/`);
   - оставить в `results/` только прогоны, на которые ссылаются `experiments/EXP-*.md` и `ci/run_experiments.py` (плюс последний зелёный прогон), а промежуточные одинаковые PNG/json-снимки ноября 2026 удалить из HEAD (история останется в git).
