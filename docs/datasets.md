# Датасеты проекта: текущая раскладка и работа с данными

Все датасеты и кэши dense-скоров проекта `a2179_monitor` сведены в единую симметричную структуру `datasets/<target>/` с машиночитаемым реестром `datasets/manifest.json`. Для обратной совместимости со старыми командами и документацией в `eval/` сохранены переходные симлинки.

## 1. Текущая раскладка (`datasets/`)

| Цель (`target`) | Роль | Канонический путь | Строк | Позитивов | Переходный алиас в `eval/` | Примечание |
|---|---|---|---:|---:|---|---|
| `a2179_screen` | `labeled` | `datasets/a2179_screen/labeled.jsonl` | 430 | 48 (17 реальных + 31 синт.) | `eval/labeled.jsonl` (symlink) | основной train/eval |
| `a2179_screen` | `holdout` | `datasets/a2179_screen/holdout.jsonl` | 85 | 6 | `eval/holdout/fresh_2026-11-20{,_wide}.jsonl`, `fresh_2026-11-21.jsonl` | единый дедуплицированный holdout по `key`/`url` с полем `batch` |
| `a2179_screen` | `unlabeled_pool` | `datasets/a2179_screen/unlabeled_pool.jsonl` | 31 | — | — | дедуплицированный пул новых лотов из `kp_daily/*/candidates.jsonl` (исключены уже известные из `labeled` и `holdout`) |
| `a2179_screen` | `dense_scores` | `datasets/a2179_screen/dense_scores/dense_scores*.jsonl` | 430 × 12 моделей | — | `eval/dense_scores{,_e5-small,_mpnet}.jsonl` (symlinks) | 1 каноническая копия на модель (MiniLM, mpnet, e5-*, bge-*, labse) |
| `de_jobs` | `labeled` | `datasets/de_jobs/labeled.jsonl` | 462 | 213 (91 E + 122 S) | `eval/de_jobs/labeled.jsonl` (symlink) | основной train/eval (`labeler: bot`, ADR-0024) |
| `de_jobs` | `holdout` | `datasets/de_jobs/holdout.jsonl` | 150 | — (ESCI) | `eval/de_jobs/batch3.jsonl` (symlink) | свежий holdout batch 3 (`EXP-011` / `EXP-022` / `EXP-030`) |
| `de_jobs` | `dense_scores` | `datasets/de_jobs/dense_scores/dense_scores*.jsonl` | 462 × 12 моделей | — | — | 1 каноническая копия на модель |

Промежуточные артефакты разметки пачек 1–2 для `de_jobs` (`to_label.csv`, `to_label_strata.json`, `uncertain*.md`, `batch3_strata.json`) и исходные сырые кандидаты `eval/candidates_2026-11-19.jsonl` оставлены в `eval/` как исторические файлы.

## 2. Реестр `datasets/manifest.json`

`datasets/manifest.json` хранит единый индекс всех канонических датасетов и dense-скоров:
- `datasets[]`: `target`, `role`, `path`, `aliases`, `rows`, `positives`, `sha256`, `notes`;
- `dense_scores.<target>[]`: `model`, `path`, `rows`, `sha256`.

Целостность реестра проверяется тестом `tests/test_datasets.py` (совпадение числа строк, `sha256` и наличие алиасов).

## 3. Синхронизация свежих кандидатов (`eval/dataset_sync.py`)

Скрипт `eval/dataset_sync.py` сворачивает ежедневные сборы `results/*/reports/kp_daily/*/candidates.jsonl` в единый пул `datasets/a2179_screen/unlabeled_pool.jsonl` и обновляет `datasets/manifest.json`:

```bash
python3 eval/dataset_sync.py                 # дописать новые лоты из kp_daily и обновить manifest.json
python3 eval/dataset_sync.py --manifest-only # только пересобрать datasets/manifest.json
```

Правила дедупликации:
- сопоставление по `key` и нормализованному `url` (без хвостового `/`);
- любые объявления, уже присутствующие в `labeled.jsonl` или `holdout.jsonl`, пропускаются;
- повторные появления в новых днях не создают дубли, а обновляют `seen_dates`, `first_seen`, `last_seen` и `seen_count`;
- повторный запуск идемпотентен.

При первом свёртывании 4 ежедневных сборов (`2026-11-20`, `11-21`, `11-22`, `12-20`): из 90 сырых строк 23 совпали с уже известными лотами из `holdout.jsonl`, 36 оказались междневными дублями, в `unlabeled_pool.jsonl` попала 31 уникальная новая запись.

## 4. Кэш эмбеддингов и расчистка `results/`

- Канонические `dense_scores*.jsonl` (12 моделей на цель, всего 24 файла) перенесены в `datasets/<target>/dense_scores/`.
- `targets/<name>.json`, `a2179/target.py` (`eval_data_path`, `dense_scores_dir`), `eval/gnn_experiment.py` (`find_dense_files`), `eval/sweep.py`, `eval/candidate_budget.py`, `eval/exp030_cv_ensemble.py` и `ci/select_steps.py` читают канонические пути в `datasets/` в первую очередь.
- Из `results/` удалены 14 несвязанных промежуточных прогонов ноября 2026 и все 425 дублирующих копий `dense_scores*.jsonl` (~42.3 MiB; полная история сохранена в git). Оставлены 33 прогона, на которые ссылаются `experiments/EXP-*.md`, `work/T-*.md`, `reports/PROJECT_REPORT.md` и `ci/requests/*.json`, плюс последний зелёный прогон на `main`.
