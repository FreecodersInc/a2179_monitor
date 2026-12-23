# results

Единственный фиксированный отчёт CI лежит в `results/latest/` и перезаписывается на месте (чтобы `git diff` показывал только реальные изменения, без накопления папок по датам и коммитам).

## Что лежит в `results/latest/` (только текстовые diff-friendly файлы)

- `result.json` — сводка прогона (`schema: 3`: `generated_utc`, `ok`, `tests_ok`, `total_duration_s`, `workflow_in_sync`, `commit`, `runner`, `secrets` present/absent, `dense`, `steps[]`, `metrics`).
- `eval_report.json`, `eval_report.md` — метрики eval основного таргета.
- `sweep.tables.md` — сводные таблицы sweep (с вклеенной таблицей ранжирования `plots.md`).
- `plots.json`, `plots.md` — текстовые метрики ранжирования (R@npos, P@R95, P@R1, nDCG, MRR).
- `targets/<name>/eval_report.{json,md}`, `sweep.tables.md` — текстовые отчёты по дополнительным таргетам (`de_jobs` и др.).
- `setup.log` — лог подготовки окружения.
- `fulfilled.json` — реестр выполненных разовых заявок из `ci/requests/` (чтобы старые заявки не перезапускались).

Бинарные графики (`*.png`) и сырые дампы скоров (`dense_scores*.jsonl`) в git не коммитятся — при запуске отчёта они остаются только в `ci_out/` на раннере.

## Как запросить пересчёт отчёта

По умолчанию `eval`, `sweep`, `plots`, `targets` и `review` **не запускаются** и `results/latest/` не перезаписывается.

Чтобы сгенерировать свежий отчёт:
1. В `ci/requests/report.json` выставить `"enabled": true` и обновить `"id"` (например `"report-2026-12-24"`), либо
2. Передать переменную окружения / репозитория `A2179_CI_REPORT=1`.

Музыкальные пуши (изменения только в `music/` или `ci/requests/music_{generation,send}.json`) идут по режиму `music`: запускается **только** музыкальный шаг (и отправка в бот, если запрошена), без eval/отчётов/тестов.
