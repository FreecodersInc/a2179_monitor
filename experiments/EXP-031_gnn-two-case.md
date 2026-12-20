# EXP-031: PyG GNN (GCN, SAGE, GAT) против MLP и эмбеддеров на двух кейсах (A2179 и de_jobs)

| поле | значение |
|---|---|
| статус | in progress (A2179 прогнан на Air в `d0b28aa`; `de_jobs` ждёт прогона Air) |
| дата | 2026-12-20 |
| автор | ci/air |
| код | `eval/gnn_experiment.py`, `ci/run_experiments.py`, `ci/requests/runner_experiments.json` |
| данные | `eval/labeled.jsonl` (430 строк: 48 pos, 382 neg); `eval/de_jobs/labeled.jsonl` (462 строки: 213 pos, 249 neg, `labeler: bot`) |
| окружение | Intel macOS Air runner (x86_64), Python 3.11.18, PyTorch 2.2.2 (CPU), PyTorch Geometric 2.8.1 |
| seed | 42 (5-fold stratified grouped CV × 3 repeats) |
| артефакты | `results/2026-12-20_69c8d09/reports/runner_exp/gnn-pyg-2026-12-20/gnn_report.{json,md}`; `de_jobs` — `reports/runner_exp/gnn-pyg-2026-12-20/de_jobs/gnn_report.{json,md}` (pending) |
| вердикты | H-46 waiting |

## Вопрос и гипотеза

Проверяем, даёт ли графовая нейросеть (PyTorch Geometric: `GCNConv`, `SAGEConv`, `GATConv`) на kNN-графе похожести (k=8 по косинусу char 3..5-gram TF-IDF) прирост качества классификации над табличным `mlp_baseline` на тех же узловых признаках (без графа) и над одиночными эмбеддерами на обоих кейсах проекта (`a2179_screen` и `de_jobs`, ADR-0017).

- **Гипотеза (H-46)**: на обоих кейсах лучшая PyG-модель (`pyg_sage`) превосходит `mlp_baseline` по pooled CV Best-F1 минимум на +0.02 (при сохранении преимущества над одиночными эмбеддерами).
- **Критерий опровержения**: на втором кейсе (`de_jobs`) графовая модель не даёт прироста ≥ 0.02 над `mlp_baseline` или уступает `mlp_baseline`, либо лидерство `pyg_sage` не воспроизводится.

## Что именно проверяем и сравниваем

### Датасеты

1. **`a2179_screen`** (`eval/labeled.jsonl`): **430** объявлений (48 позитивов, 382 негатива).
2. **`de_jobs`** (`eval/de_jobs/labeled.jsonl`): **462** вакансии (213 позитивов: 91 E + 122 S; 249 негативов: 83 C + 166 I; все метки `labeler: bot`, ADR-0024).

### Методы

- **Базовые каналы и гибриды** (`eval/run_eval.py`, `eval/sweep.py`, full-set оценка на тех же датасетах):
  - `regex` (профильные правила `targets/<name>.json`),
  - `tfidf` (char 3..5-gram TF-IDF по прототипам),
  - `dense` / эмбеддер (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + доп. эмбеддеры из кэша `results/`),
  - гибриды: `hybrid_tfidf`, `hybrid_embed`, `tfidf+feat`.
- **Модели в CV-эксперименте** (`eval/gnn_experiment.py`, один протокол 5-fold stratified grouped CV × 3 repeats, группировка по нормализованному заголовку):
  - одиночные эмбеддеры: `embed_minilm_pure`, `embed_minilm_gated`, `embed_best_single_gated`,
  - бейзлайн без графа: `mlp_baseline` (MLP на тех же узловых признаках),
  - графовые модели на kNN-графе (`k=8`): `pyg_gcn`, `pyg_sage`, `pyg_gat`.
- **Узловые признаки**: 64-мерный SVD по char 3..5-gram TF-IDF + TF-IDF прототипы (pos, neg, margin) + скоры доступных эмбеддеров из `results/` (pos, neg, margin по каждому) + доменные признаки профиля (`feature_rx(target)`, `rule_gate`, `rule_strong`, `rule_any_model`, `rule_match`, длина заголовка, наличие сниппета).

### Метрики

Для каждой модели в одном формате на обоих кейсах считаются:
- **ROC-AUC**, **PR-AUC** (pooled по всем тестовым фолдам всех 3 повторов),
- **Best-F1** (порог подбирается на train/val): Precision, Recall, F1, Macro-F1, Accuracy, матрица ошибок **TP/FP/FN/TN**,
- **Repeat F1** (среднее ± sd по 3 повторам),
- **High-Recall рабочая точка** (порог на train/val с `recall >= 0.95`): Precision, Recall, F1, FP, FN.

### Важная оговорка по сопоставимости

Метрики в `eval/gnn_experiment.py` — это **pooled out-of-fold CV метрики** (5 фолдов × 3 повтора = 1290 предсказаний на A2179 и 1386 на `de_jobs`). Они **не сопоставимы напрямую** с full-set метриками `eval/run_eval.py` (например, на A2179 в `49facb3`: `regex` F1 0.949, `hybrid_tfidf` F1 0.889, `hybrid_embed` F1 0.768; на `de_jobs`: `regex` F1 0.727). Корректное прямое сравнение внутри `EXP-031` идёт между `pyg_sage` / `pyg_gcn` / `pyg_gat`, `mlp_baseline` и `embed_*` в одном и том же CV-разбиении.

## Процедура

```bash
# Кейс 1: A2179 (уже прогнан в d0b28aa)
python eval/gnn_experiment.py --out reports/runner_exp/gnn-pyg-2026-12-20 --device cpu

# Кейс 2: de_jobs (шаг runner_exp[gnn_de_jobs] в ci/requests/runner_experiments.json)
python eval/gnn_experiment.py --target de_jobs --out reports/runner_exp/gnn-pyg-2026-12-20/de_jobs --device cpu
```

## Результаты

### Кейс 1: A2179 (`eval/labeled.jsonl`, 430 строк: 48 pos, 382 neg)

Источник: `results/2026-12-20_69c8d09/reports/runner_exp/gnn-pyg-2026-12-20/gnn_report.md` (коммит `d0b28aa`, 8 эмбеддеров, 109 узловых признаков, 430 узлов, 4698 направленных / 2349 ненаправленных рёбер, средняя степень 10.93).

| Model | ROC-AUC | PR-AUC | Best-F1 | Prec | Rec | Macro-F1 | Acc | TP/FP/FN/TN | Repeat F1 (mean ± sd) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `embed_minilm_pure` | 0.8477 | 0.3568 | 0.4397 | 0.3581 | 0.5694 | 0.6725 | 0.8380 | 82/147/62/999 | 0.4400 ± 0.0200 |
| `embed_minilm_gated` | 0.9082 | 0.4695 | 0.4952 | 0.3768 | 0.7222 | 0.6985 | 0.8357 | 104/172/40/974 | 0.4949 ± 0.0120 |
| `embed_best_single_gated` | 0.9337 | 0.7044 | 0.6209 | 0.6466 | 0.5972 | 0.7877 | 0.9186 | 86/47/58/1099 | 0.6210 ± 0.0163 |
| `mlp_baseline` | 0.9914 | 0.9506 | 0.8366 | 0.7901 | 0.8889 | 0.9073 | 0.9612 | 128/34/16/1112 | 0.8376 ± 0.0249 |
| `pyg_gcn` | 0.9556 | 0.7052 | 0.6949 | 0.6150 | 0.7986 | 0.8250 | 0.9217 | 115/72/29/1074 | 0.6952 ± 0.0196 |
| `pyg_sage` | 0.9923 | 0.9513 | 0.8571 | 0.8824 | 0.8333 | 0.9199 | 0.9690 | 120/16/24/1130 | 0.8569 ± 0.0341 |
| `pyg_gat` | 0.9133 | 0.6239 | 0.5964 | 0.5266 | 0.6875 | 0.7684 | 0.8961 | 99/89/45/1057 | 0.5962 ± 0.0285 |

High-Recall рабочая точка (train/val `recall >= 0.95`): `pyg_sage` P 0.8205 / R 0.8889 / F1 0.8533 (FP 28, FN 16) против `mlp_baseline` P 0.7486 / R 0.9097 / F1 0.8213 (FP 44, FN 13) и `embed_best_single_gated` P 0.2909 / R 0.9514 / F1 0.4455 (FP 334, FN 7).

### Кейс 2: `de_jobs` (`eval/de_jobs/labeled.jsonl`, 462 строки: 213 pos, 249 neg)

**Pending**: шаг `gnn_de_jobs` добавлен в `ci/requests/runner_experiments.json`, ждём результатов прогона на Air runner.

## Выводы (предварительно, до `de_jobs`)

На A2179 `pyg_sage` опередил `mlp_baseline` на +0.0205 по Best-F1 (0.8571 против 0.8366) при почти равных ROC-AUC (0.9923 против 0.9914) и PR-AUC (0.9513 против 0.9506), в основном за счёт меньшего числа FP (16 против 34). `pyg_gcn` (0.6949) и `pyg_gat` (0.5964) сильно уступили `mlp_baseline`. Чтобы понять, даёт ли граф стабильный выигрыш или это эффект конкретного маленького набора с 48 позитивами, нужен прогон на `de_jobs` (462 строки, 213 позитивов).

## Угрозы валидности

- Узлы графа включают `rule_*` и скоры прототипов, написанных с оглядкой на датасет; это общий фактор и для `mlp_baseline`, и для GNN, поэтому честный тест графа — сравнение GNN именно с `mlp_baseline`.
- В `eval/de_jobs/labeled.jsonl` все 462 метки — `labeler: bot` (ADR-0024), не независимая человеческая разметка.
- Трансдуктивная постановка (kNN-граф строится по всем узлам без использования меток) не проверяет индуктивный перенос на свежие объявления/вакансии.

## Следующие шаги

Дождаться результатов Air для `runner_exp[gnn_de_jobs]`, заполнить таблицу Кейса 2 и закрыть вердикт `H-46`.
