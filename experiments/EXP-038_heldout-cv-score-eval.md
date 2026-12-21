# EXP-038: проверка правил `cv_score` из `EXP-036` на невидимом holdout (`de_jobs` и инвентаризация `a2179_screen` / `T-023`)

| поле | значение |
|---|---|
| дата | 2026-12-21 |
| статус | done |
| автор | Grok Ebanutyi, постановка Лёня |
| код | `d8ded2d`, `eval/exp038_heldout_cv_score.py`, `targets/de_jobs.json`, `eval/cv_distance.py` |
| данные | `datasets/de_jobs/holdout.jsonl` (150 вакансий, 0 пересечений с `datasets/de_jobs/labeled.jsonl`), `datasets/de_jobs/labeled.jsonl` (462 строки, `label_version: "EXP-035"`), `datasets/a2179_screen/holdout.jsonl` (85 строк, 6 позитивов), `datasets/a2179_screen/unlabeled_pool.jsonl` (31 строка, 1 авто-позитив) |
| артефакты | `reports/exp038/results.json` |
| вердикты | H-35 остаётся `refuted` (на невидимых 150 вакансиях `datasets/de_jobs/holdout.jsonl`: против `esci` F1 0.8729, PR-AUC 0.9115, ROC-AUC 0.8754 против 0.9765 CV в `EXP-036`; против `esci_text` F1 0.6013, ROC-AUC 0.6285 < 0.70) |

## 1. Инвентаризация невидимых данных

1. **`de_jobs` (`datasets/de_jobs/holdout.jsonl`)**:
   - **150 вакансий** (75 из страты `match`, 75 из страты `rest`), **0 пересечений** с `datasets/de_jobs/labeled.jsonl` по `id`, `url` и паре `company|title`. Строки никогда не участвовали в подборе правил `EXP-036`.
   - Поле `snippet` отсутствует у всех 150 строк (доступны только `title`, `company`, `location`, `url`), а precomputed `dense_scores` есть для **0 из 150** строк (поэтому `all_feat_logreg` с 36 dense-признаками на holdout не запускается без прогона 12 эмбеддеров на Air).
   - Схема разметки — ESCI от **2026-11-20** (`EXP-011`), сделанная до заморозки `docs/labeling_rules_2026-12-21.md`:
     - `esci` (по заголовку и компании): 92 позитива (`E=6, S=86`), 58 негативов (`C=38, I=20`).
     - `esci_text` (по полному описанию): 64 позитива (`E=6, S=58`), 86 негативов (`C=68, I=18`).
2. **`a2179_screen` (`T-023`)**:
   - В `datasets/a2179_screen/holdout.jsonl` **85 строк и 6 позитивов** при пороге `T-023` **≥ 100 строк и ≥ 15 позитивов** (не хватает **15 строк** и **9 позитивов**).
   - В `datasets/a2179_screen/unlabeled_pool.jsonl` лежит ещё **31 строка**, из них лишь **1** авто-позитив (не проверена глазами). Даже после её разметки позитивов будет не больше 7, до 15 не хватает минимум 8 реальных позитивов с KP.

## 2. Метрики на невидимом `datasets/de_jobs/holdout.jsonl` (150 строк)

Все пороги заморожены на обучающей выборке `datasets/de_jobs/labeled.jsonl` (`EXP-035`, 462 строки) без подглядывания в holdout. Для `tfidf_feat` словарь char-ngram TF-IDF, IDF, SVD (32 комп.) и L2-логстическая регрессия обучены строго на 462 строках и применены zero-shot.

### 2.1. Против `esci` (заголовок + компания, 92 позитива / 58 негативов)

| Модель | Порог (frozen train) | F1 (frozen) | P / R (frozen) | F1 (best holdout) | PR-AUC | ROC-AUC | Spearman (E>S>C>I) |
|---|---:|---:|---|---:|---:|---:|---:|
| `cv_score` (`EXP-036`, новые правила) | 0.260 | **0.8729** | 0.8876 / 0.8587 | 0.8729 | **0.9115** | 0.8754 | **0.6741** |
| `cv_score` (до `EXP-036`, коммит `ca20e02`) | 0.315 | 0.8602 | 0.8511 / 0.8696 | 0.8602 | 0.8675 | 0.8338 | 0.6025 |
| `tfidf_feat` (zero-shot на `EXP-035`) | 0.460 | 0.8587 | 0.8587 / 0.8587 | 0.8756 | 0.9024 | **0.8797** | 0.6412 |

Сравнение с CV в `EXP-036` (**0.9765**): на невидимых 150 строках `cv_score` проседает на **−0.1036 F1** (0.9765 → 0.8729), но всё равно обходит и старые правила (`+0.0127 F1`, `+0.0440 PR-AUC`, `+0.0416 ROC-AUC`), и zero-shot `tfidf_feat` на замороженном пороге (`+0.0142 F1`, `+0.0091 PR-AUC`).

### 2.2. Против `esci_text` (полный текст описания, 64 позитива / 86 негативов)

| Модель | Порог (frozen train) | F1 (frozen) | P / R (frozen) | PR-AUC | ROC-AUC | Spearman (E>S>C>I) |
|---|---:|---:|---|---:|---:|---:|
| `cv_score` (`EXP-036`, новые правила) | 0.260 | 0.6013 | 0.5169 / 0.7188 | **0.5367** | **0.6285** | **0.3530** |
| `cv_score` (до `EXP-036`, коммит `ca20e02`) | 0.315 | **0.6203** | 0.5213 / 0.7656 | 0.4934 | 0.6079 | 0.2977 |
| `tfidf_feat` (zero-shot на `EXP-035`) | 0.460 | 0.6154 | 0.5217 / 0.7500 | 0.4607 | 0.5836 | 0.2771 |

Против полных описаний (`esci_text`) ROC-AUC остаётся **0.6285 < 0.70**, поэтому вердикт **`H-35` остаётся `refuted`**: по одному заголовку нельзя отсечь modeling-heavy ML-роли (29 из 46 ML-инженеров в `esci_text` ушли в `C`) и вакансии с обязательным допуском (`TS/SCI clearance`).

## 3. Разбор 23 расхождений `EXP-036` `cv_score` против `esci` (10 FP, 13 FN)

1. **Расхождение спецификации разметки (6 из 13 FN — правила `EXP-036` правы по `docs/labeling_rules_2026-12-21.md`)**:
   - `b3-028` (`Senior Forward Deployed Infrastructure Engineer @ cloudflare`, `S/S`) — FDE исключён в замороженной спецификации `2026-12-21`.
   - `b3-084`, `b3-085`, `b3-086`, `b3-098`, `b3-136` (5 ролей `Applied AI Architect` / `AI Agent Security Architect`, включая `Partnerships`, `Large Enterprise`, `Partner`) — клиентские/партнёрские и architect-роли исключены в `2026-12-21`.
   - В `esci_text` дополнительно 2 роли менеджеров (`b3-081` и др.) и 1 FDE (`b3-028`) помечены как `S`. Для чистой проверки без сдвига правил `holdout.jsonl` нужна отдельная слепая переразметка по `docs/labeling_rules_2026-12-21.md`.
2. **Реальные пробелы правил на невидимых формулировках (10 FP + 7 FN)**:
   - **IT / Client / Endpoint Platform (6 из 10 FP)**: `Client Platform Engineer`, `Endpoint Platform Engineer`, `Corporate Enterprise Platform Engineer, Windows`, `IT Systems Engineer ... ChromeOS` (`b3-023`, `b3-031`, `b3-035`, `b3-038`, `b3-040`, `b3-074`) зацепились за `Platform Engineer`.
   - **Сокращение `Jr` и пограничные роли (4 из 10 FP)**: `Canada- Jr Software Engineer (SRE)` (`b3-059`, в `LOW` есть `junior`, но нет `jr\b`), `Manufacturing Test Infrastructure Engineer` (`b3-044`), две роли `Infrastructure Security` SWE (`b3-090`, `b3-138`).
   - **Новые формулировки IC-позитивов (7 из 13 FN)**: `Principal Software Engineer, Data Lakes` (`b3-083`), `Senior Staff Software Developer, Core Infrastructure` (`b3-082`), `Principal Engineer, Core Infrastructure` (`b3-111`), `Principal Engineer, Platform Engineering` (`b3-141`), `Tech lead, Agentic Platform` (`b3-129`), `Staff/Principal Software Engineer - Security Platform` (`b3-131`), `Senior AI Application Engineer` (`b3-100`).
