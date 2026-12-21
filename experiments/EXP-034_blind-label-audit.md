# EXP-034: слепой контрольный аудит разметки (H-55, откат `def5d4b`)

| поле | значение |
|---|---|
| дата | 2026-12-21 |
| статус | done |
| автор | Grok Ebanutyi, постановка и ревью Лёня |
| код | `80bb860`, `eval/exp034_blind_audit.py` |
| правила разметки | заморожены в [`docs/labeling_rules_2026-12-21.md`](../docs/labeling_rules_2026-12-21.md) (включая расширение `de_jobs` от 2026-11-20) |
| данные | основные метки `datasets/de_jobs/labeled.jsonl` возвращены к `84bb4ca` (до `def5d4b`); 10 неслепых правок `def5d4b` сохранены отдельно в `datasets/de_jobs/exp033_unblinded_review.jsonl` (вне CV); слепая выборка сохранена в `datasets/{a2179_screen,de_jobs}/exp034_blind_audit.jsonl` |
| выборка (`seed=20261221`) | `a2179_screen`: 40 строк (все 4 подозреваемых + 36 случайных неподозреваемых); `de_jobs`: 100 строк (все 32 подозреваемых + 68 случайных неподозреваемых) |
| артефакты | `reports/exp034/results.json` |
| вердикты | H-55 `partial` |

## 1. Зачем сделан слепой контроль

В `def5d4b` мы проверили только списки подозреваемых из `EXP-033`, видя предсказания моделей и старые метки. Править только те строки, где модели не согласны с меткой, создаёт смещение подтверждения (confirmation bias) и искусственно завышает CV-метрики. Поэтому:

1. Все 10 правок `def5d4b` в `datasets/de_jobs/labeled.jsonl` откатили обратно к `84bb4ca` и перенесли в отдельный файл `datasets/de_jobs/exp033_unblinded_review.jsonl` (вне CV).
2. Заморозили критерии разметки в `docs/labeling_rules_2026-12-21.md` (без упоминания конкретных заголовков из списка подозреваемых).
3. Смешали всех подозреваемых со случайными неподозреваемыми, перемешали (`seed=20261221`), убрали `row_index`, старые метки, флаги подозреваемых и скоры моделей, и отдали на разметку независимому разметчику без контекста переписки.

## 2. Доля ошибок разметки внутри и вне списка подозреваемых

| кейс | внутри подозреваемых | вне подозреваемых | обогащение | Fisher p (1-ст. / 2-ст.) | оценка ошибок во всём датасете |
|---|---|---|---|---|---|
| `a2179_screen` (430) | **0 / 4 (0.0%)** | **0 / 36 (0.0%)** | — | 1.000 / 1.000 | ~0.0 (0.0%) |
| `de_jobs` (462) | **11 / 32 (34.4%)** | **11 / 68 (16.2%)** | **2.12×** | **0.0388** / 0.0679 | **~80.6 из 462 (17.4%)** |

Главный вывод по `de_jobs`:

1. Список подозреваемых `EXP-033` действительно обогащён реальными ошибками разметки в **2.12 раза** (`34.4%` против `16.2%`, односторонний тест Фишера `p = 0.0388`). Причём из 11 слепых расхождений внутри списка 10 в точности совпали с `def5d4b` (согласие `31/32 = 96.9%`).
2. Однако **вне списка подозреваемых ошибка всё равно 16.2%** (11 из 68, экстраполяция ~70 ненайденных устаревших меток на 430 неподозреваемых). Причина — неполный перенос расширения профиля от 2026-11-20 (`EXP-009` переметил только 6 строк, а старые роли вроде `Kubernetes Control Plane`, `Distributed Data Systems`, `Pretraining Data` и `Analytics Engineer Intern` остались со старыми метками, на которых модели дружно сошлись).
3. По `a2179_screen` расхождений `0/4` внутри и `0/36` снаружи: разметка чистая.

## 3. Метрики на старых, слепых новых и неслепых (`def5d4b`) метках (`de_jobs`)

Одинаковые сплиты 5 фолдов × 3 повтора (`seed=42`, чистый OOF без утечки, `eval/exp034_blind_audit.py`).

### 3.1. На слепой выборке (100 строк), фиксированные OOF-модели обучены на старых метках

| канал | старые метки (`84bb4ca`) F1 / PR-AUC / ROC-AUC | слепые метки (`EXP-034`) F1 / PR-AUC / ROC-AUC | только правки подозреваемых (`def5d4b`) F1 / PR-AUC / ROC-AUC |
|---|---|---|---|
| `tfidf_feat` | 0.7350 / 0.8491 / 0.8347 | 0.7438 / 0.8123 / 0.7839 | **0.7952** / 0.8855 / 0.8784 *(+0.060 F1 смещение)* |
| `all_feat_logreg` (TF-IDF + dense) | 0.7414 / 0.8420 / 0.8299 | 0.7377 / 0.8128 / 0.7899 | **0.7857** / 0.8761 / 0.8735 *(+0.044 F1 смещение)* |
| `cv_score` (правила профиля) | 0.7391 / 0.8054 / 0.7816 | **0.7769** / **0.8438** / **0.8203** | — |

### 3.2. На всём датасете (462 строки), переобученный OOF

| канал | старые метки (`84bb4ca`) | с патчем 100 слепых строк | с патчем только 10 подозреваемых (`def5d4b`) |
|---|---|---|---|
| `tfidf_feat` | 0.9074 / 0.9706 / 0.9712 | 0.9128 / 0.9625 / 0.9628 | **0.9306** / 0.9755 / 0.9790 *(+0.023 F1 смещение)* |
| `all_feat_logreg` | 0.9060 / 0.9715 / 0.9736 | 0.9066 / 0.9611 / 0.9651 | **0.9296** / 0.9755 / 0.9798 *(+0.024 F1 смещение)* |

На `a2179_screen` старые и слепые метки идентичны (`0/40` расхождений): `tfidf_feat` и `all_feat_logreg` дают `F1 0.9684` (полный датасет) и `0.8000` (на 40 строках выборки) без изменений.

**Что это доказывает**: точечная правка только подозреваемых (`def5d4b`) даёт искусственный прирост `+0.044…+0.060` F1 на выборке (`+0.023…+0.024` на полном CV). При честной слепой оценке PR-AUC старых ML-моделей на самом деле падает на `−0.029…−0.037` (модели запомнили старую разметку на неподозреваемых), зато профильный канал `cv_score` вырастает на `+0.038` по всем трём метрикам, потому что уже соответствует правилам от 2026-11-20.

## 4. Все 22 слепых расхождения на `de_jobs`

### 4.1. Внутри списка подозреваемых (11 / 32)

| row | id | старая → слепая | заголовок | причина слепого разметчика |
|---:|---:|---|---|---|
| 20 | 21 | `0→1` | Senior Staff Infrastructure & Security Engineer | Senior Staff Infrastructure & Security Engineer IC |
| 22 | 23 | `0→1` | Software Engineer Infrastructure | Infrastructure Software Engineer IC |
| 185 | 186 | `1→0` | AI Forward Deployed Engineer | Client-facing Forward Deployed Engineer excluded |
| 191 | 192 | `0→1` | Member of Data Staff (Data Acceleration) | IC Data Staff / Data Engineering role (Data Acceleration) |
| 202 | 203 | `0→1` | Backend Engineer, Platform | Backend Platform Engineer on reverse-ETL platform (Hightouch) |
| 206 | 207 | `1→0` | Senior Manager, Data Engineering - Valorant | People management role (Senior Manager, Data Engineering) |
| 227 | 228 | `1→0` | Data Engineering Intern - Summer 2027 | Internship role excluded regardless of domain |
| 278 | 279 | `0→1` | Senior Java Software Engineer - Search Inference - Platform | Senior Software Engineer on Search Inference Platform |
| 284 | 285 | `0→1` | Software Engineer - Apollo Platform | Software Engineer on Apollo continuous deployment / infra platform |
| 314 | 315 | `1→0` | Director, GTM AI Engineering | Executive/management and GTM role (Director, GTM AI Engineering) |
| 332 | 333 | `1→0` | Manager, Site Reliability Engineering | People management role (Manager, Site Reliability Engineering) |

### 4.2. Вне списка подозреваемых (11 / 68)

| row | id | старая → слепая | заголовок | причина слепого разметчика |
|---:|---:|---|---|---|
| 2 | 3 | `0→1` | Senior Software Engineer — Kubernetes Control Plane | Senior Software Engineer on Kubernetes Control Plane infrastructure |
| 43 | 44 | `0→1` | Senior Backend Engineer Build AI Agents | Senior Backend / AI Engineer building AI agents |
| 119 | 120 | `0→1` | Staff Software Engineer - Search Platform | Staff Software Engineer on Search Platform infrastructure |
| 165 | 166 | `0→1` | Software Engineer - Distributed Data Systems | Software Engineer on Distributed Data Systems |
| 200 | 201 | `1→0` | Evergreen - AI Engineer, AI FDE | Forward Deployed Engineer (AI FDE) excluded |
| 291 | 292 | `1→0` | Partner Applied AI Engineer, AWS | Partner/client-facing Applied AI role with AWS (solutions/enablement) |
| 298 | 299 | `0→1` | Staff Software Engineer, Applied AI | Staff Software Engineer in Applied AI IC |
| 309 | 310 | `1→0` | Analytics Engineer Intern | Internship role excluded regardless of domain |
| 333 | 334 | `0→1` | Senior AI Research Engineer - GPU Systems & Kernels | Senior AI Research Engineer on GPU Systems & Kernels (ML systems IC) |
| 415 | 416 | `0→1` | Staff Software Engineer, AI Developer Productivity | Staff Software Engineer on AI Developer Productivity platform/infra |
| 433 | 434 | `0→1` | Sr. Software Engineer, Pretraining Data | Senior Software Engineer on Pretraining Data pipelines/platform |

## 5. Вердикт и следующий шаг

- **`H-55` → `partial`**: аудит по подозреваемым действительно находит ошибки в 2.12 раза чаще, чем случайная выборка (`34.4%` vs `16.2%`, `p = 0.0388`), но при `16.2%` фонового шума на неподозреваемых (`~70` строк) точечная правка только подозреваемых ловит ~14% проблем и вносит смещение в CV. Основные метки `datasets/de_jobs/labeled.jsonl` оставлены на `84bb4ca`.
- **Практический шаг**: если хотим чистый `de_jobs` под правила `docs/labeling_rules_2026-12-21.md`, нужен полный слепой проход по всем 462 строкам (или отдельный чистый `holdout`), а не выборочная правка подозреваемых.
