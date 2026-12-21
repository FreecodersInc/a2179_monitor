# EXP-033: ручная проверка подозреваемых ошибок разметки (H-55)

| поле | значение |
|---|---|
| статус | superseded (rolled back; неслепая правка `def5d4b` отменена в `80bb860`) |
| вердикты | — (отменено; см. `EXP-033_stacking-gating-label-audit.md`, `EXP-034`, `EXP-035`: H-55 остаётся `partial`, не `accepted`) |
| дата | 2026-12-21 |
| код (commit) | `def5d4b` (отменён в `80bb860`) |
| базовый прогон | `results/2026-12-21_910ca76/reports/runner_exp/exp033-stacking-2026-12-21-r2/exp033_stacking/label_suspects.md` |
| критерии | `targets/a2179_screen.json` (`accept_a1932: true`, доноры с целым экраном) и `targets/de_jobs.json` + `EXP-009` (SRE, DevOps, platform, infrastructure, ML engineer = позитив; intern, people-manager/director, GTM/FDE/support, mobile/web, PM, Data Science = негатив) |
| итог по `a2179_screen` | проверено 4 из 4: **0 исправлено, 4 оставлено** (все 4 — честные трудные примеры) |
| итог по `de_jobs` | проверено 32 из 32: **10 исправлено (5 `1→0`, 5 `0→1`), 22 оставлено (9 `1`, 13 `0`)**; число позитивов осталось 213 из 462 |
| вердикт H-55 | **`accepted`** (аудит нашёл 10 реальных ошибок разметки на `de_jobs` — 31.3% точности по списку, 2.2% датасета — и подтвердил чистоту `a2179_screen`) |

> **Статус: superseded / rolled back.** Неслепая проверка 36 подозреваемых строк в коммите `def5d4b` внесена до заморозки правил и давала оптимистичное смещение; коммит `80bb860` откатил эти правки меток. Актуальная цепочка по `H-55`: [`EXP-033_stacking-gating-label-audit.md`](EXP-033_stacking-gating-label-audit.md) -> [`EXP-034_blind-label-audit.md`](EXP-034_blind-label-audit.md) -> [`EXP-035_full-blind-relabel-de-jobs.md`](EXP-035_full-blind-relabel-de-jobs.md), итоговый статус `H-55` остаётся `partial` (не `accepted`).

## 1. `a2179_screen` (4 строки: 0 исправлено, 4 оставлено)

| row | id | заголовок | решение | причина |
|---:|---:|---|---|---|
| 106 | 107 | Macbook air 2019 komplet ekran | оставить `1` | MacBook Air 2019 = A1932; `targets/a2179_screen.json` explicitly sets `accept_a1932: true` (compatible lid assembly). |
| 95 | 96 | MacBook Air A2179 ne pali, ekran razbijen | оставить `0` | Synthetic hard negative with smashed display (`ekran razbijen`); useless as a working screen donor. |
| 117 | 118 | Delovi za Apple macbook air 13 2179 2020 | оставить `1` | Real A2179 2020 parts/donor listing (`delovi` is in `donor_terms`; donor laptops are in target scope). |
| 118 | 119 | MacBook Air M2 2022 DELOVI A2681 A1932 | оставить `0` | M2 2022 A2681 parts listing with mixed model tags and no screen mentioned (`other_model`). |

## 2. `de_jobs` (32 строки: 10 исправлено, 22 оставлено)

| row | id | компания и заголовок | решение | причина |
|---:|---:|---|---|---|
| 414 | 415 | anthropic: Staff+ Software Engineer, ML Sampling Path | оставить `1` | Anthropic ML Sampling Path SWE; positive under 2026-11-20 ML-engineer redefinition (`esci_text: S`). |
| 143 | 144 | chime: Senior Mobile Cross Platform Engineer | оставить `0` | Chime Senior Mobile Cross Platform Engineer; mobile (`frontend_mobile` exclude), models fooled by word `Platform`. |
| 188 | 189 | databricks: Senior Software Engineer (Backend) - AI/ML Environments | оставить `1` | Databricks AI/ML Environments backend SWE; positive under 2026-11-20 ML-engineer redefinition (`esci_text: S`). |
| 32 | 33 | RedMimicry: Platform and Integration Engineer Security Telemetry | оставить `1` | RedMimicry Security Telemetry Platform & Integration Engineer; pipeline/platform role (`esci_text: S`). |
| 206 | 207 | riotgames: Senior Manager, Data Engineering - Valorant | **`1→0`** (`C`) | People-manager role (`Senior Manager, Data Engineering`); all other Engineering Manager rows in `de_jobs` are `0`. |
| 393 | 394 | openai: Network Infrastructure Engineer, Global Network Infra (WAN) | оставить `0` | OpenAI Global Network Infra (WAN); physical/telecom WAN networking rather than DE/cloud/SRE software stack. |
| 29 | 30 | Toptal: ML Inference Engineer – Terminal-Bench Task Designer (vLLM / SGLang / TensorRT-LLM) | оставить `0` | Toptal Terminal-Bench Task Designer; freelance benchmark-writing gig, not an engineering role (`esci_text: C`). |
| 191 | 192 | perplexity: Member of Data Staff (Data Acceleration) | оставить `0` | Perplexity Member of Data Staff (Data Acceleration); data-ops/annotation track (`esci_text: C`). |
| 278 | 279 | elastic: Senior Java Software Engineer - Search Inference - Platform | **`0→1`** (`S`) | Elastic Search Inference Platform engineer; matches `ml_sre_infra` (`software engineer ... platform`) and `esci_text: S`. |
| 227 | 228 | riotgames: Data Engineering Intern - Summer 2027 | **`1→0`** (`I`) | Summer 2027 Intern; explicitly excluded by `targets/de_jobs.json` negative group `junior_intern`. |
| 314 | 315 | samsara: Director, GTM AI Engineering | **`1→0`** (`I`) | Executive Go-To-Market (sales/GTM) Director, not an IC engineering role; `EXP-020` full-text already graded `I`. |
| 343 | 344 | clickhouse: Senior Backend Engineer - ClickPipes Platform | оставить `1` | ClickHouse ClickPipes Platform backend SWE; ClickPipes is managed data-ingestion/ETL (`esci_text: E`). |
| 22 | 23 | Sodalis, Inc.: Software Engineer Infrastructure | **`0→1`** (`S`) | Matches `ml_sre_infra` (`Software Engineer Infrastructure`) under 2026-11-20 redefinition; `esci_text` already `S`. |
| 171 | 172 | databricks: Sr Platform Monitoring Engineer | оставить `1` | Databricks Sr Platform Monitoring Engineer; observability/SRE platform role (`esci_text: S`). |
| 201 | 202 | perplexity: Member of Technical Staff (AI Inference Engineer) | оставить `1` | Perplexity AI Inference Engineer (SF); positive under 2026-11-20 ML-engineer redefinition (`esci_text: S`). |
| 207 | 208 | perplexity: Member of Technical Staff (AI Inference Engineer) | оставить `1` | Perplexity AI Inference Engineer (London); positive under 2026-11-20 ML-engineer redefinition (`esci_text: S`). |
| 114 | 115 | databricks: Senior Software Engineer, AI Native Web Platform | оставить `0` | Databricks AI Native Web Platform; web/frontend platform (`frontend_mobile`), not data/infra (`esci_text: I`). |
| 20 | 21 | CivilGrid: Senior Staff Infrastructure & Security Engineer | **`0→1`** (`S`) | Senior Staff Infrastructure & Security Engineer matches 2026-11-20 infra redefinition; `esci_text` already `S`. |
| 235 | 236 | crypto: Software Engineer, Prediction Markets Platform | оставить `0` | Crypto.com Prediction Markets Platform; product-domain SWE, not data/infra platform (`esci_text: I`). |
| 332 | 333 | lightspeedhq: Manager, Site Reliability Engineering | **`1→0`** (`I`) | People-manager role (`Manager, Site Reliability Engineering`), not IC SRE; `EXP-020` full-text already graded `I`. |
| 270 | 271 | elastic: Senior Software Engineer - Platform Billing Core | оставить `0` | Elastic Platform Billing Core; billing product SWE, not data/infra platform (`esci_text: I`). |
| 213 | 214 | databricks: AI Automation Engineer | оставить `0` | Databricks AI Automation Engineer (Costa Rica); internal/QA automation (`esci_text: I`). |
| 284 | 285 | palantir: Software Engineer - Apollo Platform | **`0→1`** (`S`) | Palantir Apollo Platform (continuous deployment / Kubernetes infra platform); `esci_text` already `S`. |
| 173 | 174 | databricks: Staff Backline Engineer – ML/AI | оставить `0` | Databricks Staff Backline Engineer ML/AI; customer-support escalation role (`esci_text: I`). |
| 179 | 180 | databricks: Staff Backend Software Engineer- (AI Platform) | оставить `1` | Databricks Staff Backend Software Engineer (AI Platform); AI platform infra role (`esci_text: S`). |
| 283 | 284 | openai: Machine Learning Data Scientist - Consumer Forecasting | оставить `0` | OpenAI Machine Learning Data Scientist; Data Science is excluded from base `de_jobs` profile (`EXP-009`). |
| 185 | 186 | databricks: AI Forward Deployed Engineer | **`1→0`** (`C`) | Customer-facing Forward Deployed Engineer; consistent with Hopper FDE rows (`336`, `337` = `0`/`C`) and `esci_text: C`. |
| 378 | 379 | roblox: Distinguished Engineer, Machine Learning - Economy | оставить `1` | Roblox Distinguished Engineer, Machine Learning - Economy; kept positive per 2026-11-20 ML-engineer redefinition. |
| 336 | 337 | hopper: Forward Deployed Engineer, Applied ML and Data | оставить `0` | Hopper Forward Deployed Engineer (Canada); customer-facing implementation role (`esci_text: C`). |
| 337 | 338 | hopper: Forward Deployed Engineer, Applied ML and Data | оставить `0` | Hopper Forward Deployed Engineer (US); customer-facing implementation role (`esci_text: C`). |
| 202 | 203 | hightouch: Backend Engineer, Platform | **`0→1`** (`S`) | Platform Backend Engineer at Hightouch (reverse-ETL data platform); `esci_text` already `S`. |
| 381 | 382 | spotify: Product Manager - Data Platform | оставить `0` | Spotify Product Manager - Data Platform; Product Manager, not engineer (`esci_text: I`). |

## 3. Замечания по производным артефактам и прогону метрик

1. `eval/de_jobs/labeled.jsonl` — симлинк на `datasets/de_jobs/labeled.jsonl`, обновился автоматически.
2. Предвычисленные `datasets/de_jobs/dense_scores/*` зависят только от текстов и прототипов, не от поля `label`, поэтому остаются валидными.
3. Метрики CV для `de_jobs` в `EXP-025…EXP-033` считались до этих 10 правок (5 ложных позитивов и 5 ложных негативов, 2.2% датасета): перезапуск `exp033_stacking` (или `nested_cv`) на `de_jobs` имеет смысл, чтобы увидеть честный прирост F1/PR-AUC после очистки. Для `a2179_screen` перезапуск не нужен (0 правок).
4. Побочная находка вне списка 32 подозреваемых: в `datasets/de_jobs/labeled.jsonl` остались ещё 4 строки со словом `Intern`/`Internship` (`row 309, 318, 334, 427`) и 1 `Director of Engineering (Data Infrastructure)` (`row 197`) с `label=1`, которые модели не выделили в `label_suspects`. Их намеренно не трогали в рамках этой проверки списка, можно вычистить отдельным проходом.
