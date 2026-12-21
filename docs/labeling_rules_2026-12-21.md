# Замороженные правила разметки (2026-12-21)

Этот документ фиксирует канонические критерии разметки для обоих кейсов (`a2179_screen` и `de_jobs`) на момент **2026-12-21**, включая расширение профиля `de_jobs` от **2026-11-20** (`EXP-009`). Любая слепая проверка или доразметка опирается только на этот документ и текст строки.

## 1. `a2179_screen` (`targets/a2179_screen.json`)

Задача: найти объявление о продаже **целого рабочего экрана / крышки в сборе или донора с целым экраном** для **MacBook Air 13" 2020 Intel (A2179)**.

### Позитив (`1`)
1. Экран, LCD-матрица, верхняя крышка в сборе (`komplet ekran`, `display assembly`, `gornji deo`, `lid`) для **MacBook Air A2179 (2020 Intel)**.
2. Экран или крышка в сборе для **MacBook Air A1932 (2018–2019)** — профиль явно задаёт `accept_a1932: true`, так как крышка A1932 совместима с A2179.
3. Нерабочий ноутбук-донор или разбор на запчасти (`delovi`, `za delove`, `ne pali`, `pokvaren`, `icloud`, `matična ne radi`) именно модели **A2179** (или совместимой **A1932**), если экран **не** указан как разбитый или неисправный.

### Негатив (`0`)
1. Другие модели MacBook Air или Pro: Apple Silicon (`M1`/`A2337`, `M2`/`A2681`, `M3`), старые 2012–2017 (`A1466`, `A1369`), любые MacBook Pro. Смешанные объявления, где основной товар — другая модель, а совместимая модель дописана тегом без упоминания экрана, тоже `0`.
2. Объявление про ноутбук с **разбитым или сломанным экраном** (`ekran razbijen`, `pukao ekran`, `slomljen ekran`, `ne radi ekran`, `linije na ekranu`) — такой донор не даёт целый экран.
3. Аксессуары, мелкие детали без матрицы, чехлы, плёнки, шлейфы (`flet`, `kabl`), петли (`šarke`), платы, клавиатуры, батареи, зарядки, услуги ремонта (`zamena ekrana`, `servis`).
4. Целый рабочий ноутбук целиком по рыночной цене (не экран и не донор).

## 2. `de_jobs` (`targets/de_jobs.json` + расширение от 2026-11-20, `EXP-009`)

Задача: найти **инженерные IC-вакансии** (Mid-Senior / Senior / Staff / Principal / Lead) профиля Data / Data Platform / Analytics / AI-ML / Infrastructure / SRE / DevOps Engineer.

### Позитив (`1`, ESCI `E` или `S`)
1. **Ядро DE / Analytics / Data Platform**: Data Engineer, Analytics Engineer, Data Platform Engineer, Big Data / ETL / Streaming / Data Warehouse / Lakehouse Engineer, Data Infrastructure Engineer, Pipeline / Ingestion Platform Engineer (включая Backend Engineer на data-ingestion или reverse-ETL платформе).
2. **Расширение профиля от 2026-11-20 (`EXP-009`)**:
   - **ML / AI / MLOps / LLMOps Engineer**: Machine Learning Engineer, AI Engineer, AI/ML Inference Engineer, AI Platform / ML Infrastructure / ML Systems / MLOps / LLMOps Engineer, Software Engineer в командах ML / AI Platform / AI Environments / Search Inference Platform.
   - **SRE / DevOps / Cloud / Platform / Infrastructure Engineer**: Site Reliability Engineer (SRE), DevOps Engineer, Cloud / Platform / Infrastructure Software Engineer (включая Kubernetes, CI/CD, observability/monitoring platform, security telemetry platform, continuous deployment / infra platform).

### Негатив (`0`, ESCI `C` или `I`)
1. **Стажёры и джуны (`junior_intern`)**: любые стажёрские и начальные роли (`Intern`, `Internship`, `Co-op`, `Praktikum`, `Graduate`, `Entry-level`, `Junior`), независимо от домена.
2. **People-менеджмент и executive-уровень**: менеджеры инженерных команд (`Engineering Manager`, `Manager`, `Senior Manager`), `Director`, `VP`, `Head of`. Исключение — только явные IC-инженерные грейды (`Tech Lead`, `Staff`, `Principal`, `Distinguished Engineer`).
3. **Product / Project / Program / Operations менеджмент**: `Product Manager`, `Technical Program Manager`, `Project Manager`, `Account Manager`, `Business Development`.
4. **Не-инженерные и клиентские/внедренческие роли**: клиентское внедрение (`Forward Deployed Engineer`), `Solutions Architect`, `Pre-sales`, `Sales Engineer`, техническая поддержка и эскалация (`Support` / `Backline Engineer`), `GTM` (Go-To-Market), фриланс-гиги по составлению задач или бенчмарков, разметка/аннотация/операции данных (`Data Entry`, data-ops/annotation).
5. **Data Science / BI / Analyst-only (базовый профиль)**: `Data Scientist`, `Research Scientist`, `Applied Scientist`, `Business Analyst`, `Data Analyst`, `BI Analyst` (Data Science рассматривался отдельным вариантом в `EXP-009` и в базовый профиль `de_jobs` не входит).
6. **Нецелевая разработка и физические сети**: `Frontend`, `Web` / UI, `Mobile` / `iOS` / `Android` / мобильный `Cross Platform`, прикладной продуктовый backend вне data/infra/ML-платформ (биллинг, финтех/продуктовые рынки и т.п.), внутренняя QA/бизнес-автоматизация без infra/ML, чисто физические/телеком WAN-сети.
