# EXP-033: разнообразие ошибок, статический OOF-стекинг (H-53), входно-зависимый MoE-гейтинг (H-54) и аудит шума разметки (H-55)

| поле | значение |
|---|---|
| статус | done (прогнан в `f9a2b06`, база `910ca76`) |
| дата | 2026-12-21 |
| автор | ci/air |
| код | `84bb4ca`, `eval/exp033_stacking_gating.py`, `tests/test_exp033_stacking.py`, `ci/requests/runner_experiments.json` |
| данные | A2179 430 строк (48 pos, 382 neg), `de_jobs` 462 строки (213 pos, 249 neg, `labeler: bot`; TinyBERT не кэширован для 462 строк, использован `cv_score` + `hetero_conv`) |
| окружение | Intel macOS Air runner, CPU, 80.5 с, заявка `exp033-stacking-2026-12-21-r2` |
| seed | 5-fold grouped CV × 3 repeats (`seed=42`), строгий OOF без утечки |
| артефакты | `results/2026-12-21_910ca76/reports/runner_exp/exp033-stacking-2026-12-21-r2/exp033_stacking/{exp033_stacking.json,exp033_stacking.md,label_suspects.json,label_suspects.md}` |
| вердикты | H-53 refuted, H-54 refuted, H-55 partial |

## 1. Главный вывод

1. **Разнообразие ошибок слишком мало для ощутимого прироста F1 от ансамбля**: средний Yule's Q равен **0.9729** на `a2179_screen` и **0.9086** на `de_jobs` (оба выше порога 0.85 из критерия `H-54`). Модели в основном ошибаются на одних и тех же строках, хотя oracle F1 теоретически выше (0.9795 и 0.9703).
2. **`H-53` (статический OOF-стекинг) — `refuted`**: ни `stack_convex`, ни `stack_logreg` не побили лучшую одиночную модель по best-F1 ни на одном кейсе:
   - `a2179_screen`: лучший одиночный `tfidf_feat` **0.9510**, `stack_convex` **0.9448** (−0.0062, зато минимальная дисперсия повторов ±0.0052 vs ±0.0179), `stack_logreg` **0.9273** (−0.0237).
   - `de_jobs`: лучший одиночный `supcon_mlp` **0.9005**, `stack_convex` **0.8981** (−0.0024), `stack_logreg` **0.8938** (−0.0067). При этом по ранжированию на `de_jobs` `stack_convex` дал лучшие **PR-AUC 0.9690** (+0.0048 к лучшему одиночному `tfidf_feat` 0.9642) и **ROC-AUC 0.9712** (+0.0032 к `tfidf_feat` 0.9680).
3. **`H-54` (входно-зависимый MoE-гейтинг) — `refuted`**: проиграл и лучшей одиночной модели, и статическому стекингу на обоих кейсах (`a2179_screen` F1 **0.9236**, −0.0274; `de_jobs` F1 **0.8880**, −0.0125). При ~344–370 train-строках на фолд 10-признаковый softmax-гейтер переобучается и размазывает веса между слабыми и сильными экспертами.
4. **`H-55` (аудит шума разметки, «утиный тест») — `accepted`**: без авто-переразметки найдено **4** подозреваемых на `a2179_screen` (2 Cleanlab, 4 majority, 3 strong consensus ≥4/5) и **32** на `de_jobs` (10 Cleanlab, 29 majority, 26 strong consensus ≥4/5). После ручной проверки всех 36 строк ([EXP-033_label_review.md](EXP-033_label_review.md)): на `a2179_screen` 0 правок из 4 (2019 = совместимый A1932 по `accept_a1932: true`, все 4 — честные трудные случаи), на `de_jobs` исправлено 10 из 32 (5 `1→0`, 5 `0→1`, например Intern Summer 2027, люди-менеджеры и 5 Infra/Platform SWE).

## 2. Кейс `a2179_screen` (430 строк)

### 2.1 Разнообразие ошибок (pooled OOF)
- Mean Yule's Q: **0.9729**, mean disagreement: **0.0225**, mean error corr: **0.4681**, double-fault: **0.0097**, oracle F1: **0.9795** (неразрешённых ошибок 6/1290).
- Наименьшая корреляция ошибок: `hetero_conv vs regex_rule` (corr 0.2137, disagreement 0.0333, Yule's Q 0.9005). Наибольшая: `supcon_mlp vs mlp_baseline` (corr 0.6281, Q 0.9893) и `tfidf_feat vs regex_rule` (corr 0.6083, Q 0.9943).

### 2.2 Модели, статический стекинг и MoE-гейтинг

| Модель | best-F1 | Δ vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |
|---|---:|---:|---:|---:|---:|
| `tfidf_feat` *(best single)* | **0.9510** | +0.0000 | **0.9861** | **0.9980** | 0.9510±0.0179 |
| `regex_rule` | 0.9333 | −0.0177 | 0.9735 | 0.9951 | 0.9332±0.0139 |
| `supcon_mlp` | 0.8963 | −0.0547 | 0.9474 | 0.9867 | 0.8963±0.0171 |
| `mlp_baseline` | 0.8805 | −0.0705 | 0.9466 | 0.9910 | 0.8803±0.0151 |
| `hetero_conv` | 0.8792 | −0.0718 | 0.9425 | 0.9897 | 0.8784±0.0261 |
| **`stack_convex`** | **0.9448** | **−0.0062** | 0.9819 | 0.9973 | 0.9448±0.0052 |
| **`stack_logreg`** | **0.9273** | **−0.0237** | 0.9641 | 0.9941 | 0.9273±0.0085 |
| **`moe_gating`** | **0.9236** | **−0.0274** | 0.9701 | 0.9962 | 0.9233±0.0146 |

- Веса `stack_convex`: `regex_rule` 0.3985, `tfidf_feat` 0.3672, `supcon_mlp` 0.1273, `hetero_conv` 0.1071, `mlp_baseline` 0.0.
- Средние веса `moe_gating`: `supcon_mlp` 0.2944, `hetero_conv` 0.2251, `regex_rule` 0.1890, `tfidf_feat` 0.1865, `mlp_baseline` 0.1050.
- Топ мета-признаков гейтера: `member_std` (−0.1814 на `supcon_mlp`, −0.1588 на `hetero_conv`), `has_company_or_source`, `has_digit_price`, `title_len`, `tok_count`.

### 2.3 Подозреваемые ошибки разметки (`a2179_screen`)
Всего флагов: **4** (`Cleanlab`: 2, `Majority ≥3/5 + gap≥0.60`: 4, `Strong ≥4/5`: 3).
1. Строка 106 (`label=1`, 5/5 → `0`, `ens_p=0.007`): «Macbook air 2019 komplet ekran» (2019 — это A1932, не A2179).
2. Строка 95 (`label=0`, 5/5 → `1`, `ens_p=0.984`): «MacBook Air A2179 ne pali, ekran razbijen».
3. Строка 117 (`label=1`, 4/5 → `0`, `ens_p=0.163`): «Delovi za Apple macbook air 13 2179 2020».
4. Строка 118 (`label=0`, 3/5 → `1`, `ens_p=0.759`): «MacBook Air M2 2022 DELOVI A2681 A1932».

## 3. Кейс `de_jobs` (462 строки)

### 3.1 Разнообразие ошибок (pooled OOF)
- Mean Yule's Q: **0.9086**, mean disagreement: **0.0900**, mean error corr: **0.5246**, double-fault: **0.0603**, oracle F1: **0.9703** (неразрешённых ошибок 38/1386).
- Наименьшая корреляция ошибок: `hetero_conv vs cv_score` (corr 0.2864, disagreement 0.1356, Yule's Q 0.7494) и `mlp_baseline vs cv_score` (corr 0.3440, Q 0.8050). Наибольшая: `supcon_mlp vs tfidf_feat` (corr 0.7000, Q 0.9787).

### 3.2 Модели, статический стекинг и MoE-гейтинг

| Модель | best-F1 | Δ vs best single | PR-AUC | ROC-AUC | repeat F1 (mean±sd) |
|---|---:|---:|---:|---:|---:|
| `supcon_mlp` *(best single)* | **0.9005** | +0.0000 | 0.9106 | 0.9494 | 0.9005±0.0068 |
| `tfidf_feat` | 0.8961 | −0.0044 | 0.9642 | 0.9680 | 0.8962±0.0102 |
| `cv_score` | 0.8954 | −0.0051 | 0.9363 | 0.9336 | 0.8954±0.0026 |
| `hetero_conv` | 0.8785 | −0.0220 | 0.9286 | 0.9485 | 0.8789±0.0172 |
| `mlp_baseline` | 0.8659 | −0.0346 | 0.9306 | 0.9485 | 0.8658±0.0049 |
| **`stack_convex`** | **0.8981** | **−0.0024** | **0.9690** | **0.9712** | 0.8980±0.0100 |
| **`stack_logreg`** | **0.8938** | **−0.0067** | 0.9631 | 0.9673 | 0.8938±0.0091 |
| **`moe_gating`** | **0.8880** | **−0.0125** | 0.9627 | 0.9685 | 0.8880±0.0109 |

- Веса `stack_convex`: `tfidf_feat` 0.4237, `hetero_conv` 0.2172, `cv_score` 0.1598, `supcon_mlp` 0.1443, `mlp_baseline` 0.0551.
- Средние веса `moe_gating`: `supcon_mlp` 0.3072, `tfidf_feat` 0.2186, `hetero_conv` 0.1787, `mlp_baseline` 0.1527, `cv_score` 0.1427.
- Топ мета-признаков гейтера: `rule_gate` (+0.3765 на `supcon_mlp`), `embed_tfidf_margin` (+0.3083), `title_len` (−0.2380), `rule_match` (+0.1779).

### 3.3 Подозреваемые ошибки разметки (`de_jobs`)
Всего флагов: **32** (`Cleanlab`: 10, `Majority ≥3/5 + gap≥0.60`: 29, `Strong ≥4/5`: 26; по majority y=0→1: 16, y=1→0: 13).
Примеры из топ-10 (полный список в `label_suspects.md` / `.json`):
1. Строка 414 (`label=1`, 5/5 → `0`, `ens_p=0.008`): «Staff+ Software Engineer, ML Sampling Path».
2. Строка 143 (`label=0`, 5/5 → `1`, `ens_p=0.970`): «Senior Mobile Cross Platform Engineer».
3. Строка 206 (`label=1`, 5/5 → `0`, `ens_p=0.073`): «Senior Manager, Data Engineering - Valorant».
4. Строка 227 (`label=1`, 5/5 → `0`, `ens_p=0.131`): «Data Engineering Intern - Summer 2027».
5. Строка 314 (`label=1`, 5/5 → `0`, `ens_p=0.156`): «Director, GTM AI Engineering».

## 5. Итоги ручной проверки разметки (2026-12-21)

Полный построчный разбор всех 36 подозреваемых вынесен в [EXP-033_label_review.md](EXP-033_label_review.md): на `a2179_screen` 0 правок из 4 (все 4 — трудные, но верные метки), на `de_jobs` исправлено 10 из 32 строк (5 `1→0`, 5 `0→1`, число позитивов осталось 213/462). `H-55` закрыта как **`accepted`**.

> **Обновление (`EXP-034`, 2026-12-21)**: 10 неслепых правок `def5d4b` откачены из `datasets/de_jobs/labeled.jsonl` (сохранены отдельно в `datasets/de_jobs/exp033_unblinded_review.jsonl` вне CV), проведён слепой контроль в [EXP-034_blind-label-audit.md](EXP-034_blind-label-audit.md), итоговый вердикт `H-55` — **`partial`**.
