# Реестр экспериментов

Проект шире, чем один экран для старого MacBook: это площадка для исследований **сопоставления и поиска** (matching / retrieval). Как понять, что объявление, документ или карточка товара это именно то, что ищут, а не просто «про то же самое». Мониторинг A2179 здесь первый полигон с живыми данными и честной разметкой. Второй кейс: английские вакансии Data Engineer (`targets/de_jobs.json`). По [ADR-0017](../docs/adr/0017-two-case-eval.md) гипотезы в `reports/` проверяются на обоих параллельно, унификация в плане выше прогонов.

## Метод

Каждый эксперимент идёт по научному методу:
1. **Вопрос и гипотеза**, записанные *до* прогона. Что ожидаем увидеть и что будет считаться опровержением.
2. **Условия**: данные, код, параметры, окружение.
3. **Процедура**: точная команда, которую можно повторить.
4. **Результаты**: только числа из реального прогона или ссылки на артефакты. Чего не считали, так и пишем: «не прогонялось».
5. **Выводы**: что подтвердилось, что нет.
6. **Угрозы валидности**: размер выборки, синтетика, переобучение порогов, одна модель, утечки.
7. **Следующие шаги**.

Правила:
- **Один эксперимент = один файл** `experiments/EXP-NNN_<slug>.md` по шаблону [`TEMPLATE.md`](TEMPLATE.md) и свои артефакты в `reports/` (сырые логи в `reports/raw/`). Номера не переиспользуются, файл не удаляется, даже если гипотеза провалилась. Отрицательный результат тоже результат.
- **Воспроизводимость**: в записи всегда есть commit hash кода, версия данных (git blob и sha256 файла с данными), параметры, команда, seed (или «детерминировано», если случайности нет), окружение (ОС, Python, версии ключевых библиотек, CPU/GPU).
- **Данные меняются только новой версией**: дописали строки в набор, значит у набора новый hash, и старые числа относятся к старому hash.
- Решения, которые выросли из эксперимента, записываются как ADR в [`docs/adr/`](../docs/adr/README.md), задачи и планы в [`work/`](../work/README.md).
- **Никаких выдуманных чисел**: если цифра взята из чужого прогона (например, с другой машины), пишем откуда.

Снять отпечаток для записи:
```bash
git rev-parse HEAD                    # commit кода
git rev-parse HEAD:eval/labeled.jsonl # версия данных (git blob)
sha256sum eval/labeled.jsonl          # то же, sha256 (Windows: certutil -hashfile eval\labeled.jsonl SHA256)
python --version && pip freeze | grep -iE "torch|sentence|transformers|numpy"
```

Статусы: `planned` (записан, не прогонялся), `running`, `done`, `awaiting data` (код готов, ждём прогона или данных), `superseded by EXP-NNN`.

## Гипотезы
Бэклог гипотез с критериями опровержения, метриками и нужными данными: [`HYPOTHESES.md`](HYPOTHESES.md). Карта факторов гибридного поиска, взаимодействия и проверенные ссылки: [`RESEARCH_MAP.md`](RESEARCH_MAP.md). План: унификация [`work/M-001`](../work/M-001_configurable-targets.md) и [`work/M-003`](../work/M-003_de-job-search.md) выше прогонов [`work/M-002_research-plan.md`](../work/M-002_research-plan.md) (ADR-0017).

## Индекс

| id | тема | вопрос | статус | код | данные | главный результат |
|---|---|---|---|---|---|---|
| [EXP-000](EXP-000_embedder-native-crash.md) | инженерия | почему эмбеддер роняет процесс на WSL2 + CUDA и как не дать ему уронить монитор | fix shipped, ждём подтверждения на машине, где падало | a9fb3cd, d8cc345 | n/a | крэш в transformers `is_cuda_stream_capturing` даже на cpu, изоляция в дочернем процессе + cpu guard |
| [EXP-001](EXP-001_matcher-sweep.md) | сопоставление | что лучше отличает нужный товар от «того же по теме»: regex, TF-IDF, BM25, MiniLM, их смеси, явные признаки | done (dense часть частично) | 7bd8ef1 | labeled.jsonl blob 7dcab24ea726, 99 строк | hybrid regex+TF-IDF P 0.977 R 1.000, чистый MiniLM P 0.600 (28 FP из 57 негативов): косинус меряет тему, а не товар |
| [EXP-002](EXP-002_dataset-enrichment.md) | данные | меняются ли выводы EXP-001 на большом реальном наборе с трудными негативами | done (первый круг) | ac0e7ce, 3b678fa, ca9820f | labeled.jsonl blob 89e2f32dfd8b, 430 строк | на реальных трудных негативах MiniLM pure P 0.239, tfidf hybrid 0.667, tfidf+feat hybrid 0.857 (8 FP) |
| [EXP-003](EXP-003_embedder-comparison.md) | модели | тянут ли мультиязычные эмбеддеры сербский лучше MiniLM (H-30), что дают префиксы E5 (H-17) | done, пороги под подозрением (ADR-0020) | 247d60c | labeled.jsonl blob 89e2f32dfd8b, 430 строк | H-30 inconclusive: e5-base pure P@R1 0.298 против MiniLM 0.155, интервалы касаются. Ни один эмбеддер не лучше tfidf (0.304) |
| [EXP-004](EXP-004_nested-cv.md) | оценка | что остаётся от EXP-003, если t, λ и min-max выбирать только на train (вложенная CV, группы дублей, 5×12) | done | `eval/nested_cv.py` | то же | regex один F1 0.948, tfidf+feat 0.908 ± 0.007 = mpnet+feat 0.908 ± 0.014 (парно ничья), MiniLM+feat 0.873, хуже tfidf+feat в 12 из 12 |
| [EXP-005](EXP-005_de-jobs-ats-batch.md) | оценка | сколько матчер de_jobs отдаёт верно и сколько пропускает на настоящем сборе с ATS (3298 вакансий) | done | `eval/strata_eval.py` | `eval/de_jobs/labeled.jsonl` blob 6f94cfb65132, пачка 2, 350 строк, labeler bot | P 0.714, R по E+S 0.122 (H-33 разведочно, не предрегистрирована), по E 0.40, промах: SWE + data platform, SRE, ML, platform |
| [EXP-006](EXP-006_de-jobs-nested-cv.md) | оценка | нужен ли ML на вакансиях: regex профиля против tfidf и эмбеддеров во вложенной CV | done | `eval/nested_cv.py --target de_jobs --min-recall` | `eval/de_jobs/labeled.jsonl` 462 строки, labeler bot | recall 1.0 недостижим: gate профиля закрывает 67 из 207 позитивов. По max F1: признаки профиля без ML 0.743, MiniLM+feat 0.734, regex 0.602. H-15 на вакансиях опровергнута |
| [EXP-007](EXP-007_prototype-count.md) | лексика | сколько прототипов нужно tfidf и bm25 (H-06, половина) | done | `eval/nested_cv.py --proto-frac` | A2179 430, вакансии 462 | A2179 tfidf+feat −0.029 F1 (inconclusive), bm25 очень чувствителен к выбору прототипов (0.456…0.911), вакансии без эффекта |
| [EXP-008](EXP-008_small-train-weights.md) | калибровка | держатся ли λ и порог, выбранные на 100 строках (H-14, вторая часть) | done | `eval/nested_cv.py --train-cap` | A2179 430 | держатся и даже лучше (tfidf+feat 0.916 против 0.908), потому что правило recall 1.0 сидит на одном двух трудных позитивах |
| [EXP-009](EXP-009_de-jobs-positives-v2.md) | оценка | как меняются числа вакансий при новом определении позитива (SRE, DevOps, ML engineer да), вариант Data Science | done | `eval/nested_cv.py --target de_jobs` | `eval/de_jobs/labeled.jsonl` 462 строки, 213 позитивов | признаки профиля без ML F1 0.879, MiniLM+feat 0.874, regex v2 один 0.727. Вариант DS F1 0.903 |
| [EXP-010](EXP-010_cv-distance.md) | оценка | насколько вакансия далеко от опыта кандидата (H-35) | done | `eval/cv_distance.py` | 462 вакансии, метки по заголовку | AUC cv_score 0.902 (профиль) и 0.904 (полное CV), Spearman 0.776. H-35 тогда accepted, позже refuted на свежих (EXP-011, EXP-020) |
| [EXP-011](EXP-011_de-jobs-batch3-fulltext.md) | оценка | держатся ли правила вакансий и близость к CV на 150 невиденных вакансиях, прочитанных целиком | done | `eval/batch3.py` | пачка 3, 150 строк, метки по заголовку и по тексту | H-33, H-34, H-35 refuted, H-37 mixed: R по E+S 0.236 (заголовок) и 0.132 (текст), AUC cv_score 0.656 и 0.647, 28% меток меняются |
| [EXP-012](EXP-012_fusion-fields-operating-point.md) | слияние | CC против RRF (H-14), вес заголовка (H-16), рабочая точка из профиля | done | `eval/nested_cv.py --rrf` | A2179 430, вакансии 462 | H-14 refuted (RRF не хуже, A2179 tfidf+feat 0.915 против 0.907, вакансии в пределах 0.002), H-16 partial (−1.6% FP) |
| [EXP-013](EXP-013_bm25-prototype-selection.md) | лексика | отбор прототипов для BM25 внутри train (H-39) | done | `eval/proto_select.py` | A2179 430, вакансии 462 | H-39 accepted: A2179 bm25 F1 0.728 → 0.903, FP 34.2 → 8.2 (в наборе 59 синтетических строк, на свежих не проверено) |
| [EXP-014](EXP-014_jobs-more-embedders.md) | модели | эмбеддеры кроме MiniLM на вакансиях | done | `eval/nested_cv.py` | 462 вакансии, скоры раннера | лучший bge-base-en+feat 0.881 против признаков 0.879, порог опровержения 0.889, ML не добавляет |
| [EXP-015](EXP-015_a2179-fresh-wide.md) | оценка | замороженный regex A2179 на свежих лотах после заморозки (T-023) | done, данных мало | `eval/freeze.py score` | 77 свежих лотов, 6 позитивов | regex R 1.0, P 0.857, tfidf+feat P 0.75. Цель ≥ 100 лотов и ≥ 15 позитивов не достигнута, вывод не делаем. Пачка 2026-11-21: 8 лотов, все отрицательные |
| [EXP-016](EXP-016_a2179-full-cards.md) | данные | полная карточка объявления KP вместо заголовка (H-38) | blocked, сбор остановлен | `a2179/parsers.py` | снимки карточек KP | прогон не делался: 12 из нужных 15 позитивов с карточкой, H-38 waiting |
| [EXP-017](EXP-017_limundo-kupindo.md) | данные | Limundo и KupindO как второй источник б/у (H-40) | blocked, сбор остановлен | `a2179/parsers.py` | разделы ноутбуков обоих сайтов, robots разрешил | поиск закрыт robots.txt, сбор по разделам: 0 совпадений из 192 лотов в день 1, 2 недели не набраны, H-40 waiting |
| [EXP-018](EXP-018_de-jobs-sources-relabel-trial.md) | данные | три новых источника вакансий, переразметка по тексту, живой пробный прогон | done (замер), P@10 ждёт оценки | `a2179/jobs.py` | живые API 2026-11-20, 462 вакансии | подключены Arbeitnow, We Work Remotely RSS и HN, 120 вакансий переразмечены по тексту, P@10 по оценкам Лёни не снят |
| [EXP-019](EXP-019_t016-and-t008-t015-review.md) | обзор | сводка T-016 и сверка T-008…T-015 с уже сделанными EXP | done (обзор), новых прогонов нет | – | числа из EXP-003, 004, 007, 012, 013, 014, 015 | итог по двум кейсам и список того, что закрыто и что нет |
| [EXP-020](EXP-020_de-jobs-full-relabel-462.md) | данные | все 462 вакансии по полному тексту, H-35 и H-37 на полном наборе | done | `eval/relabel462.py` | 462 вакансии, `esci_text` | H-35 refuted, H-37 mixed (по полному тексту AUC падает на 0.10) |
| [EXP-021](EXP-021_a2179-esci-granularity-intent-price.md) | постановка | классы ESCI (H-27), гранулярность (H-24), намерение (H-05), цена (H-09), расширение прототипов (H-20) | done | `eval/esci_framing.py`, `eval/granularity.py` | A2179 430 (371 реальная) | H-27 refuted (FP 66.0 → 179.9, +173%), H-24 refuted (P@R1 0.066 против 0.067), H-05 и H-09 waiting, H-20 blocked |
| [EXP-022](EXP-022_jobs-tinybert-rerank.md) | реранк | cross-encoder TinyBERT-L2 по заголовку на вакансиях (H-43) | done | `eval/rerank_jobs.py` | 462 вакансии и 150 свежих | H-43 accepted: на свежих AUC 0.787 против 0.608 у cv_score, среднее рангов 0.748 |
| [EXP-023](EXP-023_h35-nested-cv-462.md) | оценка | вложенная CV для cv_score на 462 вакансиях (H-44) | done (проверка страт refuted) | `eval/nested_cv_jobs.py` | 462 вакансии и 150 свежих | H-44 accepted: вложенная CV AUC 0.916, подобранный профиль на свежих 0.690 |
| [EXP-024](EXP-024_candidate-recall-budget.md) | ретрив | похожесть как первая стадия при бюджете кандидатов (H-12) | done | `eval/candidate_budget.py` | 371 реальная строка A2179 | H-12 refuted: при бюджете 3×npos находит 6 из 17 позитивов, R 0.353 |
| [EXP-025](EXP-025_threshold-transfer.md) | калибровка | перенос порога TF-IDF с A2179 на вакансии (H-03) | done | `eval/threshold_transfer.py` | 371 строка A2179 и 462 вакансии | H-03 accepted: порог теряет 22.3 п.п. recall |
| [EXP-026](EXP-026_bm25-k1-b-grid.md) | лексика | сетка k1 и b у BM25 внутри train (H-45) | done | `eval/bm25_grid.py` | A2179 реальные 371 и вакансии 462 | H-45 refuted: A2179 0.686 → 0.686, вакансии 0.770 → 0.769 |
| [EXP-027](EXP-027_model-size-gpu-probe.md) | модели | какие из заблокированных прогонов (cross-encoder, ColBERT, SPLADE, крупные dense, H-11) влезают в потолок 50 MiB и есть ли CUDA | done | `eval/model_size_probe.py` (`af5c528`) | метаданные Hub, 55 id, проба GPU | нет CUDA. Полного набора для H-04/H-13/H-19/H-23 в 50 MiB нет. Влезают TinyBERT-L2 17.6 (уже EXP-022), query SPLADE 17.5 (doc 256.2) и три английских крошечных dense |
| [EXP-028](EXP-028_runner-cpu-blocked-models.md) | модели | H-04, H-13, H-19, H-23 на раннере, только CPU, по одной модели | done | `eval/exp028_blocked_models.py` (`ac25fc3`) | 371 реальная строка labeled.jsonl | H-04 и H-13 refuted, H-19 accepted, H-23 refuted |
| [EXP-029](EXP-029_h11-cuda-vs-cpu.md) | инженерия | CUDA и CPU дают те же косинусы эмбеддера (H-11) | done | `eval/exp029_h11.py` (`fb17a84`) | 371 реальная строка labeled.jsonl | suggested accepted (max ∣Δcos∣ 6.56e-7), ждём вердикт Лёни |
| [EXP-030](EXP-030_cv-ensemble.md) | ранжирование | ансамбль cv_score, TinyBERT и 12 эмбеддеров против одиночных каналов на вакансиях | done, критерий не выполнен | `eval/exp030_cv_ensemble.py` | 462 вакансии и 150 свежих | AUC ансамбля 0.913 на 462 (cv_score 0.885, TinyBERT 0.862), на свежих 150 0.774 против TinyBERT 0.787. Вердикта H-36 нет |
| [EXP-031](EXP-031_gnn-two-case.md) | графы | PyG GNN (GCN, SAGE, GAT) на kNN-графе против MLP и эмбеддеров на двух кейсах (H-46) | done (H-46 refuted) | `eval/gnn_experiment.py` | A2179 430 и `de_jobs` 462 (`labeler: bot`) | A2179: `pyg_sage` 0.8571 vs `mlp_baseline` 0.8366 (+0.0205, в пределах 1 SD); `de_jobs`: `mlp_baseline` 0.8808 > `pyg_sage` 0.8668 (−0.0140), `gcn` 0.8209, `gat` 0.8082. Граф не даёт стабильного прироста |
| [EXP-032](EXP-032_hypothesis-queue-r2.md) | графы и контрастив | очередь гипотез r2 на Air: H-47…H-52 и бэклог H-10, H-21, H-26, H-28, H-29, H-36 на двух кейсах | done (H-28 accepted, H-47 и H-26 partial, H-52 и H-29 mixed, H-10 inconclusive, остальные refuted) | `eval/hypothesis_queue.py` | A2179 430 и `de_jobs` 462 | SupCon+MLP (H-47) лучше MLP на обоих: A2179 0.8669 (+0.0303), de_jobs 0.8894 (+0.0086). HeteroConv (H-50) лучший на A2179 0.8704, но на de_jobs 0.8734 < MLP. Active learning (H-29) до R 0.95 за 26.74% разметки на A2179 |
| [EXP-033](EXP-033_stacking-gating-label-audit.md) | ансамбли и разметка | разнообразие ошибок, статический OOF-стекинг (H-53), MoE-гейтинг (H-54) и аудит шума разметки (H-55) | done (H-53 refuted, H-54 refuted, H-55 accepted) | `eval/exp033_stacking_gating.py` (`910ca76`) | A2179 430 и `de_jobs` 462 | mean Yule Q 0.9729 / 0.9086 (мало разнообразия); `stack_convex` F1 0.9448 (−0.0062) и 0.8981 (−0.0024, но лучшие PR-AUC 0.9690 / ROC-AUC 0.9712 на de_jobs); `moe_gating` 0.9236 и 0.8880; ручной разбор ([label_review](EXP-033_label_review.md)): A2179 0/4 правок, `de_jobs` 10/32 правок |
