# EXP-044 — Чистый CV-агностичный зоопарк (8 готовых моделей без дообучения на разметке Леонида)

| поле | значение |
|---|---|
| статус | done |
| дата | 2026-12-22 |
| цель | Оценить 8 готовых off-the-shelf моделей (4 bi-encoder, 3 cross-encoder, 1 multilingual zero-shot NLI) с **нулевым** дообучением на разметке Леонида против `cv/master_cv.md` (1200 символов) на замороженном 500-строчном тесте `split_v4_unseen_test.jsonl` и сравнить с `setfit_multilingual` (F1 `0.9474`, 3 FN) и `cv_score` (F1 `0.8380`, 37 FN) из `EXP-043` |
| гипотезы | H-35 |
| код | `eval/exp044_clean_cv_agnostic_zoo.py`, `ci/run_experiments.py`, `ci/requests/runner_experiments.json` (`38d528c`, Air CI results `4c268fa`) |
| данные | `datasets/de_jobs/split_v4_unseen_test.jsonl` (500 строк, 156 позитивов / 344 негатива, 31.20%, заморожен), `cv/master_cv.md` (очищенный запрос 1200 символов) |
| артефакты | `results/2026-12-22_38d528c/reports/runner_exp/exp044-clean-cv-agnostic-zoo-2026-12-22/exp044/biencoders_results.json`, `results/2026-12-22_38d528c/reports/runner_exp/exp044-clean-cv-agnostic-zoo-2026-12-22/exp044/crossencoders_results.json`, `results/2026-12-22_38d528c/reports/runner_exp/exp044-clean-cv-agnostic-zoo-2026-12-22/exp044/zeroshot_nli_results.json` (Air run `51170225936`, commit `4c268fa`) |
| вердикты | H-35 подтверждённо `refuted` (ни одна из 8 готовых CV-агностичных моделей без дообучения не дотягивает даже до `cv_score` PR-AUC `0.8512` / ROC-AUC `0.9016`, не говоря о SetFit Леонида PR-AUC `0.9699` / ROC-AUC `0.9885`; лучший off-the-shelf `ce_bge_reranker_base` даёт PR-AUC `0.6852`, ROC-AUC `0.8468`, 114 FP при R>=0.90 и 161 FP при R>=0.95 против 14 FP и 3 FN у SetFit при R=`0.9808`) |

## 1. Статус Air CI `51170225936`

- Коммит кода: `38d528c`, коммит результатов: `4c268fa`, окно: `2026-12-22 21:08` .. `21:27 UTC`.
- Все 3 шага `EXP-044` завершились с `exit=0`: `exp044_biencoders` (156.3s), `exp044_crossencoders` (302.87s), `exp044_zeroshot_nli` (124.06s), результаты запушены в `4c268fa`.
- Итоговый статус workflow — `failure` по одной сторонней причине на шаге `tests` (1/411): `tests.test_jobmode.Rerank.test_off_and_unavailable_keep_old_ranking` подхватил сохранённый в `EXP-043` на Air `~/.a2179_monitor/models/setfit_de_jobs/current` (`setfit (current, thr=0.605)` вместо `rerank off`). Исправлено передачей `setfit="off"` в `Rerank._run_off()`.

## 2. Итоги на замороженных 500 строках (`split_v4_unseen_test.jsonl`, 156 плюсов / 344 минуса)

Сравнение 8 чистых off-the-shelf моделей (по `cv/master_cv.md`) с референсами `EXP-043` (`setfit_multilingual` и `cv_score`):

| модель | семейство | время | PR-AUC | ROC-AUC | R@100 (TP) | R@156 (TP) | R>=0.90 (FN / FP / P / F1) | R>=0.95 (FN / FP / P / F1) | oracle best-F1 |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `setfit_multilingual` (EXP-043, модель Леонида) | fine-tuned SetFit | — | **0.9699** | **0.9885** | — | — | **3 FN / 14 FP** (R=0.9808, P=0.9162) | **3 FN / 14 FP** (R=0.9808, P=0.9162) | **0.9474** (thr 0.605) |
| `cv_score` (EXP-043, правила+CV) | rules + CV | — | 0.8512 | 0.9016 | — | — | 37 FN / 9 FP (при thr 0.165, R=0.7628) | — | 0.8380 (thr 0.165) |
| `ce_bge_reranker_base` (`BAAI/bge-reranker-base`) | cross-encoder | 210.09s | **0.6852** | **0.8468** | 0.4295 (67) | 0.6282 (98) | 15 / 114 / 0.5529 / 0.6861 | 7 / 161 / 0.4806 / 0.6395 | 0.6915 |
| `bi_bge_small_en` (`BAAI/bge-small-en-v1.5`) | bi-encoder | 12.93s | 0.6611 | 0.8436 | **0.4359** (68) | **0.6474** (101) | 15 / 127 / 0.5261 / 0.6651 | 7 / 164 / 0.4760 / 0.6354 | **0.6981** |
| `bi_e5_base` (`intfloat/multilingual-e5-base`) | bi-encoder | 52.44s | 0.6154 | 0.8080 | 0.4038 (63) | 0.5897 (92) | 15 / 145 / 0.4930 / 0.6380 | 7 / 201 / 0.4257 / 0.5889 | 0.6522 |
| `bi_e5_small` (`intfloat/multilingual-e5-small`) | bi-encoder | 15.78s | 0.5962 | 0.7713 | 0.4167 (65) | 0.5962 (93) | 15 / 213 / 0.3983 / 0.5529 | 7 / 284 / 0.3441 / 0.5059 | 0.6110 |
| `ce_tinybert_l2` (`cross-encoder/ms-marco-TinyBERT-L2-v2`) | cross-encoder | 8.47s | 0.5466 | 0.7777 | 0.3654 (57) | 0.5641 (88) | 15 / 172 / 0.4505 / 0.6013 | 7 / 216 / 0.4082 / 0.5720 | 0.6237 |
| `bi_mpnet_multi` (`paraphrase-multilingual-mpnet-base-v2`) | bi-encoder | 65.81s | 0.5441 | 0.7555 | 0.3846 (60) | 0.5513 (86) | 15 / 197 / 0.4172 / 0.5709 | 7 / 215 / 0.4093 / 0.5731 | 0.5882 |
| `nli_mdeberta_v3` (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) | zero-shot NLI | 115.93s | 0.4696 | 0.7512 | 0.2949 (46) | 0.4936 (77) | 15 / 161 / 0.4669 / 0.6157 | 7 / 166 / 0.4730 / 0.6327 | 0.6372 |
| `ce_mmarco_minilm_l12` (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) | cross-encoder | 72.91s | 0.2915 | 0.4782 | 0.1603 (25) | 0.3013 (47) | 15 / 305 / 0.3161 / 0.4684 | 7 / 317 / 0.3197 / 0.4791 | 0.4817 |

## 3. Выводы

1. **Лучшие среди чистых off-the-shelf**: `ce_bge_reranker_base` (PR-AUC `0.6852`, ROC-AUC `0.8468`, минимум ложных при R>=0.90: 114 FP и при R>=0.95: 161 FP, но 210s на 500 строк) и `bi_bge_small_en` (PR-AUC `0.6611`, ROC-AUC `0.8436`, лучшие R@100 `0.4359` и R@156 `0.6474`, oracle F1 `0.6981`, в 16 раз быстрее — 12.93s).
2. **Провал `ce_mmarco_minilm_l12`**: ROC-AUC `0.4782` (хуже случайного), PR-AUC `0.2915`. Мультиязычный zero-shot NLI (`nli_mdeberta_v3`) слаб в ранжировании (PR-AUC `0.4696`, R@100 `0.2949`), хотя на высоком recall держится близко к BGE (166 FP при R>=0.95).
3. **Разрыв с моделью Леонида огромен**: даже лучший off-the-shelf (`ce_bge_reranker_base`) уступает `cv_score` на `-0.1660` PR-AUC и `-0.0548` ROC-AUC, а `setfit_multilingual` Леонида — на `-0.2847` PR-AUC и `-0.1417` ROC-AUC. Чтобы поймать >=95% нужных вакансий (FN=7), лучшему готовому реранкеру приходится пропускать **161** мусорную вакансию, тогда как SetFit Леонида при R=`0.9808` даёт всего **3 FN** и **14 FP** (в 11.5 раз меньше шума при более высокой полноте).
4. **Решение**: ни одну из 8 готовых CV-агностичных моделей в прод не берём — в живом `monitor.py` остаётся SetFit Леонида (`~/.a2179_monitor/models/setfit_de_jobs/current`) с фолбэком на `cv_score`.
