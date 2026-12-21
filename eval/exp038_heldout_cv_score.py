#!/usr/bin/env python3
"""EXP-038: Held-out unseen evaluation of EXP-036 cv_score rules and zero-shot lexical baseline.

Evaluates the EXP-036 aligned de_jobs profile rules (targets/de_jobs.json + eval/cv_distance.py)
and pre-EXP-036 rules (loaded cleanly from git commit ca20e02) on the completely unseen
datasets/de_jobs/holdout.jsonl (150 vacancies, 0 overlap with datasets/de_jobs/labeled.jsonl),
plus a leak-free zero-shot tfidf_feat L2 logistic regression trained on labeled.jsonl (EXP-035).

Also records the exact a2179_screen T-023 holdout inventory (85 rows, 6 positives vs >= 15 needed).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import cv_distance as CVD  # noqa: E402
import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import sweep as S  # noqa: E402
from a2179.normalize import normalize  # noqa: E402
from a2179.rules import classify  # noqa: E402
from a2179.similarity import TfidfSim, char_ngrams  # noqa: E402
from a2179.target import load_target  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def _rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=np.float64)
        i = 0
        xs = x[order]
        while i < len(xs):
            j = i + 1
            while j < len(xs) and xs[j] == xs[i]:
                j += 1
            r[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return r

    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return round(float((ra * rb).sum() / denom), 4) if denom > 0 else 0.0


def _metrics_at_thr(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {
        "thr": round(float(thr), 3),
        "f1": round(f1, 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _eval_full(y: np.ndarray, ord_y: np.ndarray, s: np.ndarray, frozen_thr: float) -> dict:
    best = E35.eval_metrics(y, s)
    return {
        "at_frozen_train_thr": _metrics_at_thr(y, s, frozen_thr),
        "at_holdout_best_thr": best,
        "pr_auc": best["pr_auc"],
        "roc_auc": best["roc_auc"],
        "spearman_esci": _spearman(s, ord_y),
    }


def _build_train_test_tfidf_feat(
    train_rows: list[dict], test_rows: list[dict], tg, max_vocab: int = 4000, n_comp: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Fit char-ngram TF-IDF + SVD strictly on train_rows and transform both train and test."""
    def _text(r: dict) -> str:
        return f"{r.get('title', '')} {r.get('snippet', '')}".strip()

    tr_docs = [Counter(char_ngrams(_text(r))) for r in train_rows]
    te_docs = [Counter(char_ngrams(_text(r))) for r in test_rows]
    df = Counter()
    for d in tr_docs:
        df.update(d.keys())
    n_tr = len(tr_docs)
    vocab = [g for g, c in df.most_common() if c >= 2][:max_vocab]
    if not vocab:
        vocab = [g for g, _ in df.most_common(max_vocab)]
    idx = {g: i for i, g in enumerate(vocab)}
    idf = np.array([np.log((n_tr + 1.0) / (df[g] + 1.0)) + 1.0 for g in vocab], dtype=np.float32)

    def _to_mat(docs: list[Counter]) -> np.ndarray:
        mat = np.zeros((len(docs), len(vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            for g, c in d.items():
                j = idx.get(g)
                if j is not None:
                    mat[i, j] = (1.0 + np.log(c)) * idf[j]
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat

    m_tr = _to_mat(tr_docs)
    m_te = _to_mat(te_docs)
    u, s, vt = np.linalg.svd(m_tr, full_matrices=False)
    k = min(n_comp, len(s))
    tr_svd = (u[:, :k] * s[:k]).astype(np.float32)
    te_svd = (m_te @ vt[:k].T).astype(np.float32)

    sim = TfidfSim(tg.positive, tg.negative)
    rx_disp, rx_other = S.feature_rx(tg)
    strong_tier = tg.rules.models[0].name if tg.rules.models else "strong"
    other_keys = sorted(rx_other.keys())

    def _extra(rows: list[dict]) -> np.ndarray:
        out = []
        for r in rows:
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            text = f"{title} {snippet}".strip()
            nt = normalize(text)
            ntitle = normalize(title)
            rr = classify(title, snippet, target=tg)
            tpos, tneg = sim.score(text)
            feats = [
                float(tpos),
                float(tneg),
                float(tpos - tneg),
                1.0 if rx_disp.search(nt) else 0.0,
                1.0 if rx_disp.search(ntitle) else 0.0,
                1.0 if rr.gate else 0.0,
                1.0 if rr.model == strong_tier else 0.0,
                1.0 if rr.model != "none" else 0.0,
                1.0 if rr.match else 0.0,
                min(len(title) / 100.0, 2.0),
                1.0 if snippet.strip() else 0.0,
            ]
            for ko in other_keys:
                feats.append(1.0 if rx_other[ko].search(nt) else 0.0)
            out.append(feats)
        return np.array(out, dtype=np.float32)

    return np.concatenate([tr_svd, _extra(train_rows)], axis=1), np.concatenate([te_svd, _extra(test_rows)], axis=1)


def _score_old_rules(rows: list[dict], commit: str = "ca20e02") -> np.ndarray | None:
    """Load pre-EXP-036 targets/de_jobs.json and eval/cv_distance.py from git commit."""
    try:
        old_target_txt = subprocess.check_output(
            ["git", "show", f"{commit}:targets/de_jobs.json"], cwd=ROOT, text=True
        )
        old_cvd_txt = subprocess.check_output(
            ["git", "show", f"{commit}:eval/cv_distance.py"], cwd=ROOT, text=True
        )
    except Exception:
        return None

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tg_p = td_p / "de_jobs_old.json"
        cvd_p = td_p / "cv_distance_old.py"
        tg_p.write_text(old_target_txt, encoding="utf-8")
        cvd_p.write_text(old_cvd_txt, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("cv_distance_old", cvd_p)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        old_tg = load_target(tg_p)
        old_stack = mod.stack_terms(json.loads(old_target_txt).get("skills", {}))
        return np.array(
            [mod.parts(r.get("title", ""), r.get("snippet", ""), old_tg, old_stack)["cv_score"] for r in rows],
            dtype=np.float64,
        )


def run() -> dict:
    lab_rows = _load_jsonl(ROOT / "datasets/de_jobs/labeled.jsonl")
    hold_rows = _load_jsonl(ROOT / "datasets/de_jobs/holdout.jsonl")

    # Overlap checks
    lab_ids = {r.get("id") for r in lab_rows}
    lab_urls = {r.get("url") for r in lab_rows if r.get("url")}
    lab_ct = {f"{r.get('company', '')}|{r.get('title', '')}".lower() for r in lab_rows}
    overlap = {
        "by_id": sum(1 for r in hold_rows if r.get("id") in lab_ids),
        "by_url": sum(1 for r in hold_rows if r.get("url") and r.get("url") in lab_urls),
        "by_company_title": sum(
            1 for r in hold_rows if f"{r.get('company', '')}|{r.get('title', '')}".lower() in lab_ct
        ),
    }

    # Check dense_scores availability on holdout
    ds_ids = {r.get("id") for r in _load_jsonl(ROOT / "datasets/de_jobs/dense_scores/dense_scores.jsonl")}
    hold_dense_overlap = sum(1 for r in hold_rows if r.get("id") in ds_ids)

    # Labels on holdout
    y_train = np.array([int(r["label"]) for r in lab_rows], dtype=int)
    y_esci = np.array([1 if r["esci"] in ("E", "S") else 0 for r in hold_rows], dtype=int)
    y_text = np.array([1 if r["esci_text"] in ("E", "S") else 0 for r in hold_rows], dtype=int)
    ord_esci = np.array([{"I": 0, "C": 1, "S": 2, "E": 3}[r["esci"]] for r in hold_rows], dtype=np.float64)
    ord_text = np.array([{"I": 0, "C": 1, "S": 2, "E": 3}[r["esci_text"]] for r in hold_rows], dtype=np.float64)

    # 1. Current EXP-036 cv_score
    tg = load_target(ROOT / "targets/de_jobs.json")
    prof = json.loads((ROOT / "targets/de_jobs.json").read_text(encoding="utf-8"))
    stack = CVD.stack_terms(prof.get("skills", {}))
    cv_tr = np.array([CVD.parts(r.get("title", ""), r.get("snippet", ""), tg, stack)["cv_score"] for r in lab_rows], dtype=np.float64)
    cv_te = np.array([CVD.parts(r.get("title", ""), r.get("snippet", ""), tg, stack)["cv_score"] for r in hold_rows], dtype=np.float64)
    cv_tr_best = E35.eval_metrics(y_train, cv_tr)
    frozen_cv_thr = cv_tr_best["thr"]

    # Calibrated cv_score (L2 logreg on train, same as EXP-035/036)
    mu_r, sd_r = float(cv_tr.mean()), float(cv_tr.std()) or 1.0
    w_r, b_r = E33.fit_l2_logreg(((cv_tr - mu_r) / sd_r)[:, None], y_train, l2=2.0)
    p_cv_tr = E33.predict_l2_logreg(((cv_tr - mu_r) / sd_r)[:, None], w_r, b_r)
    p_cv_te = E33.predict_l2_logreg(((cv_te - mu_r) / sd_r)[:, None], w_r, b_r)
    frozen_pcv_thr = E35.eval_metrics(y_train, p_cv_tr)["thr"]

    # 2. Old pre-EXP-036 cv_score (from commit ca20e02)
    old_cv_tr = _score_old_rules(lab_rows, "ca20e02")
    old_cv_te = _score_old_rules(hold_rows, "ca20e02")
    old_cv_res = None
    if old_cv_tr is not None and old_cv_te is not None:
        old_thr = E35.eval_metrics(y_train, old_cv_tr)["thr"]
        old_cv_res = {
            "train_exp035_best_thr": old_thr,
            "vs_esci_title": _eval_full(y_esci, ord_esci, old_cv_te, old_thr),
            "vs_esci_text": _eval_full(y_text, ord_text, old_cv_te, old_thr),
        }

    # 3. Zero-shot tfidf_feat trained on labeled.jsonl (EXP-035)
    x_tr, x_te = _build_train_test_tfidf_feat(lab_rows, hold_rows, tg)
    mu_x = x_tr.mean(axis=0, keepdims=True)
    sd_x = x_tr.std(axis=0, keepdims=True)
    sd_x = np.where(sd_x < 1e-6, 1.0, sd_x)
    x_tr_s = (x_tr - mu_x) / sd_x
    x_te_s = (x_te - mu_x) / sd_x
    w_l, b_l = E33.fit_l2_logreg(x_tr_s, y_train, l2=5.0)
    p_lex_tr = E33.predict_l2_logreg(x_tr_s, w_l, b_l)
    p_lex_te = E33.predict_l2_logreg(x_te_s, w_l, b_l)
    frozen_lex_thr = E35.eval_metrics(y_train, p_lex_tr)["thr"]

    # Disagreement audit on holdout vs esci (title+company) at frozen EXP-036 threshold
    disagreements_esci = []
    for r, sc, yt in zip(hold_rows, cv_te, y_esci):
        pred = 1 if sc >= frozen_cv_thr else 0
        if pred != yt:
            disagreements_esci.append({
                "id": r["id"],
                "kind": "FP" if pred == 1 else "FN",
                "cv_score": round(float(sc), 4),
                "esci": r["esci"],
                "esci_text": r["esci_text"],
                "stratum": r.get("stratum", ""),
                "title": r.get("title", ""),
                "company": r.get("company", ""),
                "note": r.get("note", ""),
                "note_text": r.get("note_text", ""),
            })

    # Disagreements vs esci_text at frozen EXP-036 threshold
    disagreements_text = []
    for r, sc, yt in zip(hold_rows, cv_te, y_text):
        pred = 1 if sc >= frozen_cv_thr else 0
        if pred != yt:
            disagreements_text.append({
                "id": r["id"],
                "kind": "FP" if pred == 1 else "FN",
                "cv_score": round(float(sc), 4),
                "esci": r["esci"],
                "esci_text": r["esci_text"],
                "stratum": r.get("stratum", ""),
                "title": r.get("title", ""),
                "company": r.get("company", ""),
                "note_text": r.get("note_text", ""),
            })

    # a2179_screen T-023 inventory
    a_lab = _load_jsonl(ROOT / "datasets/a2179_screen/labeled.jsonl")
    a_hold = _load_jsonl(ROOT / "datasets/a2179_screen/holdout.jsonl")
    a_pool = _load_jsonl(ROOT / "datasets/a2179_screen/unlabeled_pool.jsonl")
    a2179_inventory = {
        "labeled_rows": len(a_lab),
        "labeled_positives": sum(1 for r in a_lab if int(r.get("label", 0)) == 1),
        "holdout_rows": len(a_hold),
        "holdout_positives": sum(1 for r in a_hold if int(r.get("label", 0)) == 1),
        "t023_required_rows": 100,
        "t023_required_positives": 15,
        "t023_missing_rows": max(0, 100 - len(a_hold)),
        "t023_missing_positives": max(0, 15 - sum(1 for r in a_hold if int(r.get("label", 0)) == 1)),
        "unlabeled_pool_rows": len(a_pool),
        "unlabeled_pool_auto_positives": sum(1 for r in a_pool if int(r.get("label", 0)) == 1),
    }

    return {
        "experiment": "EXP-038",
        "de_jobs_holdout": {
            "path": "datasets/de_jobs/holdout.jsonl",
            "rows": len(hold_rows),
            "rows_with_snippet": sum(1 for r in hold_rows if r.get("snippet")),
            "overlap_with_labeled": overlap,
            "dense_scores_overlap": hold_dense_overlap,
            "esci_counts": dict(Counter(r["esci"] for r in hold_rows)),
            "esci_text_counts": dict(Counter(r["esci_text"] for r in hold_rows)),
            "positives_esci": int(y_esci.sum()),
            "positives_esci_text": int(y_text.sum()),
            "label_schema_note": (
                "Labeled on 2026-11-20 (EXP-011) before frozen docs/labeling_rules_2026-12-21.md; "
                "contains title+company only (no full-text descriptions in JSONL). "
                "esci_text downgraded 29/46 ML Engineers to C based on modeling-heavy descriptions / clearances "
                "and marked 2 Managers + 1 FDE as S."
            ),
        },
        "exp036_cv_reference": {
            "cv_f1": 0.9765,
            "raw_train_best_thr": frozen_cv_thr,
            "raw_train_f1": cv_tr_best["best_f1"],
        },
        "models_on_de_jobs_holdout": {
            "cv_score_exp036_raw": {
                "frozen_train_thr": frozen_cv_thr,
                "vs_esci_title": _eval_full(y_esci, ord_esci, cv_te, frozen_cv_thr),
                "vs_esci_text": _eval_full(y_text, ord_text, cv_te, frozen_cv_thr),
            },
            "cv_score_exp036_calibrated": {
                "frozen_train_thr": frozen_pcv_thr,
                "vs_esci_title": _eval_full(y_esci, ord_esci, p_cv_te, frozen_pcv_thr),
                "vs_esci_text": _eval_full(y_text, ord_text, p_cv_te, frozen_pcv_thr),
            },
            "cv_score_pre_exp036_ca20e02": old_cv_res,
            "tfidf_feat_zeroshot_exp035": {
                "frozen_train_thr": frozen_lex_thr,
                "vs_esci_title": _eval_full(y_esci, ord_esci, p_lex_te, frozen_lex_thr),
                "vs_esci_text": _eval_full(y_text, ord_text, p_lex_te, frozen_lex_thr),
            },
            "all_feat_logreg_dense": {
                "status": "not_run",
                "reason": "0/150 holdout rows have precomputed dense_scores in datasets/de_jobs/dense_scores/ (requires Air runner)",
            },
        },
        "disagreements_cv_score_exp036_vs_esci_title": {
            "count": len(disagreements_esci),
            "fp_count": sum(1 for d in disagreements_esci if d["kind"] == "FP"),
            "fn_count": sum(1 for d in disagreements_esci if d["kind"] == "FN"),
            "rows": disagreements_esci,
        },
        "disagreements_cv_score_exp036_vs_esci_text": {
            "count": len(disagreements_text),
            "fp_count": sum(1 for d in disagreements_text if d["kind"] == "FP"),
            "fn_count": sum(1 for d in disagreements_text if d["kind"] == "FN"),
        },
        "a2179_screen_t023_inventory": a2179_inventory,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/exp038/results.json"))
    args = ap.parse_args()
    res = run()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "cv_score_exp036_vs_esci": res["models_on_de_jobs_holdout"]["cv_score_exp036_raw"]["vs_esci_title"],
        "cv_score_exp036_vs_esci_text": res["models_on_de_jobs_holdout"]["cv_score_exp036_raw"]["vs_esci_text"],
        "cv_score_old_vs_esci": (res["models_on_de_jobs_holdout"]["cv_score_pre_exp036_ca20e02"] or {}).get("vs_esci_title"),
        "cv_score_old_vs_esci_text": (res["models_on_de_jobs_holdout"]["cv_score_pre_exp036_ca20e02"] or {}).get("vs_esci_text"),
        "tfidf_feat_vs_esci": res["models_on_de_jobs_holdout"]["tfidf_feat_zeroshot_exp035"]["vs_esci_title"],
        "tfidf_feat_vs_esci_text": res["models_on_de_jobs_holdout"]["tfidf_feat_zeroshot_exp035"]["vs_esci_text"],
        "disagreements_vs_esci": res["disagreements_cv_score_exp036_vs_esci_title"]["count"],
        "a2179_t023": res["a2179_screen_t023_inventory"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
