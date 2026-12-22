#!/usr/bin/env python3
"""EXP-044: Clean, off-the-shelf (zero fine-tuning on Leonid's labels) CV-agnostic model zoo
evaluated on the frozen 500-row split_v4_unseen_test.jsonl against cv/master_cv.md.

Families (run via --family biencoders | crossencoders | zeroshot_nli | all):
  1. biencoders:
     - intfloat/multilingual-e5-small
     - intfloat/multilingual-e5-base
     - sentence-transformers/paraphrase-multilingual-mpnet-base-v2
     - BAAI/bge-small-en-v1.5
  2. crossencoders:
     - cross-encoder/ms-marco-TinyBERT-L2-v2
     - cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
     - BAAI/bge-reranker-base
  3. zeroshot_nli:
     - MoritzLaurer/mDeBERTa-v3-base-mnli-xnli

Reports PR-AUC, ROC-AUC, Recall@100 / Precision@100, Recall@156, Recall@200,
oracle best-F1, operating points at R>=0.90 and R>=0.95 (focusing on FN/FP),
and saves full per-row scores for side-by-side comparison with EXP-043 SetFit & cv_score.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import exp035_full_blind_relabel as E35  # noqa: E402

TEST_PATH = ROOT / "datasets/de_jobs/split_v4_unseen_test.jsonl"
CV_PATH = ROOT / "cv/master_cv.md"
EXP043_RES = ROOT / "reports/exp043/results.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_cv_query(cv_path: Path = CV_PATH, max_chars: int = 1200) -> str:
    """Extract a clean, compact CV summary (role headline + summary + core stack) for off-the-shelf encoders."""
    if not cv_path.is_file():
        return (
            "Senior Data Engineer, MLOps and Platform Engineer, AI Infrastructure and SRE Engineer. "
            "Python, SQL, Spark, Kafka, Airflow, dbt, Kubernetes, AWS, Terraform, ML pipelines, LLMOps."
        )
    raw = cv_path.read_text(encoding="utf-8")
    # Strip markdown links & contact info (emails, phones, URLs) so encoders see pure professional profile
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    cleaned = re.sub(r"https?://\S+|\S+@\S+|\+\d[\d\s()\-]{6,}", " ", cleaned)
    lines = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s or s.startswith(">"):
            continue
        if s.startswith("#") and ("Leonid" in s or "Master CV" in s):
            continue
        lines.append(re.sub(r"^#+\s*", "", s))
        if sum(len(x) for x in lines) >= max_chars:
            break
    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return text[:max_chars]


def _recall_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> dict:
    order = np.argsort(-scores, kind="mergesort")
    top = y[order[:k]]
    n_pos = int(y.sum())
    tp = int(top.sum())
    return {
        "k": k,
        "tp": tp,
        "fp": int(len(top) - tp),
        "fn": int(n_pos - tp),
        "recall": round(tp / n_pos, 4) if n_pos else 0.0,
        "precision": round(tp / len(top), 4) if len(top) else 0.0,
    }


def _op_at_min_recall(y: np.ndarray, scores: np.ndarray, min_rec: float) -> dict:
    order = np.argsort(-scores, kind="mergesort")
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    tp = 0
    best = None
    for idx_pos, i in enumerate(order, start=1):
        if y[i] == 1:
            tp += 1
        rec = tp / n_pos if n_pos else 0.0
        if rec >= min_rec:
            fp = idx_pos - tp
            fn = n_pos - tp
            tn = n_neg - fp
            prec = tp / idx_pos if idx_pos else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            best = {
                "thr": round(float(scores[i]), 6),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
            break
    return best or {}


def _oracle_best_f1(y: np.ndarray, scores: np.ndarray) -> dict:
    order = np.argsort(-scores, kind="mergesort")
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    tp = 0
    best = {"f1": -1.0}
    for idx_pos, i in enumerate(order, start=1):
        if y[i] == 1:
            tp += 1
        fp = idx_pos - tp
        fn = n_pos - tp
        tn = n_neg - fp
        prec = tp / idx_pos
        rec = tp / n_pos if n_pos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best["f1"]:
            best = {
                "thr": round(float(scores[i]), 6),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
    return best


def evaluate_scores(y: np.ndarray, scores: np.ndarray, runtime_s: float) -> dict:
    return {
        "status": "ok",
        "runtime_s": round(runtime_s, 2),
        "pr_auc": round(float(E35._pr_auc(y, scores)), 4),
        "roc_auc": round(float(E35._roc_auc(y, scores)), 4),
        "at_k": {
            "top_100": _recall_at_k(y, scores, 100),
            "top_156": _recall_at_k(y, scores, int(y.sum())),
            "top_200": _recall_at_k(y, scores, 200),
        },
        "oracle_best_f1": _oracle_best_f1(y, scores),
        "at_recall_90": _op_at_min_recall(y, scores, 0.90),
        "at_recall_95": _op_at_min_recall(y, scores, 0.95),
        "per_row_scores": [round(float(v), 6) for v in scores],
    }


def run_biencoders(cv_query: str, titles: list[str], y: np.ndarray, device: str) -> dict:
    from sentence_transformers import SentenceTransformer

    specs = [
        ("bi_e5_small", "intfloat/multilingual-e5-small", "query: ", "passage: "),
        ("bi_e5_base", "intfloat/multilingual-e5-base", "query: ", "passage: "),
        ("bi_mpnet_multi", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", ""),
        ("bi_bge_small_en", "BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    ]
    out = {}
    for key, model_id, q_pref, p_pref in specs:
        t0 = time.time()
        print(f"[exp044] bi-encoder: {key} ({model_id})", flush=True)
        try:
            st = SentenceTransformer(model_id, device=device)
            qv = np.asarray(st.encode([q_pref + cv_query], normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)[0]
            pv = np.asarray(st.encode([p_pref + t for t in titles], batch_size=32, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
            scores = pv @ qv
            out[key] = {"model_id": model_id, "family": "biencoder", **evaluate_scores(y, scores, time.time() - t0)}
        except Exception as exc:
            out[key] = {"model_id": model_id, "family": "biencoder", "status": "skipped", "reason": str(exc)}
    return out


def run_crossencoders(cv_query: str, titles: list[str], y: np.ndarray, device: str) -> dict:
    from sentence_transformers import CrossEncoder

    short_cv = cv_query[:550]
    specs = [
        ("ce_tinybert_l2", "cross-encoder/ms-marco-TinyBERT-L2-v2", 256, 32),
        ("ce_mmarco_minilm_l12", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", 256, 16),
        ("ce_bge_reranker_base", "BAAI/bge-reranker-base", 256, 8),
    ]
    out = {}
    pairs = [(short_cv, t) for t in titles]
    for key, model_id, max_len, bs in specs:
        t0 = time.time()
        print(f"[exp044] cross-encoder: {key} ({model_id})", flush=True)
        try:
            ce = CrossEncoder(model_id, max_length=max_len, device=device)
            raw = np.asarray(ce.predict(pairs, batch_size=bs, show_progress_bar=False), dtype=np.float64)
            if raw.ndim > 1:
                raw = raw[:, -1]
            out[key] = {"model_id": model_id, "family": "crossencoder", **evaluate_scores(y, raw, time.time() - t0)}
        except Exception as exc:
            out[key] = {"model_id": model_id, "family": "crossencoder", "status": "skipped", "reason": str(exc)}
    return out


def run_zeroshot_nli(cv_query: str, titles: list[str], y: np.ndarray, device: str) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    hypothesis = (
        "This job vacancy is a hands-on engineering role matching a senior Data, "
        "ML/AI, MLOps, Platform, SRE, or Cloud Infrastructure Engineer CV."
    )
    t0 = time.time()
    print(f"[exp044] zero-shot NLI: {model_id}", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        mod = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)
        mod.eval()
        # Find entailment label index dynamically from config
        id2label = {int(k): str(v).lower() for k, v in mod.config.id2label.items()}
        ent_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 0)
        scores = []
        bs = 16
        with torch.no_grad():
            for i in range(0, len(titles), bs):
                batch_t = titles[i : i + bs]
                enc = tok(batch_t, [hypothesis] * len(batch_t), padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                logits = mod(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, ent_idx].cpu().numpy()
                scores.extend(probs.tolist())
        arr = np.asarray(scores, dtype=np.float64)
        return {
            "nli_mdeberta_v3": {
                "model_id": model_id,
                "family": "zeroshot_nli",
                "hypothesis": hypothesis,
                **evaluate_scores(y, arr, time.time() - t0),
            }
        }
    except Exception as exc:
        return {"nli_mdeberta_v3": {"model_id": model_id, "family": "zeroshot_nli", "status": "skipped", "reason": str(exc)}}


def main(argv=None) -> int:
    faulthandler.enable(file=sys.stderr, all_threads=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/exp044"))
    ap.add_argument("--out-file", default="exp044_results.json")
    ap.add_argument("--family", default="all", choices=["all", "biencoders", "crossencoders", "zeroshot_nli"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_jsonl(TEST_PATH)
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    titles = [str(r.get("title", "")).strip() for r in rows]
    cv_query = build_cv_query(CV_PATH)

    t0 = time.time()
    models = {}
    if args.family in ("all", "biencoders"):
        models.update(run_biencoders(cv_query, titles, y, args.device))
    if args.family in ("all", "crossencoders"):
        models.update(run_crossencoders(cv_query, titles, y, args.device))
    if args.family in ("all", "zeroshot_nli"):
        models.update(run_zeroshot_nli(cv_query, titles, y, args.device))

    refs = {}
    if EXP043_RES.is_file():
        e43 = json.loads(EXP043_RES.read_text(encoding="utf-8"))
        for rk in ("setfit_multilingual", "cv_score"):
            if rk in e43.get("models", {}):
                refs[f"exp043_{rk}"] = e43["models"][rk]

    report = {
        "experiment": "EXP-044-clean-cv-agnostic",
        "date": "2026-12-22",
        "family": args.family,
        "test_path": str(TEST_PATH.relative_to(ROOT)),
        "test_rows": len(rows),
        "test_positives": int(y.sum()),
        "cv_query_chars": len(cv_query),
        "runtime_s": round(time.time() - t0, 2),
        "models": models,
        "exp043_references": refs,
    }
    out_file = out_dir / args.out_file
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"EXP-044 ({args.family}) finished in {report['runtime_s']}s -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
