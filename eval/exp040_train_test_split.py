#!/usr/bin/env python3
"""EXP-040: Fixed deduplicated stratified 80/20 train/test split (seed=42) on de_jobs
and single frozen test evaluation with train-only CV 5x3 (seed=42) model selection.

Leakage honesty:
- Hand-written cv_score rules (targets/de_jobs.json + eval/cv_distance.py) were already
  tuned after inspecting both EXP-035 (labeled.jsonl) and EXP-039 (holdout.jsonl).
  Therefore cv_score, all_feat_logreg (which includes cv_score components), and all
  stacking/MoE models that include cv_score are OPTIMISTIC on split_v1_test.jsonl.
- By contrast, pure_tfidf_svd (char 3..5-gram TF-IDF + SVD + length/snippet, fitted
  strictly on split_v1_train.jsonl, zero hand-written rules) has a 100% CLEAN split.
- tfidf_feat (train-fitted TF-IDF SVD + targets/de_jobs.json prototype/regex flags,
  NO cv_score) has mild indirect exposure to targets/de_jobs.json rules, no cv_score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import cv_distance as CVD  # noqa: E402
import exp033_stacking_gating as E33  # noqa: E402
import exp035_full_blind_relabel as E35  # noqa: E402
import exp038_heldout_cv_score as E38  # noqa: E402
import gnn_experiment as GNN  # noqa: E402
import nested_cv as NCV  # noqa: E402
import sweep as S  # noqa: E402
from a2179.normalize import normalize  # noqa: E402
from a2179.rules import classify  # noqa: E402
from a2179.similarity import TfidfSim  # noqa: E402
from a2179.target import load_target  # noqa: E402

SEED = 42
TEST_FRACTION = 0.20
SAME_COMPANY_JACCARD = 0.75
ANY_COMPANY_JACCARD = 0.85

TRAIN_OUT = ROOT / "datasets/de_jobs/split_v1_train.jsonl"
TEST_OUT = ROOT / "datasets/de_jobs/split_v1_test.jsonl"
REPORT_OUT = ROOT / "reports/exp040/results.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9äöüß]+", " ", (s or "").lower())).strip()


def _norm_url(u: str) -> str:
    return (u or "").strip().rstrip("/")


def _title_tokens(s: str) -> set[str]:
    return set(_norm_text(s).split())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_split(seed: int = SEED) -> tuple[list[dict], list[dict], dict]:
    """Combine labeled.jsonl + holdout.jsonl, deduplicate exact duplicates,
    group near-duplicates, and produce a fixed stratified 80/20 group split."""
    lab_rows = _load_jsonl(ROOT / "datasets/de_jobs/labeled.jsonl")
    hold_rows = _load_jsonl(ROOT / "datasets/de_jobs/holdout.jsonl")

    raw_pool: list[tuple[str, dict]] = [("labeled", r) for r in lab_rows] + [("holdout", r) for r in hold_rows]
    raw_total = len(raw_pool)
    raw_pos = sum(int(r["label"]) for _, r in raw_pool)

    # 1. Exact deduplication by URL and normalized (title, company)
    seen_urls: dict[str, int] = {}
    seen_tc: dict[tuple[str, str], int] = {}
    dedup_rows: list[dict] = []
    removed_dups: list[dict] = []
    label_conflicts = 0

    for src, r in raw_pool:
        u = _norm_url(str(r.get("url", "")))
        nt = _norm_text(str(r.get("title", "")))
        nc = _norm_text(str(r.get("company", "")))
        tc = (nt, nc)
        lbl = int(r["label"])

        dup_reason = None
        kept_idx = None
        if u and u in seen_urls:
            dup_reason = "exact_url"
            kept_idx = seen_urls[u]
        elif tc in seen_tc:
            dup_reason = "exact_norm_title_company"
            kept_idx = seen_tc[tc]

        if dup_reason is not None and kept_idx is not None:
            if int(dedup_rows[kept_idx]["label"]) != lbl:
                label_conflicts += 1
            removed_dups.append({
                "pool_source": src,
                "id": r.get("id"),
                "title": r.get("title", ""),
                "company": r.get("company", ""),
                "label": lbl,
                "reason": dup_reason,
                "kept_split_id": dedup_rows[kept_idx]["split_id"],
            })
            continue

        rec = dict(r)
        rec["pool_source"] = src
        rec["split_id"] = f"{src}:{r.get('id')}"
        rec["label"] = lbl
        rec["source_label_version"] = r.get("label_version", "")
        rec["label_version"] = "2026-12-21"
        idx = len(dedup_rows)
        dedup_rows.append(rec)
        if u:
            seen_urls[u] = idx
        seen_tc[tc] = idx

    n = len(dedup_rows)
    assert label_conflicts == 0, f"Found {label_conflicts} label conflicts among exact duplicates!"

    # 2. Group near-duplicates via Union-Find so no exact/near-dup straddles train/test
    uf = _UnionFind(n)
    ntitles = [_norm_text(str(r.get("title", ""))) for r in dedup_rows]
    ncomps = [_norm_text(str(r.get("company", ""))) for r in dedup_rows]
    toks = [_title_tokens(str(r.get("title", ""))) for r in dedup_rows]

    edges_same_title = 0
    edges_same_comp_near = 0
    edges_any_comp_near = 0

    for i in range(n):
        for j in range(i + 1, n):
            if ntitles[i] == ntitles[j]:
                uf.union(i, j)
                edges_same_title += 1
                continue
            jacc = _jaccard(toks[i], toks[j])
            if ncomps[i] and ncomps[i] == ncomps[j] and jacc >= SAME_COMPANY_JACCARD:
                uf.union(i, j)
                edges_same_comp_near += 1
            elif jacc >= ANY_COMPANY_JACCARD:
                uf.union(i, j)
                edges_any_comp_near += 1

    comp_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)

    # Assign canonical group ids
    components: list[list[int]] = sorted(comp_map.values(), key=lambda g: dedup_rows[g[0]]["split_id"])
    for gid, idxs in enumerate(components):
        for idx in idxs:
            dedup_rows[idx]["split_group_id"] = f"grp-{gid:04d}"

    # 3. Deterministic stratified group 80/20 split (seed=42)
    total_pos = sum(r["label"] for r in dedup_rows)
    target_test_n = round(TEST_FRACTION * n)
    target_test_pos = round(TEST_FRACTION * total_pos)
    target_pos_rate = total_pos / n

    rng = random.Random(seed)
    # Shuffle components deterministically, then sort by size desc so big groups are placed first
    comp_items = []
    for gid, idxs in enumerate(components):
        c_n = len(idxs)
        c_pos = sum(dedup_rows[i]["label"] for i in idxs)
        comp_items.append((gid, idxs, c_n, c_pos, rng.random()))
    comp_items.sort(key=lambda x: (-x[2], x[4]))

    # Clean, exact deterministic stratified group split:
    # Partition components into pos-majority (c_pos >= c_n / 2) and neg-majority (c_pos < c_n / 2),
    # shuffle each with seed=42, and draw into test until hitting target_test_pos and target_test_neg.
    pos_comps = [c for c in comp_items if c[3] * 2 >= c[2]]
    neg_comps = [c for c in comp_items if c[3] * 2 < c[2]]
    rng2 = random.Random(seed)
    rng2.shuffle(pos_comps)
    rng2.shuffle(neg_comps)

    test_idxs = []
    train_idxs = []
    t_pos, t_neg = 0, 0
    target_test_neg = target_test_n - target_test_pos

    for gid, idxs, c_n, c_pos, _ in pos_comps:
        c_neg = c_n - c_pos
        if t_pos + c_pos <= target_test_pos and (t_pos + t_neg + c_n) <= target_test_n:
            test_idxs.extend(idxs)
            t_pos += c_pos
            t_neg += c_neg
        else:
            train_idxs.extend(idxs)

    for gid, idxs, c_n, c_pos, _ in neg_comps:
        c_neg = c_n - c_pos
        if t_neg + c_neg <= target_test_neg and (t_pos + t_neg + c_n) <= target_test_n:
            test_idxs.extend(idxs)
            t_pos += c_pos
            t_neg += c_neg
        else:
            train_idxs.extend(idxs)

    train_rows = []
    for i in sorted(train_idxs, key=lambda idx: dedup_rows[idx]["split_id"]):
        rec = dict(dedup_rows[i])
        rec["split"] = "train"
        train_rows.append(rec)

    test_rows = []
    for i in sorted(test_idxs, key=lambda idx: dedup_rows[idx]["split_id"]):
        rec = dict(dedup_rows[i])
        rec["split"] = "test"
        test_rows.append(rec)

    # 4. Strict zero-leakage assertions
    verify_zero_leakage(train_rows, test_rows)

    train_pos = sum(r["label"] for r in train_rows)
    test_pos = sum(r["label"] for r in test_rows)
    multi_groups = sum(1 for g in components if len(g) > 1)
    max_group_size = max(len(g) for g in components)

    split_meta = {
        "seed": seed,
        "target_test_fraction": TEST_FRACTION,
        "raw_pool": {
            "labeled_rows": len(lab_rows),
            "labeled_positives": sum(int(r["label"]) for r in lab_rows),
            "holdout_rows": len(hold_rows),
            "holdout_positives": sum(int(r["label"]) for r in hold_rows),
            "total_rows": raw_total,
            "total_positives": raw_pos,
            "pos_rate": round(raw_pos / raw_total, 4),
        },
        "deduplication": {
            "exact_duplicates_removed": len(removed_dups),
            "exact_duplicate_label_conflicts": label_conflicts,
            "dedup_pool_rows": n,
            "dedup_pool_positives": total_pos,
            "dedup_pool_pos_rate": round(target_pos_rate, 4),
            "near_dup_groups_total": len(components),
            "near_dup_multi_row_groups": multi_groups,
            "near_dup_max_group_size": max_group_size,
            "near_dup_edges": {
                "same_norm_title": edges_same_title,
                "same_company_jacc_ge_075": edges_same_comp_near,
                "any_company_jacc_ge_085": edges_any_comp_near,
            },
        },
        "train": {
            "path": str(TRAIN_OUT.relative_to(ROOT)),
            "rows": len(train_rows),
            "positives": train_pos,
            "negatives": len(train_rows) - train_pos,
            "pos_rate": round(train_pos / len(train_rows), 4),
            "fraction": round(len(train_rows) / n, 4),
            "from_labeled": sum(1 for r in train_rows if r["pool_source"] == "labeled"),
            "from_holdout": sum(1 for r in train_rows if r["pool_source"] == "holdout"),
        },
        "test": {
            "path": str(TEST_OUT.relative_to(ROOT)),
            "rows": len(test_rows),
            "positives": test_pos,
            "negatives": len(test_rows) - test_pos,
            "pos_rate": round(test_pos / len(test_rows), 4),
            "fraction": round(len(test_rows) / n, 4),
            "from_labeled": sum(1 for r in test_rows if r["pool_source"] == "labeled"),
            "from_holdout": sum(1 for r in test_rows if r["pool_source"] == "holdout"),
            "frozen": True,
        },
        "zero_overlap_verified": True,
    }
    return train_rows, test_rows, split_meta


def verify_zero_leakage(train_rows: list[dict], test_rows: list[dict]) -> None:
    """Assert zero exact or near-duplicate overlap between train and test."""
    tr_ids = {r["split_id"] for r in train_rows}
    te_ids = {r["split_id"] for r in test_rows}
    assert not (tr_ids & te_ids), f"ID overlap: {tr_ids & te_ids}"

    tr_urls = {_norm_url(str(r.get("url", ""))) for r in train_rows if _norm_url(str(r.get("url", "")))}
    te_urls = {_norm_url(str(r.get("url", ""))) for r in test_rows if _norm_url(str(r.get("url", "")))}
    assert not (tr_urls & te_urls), f"URL overlap: {tr_urls & te_urls}"

    tr_tc = {(_norm_text(str(r.get("title", ""))), _norm_text(str(r.get("company", "")))) for r in train_rows}
    te_tc = {(_norm_text(str(r.get("title", ""))), _norm_text(str(r.get("company", "")))) for r in test_rows}
    assert not (tr_tc & te_tc), f"(title, company) overlap: {tr_tc & te_tc}"

    tr_t = {_norm_text(str(r.get("title", ""))) for r in train_rows}
    te_t = {_norm_text(str(r.get("title", ""))) for r in test_rows}
    assert not (tr_t & te_t), f"norm(title) overlap: {tr_t & te_t}"

    tr_toks = [(_norm_text(str(r.get("company", ""))), _title_tokens(str(r.get("title", "")))) for r in train_rows]
    te_toks = [(_norm_text(str(r.get("company", ""))), _title_tokens(str(r.get("title", "")))) for r in test_rows]
    for c_te, t_te in te_toks:
        for c_tr, t_tr in tr_toks:
            j = _jaccard(t_te, t_tr)
            if c_te and c_te == c_tr and j >= SAME_COMPANY_JACCARD:
                raise AssertionError(f"Same-company near-dup leakage: {c_te}, jacc={j:.2f}")
            if j >= ANY_COMPANY_JACCARD:
                raise AssertionError(f"Cross-company near-dup leakage: jacc={j:.2f}")


# ---------------------------------------------------------------------------
# Leak-free TF-IDF + SVD fitted strictly on train texts
# ---------------------------------------------------------------------------
def fit_tfidf_svd(train_texts: list[str], max_vocab: int = 4000, dim: int = 64) -> dict:
    docs = [Counter(GNN.char_ngrams(t)) for t in train_texts]
    df = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    vocab = [g for g, c in df.most_common() if c >= 2][:max_vocab]
    if not vocab:
        vocab = [g for g, _ in df.most_common(max_vocab)]
    vocab_idx = {g: i for i, g in enumerate(vocab)}
    idf = np.array([math.log((1.0 + n) / (1.0 + df[g])) + 1.0 for g in vocab], dtype=np.float64)

    mat = _transform_tfidf(train_texts, vocab_idx, idf)
    k = min(dim, mat.shape[0], mat.shape[1])
    _, _, vt = np.linalg.svd(mat, full_matrices=False)
    vt_k = vt[:k].astype(np.float64)
    return {"vocab_idx": vocab_idx, "idf": idf, "vt_k": vt_k, "k": k}


def _transform_tfidf(texts: list[str], vocab_idx: dict[str, int], idf: np.ndarray) -> np.ndarray:
    mat = np.zeros((len(texts), len(vocab_idx)), dtype=np.float64)
    for row_i, t in enumerate(texts):
        d = Counter(GNN.char_ngrams(t))
        for g, c in d.items():
            j = vocab_idx.get(g)
            if j is not None:
                mat[row_i, j] = (1.0 + math.log(c)) * idf[j]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return mat / norms


def transform_tfidf_svd(texts: list[str], model: dict) -> np.ndarray:
    mat = _transform_tfidf(texts, model["vocab_idx"], model["idf"])
    proj = mat @ model["vt_k"].T
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return proj / norms


def _row_texts(rows: list[dict]) -> list[str]:
    return [f"{r.get('title', '')} {r.get('snippet', '')}".strip() for r in rows]


def _pure_extra_features(rows: list[dict]) -> np.ndarray:
    """Purely text-surface features with ZERO hand-written target rules."""
    out = []
    for r in rows:
        title = str(r.get("title", ""))
        snippet = str(r.get("snippet", ""))
        out.append([min(len(title) / 100.0, 2.0), 1.0 if snippet.strip() else 0.0])
    return np.array(out, dtype=np.float64)


def _target_extra_features(rows: list[dict], tg) -> tuple[np.ndarray, list[str]]:
    """Same non-dense target lexical/prototype/rule features as GNN.build_node_features."""
    sim = TfidfSim(tg.positive, tg.negative)
    rx_disp, rx_other = S.feature_rx(tg)
    strong_tier = tg.rules.models[0].name if tg.rules.models else "strong"
    other_keys = sorted(rx_other.keys())
    feats_all = []
    for r in rows:
        title = str(r.get("title", ""))
        snippet = str(r.get("snippet", ""))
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
        for k_other in other_keys:
            feats.append(1.0 if rx_other[k_other].search(nt) else 0.0)
        feats_all.append(feats)
    names = (
        ["tfidf_pos", "tfidf_neg", "tfidf_margin", "has_disp_text", "has_disp_title",
         "rule_gate", "rule_strong", "rule_any_model", "rule_match", "title_len", "has_snippet"]
        + [f"other_{k}" for k in other_keys]
    )
    return np.array(feats_all, dtype=np.float64), names


def _cv_components(rows: list[dict], tg, stack) -> np.ndarray:
    """Return [cv_score, skills, stack, domain, seniority] per row."""
    out = []
    for r in rows:
        p = CVD.parts(str(r.get("title", "")), str(r.get("snippet", "")), tg, stack)
        out.append([
            float(p["cv_score"]),
            float(p["skills"]),
            float(p["stack"]),
            float(p["domain"]),
            float(p["seniority"]),
        ])
    return np.array(out, dtype=np.float64)


def _standardize_fit_transform(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def _bootstrap_ci(
    y: np.ndarray,
    s: np.ndarray,
    thr: float,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict:
    """95% percentile bootstrap CI for F1 (at frozen thr), PR-AUC, ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y)
    f1s, prs, rocs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        sb = s[idx]
        pb = (sb >= thr).astype(np.int64)
        tp = int(((pb == 1) & (yb == 1)).sum())
        fp = int(((pb == 1) & (yb == 0)).sum())
        fn = int(((pb == 0) & (yb == 1)).sum())
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        f1s.append(f1)
        prs.append(float(GNN.pr_auc_score(yb, sb)))
        rocs.append(float(GNN.roc_auc_score(yb, sb)))

    def _ci(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_boot": len(f1s),
        "f1_ci95": _ci(f1s),
        "pr_auc_ci95": _ci(prs),
        "roc_auc_ci95": _ci(rocs),
    }


def _eval_frozen_test(y: np.ndarray, s: np.ndarray, frozen_thr: float, n_boot: int = 2000) -> dict:
    m = E38._metrics_at_thr(y, s, frozen_thr)
    pr = round(float(GNN.pr_auc_score(y, s)), 4)
    roc = round(float(GNN.roc_auc_score(y, s)), 4)
    sp = E38._spearman(s, y.astype(np.float64))
    ci = _bootstrap_ci(y, s, frozen_thr, n_boot=n_boot, seed=SEED)
    return {
        "frozen_thr": round(float(frozen_thr), 4),
        "f1": m["f1"],
        "precision": m["precision"],
        "recall": m["recall"],
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "tn": m["tn"],
        "pr_auc": pr,
        "roc_auc": roc,
        "spearman": sp,
        "bootstrap_95ci": ci,
    }


def audit_fresh_unseen_sources() -> dict:
    """Audit existing unlabeled ATS cache & live collector capabilities in the repo."""
    lab_rows = _load_jsonl(ROOT / "datasets/de_jobs/labeled.jsonl")
    hold_rows = _load_jsonl(ROOT / "datasets/de_jobs/holdout.jsonl")
    known_urls = {_norm_url(str(r.get("url", ""))) for r in lab_rows + hold_rows if _norm_url(str(r.get("url", "")))}
    known_tc = {(_norm_text(str(r.get("title", ""))), _norm_text(str(r.get("company", "")))) for r in lab_rows + hold_rows}

    ats_dir = ROOT / "data/cache/jobs/ats"
    ats_files = sorted(ats_dir.glob("*.json")) if ats_dir.is_dir() else []
    total_unique = 0
    unseen_url = 0
    unseen_both = 0
    seen_cache_urls: set[str] = set()

    for f in ats_files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = d if isinstance(d, list) else (d.get("jobs") or d.get("postings") or d.get("items") or [])
        comp = f.stem.split("_", 1)[1] if "_" in f.stem else f.stem
        for it in items:
            if not isinstance(it, dict):
                continue
            u = _norm_url(str(it.get("url") or it.get("absolute_url") or it.get("hostedUrl") or ""))
            t = str(it.get("title") or it.get("text") or "")
            if not t:
                continue
            if u and u in seen_cache_urls:
                continue
            if u:
                seen_cache_urls.add(u)
            total_unique += 1
            if u not in known_urls:
                unseen_url += 1
                if (_norm_text(t), _norm_text(comp)) not in known_tc:
                    unseen_both += 1

    return {
        "cached_ats_dir": "data/cache/jobs/ats",
        "cached_ats_files": len(ats_files),
        "cached_ats_unique_items": total_unique,
        "cached_ats_unseen_by_url": unseen_url,
        "cached_ats_unseen_by_url_and_title_company": unseen_both,
        "cached_ats_caveat": "Cached ATS JSONs are from the 2026-11-19/20 scrape (same vintage/company list as labeled.jsonl and holdout.jsonl), though those 2,636 rows were never inspected or labeled.",
        "live_collectors": [
            "monitor.py",
            "a2179/ats.py",
            "a2179/jobs.py",
            "a2179/jobmode.py",
            "targets/ats_companies.json",
            "targets/de_jobs.json",
        ],
        "recommended_unseen_protocol": (
            "1) Run a fresh live scrape (via monitor.py / daily cron T-023 in experiments.yml) "
            "or draw a stratified sample from unseen ATS postings; "
            "2) Deduplicate against labeled.jsonl + holdout.jsonl by URL and normalized (title, company); "
            "3) Blind-label 150-200 new postings strictly per docs/labeling_rules_2026-12-21.md; "
            "4) Freeze as split_v2_unseen_test.jsonl BEFORE inspecting errors or editing cv_score rules."
        ),
    }


def run() -> dict:
    train_rows, test_rows, split_meta = build_split(seed=SEED)
    _write_jsonl(TRAIN_OUT, train_rows)
    _write_jsonl(TEST_OUT, test_rows)

    tg = load_target("de_jobs")
    stack = CVD.stack_terms(json.loads((ROOT / "targets/de_jobs.json").read_text(encoding="utf-8")).get("skills", {}))

    y_tr = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_te = np.array([int(r["label"]) for r in test_rows], dtype=np.int64)
    tr_texts = _row_texts(train_rows)
    te_texts = _row_texts(test_rows)
    tr_groups = [r["split_group_id"] for r in train_rows]

    # Precompute row-wise deterministic non-learned features
    pure_extra_tr = _pure_extra_features(train_rows)
    pure_extra_te = _pure_extra_features(test_rows)
    tg_extra_tr, tg_extra_names = _target_extra_features(train_rows, tg)
    tg_extra_te, _ = _target_extra_features(test_rows, tg)
    cv_comp_tr = _cv_components(train_rows, tg, stack)
    cv_comp_te = _cv_components(test_rows, tg, stack)
    cv_raw_tr = cv_comp_tr[:, 0:1]
    cv_raw_te = cv_comp_te[:, 0:1]

    # Meta-features for MoE gating (dense_map={} since holdout rows lack dense_scores)
    meta_X_tr = E33.build_meta_features_base(train_rows, "de_jobs", dense_map={})
    meta_X_te = E33.build_meta_features_base(test_rows, "de_jobs", dense_map={})

    # -----------------------------------------------------------------------
    # Train-only CV 5-fold x 3 repeats (seed=42), leak-free TF-IDF/SVD per fold
    # -----------------------------------------------------------------------
    folds_per_repeat = [
        NCV.folds_grouped(y_tr.tolist(), tr_groups, 5, random.Random(SEED + r))
        for r in range(3)
    ]

    base_names = ["pure_tfidf_svd", "tfidf_feat", "all_feat_logreg", "cv_score"]
    stack_members = ["tfidf_feat", "all_feat_logreg", "cv_score"]
    n_tr = len(y_tr)
    mean_oof = {k: np.zeros(n_tr, dtype=np.float64) for k in base_names}
    probs_by_repeat: list[dict[str, np.ndarray]] = []
    preds_by_repeat: list[dict[str, np.ndarray]] = []

    for fold_list in folds_per_repeat:
        rep_p = {k: np.zeros(n_tr, dtype=np.float64) for k in base_names}
        rep_d = {k: np.zeros(n_tr, dtype=np.int64) for k in base_names}
        for val_idx in fold_list:
            val_set = set(val_idx)
            tr_idx = [i for i in range(n_tr) if i not in val_set]

            # Fit TF-IDF + SVD strictly on tr_idx
            svd_m = fit_tfidf_svd([tr_texts[i] for i in tr_idx], max_vocab=4000, dim=64)
            svd_tr = transform_tfidf_svd([tr_texts[i] for i in tr_idx], svd_m)
            svd_val = transform_tfidf_svd([tr_texts[i] for i in val_idx], svd_m)

            # 1. pure_tfidf_svd (100% clean, zero rules)
            xp_tr, xp_val = _standardize_fit_transform(
                np.concatenate([svd_tr, pure_extra_tr[tr_idx]], axis=1),
                np.concatenate([svd_val, pure_extra_tr[val_idx]], axis=1),
            )
            wp, bp = E33.fit_l2_logreg(xp_tr, y_tr[tr_idx], l2=5.0)
            p_pure_tr = E33.predict_l2_logreg(xp_tr, wp, bp)
            p_pure_val = E33.predict_l2_logreg(xp_val, wp, bp)

            # 2. tfidf_feat (SVD + targets/de_jobs.json lexical/rule features, no cv_score)
            xl_tr, xl_val = _standardize_fit_transform(
                np.concatenate([svd_tr, tg_extra_tr[tr_idx]], axis=1),
                np.concatenate([svd_val, tg_extra_tr[val_idx]], axis=1),
            )
            wl, bl = E33.fit_l2_logreg(xl_tr, y_tr[tr_idx], l2=5.0)
            p_lex_tr = E33.predict_l2_logreg(xl_tr, wl, bl)
            p_lex_val = E33.predict_l2_logreg(xl_val, wl, bl)

            # 3. all_feat_logreg (tfidf_feat + 5 cv_score components)
            xa_tr, xa_val = _standardize_fit_transform(
                np.concatenate([svd_tr, tg_extra_tr[tr_idx], cv_comp_tr[tr_idx]], axis=1),
                np.concatenate([svd_val, tg_extra_tr[val_idx], cv_comp_tr[val_idx]], axis=1),
            )
            wa, ba = E33.fit_l2_logreg(xa_tr, y_tr[tr_idx], l2=5.0)
            p_all_tr = E33.predict_l2_logreg(xa_tr, wa, ba)
            p_all_val = E33.predict_l2_logreg(xa_val, wa, ba)

            # 4. cv_score (calibrated 1D rule score)
            xr_tr, xr_val = _standardize_fit_transform(cv_raw_tr[tr_idx], cv_raw_tr[val_idx])
            wr, br = E33.fit_l2_logreg(xr_tr, y_tr[tr_idx], l2=2.0)
            p_cv_tr = E33.predict_l2_logreg(xr_tr, wr, br)
            p_cv_val = E33.predict_l2_logreg(xr_val, wr, br)

            for k, p_tr_f, p_val_f in (
                ("pure_tfidf_svd", p_pure_tr, p_pure_val),
                ("tfidf_feat", p_lex_tr, p_lex_val),
                ("all_feat_logreg", p_all_tr, p_all_val),
                ("cv_score", p_cv_tr, p_cv_val),
            ):
                thr_f = E35.eval_metrics(y_tr[tr_idx], p_tr_f)["thr"]
                rep_p[k][val_idx] = p_val_f
                rep_d[k][val_idx] = (p_val_f >= thr_f).astype(np.int64)

        for k in base_names:
            mean_oof[k] += rep_p[k] / len(folds_per_repeat)
        probs_by_repeat.append({k: rep_p[k] for k in stack_members})
        preds_by_repeat.append({k: rep_d[k] for k in stack_members})

    # Train CV summaries & frozen thresholds for base models
    train_cv_summary: dict[str, dict] = {}
    frozen_thrs: dict[str, float] = {}
    for k in base_names:
        m = E35.eval_metrics(y_tr, mean_oof[k])
        train_cv_summary[k] = m
        frozen_thrs[k] = float(m["thr"])

    # Also raw cv_score threshold tuned strictly on train
    cv_raw_train_m = E35.eval_metrics(y_tr, cv_raw_tr[:, 0])
    frozen_thrs["cv_score_raw"] = float(cv_raw_train_m["thr"])

    # Train-only nested CV for meta-learners (stack_logreg, stack_convex, moe_gating)
    meta_cv = E33.evaluate_oof_meta(
        y=y_tr,
        folds_per_repeat=folds_per_repeat,
        oof_probs_by_repeat=probs_by_repeat,
        oof_preds_by_repeat=preds_by_repeat,
        meta_X_base=meta_X_tr,
        seed=SEED,
    )
    for mname in ("stack_logreg", "stack_convex", "moe_gating"):
        ms = meta_cv[mname]
        train_cv_summary[mname] = {
            "best_f1": round(float(ms.get("f1", ms.get("best_f1", 0.0))), 4),
            "precision": round(float(ms.get("precision", ms.get("p", 0.0))), 4),
            "recall": round(float(ms.get("recall", ms.get("r", 0.0))), 4),
            "pr_auc": round(float(ms.get("pr_auc", 0.0)), 4),
            "roc_auc": round(float(ms.get("roc_auc", 0.0)), 4),
        }

    # -----------------------------------------------------------------------
    # Fit FINAL base models & meta-learners strictly on FULL train, evaluate ONCE on test
    # -----------------------------------------------------------------------
    svd_full = fit_tfidf_svd(tr_texts, max_vocab=4000, dim=64)
    svd_tr_full = transform_tfidf_svd(tr_texts, svd_full)
    svd_te_full = transform_tfidf_svd(te_texts, svd_full)

    # 1. pure_tfidf_svd
    xp_tr, xp_te = _standardize_fit_transform(
        np.concatenate([svd_tr_full, pure_extra_tr], axis=1),
        np.concatenate([svd_te_full, pure_extra_te], axis=1),
    )
    wp, bp = E33.fit_l2_logreg(xp_tr, y_tr, l2=5.0)
    test_probs_pure = E33.predict_l2_logreg(xp_te, wp, bp)

    # 2. tfidf_feat
    xl_tr, xl_te = _standardize_fit_transform(
        np.concatenate([svd_tr_full, tg_extra_tr], axis=1),
        np.concatenate([svd_te_full, tg_extra_te], axis=1),
    )
    wl, bl = E33.fit_l2_logreg(xl_tr, y_tr, l2=5.0)
    test_probs_lex = E33.predict_l2_logreg(xl_te, wl, bl)

    # 3. all_feat_logreg
    xa_tr, xa_te = _standardize_fit_transform(
        np.concatenate([svd_tr_full, tg_extra_tr, cv_comp_tr], axis=1),
        np.concatenate([svd_te_full, tg_extra_te, cv_comp_te], axis=1),
    )
    wa, ba = E33.fit_l2_logreg(xa_tr, y_tr, l2=5.0)
    test_probs_all = E33.predict_l2_logreg(xa_te, wa, ba)

    # 4. cv_score (calibrated)
    xr_tr, xr_te = _standardize_fit_transform(cv_raw_tr, cv_raw_te)
    wr, br = E33.fit_l2_logreg(xr_tr, y_tr, l2=2.0)
    test_probs_cv = E33.predict_l2_logreg(xr_te, wr, br)

    # Meta-learners fitted strictly on train OOF (mean_oof over stack_members)
    P_tr_oof = np.column_stack([mean_oof[k] for k in stack_members])
    P_te_base = np.column_stack([test_probs_lex, test_probs_all, test_probs_cv])

    # 5. stack_logreg (L2 logreg on logits)
    L_tr = E33._logit(P_tr_oof)
    L_te = E33._logit(P_te_base)
    w_sl, b_sl = E33.fit_l2_logreg(L_tr, y_tr, l2=1.0)
    tr_sl = E33.predict_l2_logreg(L_tr, w_sl, b_sl)
    frozen_thrs["stack_logreg"] = float(E35.eval_metrics(y_tr, tr_sl)["thr"])
    test_probs_sl = E33.predict_l2_logreg(L_te, w_sl, b_sl)

    # 6. stack_convex (simplex convex blend)
    w_sc = E33.fit_convex_blend(P_tr_oof, y_tr)
    tr_sc = P_tr_oof @ w_sc
    frozen_thrs["stack_convex"] = float(E35.eval_metrics(y_tr, tr_sc)["thr"])
    test_probs_sc = P_te_base @ w_sc

    # 7. moe_gating (input-dependent MoE gater)
    mstd_tr = P_tr_oof.std(axis=1, keepdims=True)
    mstd_te = P_te_base.std(axis=1, keepdims=True)
    Z_tr, Z_te = _standardize_fit_transform(
        np.concatenate([meta_X_tr, mstd_tr], axis=1),
        np.concatenate([meta_X_te, mstd_te], axis=1),
    )
    W_moe, b_moe = E33.fit_moe_gater(Z_tr, P_tr_oof, y_tr, l2=1.0)
    tr_moe, _ = E33.predict_moe_gater(Z_tr, P_tr_oof, W_moe, b_moe)
    frozen_thrs["moe_gating"] = float(E35.eval_metrics(y_tr, tr_moe)["thr"])
    test_probs_moe, _ = E33.predict_moe_gater(Z_te, P_te_base, W_moe, b_moe)

    # Single frozen test evaluation for every model
    test_eval = {
        "pure_tfidf_svd": _eval_frozen_test(y_te, test_probs_pure, frozen_thrs["pure_tfidf_svd"]),
        "tfidf_feat": _eval_frozen_test(y_te, test_probs_lex, frozen_thrs["tfidf_feat"]),
        "cv_score": _eval_frozen_test(y_te, test_probs_cv, frozen_thrs["cv_score"]),
        "cv_score_raw": _eval_frozen_test(y_te, cv_raw_te[:, 0], frozen_thrs["cv_score_raw"]),
        "all_feat_logreg": _eval_frozen_test(y_te, test_probs_all, frozen_thrs["all_feat_logreg"]),
        "stack_logreg": _eval_frozen_test(y_te, test_probs_sl, frozen_thrs["stack_logreg"]),
        "stack_convex": _eval_frozen_test(y_te, test_probs_sc, frozen_thrs["stack_convex"]),
        "moe_gating": _eval_frozen_test(y_te, test_probs_moe, frozen_thrs["moe_gating"]),
    }

    leakage_audit = {
        "pure_tfidf_svd": {
            "status": "clean",
            "reason": "Trained strictly on split_v1_train.jsonl (char 3..5-gram TF-IDF + SVD + title_len + has_snippet). Zero hand-written rules, zero targets/de_jobs.json, zero cv_score.",
        },
        "tfidf_feat": {
            "status": "mild_indirect_target_rules",
            "reason": "TF-IDF+SVD+LogReg fitted strictly on split_v1_train.jsonl and does NOT use cv_score, but includes targets/de_jobs.json prototype similarities and regex classify() flags.",
        },
        "cv_score": {
            "status": "optimistic_rule_leakage",
            "reason": "Hand-written cv_score rules (targets/de_jobs.json + eval/cv_distance.py) were manually tuned after inspecting both EXP-035 (labeled.jsonl) and EXP-039 (holdout.jsonl).",
        },
        "all_feat_logreg": {
            "status": "optimistic_rule_leakage",
            "reason": "Includes 5 cv_score component features (dense_scores are not precomputed for the 150 holdout.jsonl rows), so it inherits cv_score rule leakage.",
        },
        "stack_logreg": {
            "status": "optimistic_rule_leakage",
            "reason": "Meta-learner fitted strictly on train OOF, but uses cv_score and all_feat_logreg as base members.",
        },
        "stack_convex": {
            "status": "optimistic_rule_leakage",
            "reason": "Convex weights fitted strictly on train OOF, but uses cv_score and all_feat_logreg as base members.",
        },
        "moe_gating": {
            "status": "optimistic_rule_leakage",
            "reason": "MoE gater fitted strictly on train OOF, but uses cv_score and all_feat_logreg as base members.",
        },
    }

    report = {
        "exp": "EXP-040",
        "date": "2026-12-21",
        "seed": SEED,
        "split": split_meta,
        "feature_notes": {
            "dense_scores_note": "Precomputed dense_scores exist only for the 462 labeled.jsonl rows, not for the 150 holdout.jsonl rows; therefore all_feat_logreg uses tfidf_feat + 5 cv_score components across the combined 579-row pool.",
            "tfidf_svd_fit": "Fitted strictly on train (and per-fold tr_idx during train CV); test texts never touch vocab, IDF, SVD, or scalers.",
            "stack_base_members": stack_members,
            "stack_convex_weights": {k: round(float(w), 4) for k, w in zip(stack_members, w_sc)},
            "stack_logreg_weights": {k: round(float(w), 4) for k, w in zip(stack_members, w_sl)},
        },
        "train_cv_5x3_seed42": train_cv_summary,
        "train_cv_raw_cv_score": cv_raw_train_m,
        "frozen_train_thresholds": {k: round(v, 4) for k, v in frozen_thrs.items()},
        "test_frozen_eval": test_eval,
        "reference_benchmarks": {
            "exp036_cv_cv_score_f1": 0.9765,
            "exp038_old_esci_holdout_cv_score_f1": 0.8729,
            "exp039_clean_frozen_holdout_cv_score_f1": 0.8864,
        },
        "leakage_audit": leakage_audit,
        "fresh_unseen_data_audit": audit_fresh_unseen_sources(),
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-040: Stratified train/test split and frozen test eval.")
    ap.parse_args(argv)
    rep = run()
    print("Split:", json.dumps(rep["split"], ensure_ascii=False))
    print("\nTrain CV 5x3 (seed=42):")
    for k, m in rep["train_cv_5x3_seed42"].items():
        print(f"  {k:16s} F1={m['best_f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f}")
    print("\nFrozen Test Eval (NO test tuning):")
    for k, m in rep["test_frozen_eval"].items():
        ci = m["bootstrap_95ci"]
        print(
            f"  {k:16s} F1={m['f1']:.4f} {ci['f1_ci95']} P={m['precision']:.4f} R={m['recall']:.4f} "
            f"PR-AUC={m['pr_auc']:.4f} {ci['pr_auc_ci95']} ROC-AUC={m['roc_auc']:.4f} {ci['roc_auc_ci95']} "
            f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} thr={m['frozen_thr']:.4f}"
        )
    print("\nStack convex weights:", rep["feature_notes"]["stack_convex_weights"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
