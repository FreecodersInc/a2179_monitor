#!/usr/bin/env python3
"""Sync unlabeled candidate pools and build datasets/manifest.json.

Folds daily KupujemProdajem sweeps (results/*/reports/kp_daily/*/candidates.jsonl)
into a single deduplicated datasets/a2179_screen/unlabeled_pool.jsonl, excluding
listings already present in labeled.jsonl or holdout.jsonl by key/url.

Also regenerates datasets/manifest.json with row counts, positive counts, sha256
hashes, canonical paths, and transitional aliases.

Usage:
  python3 eval/dataset_sync.py                 # fold kp_daily + refresh manifest
  python3 eval/dataset_sync.py --manifest-only # only refresh datasets/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm_url(url: str) -> str:
    return url.strip().rstrip("/")


def row_identity_keys(row: dict) -> set[tuple[str, str]]:
    """Return canonical (kind, value) identity tokens for cross-set deduplication."""
    keys: set[tuple[str, str]] = set()
    key = str(row.get("key") or "").strip()
    if key:
        keys.add(("key", key))
    url = norm_url(str(row.get("url") or ""))
    if url:
        keys.add(("url", url))
    return keys


def dedup_key(row: dict) -> str:
    """Primary deterministic deduplication key for a candidate row."""
    key = str(row.get("key") or "").strip()
    if key:
        return f"key:{key}"
    url = norm_url(str(row.get("url") or ""))
    if url:
        return f"url:{url}"
    if row.get("id") is not None:
        return f"id:{row['id']}"
    if row.get("cand_id"):
        return f"cand_id:{row['cand_id']}"
    return "sha:" + hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def batch_date_from_path(path: Path) -> str:
    """Extract YYYY-MM-DD (or parent folder name) from a candidates.jsonl path."""
    return path.parent.name


def merge_candidates(
    candidate_paths: list[Path],
    *,
    known_paths: list[Path] | tuple[Path, ...] = (),
    existing_pool_path: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    """Fold candidate_paths into a deduplicated unlabeled pool JSONL.

    Rows whose key or url matches any row in known_paths are skipped.
    If existing_pool_path exists, its entries are preserved and updated with any
    newly observed dates without duplicating rows.
    """
    known_tokens: set[tuple[str, str]] = set()
    for kp in known_paths:
        for row in load_jsonl(kp):
            known_tokens |= row_identity_keys(row)

    pool: dict[str, dict] = {}
    token_to_dk: dict[tuple[str, str], str] = {}

    existing_rows = load_jsonl(existing_pool_path) if existing_pool_path and existing_pool_path.is_file() else []
    for row in existing_rows:
        tokens = row_identity_keys(row)
        if tokens and (tokens & known_tokens):
            continue
        dk = dedup_key(row)
        rec = dict(row)
        dates = list(rec.get("seen_dates") or [])
        if not dates and rec.get("first_seen"):
            dates = [str(rec["first_seen"])]
        rec["seen_dates"] = sorted(set(dates))
        if rec["seen_dates"]:
            rec["first_seen"] = rec["seen_dates"][0]
            rec["last_seen"] = rec["seen_dates"][-1]
        rec["seen_count"] = max(int(rec.get("seen_count") or 1), len(rec["seen_dates"]) or 1)
        pool[dk] = rec
        for tok in tokens:
            token_to_dk[tok] = dk

    existing_count = len(pool)
    raw_rows = 0
    dup_within_sources = 0
    skipped_known = 0
    seen_in_this_run: set[str] = set()
    added_rows = 0

    for path in sorted(candidate_paths):
        batch = batch_date_from_path(path)
        for row in load_jsonl(path):
            raw_rows += 1
            tokens = row_identity_keys(row)
            if tokens and (tokens & known_tokens):
                skipped_known += 1
                continue

            existing_dk = None
            for tok in tokens:
                if tok in token_to_dk:
                    existing_dk = token_to_dk[tok]
                    break
            dk = existing_dk or dedup_key(row)

            if dk in pool:
                if dk in seen_in_this_run:
                    dup_within_sources += 1
                rec = pool[dk]
                dates = sorted(set(rec.get("seen_dates") or []) | {batch})
                rec["seen_dates"] = dates
                rec["first_seen"] = dates[0]
                rec["last_seen"] = dates[-1]
                rec["seen_count"] = len(dates)
                for tok in tokens:
                    token_to_dk[tok] = dk
                seen_in_this_run.add(dk)
                continue

            rec = dict(row)
            rec["seen_dates"] = [batch]
            rec["first_seen"] = batch
            rec["last_seen"] = batch
            rec["seen_count"] = 1
            pool[dk] = rec
            for tok in tokens:
                token_to_dk[tok] = dk
            seen_in_this_run.add(dk)
            added_rows += 1

    ordered = sorted(
        pool.values(),
        key=lambda r: (str(r.get("first_seen") or ""), dedup_key(r)),
    )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered),
            encoding="utf-8",
        )

    return {
        "source_files": len(candidate_paths),
        "raw_rows": raw_rows,
        "dup_within_sources": dup_within_sources,
        "skipped_known": skipped_known,
        "existing_pool_rows": existing_count,
        "added_rows": added_rows,
        "total_pool_rows": len(ordered),
    }


def _file_stats(path: Path) -> dict:
    rows = load_jsonl(path)
    pos = sum(1 for r in rows if r.get("label") in (1, True, "1"))
    has_labels = any("label" in r and r["label"] is not None for r in rows)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "rows": len(rows),
        "positives": pos if has_labels else None,
        "sha256": sha,
    }


def build_manifest(root: Path = ROOT) -> dict:
    """Build datasets/manifest.json from the current datasets/ directory."""
    specs = [
        {
            "target": "a2179_screen",
            "role": "labeled",
            "path": "datasets/a2179_screen/labeled.jsonl",
            "aliases": ["eval/labeled.jsonl"],
            "notes": "Main train/eval set (430 listings: 48 positives = 17 real + 31 synthetic).",
        },
        {
            "target": "a2179_screen",
            "role": "holdout",
            "path": "datasets/a2179_screen/holdout.jsonl",
            "aliases": [
                "eval/holdout/fresh_2026-11-20.jsonl",
                "eval/holdout/fresh_2026-11-20_wide.jsonl",
                "eval/holdout/fresh_2026-11-21.jsonl",
            ],
            "notes": "Unified post-freeze KP holdout deduplicated by key/url with batch tag.",
        },
        {
            "target": "a2179_screen",
            "role": "unlabeled_pool",
            "path": "datasets/a2179_screen/unlabeled_pool.jsonl",
            "aliases": [],
            "notes": "Deduplicated unlabeled KP daily candidates not present in labeled or holdout.",
        },
        {
            "target": "de_jobs",
            "role": "labeled",
            "path": "datasets/de_jobs/labeled.jsonl",
            "aliases": ["eval/de_jobs/labeled.jsonl"],
            "label_version": "EXP-035",
            "notes": "Main train/eval set (462 vacancies: 218 positives after EXP-035 full blind relabel under docs/labeling_rules_2026-12-21.md; pre-EXP-035 labels archived in datasets/de_jobs/labeled_pre_exp035.jsonl).",
        },
        {
            "target": "de_jobs",
            "role": "holdout",
            "path": "datasets/de_jobs/holdout.jsonl",
            "aliases": ["eval/de_jobs/batch3.jsonl"],
            "label_version": "EXP-039",
            "notes": "Fresh batch 3 holdout (150 vacancies: 87 positives after EXP-039 blind relabel under docs/labeling_rules_2026-12-21.md; pre-EXP-039 ESCI-only file archived in datasets/de_jobs/holdout_pre_exp039.jsonl).",
        },
        {
            "target": "de_jobs",
            "role": "holdout_pre_exp039",
            "path": "datasets/de_jobs/holdout_pre_exp039.jsonl",
            "aliases": [],
            "notes": "Archived pre-EXP-039 de_jobs holdout (150 vacancies, ESCI-labeled on 2026-11-20 under old rules).",
        },
        {
            "target": "de_jobs",
            "role": "split_v1_train",
            "split": "train",
            "seed": 42,
            "path": "datasets/de_jobs/split_v1_train.jsonl",
            "aliases": [],
            "label_version": "2026-12-21",
            "class_balance": {"positives": 226, "negatives": 237, "pos_rate": 0.4881},
            "notes": "EXP-040 fixed deduplicated stratified group 80/20 train split (seed=42, 463/579 rows after removing 33 exact norm(title, company) duplicates from 612-row labeled+holdout pool). Used for all model training, CV 5x3 selection, and threshold tuning.",
        },
        {
            "target": "de_jobs",
            "role": "split_v1_test",
            "split": "test",
            "seed": 42,
            "frozen": True,
            "path": "datasets/de_jobs/split_v1_test.jsonl",
            "aliases": [],
            "label_version": "2026-12-21",
            "class_balance": {"positives": 56, "negatives": 60, "pos_rate": 0.4828},
            "notes": "EXP-040 FROZEN stratified group 80/20 test split (seed=42, 116/579 rows, zero exact/near-dup overlap with split_v1_train.jsonl). Keep frozen and untouched during development; note hand-written cv_score rules remain optimistic on these rows because they saw labeled+holdout prior to EXP-040.",
        },
        {
            "target": "de_jobs",
            "role": "split_v2_train",
            "split": "train",
            "seed": 2026122141,
            "path": "datasets/de_jobs/split_v2_train.jsonl",
            "aliases": [],
            "label_version": "2026-12-21",
            "class_balance": {"positives": 282, "negatives": 297, "pos_rate": 0.487},
            "notes": "EXP-041 full deduplicated training pool (579 rows = split_v1_train + split_v1_test, 282 pos / 297 neg, 2026-12-21 labeling rules). Used strictly for nested CV model selection and final fit before evaluating once on split_v2_unseen_test.jsonl.",
        },
        {
            "target": "de_jobs",
            "role": "split_v2_unseen_test",
            "split": "test",
            "seed": 2026122141,
            "frozen": True,
            "path": "datasets/de_jobs/split_v2_unseen_test.jsonl",
            "aliases": [],
            "label_version": "EXP-041",
            "class_balance": {"positives": 56, "negatives": 104, "pos_rate": 0.35},
            "notes": "EXP-041 FROZEN truly unseen test set (160 ATS postings from data/cache/jobs/ats/, 56 pos / 104 neg, blind-labeled under docs/labeling_rules_2026-12-21.md with zero overlap against all prior datasets across url, norm(title, company), norm(title), same-co Jaccard>=0.75, cross-co Jaccard>=0.85).",
        },
        {
            "target": "de_jobs",
            "role": "audit_exp039",
            "path": "datasets/de_jobs/exp039_blind_holdout.jsonl",
            "aliases": [],
            "notes": "EXP-039 full blind relabel audit log for all 150 de_jobs holdout vacancies (shuffled seed=20261221).",
        },
        {
            "target": "de_jobs",
            "role": "labeled_pre_exp035",
            "path": "datasets/de_jobs/labeled_pre_exp035.jsonl",
            "aliases": [],
            "notes": "Archived pre-EXP-035 de_jobs labels (commit 84bb4ca, 462 vacancies: 213 positives).",
        },
        {
            "target": "de_jobs",
            "role": "audit_exp035",
            "path": "datasets/de_jobs/exp035_blind_relabel.jsonl",
            "aliases": [],
            "notes": "EXP-035 full blind relabel audit log for all 462 de_jobs vacancies.",
        },
        {
            "target": "de_jobs",
            "role": "audit_exp034",
            "path": "datasets/de_jobs/exp034_blind_audit.jsonl",
            "aliases": [],
            "notes": "EXP-034 blind stratified label audit sample (100 de_jobs rows: 32 suspects + 68 non-suspects).",
        },
        {
            "target": "de_jobs",
            "role": "audit_exp033",
            "path": "datasets/de_jobs/exp033_unblinded_review.jsonl",
            "aliases": [],
            "notes": "Archived unblinded EXP-033 suspect edits from reverted commit def5d4b (10 de_jobs rows).",
        },
    ]

    datasets = []
    for spec in specs:
        p = root / spec["path"]
        if not p.is_file():
            continue
        st = _file_stats(p)
        datasets.append({
            **spec,
            **st,
        })

    dense_scores: dict[str, list[dict]] = {}
    for target in ("a2179_screen", "de_jobs"):
        ddir = root / "datasets" / target / "dense_scores"
        if not ddir.is_dir():
            continue
        entries = []
        for p in sorted(ddir.glob("dense_scores*.jsonl")):
            model = "minilm" if p.name == "dense_scores.jsonl" else p.stem.replace("dense_scores_", "")
            rows = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
            entries.append({
                "model": model,
                "path": str(p.relative_to(root)),
                "rows": rows,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            })
        dense_scores[target] = entries

    return {
        "schema_version": 1,
        "datasets": datasets,
        "dense_scores": dense_scores,
    }


def write_manifest(root: Path = ROOT) -> Path:
    manifest = build_manifest(root)
    out = root / "datasets" / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deduplicate KP daily candidates into unlabeled_pool.jsonl and refresh manifest.")
    ap.add_argument("--manifest-only", action="store_true", help="Only regenerate datasets/manifest.json.")
    ap.add_argument("--root", default=str(ROOT), help="Repository root (default: project root).")
    ap.add_argument("--out", default=None, help="Output pool path (default: datasets/a2179_screen/unlabeled_pool.jsonl).")
    ap.add_argument("inputs", nargs="*", help="Optional explicit candidates.jsonl paths (default: results/*/reports/kp_daily/*/candidates.jsonl).")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    if not args.manifest_only:
        cands = [Path(p) for p in args.inputs] if args.inputs else sorted(root.glob("results/*/reports/kp_daily/*/candidates.jsonl"))
        out = Path(args.out) if args.out else (root / "datasets" / "a2179_screen" / "unlabeled_pool.jsonl")
        known = [
            root / "datasets" / "a2179_screen" / "labeled.jsonl",
            root / "datasets" / "a2179_screen" / "holdout.jsonl",
        ]
        stats = merge_candidates(cands, known_paths=known, existing_pool_path=out, out_path=out)
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    mpath = write_manifest(root)
    print(f"manifest -> {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
