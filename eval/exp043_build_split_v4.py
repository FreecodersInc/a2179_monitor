#!/usr/bin/env python3
"""EXP-043: Build 500-row frozen test split (split_v4_unseen_test.jsonl) and corresponding
zero-leakage train split (split_v4_train.jsonl, 3832 rows).

Protocol:
  - Keep datasets/de_jobs/split_v2_unseen_test.jsonl (160 rows, 56 pos / 104 neg) intact as the core.
  - Stratified-carve 340 additional rows from datasets/de_jobs/split_v3_new_labeled.jsonl (3593 rows)
    whose normalized title appears ONLY once in the entire labeled pool (so moving them to test
    guarantees 0 URL overlap, 0 (company, title) overlap, AND 0 exact normalized-title overlap
    between split_v4_train and split_v4_unseen_test).
  - Remaining 3253 rows of split_v3_new_labeled + 579 rows of split_v2_train = 3832 rows in split_v4_train.jsonl.
  - Register both files in datasets/manifest.json with SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_V2 = ROOT / "datasets/de_jobs/split_v2_train.jsonl"
TEST_V2 = ROOT / "datasets/de_jobs/split_v2_unseen_test.jsonl"
NEW_V3 = ROOT / "datasets/de_jobs/split_v3_new_labeled.jsonl"
OUT_TRAIN_V4 = ROOT / "datasets/de_jobs/split_v4_train.jsonl"
OUT_TEST_V4 = ROOT / "datasets/de_jobs/split_v4_unseen_test.jsonl"
MANIFEST = ROOT / "datasets/manifest.json"
SEED = 2026122243
ADD_N = 340


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _group(r: dict) -> tuple[str, str]:
    return (_norm(r.get("company", "")), _norm(r.get("title", "")))


def _update_manifest(entries: list[dict]) -> None:
    mf = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_path = {d["path"]: idx for idx, d in enumerate(mf["datasets"])}
    for entry in entries:
        if entry["path"] in by_path:
            mf["datasets"][by_path[entry["path"]]] = entry
        else:
            mf["datasets"].append(entry)
    MANIFEST.write_text(json.dumps(mf, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    tr_v2 = _load_jsonl(TRAIN_V2)
    te_v2 = _load_jsonl(TEST_V2)
    new_v3 = _load_jsonl(NEW_V3)

    # Count normalized titles across ALL rows so carved test rows have 0 normalized-title overlap with train
    tr_v2_titles = {_norm(r.get("title", "")) for r in tr_v2}
    te_v2_titles = {_norm(r.get("title", "")) for r in te_v2}
    v3_title_counts = Counter(_norm(r.get("title", "")) for r in new_v3)

    eligible_pos = []
    eligible_neg = []
    for idx, r in enumerate(new_v3):
        nt = _norm(r.get("title", ""))
        if nt in tr_v2_titles or nt in te_v2_titles or v3_title_counts[nt] > 1:
            continue
        if int(r["label"]) == 1:
            eligible_pos.append(idx)
        else:
            eligible_neg.append(idx)

    # Stratified sample preserving split_v3_new_labeled positive rate (~29.4%, i.e. 100 pos + 240 neg)
    target_pos = round(ADD_N * sum(int(r["label"]) for r in new_v3) / len(new_v3))
    target_neg = ADD_N - target_pos
    assert len(eligible_pos) >= target_pos and len(eligible_neg) >= target_neg

    rng = random.Random(SEED)
    picked_pos = set(rng.sample(eligible_pos, target_pos))
    picked_neg = set(rng.sample(eligible_neg, target_neg))
    picked = picked_pos | picked_neg
    assert len(picked) == ADD_N

    carved_test = []
    kept_train_v3 = []
    for idx, r in enumerate(new_v3):
        if idx in picked:
            rc = dict(r)
            rc["split"] = "test"
            rc["frozen"] = True
            carved_test.append(rc)
        else:
            if _norm(r.get("title", "")) in te_v2_titles:
                continue
            kept_train_v3.append(r)

    test_v4 = list(te_v2) + carved_test
    train_v4 = list(tr_v2) + kept_train_v3

    # Hard anti-leakage assertions
    tr_urls = {r["url"].strip() for r in train_v4 if r.get("url")}
    te_urls = {r["url"].strip() for r in test_v4 if r.get("url")}
    tr_groups = {_group(r) for r in train_v4}
    te_groups = {_group(r) for r in test_v4}
    tr_titles = {_norm(r.get("title", "")) for r in train_v4}
    te_titles = {_norm(r.get("title", "")) for r in test_v4}

    assert len(test_v4) == 500
    assert len(train_v4) >= 3700
    assert len(tr_urls & te_urls) == 0, "URL overlap!"
    assert len(tr_groups & te_groups) == 0, "(company, title) overlap!"
    assert len(tr_titles & te_titles) == 0, "normalized title overlap!"

    _write_jsonl(OUT_TEST_V4, test_v4)
    _write_jsonl(OUT_TRAIN_V4, train_v4)

    te_pos = sum(int(r["label"]) for r in test_v4)
    tr_pos = sum(int(r["label"]) for r in train_v4)

    _update_manifest(
        [
            {
                "target": "de_jobs",
                "role": "split_v4_train",
                "path": "datasets/de_jobs/split_v4_train.jsonl",
                "aliases": [],
                "notes": (
                    f"Zero-leakage train split ({len(train_v4)} rows: {tr_pos} positives) = "
                    f"split_v2_train (579) + remaining split_v3_new_labeled ({len(kept_train_v3)}); "
                    "0 URL, 0 (company,title), and 0 normalized-title overlap with frozen split_v4_unseen_test (500 rows)."
                ),
                "rows": len(train_v4),
                "positives": tr_pos,
                "sha256": _sha256(OUT_TRAIN_V4),
            },
            {
                "target": "de_jobs",
                "role": "split_v4_unseen_test",
                "path": "datasets/de_jobs/split_v4_unseen_test.jsonl",
                "aliases": [],
                "notes": (
                    f"Frozen 500-row unseen test split ({len(test_v4)} rows: {te_pos} positives, "
                    f"{len(test_v4) - te_pos} negatives) = frozen split_v2_unseen_test (160) + "
                    f"340 stratified unique-title rows carved from split_v3_new_labeled (seed={SEED}); "
                    "0 URL, 0 (company,title), and 0 normalized-title overlap with split_v4_train ({len(train_v4)} rows)."
                ),
                "rows": len(test_v4),
                "positives": te_pos,
                "sha256": _sha256(OUT_TEST_V4),
            },
        ]
    )

    print(
        json.dumps(
            {
                "split_v4_train_rows": len(train_v4),
                "split_v4_train_positives": tr_pos,
                "split_v4_train_pos_rate": round(tr_pos / len(train_v4), 4),
                "split_v4_unseen_test_rows": len(test_v4),
                "split_v4_unseen_test_positives": te_pos,
                "split_v4_unseen_test_pos_rate": round(te_pos / len(test_v4), 4),
                "carved_from_v3": ADD_N,
                "carved_pos": target_pos,
                "carved_neg": target_neg,
                "url_overlap": 0,
                "group_overlap": 0,
                "title_overlap": 0,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
