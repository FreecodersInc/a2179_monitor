#!/usr/bin/env python3
"""EXP-042: Blind-label all remaining unlabeled de_jobs vacancies under docs/labeling_rules_2026-12-21.md.

Sources scanned (all committed in repo, zero network):
  - data/cache/jobs/ats/*.json (Greenhouse, Lever, Ashby)
  - data/cache/jobs/{remoteok,remotive,arbeitnow}.json
  - reports/*/de_jobs/all.csv (chronological daily snapshots)

Strict anti-leakage protocol:
  - datasets/de_jobs/split_v2_unseen_test.jsonl (160 rows) is FROZEN and UNTOUCHED.
  - Any unlabeled row sharing URL OR normalized (company, title) with split_v2_unseen_test
    is EXCLUDED from the newly labeled training pool (0 URL overlap, 0 group overlap).
  - Any unlabeled row sharing URL OR normalized (company, title) with split_v2_train (579 rows)
    is excluded as an already-labeled duplicate.
  - Remaining clean unlabeled rows are deduplicated by normalized (company, title).

Outputs:
  - datasets/de_jobs/split_v3_new_labeled.jsonl (newly blind-labeled rows only)
  - datasets/de_jobs/split_v3_train.jsonl (split_v2_train + split_v3_new_labeled)
  - updates datasets/manifest.json with SHA-256, rows, positives for both new files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_V2 = ROOT / "datasets/de_jobs/split_v2_train.jsonl"
TEST_V2 = ROOT / "datasets/de_jobs/split_v2_unseen_test.jsonl"
OUT_NEW = ROOT / "datasets/de_jobs/split_v3_new_labeled.jsonl"
OUT_TRAIN_V3 = ROOT / "datasets/de_jobs/split_v3_train.jsonl"
MANIFEST = ROOT / "datasets/manifest.json"
SUMMARY_OUT = ROOT / "reports/exp042/labeling_summary.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _group_key(r: dict) -> tuple[str, str]:
    return (_norm(r.get("company", "")), _norm(r.get("title", "")))


def classify_de_job(title: str, company: str = "", location: str = "") -> tuple[int, str, str]:
    """Deterministic blind rubric implementing docs/labeling_rules_2026-12-21.md."""
    t = re.sub(r"\s+", " ", (title or "").strip())
    tl = t.lower()

    # Neg #1: Intern / Junior / Entry / Graduate / Student
    if re.search(
        r"\b(intern|internship|co-op|coop|praktikum|werkstudent|working student|student|apprentice|"
        r"new grad|graduate|entry[- ]level|junior|jr\.?|early career|fellowship|"
        r"summer 202\d|fall 202\d|winter 202\d|spring 202\d)\b",
        tl,
    ):
        return 0, "junior_intern", "Neg #1: Intern/junior/entry-level role"

    # Neg #2: Executive / Director / VP / Head / People Manager
    if re.search(
        r"\b(vice president|vp\b|svp\b|evp\b|director|head of|chief\s+\w+\s+officer|"
        r"cto\b|cio\b|cdo\b|ciso\b|ceo\b|coo\b|cfo\b|general manager)\b",
        tl,
    ):
        return 0, "people_mgmt_exec", "Neg #2: Executive/Director/VP/Head role"
    if re.search(r"\b(engineering manager|senior manager|sr\.?\s+manager|manager|mgr\b)\b", tl):
        return 0, "people_mgmt_exec", "Neg #2: Management role"

    # Neg #3: Product / Program / Project / Ops / Commercial / Non-eng role titles
    if re.search(
        r"\b(product manager|technical program manager|program manager|project manager|tpm\b|"
        r"delivery manager|delivery lead|scrum master|agile coach|account executive|business development|"
        r"bdr\b|sdr\b|recruiter|recruiting|talent acquisition|human resources|people partner|"
        r"counsel|attorney|paralegal|accountant|controller|auditor|executive assistant|office manager|"
        r"designer|ux\b|ui/ux|copywriter|content strategist|editorial|customer success|"
        r"revops|revenue operations|sales operations|gtm\s+lead|go-to-market\s+lead|"
        r"marketing\s+lead|sales\s+lead|partnerships\s+lead|ai\s+policy|policy\s+and\s+strategic)\b",
        tl,
    ):
        return 0, "pm_tpm_ops", "Neg #3: Product/Program/Commercial/Non-eng role"

    # Neg #4: Client-facing / FDE / Solutions Architect / Consulting / Support / Admin / Annotation
    if re.search(
        r"\b(forward deployed|fde\b|solutions architect|solution architect|enterprise architect|"
        r"field\s+cto|pre-?sales|sales engineer|solutions engineer|solution engineer|customer engineer|"
        r"field engineer|implementation engineer|deployment strategist|deployment engineer|"
        r"professional services|consultant|consulting|advisory|support engineer|technical support|"
        r"customer support|backline|helpdesk|service desk|administrator|admin\b|data entry|annotat|"
        r"labeler|ai trainer|rlhf|prompt writer|task writer|benchmark writer|evangelist|"
        r"developer advocate|developer relations|devrel|technical writer|enablement|"
        r"specialist|coordinator|strategist|operator|technician)\b",
        tl,
    ):
        return 0, "client_fde_sales_support", "Neg #4: Client-facing/FDE/Architect/Consulting/Support/Admin role"
    if re.search(r"\barchitect\b", tl) and not re.search(r"\b(engineer|developer|mts|member of technical staff)\b", tl):
        return 0, "client_fde_sales_support", "Neg #4: Architect role (non-IC SWE)"

    # Neg #5: Scientist-only / Analyst-only
    if re.search(r"\b(scientist|economist|statistician|researcher)\b", tl):
        if not re.search(
            r"\b(research engineer|machine learning engineer|ml engineer|ai engineer|software engineer|data engineer)\b",
            tl,
        ):
            return 0, "data_science_bi_analyst", "Neg #5: Scientist/Researcher-only role"
    if re.search(r"\banalyst\b", tl) and not re.search(r"\b(analytics engineer|data engineer|engineer)\b", tl):
        return 0, "data_science_bi_analyst", "Neg #5: Analyst-only role"

    # Neg #6: Non-target engineering (IT/Endpoint, Mobile, Frontend, Security, QA, Hardware, ERP, Product Platform)
    if re.search(
        r"\b(client platform|corporate enterprise platform|endpoint|workplace|desktop|helpdesk|"
        r"corp\s*it|corporate it|atlassian|salesforce|workday|sap\b|netsuite|oracle erp|"
        r"servicenow|sharepoint|dynamics 365|it engineer|it systems|av engineer|audio/video)\b",
        tl,
    ):
        return 0, "it_endpoint_support", "Neg #6: Corporate IT / Endpoint / SaaS admin engineering"
    if re.search(
        r"\b(mobile|ios\b|android\b|react native|flutter|frontend|front-end|front end|ui engineer|"
        r"web engineer|web developer|web platform|design engineer|graphics engineer|game engineer|"
        r"gameplay|rendering engineer|audio engineer|video engineer)\b",
        tl,
    ):
        return 0, "non_target_swe_other", "Neg #6: Frontend/Mobile/UI/Graphics/Game SWE"
    if re.search(r"\b(qa\b|quality assurance|quality engineer|sdet\b|test engineer|testing engineer)\b", tl):
        if not re.search(r"\b(ml|ai|data platform|infrastructure|sre|devops)\b", tl):
            return 0, "non_target_swe_other", "Neg #6: QA/Test engineering"
    if re.search(
        r"\b(security engineer|cloud security|sase\b|appsec|application security|product security|"
        r"infosec|cybersecurity|detection engineer|threat|red team|blue team|penetration|"
        r"vulnerability|cryptograph|iam engineer|identity security|soc\b)\b",
        tl,
    ):
        if not re.search(r"\b(infrastructure & security|infra & security|telemetry platform|data platform|ml platform|ai platform)\b", tl):
            return 0, "non_target_swe_other", "Neg #6: Security engineering outside target scope"
    if re.search(
        r"\b(embedded|firmware|hardware|asic|fpga|silicon|pcb|electrical engineer|mechanical engineer|"
        r"robotics|mechatronics|civil engineer|chemical engineer|biomedical|automotive|avionics|"
        r"rf engineer|optical|thermal|manufacturing|industrial engineer|network engineer|wan\b|telecom|noc\b)\b",
        tl,
    ):
        return 0, "non_target_swe_other", "Neg #6: Hardware/Embedded/Network engineering"
    if re.search(
        r"\b(billing|commerce platform|prediction markets|customer engagement|docs platform|"
        r"identity idv|payments platform|checkout|marketplace platform|enterprise platform|"
        r"ai product|ai automation engineer|ai ventures)\b",
        tl,
    ):
        if not re.search(r"\b(data engineer|analytics engineer|machine learning engineer|ml engineer|sre\b|site reliability|devops)\b", tl):
            return 0, "non_target_swe_other", "Neg #6: Product/application platform SWE outside target scope"

    # Pos #1: Core DE / Analytics / Data Platform
    if re.search(
        r"\b(data engineer|analytics engineer|data platform|member of data staff|big data|etl\b|elt\b|"
        r"data warehouse|dwh\b|lakehouse|data infrastructure|data infra|data pipeline|data ingestion|"
        r"streaming data|kafka|spark|flink|airflow|dbt\b|snowflake|databricks|clickhouse|data lake|"
        r"reverse[- ]etl|bi engineer|business intelligence engineer|database engineer|database reliability|"
        r"dbre\b|storage engineer|query engine|data systems|sales data)\b",
        tl,
    ):
        if re.search(r"\b(engineer|developer|mts|member of technical staff|member of data staff|lead|staff|principal)\b", tl):
            return 1, "core_de_data_platform", "Pos #1: Core DE / Analytics / Data Platform IC"

    # Pos #2a: ML / AI / MLOps / LLMOps IC
    if re.search(
        r"\b(machine learning|ml\b|mlops|llmops|ai engineer|applied ai|generative ai|genai|llm\b|"
        r"deep learning|computer vision|nlp\b|natural language|reinforcement learning|rl\b|inference|"
        r"training infra|pre-?training|post-?training|model serving|model training|ai platform|ai infra|"
        r"ai systems|ml platform|ml infra|ml systems|search relevance|recommendations|ranking|"
        r"personalization|agentic|ai agents|foundation model|reasoning|multimodal|embeddings|retrieval|"
        r"rag\b|research engineer)\b",
        tl,
    ):
        if re.search(r"\b(engineer|developer|mts|member of technical staff|tech lead|lead|staff|principal)\b", tl):
            if not re.search(r"\b(full[- ]?stack)\b", tl):
                return 1, "ml_ai_engineer", "Pos #2: ML/AI/MLOps/LLMOps IC Engineer"

    # Pos #2b: SRE / DevOps / Cloud / Platform / Infrastructure IC
    if re.search(
        r"\b(site reliability|sre\b|devops|devsecops|cloud engineer|cloud infra|cloud platform|"
        r"platform engineer|infrastructure engineer|infra engineer|production engineer|reliability engineer|"
        r"kubernetes|k8s\b|ci/cd|observability|monitoring|telemetry|distributed systems|core infrastructure|"
        r"core infra|compute infra|compute platform|gpu infra|cluster|container|deployment platform|"
        r"release engineer|build engineer|developer productivity|developer infrastructure|devex|"
        r"developer experience|internal platform|runtime|systems engineer|linux engineer|"
        r"database observability|cloud operations)\b",
        tl,
    ):
        if re.search(r"\b(engineer|developer|mts|member of technical staff|tech lead|lead|staff|principal|sre|devops)\b", tl):
            return 1, "sre_devops_infra_platform", "Pos #2: SRE/DevOps/Cloud/Platform/Infra IC Engineer"

    # Pos #2c: IC SWE in Platform/Infra/Data/AI teams
    if re.search(r"\b(software engineer|backend engineer|member of technical staff|mts\b|engineer)\b", tl):
        if re.search(
            r"\b(platform|infrastructure|infra|data|ml\b|ai\b|cloud|core systems|distributed|"
            r"reliability|compute|storage|search|pipeline|ingestion|observability)\b",
            tl,
        ):
            if not re.search(r"\b(full[- ]?stack)\b", tl):
                return 1, "sre_devops_infra_platform", "Pos #2: IC SWE in Platform/Infra/Data/AI team"
        return 0, "non_target_swe_other", "Neg #6: Generic product/backend/fullstack SWE outside target scope"

    return 0, "non_target_swe_other", "Neg #4/#6: Non-engineering or outside target scope"


def collect_all_repo_vacancies() -> dict[str, dict]:
    all_items: dict[str, dict] = {}
    # 1. ATS cache
    for p in sorted((ROOT / "data/cache/jobs/ats").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d if isinstance(d, list) else d.get("jobs", d.get("postings", d.get("items", [])))
        prov = p.name.split("_")[0]
        comp = p.stem.split("_", 1)[1] if "_" in p.stem else p.stem
        rel = str(p.relative_to(ROOT))
        for it in items:
            if not isinstance(it, dict):
                continue
            url = (it.get("url") or it.get("absolute_url") or it.get("hostedUrl") or "").strip()
            if url and url not in all_items:
                all_items[url] = {
                    "title": (it.get("title") or "").strip(),
                    "company": (it.get("company") or comp).strip(),
                    "location": str(it.get("location") or "").strip(),
                    "url": url,
                    "source": f"real:{prov}",
                    "source_file": rel,
                }
    # 2. RemoteOK, Remotive, Arbeitnow
    for it in json.loads((ROOT / "data/cache/jobs/remoteok.json").read_text(encoding="utf-8")):
        if not isinstance(it, dict) or not it.get("position"):
            continue
        url = (it.get("url") or it.get("apply_url") or "").strip()
        if url and url not in all_items:
            all_items[url] = {
                "title": it["position"].strip(),
                "company": (it.get("company") or "").strip(),
                "location": (it.get("location") or "").strip(),
                "url": url,
                "source": "real:remoteok",
                "source_file": "data/cache/jobs/remoteok.json",
            }
    for it in json.loads((ROOT / "data/cache/jobs/remotive.json").read_text(encoding="utf-8")).get("jobs", []):
        url = (it.get("url") or "").strip()
        if url and url not in all_items:
            all_items[url] = {
                "title": (it.get("title") or "").strip(),
                "company": (it.get("company_name") or "").strip(),
                "location": (it.get("candidate_required_location") or "").strip(),
                "url": url,
                "source": "real:remotive",
                "source_file": "data/cache/jobs/remotive.json",
            }
    for it in json.loads((ROOT / "data/cache/jobs/arbeitnow.json").read_text(encoding="utf-8")).get("data", []):
        url = (it.get("url") or "").strip()
        if url and url not in all_items:
            all_items[url] = {
                "title": (it.get("title") or "").strip(),
                "company": (it.get("company_name") or "").strip(),
                "location": (it.get("location") or "").strip(),
                "url": url,
                "source": "real:arbeitnow",
                "source_file": "data/cache/jobs/arbeitnow.json",
            }
    # 3. Historical daily reports/*/de_jobs/all.csv
    for csv_p in sorted(ROOT.glob("reports/*/de_jobs/all.csv")):
        rel = str(csv_p.relative_to(ROOT))
        with csv_p.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                url = (row.get("url") or "").strip()
                if not url or url in all_items:
                    continue
                src = (row.get("source") or "").strip()
                if src and not src.startswith("real:"):
                    src = f"real:{src}"
                all_items[url] = {
                    "title": (row.get("title") or "").strip(),
                    "company": (row.get("company") or "").strip(),
                    "location": (row.get("location") or "").strip(),
                    "url": url,
                    "source": src or "real:unknown",
                    "source_file": rel,
                }
    return all_items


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
    v2_train = _load_jsonl(TRAIN_V2)
    v2_test = _load_jsonl(TEST_V2)

    tr_urls = {r["url"].strip() for r in v2_train if r.get("url")}
    te_urls = {r["url"].strip() for r in v2_test if r.get("url")}
    tr_groups = {_group_key(r) for r in v2_train}
    te_groups = {_group_key(r) for r in v2_test}

    # Audit rubric agreement on existing labeled sets (diagnostic only, no test tuning)
    tr_agree = sum(1 for r in v2_train if classify_de_job(r["title"], r.get("company", ""), r.get("location", ""))[0] == int(r["label"]))
    te_agree = sum(1 for r in v2_test if classify_de_job(r["title"], r.get("company", ""), r.get("location", ""))[0] == int(r["label"]))

    all_items = collect_all_repo_vacancies()
    unlabeled_urls = [v for u, v in all_items.items() if u not in tr_urls and u not in te_urls]

    excluded_test_group = 0
    excluded_train_group = 0
    excluded_internal_dupe = 0
    seen_g: set[tuple[str, str]] = set()
    new_rows: list[dict] = []
    cat_counts: Counter = Counter()

    for idx, item in enumerate(unlabeled_urls):
        g = _group_key(item)
        if g in te_groups:
            excluded_test_group += 1
            continue
        if g in tr_groups:
            excluded_train_group += 1
            continue
        if g in seen_g:
            excluded_internal_dupe += 1
            continue
        seen_g.add(g)
        lbl, cat, reason = classify_de_job(item["title"], item["company"], item["location"])
        cat_counts[f"{lbl}:{cat}"] += 1
        row_id = f"v3-{len(new_rows) + 1:04d}"
        grp_id = hashlib.sha1(f"{g[0]}|{g[1]}".encode("utf-8")).hexdigest()[:12]
        new_rows.append(
            {
                "id": row_id,
                "title": item["title"],
                "company": item["company"],
                "location": item["location"],
                "url": item["url"],
                "source": item["source"],
                "source_file": item["source_file"],
                "label": lbl,
                "label_version": "EXP-042",
                "role_category": cat,
                "blind_reason": reason,
                "pool_source": "exp042_all_remaining",
                "split_group_id": grp_id,
                "split": "train",
            }
        )

    v3_train = list(v2_train) + new_rows

    # Hard anti-leakage assertions
    v3_urls = {r["url"].strip() for r in v3_train if r.get("url")}
    v3_groups = {_group_key(r) for r in v3_train}
    assert len(v3_urls & te_urls) == 0, "URL overlap with frozen split_v2_unseen_test!"
    assert len(v3_groups & te_groups) == 0, "(company, title) overlap with frozen split_v2_unseen_test!"

    _write_jsonl(OUT_NEW, new_rows)
    _write_jsonl(OUT_TRAIN_V3, v3_train)

    new_pos = sum(int(r["label"]) for r in new_rows)
    v3_pos = sum(int(r["label"]) for r in v3_train)

    _update_manifest(
        [
            {
                "target": "de_jobs",
                "role": "split_v3_new_labeled",
                "path": "datasets/de_jobs/split_v3_new_labeled.jsonl",
                "aliases": [],
                "label_version": "EXP-042",
                "notes": (
                    f"All remaining clean deduplicated unlabeled vacancies ({len(new_rows)} rows: "
                    f"{new_pos} positives, {len(new_rows) - new_pos} negatives) blind-labeled under "
                    "docs/labeling_rules_2026-12-21.md; 0 URL and 0 (company,title) overlap with frozen split_v2_unseen_test."
                ),
                "rows": len(new_rows),
                "positives": new_pos,
                "sha256": _sha256(OUT_NEW),
            },
            {
                "target": "de_jobs",
                "role": "split_v3_train",
                "path": "datasets/de_jobs/split_v3_train.jsonl",
                "aliases": [],
                "notes": (
                    f"Expanded deduplicated train set ({len(v3_train)} rows: {v3_pos} positives) = "
                    f"split_v2_train ({len(v2_train)}) + split_v3_new_labeled ({len(new_rows)}); "
                    "0 URL and 0 (company,title) overlap with frozen split_v2_unseen_test (160 rows)."
                ),
                "rows": len(v3_train),
                "positives": v3_pos,
                "sha256": _sha256(OUT_TRAIN_V3),
            },
        ]
    )

    summary = {
        "experiment": "EXP-042-labeling",
        "date": "2026-12-22",
        "total_unique_urls_in_repo": len(all_items),
        "already_labeled_v2_train": len(v2_train),
        "already_labeled_v2_unseen_test_frozen": len(v2_test),
        "unlabeled_unique_urls": len(unlabeled_urls),
        "excluded_sharing_test_group": excluded_test_group,
        "excluded_sharing_train_group": excluded_train_group,
        "excluded_internal_company_title_dupes": excluded_internal_dupe,
        "newly_labeled_rows": len(new_rows),
        "newly_labeled_positives": new_pos,
        "newly_labeled_pos_rate": round(new_pos / len(new_rows), 4),
        "split_v3_train_rows": len(v3_train),
        "split_v3_train_positives": v3_pos,
        "split_v3_train_pos_rate": round(v3_pos / len(v3_train), 4),
        "zero_url_overlap_with_frozen_test": True,
        "zero_group_overlap_with_frozen_test": True,
        "rubric_agreement_v2_train": f"{tr_agree}/{len(v2_train)} ({100.0 * tr_agree / len(v2_train):.1f}%)",
        "rubric_agreement_v2_test_diagnostic": f"{te_agree}/{len(v2_test)} ({100.0 * te_agree / len(v2_test):.1f}%)",
        "category_counts": dict(cat_counts.most_common()),
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
