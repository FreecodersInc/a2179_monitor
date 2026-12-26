#!/usr/bin/env python3
"""Which CI steps a push needs (docs/ci.md, ADR-0026). stdlib only, prints shell `export` lines.

base = the last tested commit recorded in results/latest/result.json (or legacy results/*_*.json),
else HEAD~1. changed = git diff --name-only base HEAD.

  skip      every changed path is docs: docs/, experiments/, work/, reports/, results/, *.md.
            run.sh exits 0 before the venv, nothing is committed.
  music     every non-doc changed path is music/ or ci/requests/music_{generation,send,post}.json.
            run.sh runs ONLY the music step (+ optional music_send), no eval/report/tests.
  images    every non-doc changed path is images/ or ci/requests/image_{generation,send}.json.
            run.sh runs ONLY the image step, no eval/report/tests.
  report    every non-doc changed path is ci/requests/report.json.
            run.sh runs lint + the explicitly requested report steps and overwrites results/latest/.
  full      shared code changed: a2179/, ci/ (excluding ci/requests/), monitor.py, requirements*,
            targets/, eval/run_eval.py, eval/sweep.py, eval/plots.py, eval/embedders.json,
            eval/labeled.jsonl, tests/helpers.py, tests/__init__.py, tests/fixtures/.
            Full lint + tests (eval/report still runs ONLY when explicitly requested).
  targeted  anything else: lint + only the tests for the touched files + any touched step.
A2179_CI_MODE=full (repo variable) forces a full run. Nothing changed or git missing -> full.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = re.compile(r"^(docs/|experiments/|work/|reports/|results/)|\.md$")
MUSIC = re.compile(r"^(music/|ci/requests/music_(generation|send|post)\.json$)")
IMAGES = re.compile(r"^(images/|ci/requests/image_(generation|send)\.json$)")
ESP32 = re.compile(r"^(esp32/|ci/requests/esp32_experiment\.json$)")
ESP32_CI = re.compile(r"^ci/(select_steps\.py|run\.sh|run_experiments\.py)$")
REPORT_REQ = re.compile(r"^ci/requests/report\.json$")
SHARED = re.compile(r"^(a2179/|ci/(?!requests/)|monitor\.py$|requirements|targets/|tests/helpers\.py$|tests/__init__\.py$|"
                    r"tests/fixtures/|eval/(run_eval|sweep|plots)\.py$|eval/embedders\.json$|"
                    r"eval/labeled\.jsonl$|datasets/a2179_screen/(labeled|holdout)\.jsonl$)")
# experiment steps a touched path asks for (targeted mode)
STEPS = [(re.compile(r"^(eval|datasets)/de_jobs/|^eval/jobs_label\.py$"), {"targets", "review"}),
         (re.compile(r"^eval/(review_run)\.py$"), {"review"}),
         (re.compile(r"^eval/(candidates_.*|enrich\.py)"), {"eval", "sweep", "plots"})]


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def base_commit() -> str:
    tested = {p.stem.rsplit("_", 1)[-1] for p in (ROOT / "results").glob("*_*.json")}
    latest = ROOT / "results" / "latest" / "result.json"
    if latest.is_file():
        try:
            short = (json.loads(latest.read_text(encoding="utf-8")).get("commit") or {}).get("short")
            if short:
                tested.add(short)
        except (OSError, ValueError):
            pass
    try:
        for sha in git("rev-list", "--max-count=200", "HEAD~1").split():
            if sha[:7] in tested:
                return sha
        return git("rev-parse", "HEAD~1").strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def tests_for(paths) -> list[str]:
    mods = set()
    for p in paths:
        if p.startswith("tests/test_") and p.endswith(".py"):
            mods.add("tests." + Path(p).stem)
            continue
        stem = Path(p).stem
        for t in (ROOT / "tests").glob(f"test_{stem}*.py"):
            mods.add("tests." + t.stem)
        for t in (ROOT / "tests").glob("test_*.py"):   # tests that import the module by name
            try:
                if re.search(rf"\b(import|from)\s+[\w.]*\b{re.escape(stem)}\b", t.read_text(encoding="utf-8")):
                    mods.add("tests." + t.stem)
            except OSError:
                pass
    return sorted(mods)


def tip_changed() -> list[str]:
    try:
        return git("diff", "--name-only", "HEAD~1", "HEAD").splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def decide(changed: list[str], forced: str = "", tip: list[str] | None = None) -> dict:
    if forced == "full" or not changed:
        return {"mode": "full", "tests": [], "steps": [], "why": "forced" if forced else "no diff, run everything"}
    code = [p for p in changed if not DOCS.search(p)]
    if not code:
        return {"mode": "skip", "tests": [], "steps": [], "why": "docs only"}
    if all(MUSIC.search(p) for p in code):
        return {"mode": "music", "tests": [], "steps": ["music"], "why": "music only: " + ", ".join(code[:5])}
    if all(IMAGES.search(p) for p in code):
        return {"mode": "images", "tests": [], "steps": ["images"], "why": "images only: " + ", ".join(code[:5])}
    # The recorded test base can be far behind HEAD, so a later esp32-only tip would
    # otherwise be classified as full because older shared CI files are still in that diff.
    # Judge the tip commit itself: esp32 files, its request card, and the CI wiring for it.
    tip_code = [p for p in (tip or []) if not DOCS.search(p)]
    if tip_code and any(ESP32.search(p) for p in tip_code) and all(ESP32.search(p) or ESP32_CI.search(p) for p in tip_code):
        return {"mode": "esp32", "tests": [], "steps": ["esp32"], "why": "esp32 tip: " + ", ".join(tip_code[:5])}
    if all(REPORT_REQ.search(p) for p in code):
        return {"mode": "report", "tests": [], "steps": ["report"], "why": "report request: " + ", ".join(code[:5])}
    shared = [p for p in code if SHARED.search(p)]
    if shared:
        return {"mode": "full", "tests": [], "steps": [], "why": "shared code: " + ", ".join(shared[:5])}
    steps = set()
    for p in code:
        for rx, s in STEPS:
            if rx.search(p):
                steps |= s
    return {"mode": "targeted", "tests": tests_for(code), "steps": sorted(steps), "why": ", ".join(code[:8])}


def main(argv=None):
    forced = (os.environ.get("A2179_CI_MODE") or "").strip().lower()
    base = base_commit()
    try:
        changed = git("diff", "--name-only", base, "HEAD").splitlines() if base else []
    except (subprocess.CalledProcessError, FileNotFoundError):
        changed = []
    d = decide(changed, forced=forced, tip=tip_changed())
    q = lambda s: "'" + str(s).replace("'", "'\"'\"'") + "'"
    print(f"export A2179_CI_SELECT_MODE={q(d['mode'])}")
    print(f"export A2179_CI_SELECT_TESTS={q(' '.join(d['tests']))}")
    print(f"export A2179_CI_SELECT_STEPS={q(','.join(d['steps']))}")
    print(f"export A2179_CI_SELECT_BASE={q(base[:7])}")
    print(f"export A2179_CI_SELECT_WHY={q(d['why'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
