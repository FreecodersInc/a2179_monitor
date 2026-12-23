#!/usr/bin/env python3
"""One source of truth for statuses: experiments/HYPOTHESES.md, the `| вердикты |` line of each EXP record,
the header of each work/T-*.md, EXP header commits/paths, and datasets/manifest.json.
Generates work/STATUS.md and the status block of reports/PROJECT_REPORT.md.

  python3 eval/status_check.py --write   # regenerate after editing statuses
  python3 eval/status_check.py --check   # CI (tests/test_status_sync.py): exit 1 on any divergence
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HYP = ROOT / "experiments" / "HYPOTHESES.md"
STATUS = ROOT / "work" / "STATUS.md"
REPORT = ROOT / "reports" / "PROJECT_REPORT.md"
BEGIN, END = "<!-- status:begin (eval/status_check.py --write) -->", "<!-- status:end -->"

CHECKED = ("accepted", "refuted", "mixed", "partial", "inconclusive")
OPEN = ("waiting", "blocked", "proposed", "planned")
H_TOKENS = CHECKED + OPEN
INACTIVE_EXP_TOKENS = ("superseded", "rolled_back")
EXP_TOKENS = ("done", "in progress", "waiting", "blocked", "planned") + INACTIVE_EXP_TOKENS
T_TOKENS = ("done", "review", "partial", "waiting", "blocked", "todo")

REPO_PATH_PREFIXES = (
    "eval/", "datasets/", "results/", "reports/", "docs/",
    "src/", "experiments/", "targets/", "work/", "a2179/", "ci/", "tests/",
)
PATH_FIELDS = ("код (commit)", "код", "данные", "данные до", "данные после", "артефакты", "базовый прогон")
UNCOMMITTED_MARKERS = ("не коммитил", "superseded", "историческ", "локальн")


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def field(text, name):
    m = re.search(rf"^\| {re.escape(name)} \|(.*)\|\s*$", text, re.M)
    return m.group(1).strip() if m else None


def parse_verdicts(raw):
    """Parse verdict entries from `| вердикты |` or `| вердикт |`.

    Supports both plain `H-45 refuted` and prose/backtick forms like
    `H-55 `partial`` or `H-55 остаётся `partial` (...)`.
    """
    if not raw:
        return []
    # Strip parenthetical explanations so mentions inside (...) don't pollute verdicts
    cleaned = re.sub(r"\([^()]*\)", " ", raw)
    out = []
    tokens_pat = "|".join(H_TOKENS)
    # Find each H-XX followed (before next H-XX or comma/semicolon) by a token or word
    matches = list(re.finditer(r"\b(H-\d\d)\b", cleaned))
    for i, m in enumerate(matches):
        h = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        seg = cleaned[start:end]
        # Cut at comma/semicolon to stay within this hypothesis clause
        seg = re.split(r"[,;]", seg, maxsplit=1)[0]
        # First try known H_TOKENS (with optional backticks)
        tm = re.search(rf"`?\b({tokens_pat})\b`?", seg)
        if tm:
            out.append((h, tm.group(1)))
            continue
        # Otherwise capture the immediate next ASCII word (so invalid tokens still get caught)
        wm = re.search(r"^\s*`?([A-Za-z_]+)`?", seg)
        if wm:
            out.append((h, wm.group(1)))
    return out


def _expand_braces(path_str):
    m = re.search(r"\{([^{}]+)\}", path_str)
    if not m:
        return [path_str]
    prefix, suffix = path_str[:m.start()], path_str[m.end():]
    out = []
    for opt in m.group(1).split(","):
        out.extend(_expand_braces(prefix + opt.strip() + suffix))
    return out


def _extract_header_paths(val):
    """Extract repo-relative paths from backticks and markdown links in a header field value."""
    paths = []
    # Backtick spans (take first token if a CLI command like `eval/nested_cv.py --target de_jobs`)
    for span in re.findall(r"`([^`]+)`", val):
        tok = span.strip().split()[0].rstrip(".,;:)")
        if tok.startswith(REPO_PATH_PREFIXES):
            paths.append(tok)
    # Markdown links [text](target)
    for target in re.findall(r"\]\(([^)\s]+)\)", val):
        if target.startswith(("http://", "https://", "#")):
            continue
        norm = target
        while norm.startswith("../"):
            norm = norm[3:]
        if norm.startswith(REPO_PATH_PREFIXES):
            paths.append(norm)
    return paths


def _check_git_commits(root, shas):
    """Return set of SHAs that are NOT valid git commits in root."""
    if not shas or not (root / ".git").exists():
        return set()
    uniq = sorted(set(shas))
    proc = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch-check=%(objectname) %(objecttype)"],
        input="\n".join(uniq) + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return set()
    bad = set()
    for sha, line in zip(uniq, proc.stdout.splitlines()):
        parts = line.strip().split()
        if len(parts) < 2 or parts[1] != "commit":
            bad.add(sha)
    return bad


def load(root=ROOT):
    hyp = (root / "experiments" / "HYPOTHESES.md").read_text(encoding="utf-8")
    main, final = {}, {}
    part = hyp.split("## Итог и решение по каждой гипотезе", 1)
    for line in part[0].splitlines():
        if re.match(r"\| H-\d\d \|", line):
            c = cells(line)
            m = re.match(r"`(\w+)`", c[5])
            main[c[0]] = m.group(1) if m else c[5][:30]
    if len(part) == 2:
        for line in part[1].split("\n## ", 1)[0].splitlines():
            if re.match(r"\| H-\d\d \|", line):
                c = cells(line)
                final[c[0]] = {
                    "status": c[1],
                    "exp": [e.strip() for e in c[2].split(",") if e.strip() and e.strip() not in ("–", "-")],
                    "result": c[3],
                    "decision": c[4],
                }
    exps = {}
    for f in sorted((root / "experiments").glob("EXP-*.md")):
        t = f.read_text(encoding="utf-8")
        st = field(t, "статус") or ""
        if st.startswith(INACTIVE_EXP_TOKENS):
            continue
        verdict_raw = field(t, "вердикты")
        if verdict_raw is None:
            verdict_raw = field(t, "вердикт")
        verdicts = parse_verdicts(verdict_raw or "")
        exps[f.name[:7]] = {
            "status": st,
            "verdicts": verdicts,
            "title": t.splitlines()[0].lstrip("# ").strip(),
            "file": f.name,
        }
    tasks = {}
    for f in sorted((root / "work").glob("T-0*.md")):
        t = f.read_text(encoding="utf-8")
        tasks[f.name[:5]] = {
            "status": field(t, "статус") or "",
            "exp": [e.strip() for e in (field(t, "эксперименты") or "").split(",") if e.strip()],
            "cond": field(t, "условие"),
            "title": t.splitlines()[0].lstrip("# ").strip(),
            "file": f.name,
        }
    return main, final, exps, tasks


def _check_hypotheses_doc(root, main, final, active_exps):
    out = []
    hyp = (root / "experiments" / "HYPOTHESES.md").read_text(encoding="utf-8")
    part = hyp.split("## Итог и решение по каждой гипотезе", 1)
    top_text = part[0]

    # 1. Check prose summary counts on the `**Состояние...**` line (line 3)
    prose_line = next((l for l in top_text.splitlines()[:10] if "Из " in l and "гипотез проверено" in l), None)
    if prose_line is not None:
        m = re.search(r"Из\s+(\d+)\s+гипотез\s+проверено\s+(\d+):\s*([^.]+)\.\s*Не проверены\s+(\d+):\s*([^.]+)\.", prose_line)
        if not m:
            out.append("HYPOTHESES.md: не удалось разобрать сводку счётчиков в шапке")
        else:
            p_total, p_checked, p_chk_str, p_open, p_open_str = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), m.group(5)
            real_total = len(main)
            real_checked = sum(v in CHECKED for v in main.values())
            real_open = sum(v in OPEN for v in main.values())
            if p_total != real_total:
                out.append(f"HYPOTHESES.md: в шапке всего {p_total} гипотез, в таблице {real_total}")
            if p_checked != real_checked:
                out.append(f"HYPOTHESES.md: в шапке проверено {p_checked}, в таблице {real_checked}")
            if p_open != real_open:
                out.append(f"HYPOTHESES.md: в шапке не проверены {p_open}, в таблице {real_open}")
            prose_counts = {tok: int(n) for tok, n in re.findall(r"\b([a-z]+)\s+(\d+)\b", p_chk_str + ", " + p_open_str)}
            for tok in H_TOKENS:
                real_n = sum(v == tok for v in main.values())
                prose_n = prose_counts.get(tok, 0)
                if prose_n != real_n:
                    out.append(f"HYPOTHESES.md: в шапке {tok} {prose_n}, в таблице {real_n}")

    # 2. Check section heading H-XX…H-YY ranges against actual H-* rows in each section
    cur_heading = None
    cur_range = None
    cur_rows = []
    def flush_section():
        if cur_heading and cur_range and cur_rows:
            lo, hi = cur_range
            if cur_rows[0] != lo or cur_rows[-1] != hi:
                out.append(f"HYPOTHESES.md: заголовок «{cur_heading}» заявляет {lo}…{hi}, а в таблице {cur_rows[0]}…{cur_rows[-1]}")
    for line in top_text.splitlines():
        if line.startswith("## "):
            flush_section()
            cur_heading = line[3:].strip()
            rm = re.search(r"\((H-\d\d)[…\-–.]+(H-\d\d)\)", cur_heading)
            cur_range = (rm.group(1), rm.group(2)) if rm else None
            cur_rows = []
        elif re.match(r"\| H-\d\d \|", line):
            cur_rows.append(cells(line)[0])
    flush_section()

    # 3. Check exact top-vs-bottom EXP-* list parity for every hypothesis
    for line in top_text.splitlines():
        if not re.match(r"\| H-\d\d \|", line):
            continue
        c = cells(line)
        h = c[0]
        top_exps = sorted(set(re.findall(r"EXP-\d{3}", c[5]) + re.findall(r"EXP-\d{3}", c[6] if len(c) > 6 else "")))
        if h in final:
            bot_exps = sorted(set(e for e in final[h]["exp"] if re.match(r"^EXP-\d{3}$", e)))
            if top_exps != bot_exps:
                out.append(f"{h}: список EXP в верхней таблице ({', '.join(top_exps) or '–'}) расходится с итогами ({', '.join(bot_exps) or '–'})")

    # 4. Check no active EXP-NNN is orphaned from HYPOTHESES.md
    mentioned = set(re.findall(r"EXP-\d{3}", hyp))
    for eid in sorted(active_exps):
        if eid not in mentioned:
            out.append(f"{eid}: не упомянут в experiments/HYPOTHESES.md")

    return out


def _check_exp_headers(root):
    out = []
    seen_active = {}
    shas_to_verify = []
    has_repo_tree = (root / "eval").is_dir()

    for f in sorted((root / "experiments").glob("EXP-*.md")):
        t = f.read_text(encoding="utf-8")
        eid = f.name[:7]
        st = field(t, "статус") or ""
        is_inactive = st.startswith(INACTIVE_EXP_TOKENS)
        is_blocked = st.startswith(("blocked", "planned"))

        if not any(st.startswith(tok) for tok in EXP_TOKENS):
            out.append(f"{f.name}: статус «{st[:40]}» не начинается с {EXP_TOKENS}")

        if not is_inactive:
            if eid in seen_active:
                out.append(f"{eid}: дубликат активной записи ({seen_active[eid]} и {f.name})")
            else:
                seen_active[eid] = f.name

        # Commit hash check in `код (commit)` or `код`
        kod_val = field(t, "код (commit)")
        if kod_val is None:
            kod_val = field(t, "код")
        if kod_val is None:
            out.append(f"{f.name}: нет поля «код (commit)» / «код» в шапке")
        else:
            kod_no_urls = re.sub(r"https?://\S+", " ", kod_val)
            shas = [s for s in re.findall(r"\b[0-9a-f]{7,40}\b", kod_no_urls) if not (s.isdigit() and len(s) >= 9)]
            if not shas:
                out.append(f"{f.name}: нет commit hash в поле «код»")
            else:
                for sha in shas:
                    shas_to_verify.append((f.name, sha))

        # Path check in header fields (when full repo tree is present)
        if has_repo_tree:
            for pname in PATH_FIELDS:
                val = field(t, pname)
                if not val:
                    continue
                if is_blocked and pname == "артефакты":
                    continue
                if any(marker in val.lower() for marker in UNCOMMITTED_MARKERS):
                    continue
                # Check for unresolved <...> placeholders in paths
                if re.search(r"(?:eval|datasets|results|reports)/[^\s`)]*<[^>]+>", val):
                    out.append(f"{f.name}: неподставленный плейсхолдер в «{pname}»: {val[:80]}")
                    continue
                for raw_p in _extract_header_paths(val):
                    if "<" in raw_p:
                        out.append(f"{f.name}: шаблонный/битый путь в «{pname}»: {raw_p}")
                        continue
                    for expanded in _expand_braces(raw_p):
                        # Legacy per-run results/<YYYY-MM-DD>_<sha> folders were purged in favor of results/latest/.
                        if re.match(r"^results/\d{4}-\d{2}-\d{2}_[0-9a-f]+", expanded):
                            continue
                        if "*" in expanded:
                            if not any(root.glob(expanded)):
                                out.append(f"{f.name}: glob в «{pname}» не дал совпадений на диске: {expanded}")
                        elif not (root / expanded).exists():
                            out.append(f"{f.name}: путь в «{pname}» не найден на диске: {expanded}")

    bad_shas = _check_git_commits(root, [sha for _, sha in shas_to_verify])
    for fname, sha in shas_to_verify:
        if sha in bad_shas:
            out.append(f"{fname}: commit hash «{sha}» не найден в git")

    return out


def _check_manifest(root):
    out = []
    mpath = root / "datasets" / "manifest.json"
    if not mpath.is_file():
        return out
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"datasets/manifest.json: невалидный JSON ({exc})"]

    for entry in manifest.get("datasets", []):
        rel = entry.get("path", "")
        p = root / rel
        if not p.is_file():
            out.append(f"manifest.json: отсутствует файл {rel}")
            continue
        raw_bytes = p.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha != entry.get("sha256"):
            out.append(f"manifest.json: sha256 не совпадает для {rel}")
        rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        if len(rows) != entry.get("rows"):
            out.append(f"manifest.json: rows={entry.get('rows')} для {rel}, на диске {len(rows)}")
        if entry.get("positives") is not None:
            pos = sum(1 for r in rows if r.get("label") in (1, True, "1"))
            if pos != entry["positives"]:
                out.append(f"manifest.json: positives={entry['positives']} для {rel}, на диске {pos}")
        expected_lv = entry.get("label_version")
        if expected_lv is not None:
            bad_lv = sum(1 for r in rows if r.get("label_version") != expected_lv)
            if bad_lv:
                out.append(f"manifest.json: у {bad_lv} строк в {rel} label_version != {expected_lv!r}")

    for target, entries in manifest.get("dense_scores", {}).items():
        for entry in entries:
            rel = entry.get("path", "")
            p = root / rel
            if not p.is_file():
                out.append(f"manifest.json: отсутствует dense_scores {rel}")
                continue
            raw_bytes = p.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if sha != entry.get("sha256"):
                out.append(f"manifest.json: sha256 не совпадает для {rel}")
            nrows = sum(1 for line in raw_bytes.decode("utf-8").splitlines() if line.strip())
            if nrows != entry.get("rows"):
                out.append(f"manifest.json: rows={entry.get('rows')} для {rel}, на диске {nrows}")

    return out


def problems(root=ROOT):
    main, final, exps, tasks = load(root)
    out = []
    out.extend(_check_exp_headers(root))
    for e, x in exps.items():
        for h, v in x["verdicts"]:
            if v not in H_TOKENS:
                out.append(f"{e}: вердикт {h} {v} не из {H_TOKENS}")
            if v in CHECKED and not x["status"].startswith(("done", "in progress")):
                out.append(f"{e}: вердикт {h} {v}, а статус записи «{x['status'][:30]}»")
    latest = {}
    for e in sorted(exps):
        for h, v in exps[e]["verdicts"]:
            latest[h] = (e, v)
    for h in sorted(set(main) | set(final)):
        tok = main.get(h)
        if tok not in H_TOKENS:
            out.append(f"{h}: статус в таблице гипотез «{tok}» не из {H_TOKENS}")
        f = final.get(h)
        if f is None:
            out.append(f"{h}: нет строки в «Итог и решение по каждой гипотезе»")
            continue
        if f["status"] != tok:
            out.append(f"{h}: в таблице гипотез {tok}, в итогах {f['status']}")
        for e in f["exp"]:
            if e.startswith("EXP-") and e not in exps:
                out.append(f"{h}: ссылка на несуществующую {e}")
        if h in latest:
            e, v = latest[h]
            if v != tok:
                out.append(f"{h}: последний вердикт {e} говорит {v}, а в гипотезах {tok}")
            if e not in f["exp"]:
                out.append(f"{h}: {e} с вердиктом нет в колонке EXP итогов")
        elif tok in CHECKED:
            out.append(f"{h}: статус {tok}, но ни в одной EXP нет строки «вердикты» с {h}")
        if tok in CHECKED:
            if not re.search(r"\d", f["result"]):
                out.append(f"{h}: проверена, но вывод без чисел")
            if not f["decision"]:
                out.append(f"{h}: проверена, но нет решения для приложения")
        elif not f["decision"]:
            out.append(f"{h}: не проверена и нет условия закрытия")
    out.extend(_check_hypotheses_doc(root, main, final, exps))
    for t, x in tasks.items():
        if x["status"] not in T_TOKENS:
            out.append(f"{t}: статус «{x['status']}» не из {T_TOKENS}")
        if x["cond"] is None:
            out.append(f"{t}: нет строки «условие»")
        elif x["status"] not in ("done", "todo") and not x["cond"]:
            out.append(f"{t}: статус {x['status']}, а условие пустое")
        for e in x["exp"]:
            if e not in exps:
                out.append(f"{t}: ссылка на несуществующую {e}")
            elif x["status"] == "done" and exps[e]["status"].startswith("planned"):
                out.append(f"{t}: done, но {e} ещё planned")
    out.extend(_check_manifest(root))
    return out


def counts(d, tokens):
    return ", ".join(f"{tok} {sum(v == tok for v in d)}" for tok in tokens if any(v == tok for v in d))


def status_md(root=ROOT):
    main, final, exps, tasks = load(root)
    lines = ["# Статус гипотез и задач", "",
             "Файл генерирует `python3 eval/status_check.py --write` из `experiments/HYPOTHESES.md` (таблица итогов), строк `| вердикты |` в `experiments/EXP-*.md` и шапок `work/T-*.md`. Руками не править, CI падает, если он разошёлся с источниками (`tests/test_status_sync.py`).", "",
             f"Гипотезы: {counts(main.values(), H_TOKENS)}. Задачи: {counts([t['status'] for t in tasks.values()], T_TOKENS)}.", "",
             "## Гипотезы", "| id | статус | где | вывод | решение для приложения или что нужно, чтобы закрыть |", "|---|---|---|---|---|"]
    for h in sorted(final):
        f = final[h]
        st = f"**{f['status']}**" if f["status"] in CHECKED else f["status"]
        lines.append(f"| {h} | {st} | {', '.join(f['exp']) or '–'} | {f['result'] or '–'} | {f['decision'] or '–'} |")
    lines += ["", "## Задачи", "| id | статус | эксперименты | что осталось |", "|---|---|---|---|"]
    for t, x in tasks.items():
        lines.append(f"| [{t}]({x['file']}) | {x['status']} | {', '.join(x['exp']) or '–'} | {x['cond'] or '–'} |")
    return "\n".join(lines) + "\n"


def report_block(root=ROOT):
    main, final, exps, tasks = load(root)
    rows = ["| id | статус | вывод | что меняет в приложении |", "|---|---|---|---|"]
    for h in sorted(final):
        f = final[h]
        if f["status"] in CHECKED:
            rows.append(f"| {h} | {f['status']} | {f['result']} | {f['decision']} |")
    wait = [h for h in sorted(final) if final[h]["status"] in OPEN]
    return "\n".join([BEGIN, f"Проверено {sum(final[h]['status'] in CHECKED for h in final)} гипотез из {len(final)}: {counts(main.values(), CHECKED)}. "
                      f"Не проверены ({counts(main.values(), OPEN)}): {', '.join(wait)}, условия в [`work/STATUS.md`](../work/STATUS.md).", "", *rows, END])


def report_text(root=ROOT):
    t = (root / "reports" / "PROJECT_REPORT.md").read_text(encoding="utf-8")
    if BEGIN not in t:
        return t
    a, rest = t.split(BEGIN, 1)
    return a + report_block(root) + rest.split(END, 1)[1]


def stale(root=ROOT):
    out = []
    if (root / "work" / "STATUS.md").read_text(encoding="utf-8") != status_md(root):
        out.append("work/STATUS.md устарел: python3 eval/status_check.py --write")
    t = (root / "reports" / "PROJECT_REPORT.md").read_text(encoding="utf-8")
    if BEGIN not in t:
        out.append("reports/PROJECT_REPORT.md: нет блока статусов")
    elif t != report_text(root):
        out.append("reports/PROJECT_REPORT.md: блок статусов устарел: python3 eval/status_check.py --write")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    errs = problems()
    if a.write and not errs:
        STATUS.write_text(status_md(), encoding="utf-8")
        REPORT.write_text(report_text(), encoding="utf-8")
    errs += stale()
    for e in errs:
        print(e)
    print(f"status_check: {len(errs)} problems")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
