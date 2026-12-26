#!/usr/bin/env python3
"""Collect A2179TRACE lines from an ESP32 UART log.

Trace line format (version 1):
  A2179TRACE {"v":1,"seq":1,"t_us":123,"src":"fw","event":"hello","msg":"hello world"}

Writes trace.jsonl and summary.json. Exit 0 when hello world and a GPIO 2 blink
(at least one level 1 and one level 0) are present.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PREFIX = "A2179TRACE "


def parse_lines(text: str, source_hint: str | None = None) -> tuple[list[dict], list[str]]:
    events: list[dict] = []
    plain: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        idx = line.find(PREFIX)
        if idx < 0:
            plain.append(raw.rstrip("\r"))
            continue
        payload = line[idx + len(PREFIX):].strip()
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            events.append({"parse_error": True, "raw": line})
            continue
        if not isinstance(obj, dict):
            events.append({"parse_error": True, "raw": line})
            continue
        if source_hint and "src" not in obj:
            obj["src"] = source_hint
        events.append(obj)
    return events, plain


def verdict(events: list[dict], plain: list[str], min_blink_cycles: int = 1) -> dict:
    good = [e for e in events if not e.get("parse_error")]
    hello = any(e.get("event") == "hello" for e in good) or any(
        "Hello world from a2179 esp32" in line for line in plain
    )
    levels = [
        e.get("level")
        for e in good
        if e.get("event") == "gpio" and int(e.get("pin", -1)) == 2
    ]
    blink_cycles = sum(1 for e in good if e.get("event") == "blink")
    saw_on = 1 in levels or "1" in levels
    saw_off = 0 in levels or "0" in levels
    blink = saw_on and saw_off and blink_cycles >= min_blink_cycles
    parse_errors = sum(1 for e in events if e.get("parse_error"))
    ok = bool(hello and blink and parse_errors == 0)
    return {
        "ok": ok,
        "hello": bool(hello),
        "blink": bool(blink),
        "gpio_on": bool(saw_on),
        "gpio_off": bool(saw_off),
        "blink_cycles": blink_cycles,
        "trace_events": len(good),
        "parse_errors": parse_errors,
        "plain_lines": len(plain),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uart", required=True, help="UART log captured from QEMU or Wokwi")
    ap.add_argument("--extra", action="append", default=[], help="Additional log with A2179TRACE lines")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-blink-cycles", type=int, default=1)
    ap.add_argument("--summary-json", default=None)
    a = ap.parse_args(argv)

    uart = Path(a.uart).expanduser()
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if not uart.is_file():
        summary = {"ok": False, "error": f"uart log missing: {uart}"}
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return 1

    text = uart.read_text(encoding="utf-8", errors="replace")
    events, plain = parse_lines(text)
    for extra in a.extra:
        p = Path(extra).expanduser()
        if p.is_file():
            more, _ = parse_lines(p.read_text(encoding="utf-8", errors="replace"))
            events.extend(more)

    (out / "trace.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
        encoding="utf-8",
    )
    summary = verdict(events, plain, a.min_blink_cycles)
    summary["uart"] = str(uart)
    summary["uart_excerpt"] = text[-1500:]
    qlog = out / "qemu.log"
    if qlog.is_file():
        summary["qemu_log_excerpt"] = qlog.read_text(encoding="utf-8", errors="replace")[-1500:]
    summary["trace_jsonl"] = str(out / "trace.jsonl")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if a.summary_json:
        Path(a.summary_json).expanduser().write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
