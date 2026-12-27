#!/usr/bin/env python3
"""Collect and validate A2179TRACE lines from an ESP32 Handheld OS UART log.

Writes trace.jsonl and summary.json. Exit 0 when hello world, GPIO 2 blink,
and Handheld OS subsystem checks (peripherals, sensors, rotary encoder, e-ink
frames, Wi-Fi/BLE app downloads, OTA self-update, power-saving transitions)
all pass with zero parse errors.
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


PERIPH_NAMES = [
    "epd", "pwr_mon", "pressure", "accel", "mag", "nfc", "ext_flash",
    "psram", "gps", "buttons", "encoder", "wifi", "ble",
    "gyro", "rtc", "humidity", "haptic",
]


def periph_matrix(events: list[dict]) -> dict:
    """Per-peripheral PASS/FAIL from periph_check events."""
    rows = {}
    for e in events:
        if e.get("event") == "periph_check" and not e.get("parse_error"):
            rows[str(e.get("name"))] = e
    matrix = {}
    for name in PERIPH_NAMES:
        e = rows.get(name)
        matrix[name] = {
            "result": e.get("result", "MISSING") if e else "MISSING",
            "bus": e.get("bus") if e else None,
            "backend": e.get("backend") if e else None,
            "txns": e.get("txns") if e else None,
        }
    summaries = [e for e in events if e.get("event") == "periph_check_summary" and not e.get("parse_error")]
    ok = all(matrix[n]["result"] == "PASS" for n in PERIPH_NAMES) and bool(summaries) and summaries[-1].get("result") == "PASS"
    return {"periph_check_ok": ok, "periph_matrix": matrix}


def verdict(events: list[dict], plain: list[str], min_blink_cycles: int = 1, require_os: bool = True, require_periph: bool = False) -> dict:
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

    # Handheld OS subsystem checks
    periph_init = any(e.get("event") == "periph_init" and int(e.get("count", 0)) >= 13 for e in good)
    sensors_ok = any(
        e.get("event") == "sensors_snapshot" and e.get("gps_fix") is True and e.get("nfc_tag") is True
        for e in good
    )
    encoder_ok = any(e.get("event") == "input_encoder" for e in good)
    epd_frames = sum(1 for e in good if e.get("event") == "epd_frame" and e.get("rle"))
    dl_transports = {
        e.get("transport") for e in good
        if e.get("event") == "app_dl_complete" and e.get("verified") is True
    }
    app_dl_ok = {"wifi", "ble"}.issubset(dl_transports)
    ota_ok = any(e.get("event") == "ota_confirm" and e.get("confirmed") is True for e in good)
    power_modes = {e.get("mode") for e in good if e.get("event") == "power_mode"}
    power_ok = {"LOW_POWER", "DEEP_SLEEP", "ACTIVE"}.issubset(power_modes)
    os_ready = any(e.get("event") == "os_ready" for e in good)

    os_ok = bool(periph_init and sensors_ok and encoder_ok and epd_frames >= 2 and app_dl_ok and ota_ok and power_ok and os_ready)
    pm = periph_matrix(events)
    ok = bool(hello and blink and parse_errors == 0 and (os_ok if require_os else True))
    if require_periph:
        ok = ok and pm["periph_check_ok"]
    return {
        **pm,
        "ok": ok,
        "hello": bool(hello),
        "blink": bool(blink),
        "gpio_on": bool(saw_on),
        "gpio_off": bool(saw_off),
        "blink_cycles": blink_cycles,
        "os_ok": os_ok,
        "periph_init": periph_init,
        "sensors_ok": sensors_ok,
        "encoder_ok": encoder_ok,
        "epd_frames": epd_frames,
        "app_dl_transports": sorted(dl_transports),
        "ota_ok": ota_ok,
        "power_modes": sorted(power_modes),
        "os_ready": os_ready,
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
    ap.add_argument("--no-require-os", action="store_true", help="Only require legacy blink+hello checks")
    ap.add_argument("--summary-json", default=None)
    ap.add_argument("--require-periph-check", action="store_true",
                    help="Fail unless all 17 peripherals report PASS in periph_check events")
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
    summary = verdict(events, plain, a.min_blink_cycles, require_os=not a.no_require_os,
                      require_periph=a.require_periph_check)
    matrix = summary.get("periph_matrix") or {}
    if any(v.get("result") != "MISSING" for v in matrix.values()):
        print("peripheral communication matrix:")
        for name in PERIPH_NAMES:
            v = matrix[name]
            print(f"  {name:<10} {str(v['bus']):<9} {v['result']:<8} txns={v['txns']}")
        print(f"  periph_check_ok={summary['periph_check_ok']}")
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
