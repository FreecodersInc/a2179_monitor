#!/usr/bin/env python3
"""Scripted check runner for the long-lived ESP32 Handheld OS QEMU session.

Feeds external events (buttons, encoder, pressure, accel, mag, gyro, DS3231 RTC,
SHT40 humidity, DRV2605L vibration, battery, GPS, NFC) into the unified control
channel, reads UART trace acks and rendered 296x128 EPD frames, compares expected
state transitions & frame changes, and writes session_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import epd_viewer    # noqa: E402
import qemu_session  # noqa: E402


def default_scenario() -> list[dict]:
    return [
        {"name": "ping", "cmd": "ping", "expect": {"ok": True, "pong": True}},
        {"name": "open_sensors", "cmd": "btn action", "expect": {"ok": True, "screen": "SENSORS"}, "expect_frame_change": True},
        {"name": "set_pressure", "cmd": "pressure 98500 1850", "expect": {"ok": True}, "approx": {"pressure_pa": [98500, 10], "temp_cc": [1850, 10]}, "expect_frame_change": True},
        {"name": "set_accel", "cmd": "accel 240 -120 960", "expect": {"ok": True, "ax": 240, "ay": -120, "az": 960}, "expect_frame_change": True},
        {"name": "set_mag", "cmd": "mag 0 300 -150", "expect": {"ok": True, "hdg": 90}, "expect_frame_change": True},
        {"name": "set_gyro", "cmd": "gyro 120 -45 30", "expect": {"ok": True}, "approx": {"gx": [120, 2], "gy": [-45, 2], "gz": [30, 2]}, "expect_frame_change": True},
        {"name": "set_rtc", "cmd": "rtc 2027-01-15 08:45:12 1", "expect": {"ok": True, "time": "2027-01-15T08:45:12", "vbat_ok": True}, "expect_frame_change": True},
        {"name": "set_humidity", "cmd": "humidity 6250 2310", "expect": {"ok": True}, "approx": {"rh_cc": [6250, 10], "temp_cc": [2310, 10]}, "expect_frame_change": True},
        {"name": "trigger_vibrate", "cmd": "vibrate 47", "expect": {"ok": True, "effect": 47}, "min": {"triggers": 1}, "expect_frame_change": True},
        {"name": "set_battery", "cmd": "battery 3720 -180 1", "expect": {"ok": True, "vbat_mv": 3720, "ma": -180, "charging": True}, "approx": {"ina_mv": [3720, 8], "ina_ma": [-180, 2]}, "expect_frame_change": True},
        {"name": "set_gps_paris", "cmd": "gps fix 48.8566 2.3522 35.0 11", "expect": {"ok": True, "fix_valid": True, "sats": 11}, "approx": {"lat_e6": [48856600, 300], "lon_e6": [2352200, 300]}, "expect_frame_change": True},
        {"name": "set_nfc_tag", "cmd": "nfc DEADBEEF", "expect": {"ok": True, "tag_present": True, "uid": "DEADBEEF"}, "expect_frame_change": True},
        {"name": "clear_nfc_tag", "cmd": "nfc none", "expect": {"ok": True, "tag_present": False, "uid": ""}, "expect_frame_change": True},
        {"name": "restore_nfc_tag", "cmd": "nfc 04A2179F", "expect": {"ok": True, "tag_present": True, "uid": "04A2179F"}, "expect_frame_change": True},
        {"name": "back_home", "cmd": "btn back", "expect": {"ok": True, "screen": "HOME", "cursor": 0}, "expect_frame_change": True},
        {"name": "enc_scroll_1", "cmd": "enc 1", "expect": {"ok": True, "screen": "HOME", "cursor": 1, "delta": 1}, "expect_frame_change": True},
        {"name": "open_periph", "cmd": "btn action", "expect": {"ok": True, "screen": "PERIPHERALS"}, "expect_frame_change": True},
        {"name": "back_home_2", "cmd": "btn back", "expect": {"ok": True, "screen": "HOME"}, "expect_frame_change": True},
        {"name": "enc_to_apps_menu", "cmd": "enc 1", "expect": {"ok": True, "screen": "HOME", "cursor": 1}},
        {"name": "enc_to_apps_item", "cmd": "enc 1", "expect": {"ok": True, "screen": "HOME", "cursor": 2}, "expect_frame_change": True},
        {"name": "open_apps", "cmd": "btn action", "expect": {"ok": True, "screen": "APPS", "apps": 2}, "expect_frame_change": True},
        {"name": "live_dl_wifi", "cmd": "appdl wifi live_note 1.0.0 LIVE_NOTE_PAYLOAD", "expect": {"ok": True, "app_id": "live_note", "transport": "wifi", "apps": 3, "verified": True}, "expect_frame_change": True},
        {"name": "live_dl_ble", "cmd": "appdl ble live_ble 1.0.0 BLE_NOTE_PAYLOAD", "expect": {"ok": True, "app_id": "live_ble", "transport": "ble", "apps": 4, "verified": True}, "expect_frame_change": True},
        {"name": "wifi_off", "cmd": "periph wifi off", "expect": {"ok": True, "enabled": False}},
        {"name": "live_dl_wifi_refused", "cmd": "appdl wifi blocked 1.0.0 BLOCKED_PAYLOAD", "expect": {"ok": False, "error": "radio_disabled", "apps": 4}},
        {"name": "wifi_on", "cmd": "periph wifi on", "expect": {"ok": True, "enabled": True}},
        {"name": "flash_off", "cmd": "periph ext_flash off", "expect": {"ok": True, "enabled": False}},
        {"name": "live_dl_flash_refused", "cmd": "appdl ble blocked2 1.0.0 BLOCKED_PAYLOAD", "expect": {"ok": False, "error": "ext_flash_disabled", "apps": 4}},
        {"name": "flash_on", "cmd": "periph ext_flash on", "expect": {"ok": True, "enabled": True}},
        {"name": "bad_sha_refused", "cmd": "appdl wifi badsha 1.0.0 BADSHA_PAYLOAD 0000000000000000000000000000000000000000000000000000000000000000", "expect": {"ok": False, "error": "sha256_mismatch", "apps": 4}},
        {"name": "select_live_note", "cmd": "enc 2", "expect": {"ok": True, "screen": "APPS", "cursor": 2}, "expect_frame_change": True},
        {"name": "launch_selected_app", "cmd": "btn action", "expect": {"ok": True, "screen": "APPS", "running": 2, "apps": 4}, "expect_frame_change": True},
        {"name": "launch_by_index", "cmd": "applaunch 3", "expect": {"ok": True, "index": 3, "app_id": "live_ble", "running": 3, "verified": True}, "expect_frame_change": True},
        {"name": "back_home_3", "cmd": "btn back", "expect": {"ok": True, "screen": "HOME", "cursor": 0}, "expect_frame_change": True},
        {"name": "enc_to_ota_menu", "cmd": "enc 3", "expect": {"ok": True, "screen": "HOME", "cursor": 3}, "expect_frame_change": True},
        {"name": "open_ota", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA"}, "expect_frame_change": True},
        {"name": "ota_status_initial", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.1.0", "active_slot": 1, "state": "CONFIRMED", "updates": 1, "rollbacks": 0}},
        {"name": "ota_wifi_off", "cmd": "periph wifi off", "expect": {"ok": True, "enabled": False}},
        {"name": "ota_stage_wifi_refused", "cmd": "ota stage wifi 1.2.0 LIVE_OS_120_BIN", "expect": {"ok": False, "error": "radio_disabled"}},
        {"name": "ota_wifi_on", "cmd": "periph wifi on", "expect": {"ok": True, "enabled": True}},
        {"name": "ota_downgrade_refused", "cmd": "ota stage wifi 1.1.0 LIVE_OS_110_BIN", "expect": {"ok": False, "error": "version_not_newer"}},
        {"name": "ota_bad_sha_refused", "cmd": "ota stage wifi 1.2.0 LIVE_OS_120_BIN 0000000000000000000000000000000000000000000000000000000000000000", "expect": {"ok": False, "error": "sha256_mismatch"}},
        {"name": "ota_stage_120_wifi", "cmd": "ota stage wifi 1.2.0 LIVE_OS_120_SIGNED_IMAGE", "expect": {"ok": True, "staged_version": "1.2.0", "staged_slot": 0, "state": "STAGED", "verified": True}, "expect_frame_change": True},
        {"name": "ota_apply_via_ui", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA", "ota_version": "1.2.0", "ota_slot": 0, "ota_state": "PENDING_VERIFY"}, "expect_frame_change": True},
        {"name": "ota_select_rollback", "cmd": "enc 1", "expect": {"ok": True, "screen": "OTA", "cursor": 1}, "expect_frame_change": True},
        {"name": "ota_rollback_via_ui", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA", "ota_version": "1.1.0", "ota_slot": 1, "ota_state": "ROLLED_BACK"}, "expect_frame_change": True},
        {"name": "ota_stage_121_ble", "cmd": "ota stage ble 1.2.1 LIVE_OS_121_SIGNED_IMAGE", "expect": {"ok": True, "staged_version": "1.2.1", "staged_slot": 0, "state": "STAGED", "verified": True}, "expect_frame_change": True},
        {"name": "ota_reboot_121", "cmd": "ota reboot", "expect": {"ok": True, "running_version": "1.2.1", "active_slot": 0, "state": "PENDING_VERIFY"}, "expect_frame_change": True},
        {"name": "ota_confirm_via_ui", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA", "ota_version": "1.2.1", "ota_slot": 0, "ota_state": "CONFIRMED"}, "expect_frame_change": True},
        {"name": "ota_status_final", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.2.1", "active_slot": 0, "state": "CONFIRMED", "updates": 2, "rollbacks": 1}},
        {"name": "final_snapshot", "cmd": "state", "expect": {"ok": True, "screen": "OTA"}},
    ]


def check_step_result(step: dict, res: dict, prev_hash: str | None) -> tuple[bool, list[str], str | None]:
    ack = res["ack"]
    errors: list[str] = []
    for k, v in step.get("expect", {}).items():
        if ack.get(k) != v:
            errors.append(f"{k}={ack.get(k)!r} != expected {v!r}")
    for k, (target, tol) in step.get("approx", {}).items():
        actual = ack.get(k)
        if actual is None or abs(float(actual) - float(target)) > float(tol):
            errors.append(f"{k}={actual!r} not within {tol} of {target}")
    for k, lo in step.get("min", {}).items():
        actual = ack.get(k)
        if actual is None or float(actual) < float(lo):
            errors.append(f"{k}={actual!r} < min {lo}")

    cur_frame = res.get("latest_frame")
    cur_hash = cur_frame["sha256"] if cur_frame else prev_hash
    if step.get("expect_frame_change"):
        if not res.get("new_frames"):
            errors.append("no new epd_frame emitted")
        elif prev_hash is not None and cur_hash == prev_hash:
            errors.append(f"epd_frame unchanged ({cur_hash})")
    return (len(errors) == 0), errors, cur_hash


def run_scenario(sess, steps: list[dict], save_pbm_dir: Path | None = None) -> dict:
    results = []
    prev_hash = sess.latest_frame["sha256"] if sess.latest_frame else None
    all_ok = True
    for idx, step in enumerate(steps, 1):
        res = sess.send(step["cmd"], timeout=float(step.get("timeout", 10.0)))
        ok, errs, cur_hash = check_step_result(step, res, prev_hash)
        if not ok:
            all_ok = False
        results.append({
            "step": idx,
            "name": step.get("name", step["cmd"]),
            "cmd": step["cmd"],
            "ok": ok,
            "errors": errs,
            "frame_sha256": cur_hash,
            "screen": res["ack"].get("screen"),
        })
        prev_hash = cur_hash

    still_alive = sess.is_alive()
    if not still_alive:
        all_ok = False

    if save_pbm_dir is not None:
        save_pbm_dir.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(sess.frames, 1):
            epd_viewer.save_pbm(fr, save_pbm_dir / f"frame_{i:03d}_{fr['screen'].lower()}.pbm")

    return {
        "ok": all_ok,
        "steps_passed": sum(1 for r in results if r["ok"]),
        "steps_total": len(results),
        "session_alive_after_steps": still_alive,
        "total_epd_frames": len(sess.frames),
        "final_snapshot": sess.latest_snapshot,
        "steps": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flash-image", help="Path to merged 4MB flash_image.bin")
    ap.add_argument("--connect", help="Attach to running qemu_session.py TCP host:port instead of spawning QEMU")
    ap.add_argument("--scenario", help="Optional JSON file with custom scenario step list")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summary-json", default=None)
    a = ap.parse_args(argv)

    if not a.flash_image and not a.connect:
        print("Either --flash-image or --connect is required", file=sys.stderr)
        return 2

    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    steps = json.loads(Path(a.scenario).read_text(encoding="utf-8")) if a.scenario else default_scenario()

    if a.connect:
        host, port_s = a.connect.rsplit(":", 1)
        ctx = qemu_session.RemoteSession(host, int(port_s)).start()
    else:
        ctx = qemu_session.QemuSession(a.flash_image, out_dir=out).start()

    with ctx as sess:
        summary = run_scenario(sess, steps, save_pbm_dir=out / "session_epd_frames")

    (out / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if a.summary_json:
        Path(a.summary_json).expanduser().write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"SCENARIO_CHECK {'PASS' if summary['ok'] else 'FAIL'} "
        f"steps={summary['steps_passed']}/{summary['steps_total']} "
        f"frames={summary['total_epd_frames']} alive={summary['session_alive_after_steps']}"
    )
    for r in summary["steps"]:
        if not r["ok"]:
            print(f"  FAIL step {r['step']} ({r['name']}): {'; '.join(r['errors'])}", file=sys.stderr)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
