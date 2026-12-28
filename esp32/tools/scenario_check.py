#!/usr/bin/env python3
"""Scripted check runner for the long-lived ESP32 Handheld OS QEMU session.

Feeds external events (buttons, encoder, pressure, accel, mag, gyro, DS3231 RTC,
SHT40 humidity, DRV2605L vibration, battery, GPS, NFC, live app downloads, and
real flash-slot A/B OTA writes + hardware reboots + bootloader rollback/confirm)
into the unified control channel, reads UART trace acks and rendered 296x128 EPD
frames, compares expected state transitions & frame changes, and writes
session_summary.json.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import epd_viewer    # noqa: E402
import threading
import urllib.error
import urllib.request
import qemu_session  # noqa: E402
import web_screen    # noqa: E402

OTA0_OFFSET = 0x20000
ESP_IMAGE_MAGIC = 0xE9
ESP_APP_DESC_MAGIC = 0xABCD5432


def extract_app_bin_from_flash(flash_path: Path, offset: int = OTA0_OFFSET) -> bytes:
    """Extract the exact ESP-IDF app .bin image stored at ota_0 in flash_image.bin."""
    raw = flash_path.read_bytes()
    if len(raw) <= offset + 32 or raw[offset] != ESP_IMAGE_MAGIC:
        raise ValueError(f"No valid ESP32 app image at offset 0x{offset:x} in {flash_path}")
    seg_cnt = raw[offset + 1]
    hash_appended = raw[offset + 23]
    pos = offset + 24
    for _ in range(seg_cnt):
        _load_addr, seg_len = struct.unpack_from("<II", raw, pos)
        pos += 8 + seg_len
    pad = 15 - ((pos - offset) % 16)
    chk_off = pos + pad
    end = chk_off + 1 + (32 if hash_appended else 0)
    return raw[offset:end]


def patch_app_bin_version(app_bin: bytes, new_version: str) -> bytes:
    """Return a valid ESP32 app .bin with esp_app_desc_t.version set to new_version.

    Recomputes the ESP32 image XOR checksum and trailing SHA-256 digest so
    esp_ota_end() and the ESP-IDF second-stage bootloader verify and boot it.
    """
    buf = bytearray(app_bin)
    if len(buf) < 96 or buf[0] != ESP_IMAGE_MAGIC:
        raise ValueError("Invalid ESP32 app image header")
    app_magic = struct.unpack_from("<I", buf, 32)[0]
    if app_magic != ESP_APP_DESC_MAGIC:
        raise ValueError(f"Unexpected esp_app_desc_t magic: 0x{app_magic:08x}")

    ver_bytes = new_version.encode("utf-8")[:31]
    buf[32 + 16 : 32 + 48] = ver_bytes + b"\x00" * (32 - len(ver_bytes))

    seg_cnt = buf[1]
    hash_appended = buf[23]
    off = 24
    xor = 0xEF
    for _ in range(seg_cnt):
        _load_addr, seg_len = struct.unpack_from("<II", buf, off)
        off += 8
        for b in buf[off : off + seg_len]:
            xor ^= b
        off += seg_len
    pad = 15 - (off % 16)
    chk_off = off + pad
    buf[chk_off] = xor
    if hash_appended:
        sha_off = chk_off + 1
        buf[sha_off : sha_off + 32] = hashlib.sha256(bytes(buf[:sha_off])).digest()
    return bytes(buf)


def stream_ota_image(
    sess,
    transport: str,
    version: str,
    image_bytes: bytes,
    *,
    bad_sha: bool = False,
    chunk_size: int = 1536,
) -> dict:
    """Stream a real firmware .bin into the inactive ESP32 OTA flash slot over UART0."""
    sha = ("0" * 64) if bad_sha else hashlib.sha256(image_bytes).hexdigest()
    begin_res = sess.send(f"ota begin {transport} {version} {len(image_bytes)} {sha}", timeout=30.0)
    if not begin_res["ack"].get("ok"):
        return begin_res

    for i in range(0, len(image_bytes), chunk_size):
        chunk = image_bytes[i : i + chunk_size]
        b64 = base64.b64encode(chunk).decode("ascii")
        w_res = sess.send(f"ota write {b64}", timeout=15.0)
        if not w_res["ack"].get("ok"):
            return w_res

    return sess.send("ota end", timeout=30.0)



NATIVE_APPS_DIR = TOOLS_DIR.parent / "apps"


def build_native_apps() -> dict[str, bytes]:
    """Build the native Xtensa check programs with xtensa-esp32-elf-gcc."""
    sys.path.insert(0, str(NATIVE_APPS_DIR))
    import build_apps  # noqa: E402

    out = Path(os.environ.get("A2179_NATIVE_BUILD_DIR", "/tmp/a2179_native_apps"))
    built = build_apps.build(out)
    return {p.stem: p.read_bytes() for p in built}


def build_hosc_apps() -> dict[str, bytes]:
    """Compile BASIC interpreter and feeder programs with Handheld OS C compiler (hosc)."""
    esp32_root = TOOLS_DIR.parent
    if str(esp32_root) not in sys.path:
        sys.path.insert(0, str(esp32_root))
    from hosc.compiler import compile_source  # noqa: E402

    progs_dir = esp32_root / "hosc" / "programs"
    out: dict[str, bytes] = {}
    for stem in ("basic", "feed_compute", "feed_game"):
        src = (progs_dir / f"{stem}.hc").read_text(encoding="utf-8")
        img, _stats = compile_source(src, name=stem)
        out[stem] = img
    return out


def upload_native(sess, prog_id: str, image: bytes) -> dict:
    res = sess.send(f"native begin {prog_id} {len(image)}", timeout=10.0)
    if not res["ack"].get("ok"):
        return res
    for i in range(0, len(image), 1200):
        b64 = base64.b64encode(image[i : i + 1200]).decode("ascii")
        res = sess.send(f"native chunk {b64}", timeout=10.0)
        if not res["ack"].get("ok"):
            return res
    return sess.send("native commit", timeout=10.0)


def wait_native_done(sess, timeout_s: float = 12.0, prior: dict | None = None) -> dict:
    import time
    deadline = time.time() + timeout_s
    frames = list((prior or {}).get("new_frames") or [])
    res = sess.send("native status", timeout=10.0)
    frames.extend(res.get("new_frames") or [])
    while res["ack"].get("native_state") == "running" and time.time() < deadline:
        time.sleep(0.25)
        res = sess.send("native status", timeout=10.0)
        frames.extend(res.get("new_frames") or [])
    # A frame drawn by the program can arrive on an earlier poll than the
    # status ack that reports the exit. Keep every frame from this run.
    if not frames and res["ack"].get("native_state") != "running":
        time.sleep(0.4)
        extra = sess.send("native status", timeout=10.0)
        frames.extend(extra.get("new_frames") or [])
        if extra.get("latest_frame") is not None:
            res["latest_frame"] = extra.get("latest_frame")
        if extra.get("ack"):
            # Keep the finished status, but take a later frame count if it grew.
            for key in ("epd_pixels", "native_screen", "frame"):
                if key in extra["ack"] and key not in res["ack"]:
                    res["ack"][key] = extra["ack"][key]
    res["new_frames"] = frames
    return res


def run_native_step(sess, spec: dict, images: dict[str, bytes]) -> dict:
    """Drive one native Xtensa check program on the QEMU device."""
    action = spec["action"]
    prog = spec.get("program", "")
    if action == "load_all":
        last = None
        loaded = []
        for name in sorted(images):
            last = upload_native(sess, name, images[name])
            if not last["ack"].get("ok"):
                return last
            loaded.append(name)
        listing = sess.send("native list", timeout=10.0)
        listing["ack"]["loaded"] = len(loaded)
        return listing
    if action == "load_hosc":
        hosc_imgs = build_hosc_apps()
        loaded = []
        for name in sorted(hosc_imgs):
            last = upload_native(sess, name, hosc_imgs[name])
            if not last["ack"].get("ok"):
                return last
            loaded.append(name)
        listing = sess.send("native list", timeout=10.0)
        listing["ack"]["loaded"] = len(loaded)
        return listing
    if action == "load_bad":
        bad = bytearray(images[prog])
        bad[0] = ord("X")
        return upload_native(sess, "bad_" + prog[:8], bytes(bad))
    if action == "run":
        res = sess.send(f"native start {prog} {int(spec.get('timeout_ms', 0))}", timeout=10.0)
        if not res["ack"].get("ok"):
            return res
        return wait_native_done(sess, float(spec.get("wait_s", 12.0)), prior=res)
    if action == "start_only":
        return sess.send(f"native start {prog} {int(spec.get('timeout_ms', 0))}", timeout=10.0)
    if action == "status":
        return sess.send("native status", timeout=10.0)
    if action == "pipe":
        first = spec["first"]
        second = spec["second"]
        res = sess.send(f"native pipe {first} {second} {int(spec.get('timeout_ms', 8000))}", timeout=10.0)
        if not res["ack"].get("ok"):
            return res
        return wait_native_done(sess, float(spec.get("wait_s", 16.0)), prior=res)
    if action == "web":
        bridge = web_screen.WebScreenBridge(sess, transport="qemu_bridge")
        srv = web_screen.create_server(bridge, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def http_call(method: str, path: str, body: dict | None = None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if data is not None else {}
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8")
                return exc.code, json.loads(raw) if raw.startswith("{") else {"ok": False, "raw": raw}

        import time
        errors = []
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/")
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8")
            if "Native Xtensa" not in html:
                errors.append("web UI has no Native Xtensa panel")
            code, loaded = http_call("POST", "/api/native/load", {
                "id": prog, "hos_b64": base64.b64encode(images[prog]).decode("ascii")})
            if code != 200 or not loaded.get("ok"):
                errors.append(f"web load failed: {loaded}")
            code, started = http_call("POST", "/api/native/start", {"id": prog, "timeout_ms": 5000})
            if code != 200 or not started.get("ok"):
                errors.append(f"web start failed: {started}")
            dbg = {}
            deadline = time.time() + 12
            while time.time() < deadline:
                code, dbg = http_call("GET", "/api/native/debug")
                if dbg.get("native_state") != "running":
                    break
                time.sleep(0.25)
            code, listing = http_call("GET", "/api/native")
        finally:
            srv.shutdown()
            srv.server_close()
        ack = dict(dbg)
        ack["web_loaded_ok"] = bool(loaded.get("ok"))
        ack["web_started_ok"] = bool(started.get("ok"))
        ack["web_listed"] = any(pr.get("id") == prog for pr in listing.get("programs", []))
        ack["web_errors"] = "; ".join(errors)
        ack["ok"] = not errors and bool(dbg.get("ok"))
        frame = getattr(sess, "latest_frame", None)
        return {"ack": ack, "latest_frame": frame, "new_frames": [frame] if frame else []}
    raise RuntimeError(f"unknown native action {action}")


def run_web_screen_http_check(sess, expected_epd_screen: str, expected_epd_app: str, expected_frame_hash: str | None) -> dict:
    """Spin up the real browser second-screen HTTP bridge against live QEMU and verify
    UI serving, programming (create/update/read/run), program management, game launch/input,
    and strict dual-screen independence (mini e-ink screen & framebuffer unchanged)."""
    bridge = web_screen.WebScreenBridge(sess, transport="qemu_bridge")
    srv = web_screen.create_server(bridge, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    def http_call(method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode("utf-8")
                ct = resp.headers.get("Content-Type", "")
                return resp.status, json.loads(raw) if "application/json" in ct else raw
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw.startswith("{") else raw

    errors: list[str] = []
    try:
        # 1. Static browser UI served cleanly
        c, html = http_call("GET", "/")
        if c != 200 or "A2179 Handheld OS" not in str(html):
            errors.append(f"GET / failed: status={c}")
        c, js = http_call("GET", "/app.js")
        if c != 200 or "/api/programs" not in str(js):
            errors.append(f"GET /app.js failed: status={c}")

        # 2. Connect browser second screen over QEMU host bridge
        c, conn = http_call("POST", "/api/connect", {"client_id": "browser"})
        if c != 200 or not conn.get("ws_connected"):
            errors.append(f"connect failed: {conn}")

        # 3. Programming: create v1.0.0, update to v1.1.0, read back, run on second screen
        c, s1 = http_call("POST", "/api/programs", {
            "app_id": "hello_ide",
            "version": "1.0.0",
            "kind": "script",
            "code": "PRINT Hello v1\nSENSOR\n",
        })
        if c != 200 or not s1.get("ok"):
            errors.append(f"save v1 failed: {s1}")

        c, s2 = http_call("POST", "/api/programs", {
            "app_id": "hello_ide",
            "version": "1.1.0",
            "kind": "script",
            "code": "PRINT Hello v1.1\nSENSOR\nHAPTIC 14\n",
        })
        if c != 200 or not s2.get("ok") or s2.get("version") != "1.1.0":
            errors.append(f"update v1.1 failed: {s2}")

        c, rb = http_call("GET", "/api/programs/hello_ide")
        if c != 200 or "PRINT Hello v1.1" not in str(rb.get("code", "")):
            errors.append(f"readback failed: {rb}")

        c, run_res = http_call("POST", "/api/programs/hello_ide/run")
        if c != 200 or not run_res.get("ok") or "Hello v1.1" not in str(run_res.get("ws_output", "")) or "HAPTIC#14" not in str(run_res.get("ws_output", "")):
            errors.append(f"run failed: {run_res}")

        # 4. Program management: list programs & verify cannot delete mini e-ink active app
        c, plist = http_call("GET", "/api/programs")
        ids = [p.get("app_id") for p in plist.get("programs", [])]
        if c != 200 or "hello_ide" not in ids or expected_epd_app not in ids:
            errors.append(f"prog list unexpected: {ids}")

        c, del_blocked = http_call("DELETE", f"/api/programs/{expected_epd_app}")
        if c != 400 or del_blocked.get("error") != "app_running_on_epd":
            errors.append(f"delete active epd app should fail: status={c} body={del_blocked}")

        # 5. Launch & play game on second screen
        c, g0 = http_call("POST", "/api/game/start", {"game_id": "snake"})
        if c != 200 or not g0.get("ws_game_active"):
            errors.append(f"game start failed: {g0}")
        c, g1 = http_call("POST", "/api/game/input", {"action": "eat", "score_delta": 30})
        c, g2 = http_call("POST", "/api/game/input", {"action": "eat", "score_delta": 25})
        if c != 200 or g2.get("ws_game_score") != 55 or g2.get("ws_game_level") != 2:
            errors.append(f"game input failed: {g2}")
        c, gstop = http_call("POST", "/api/game/stop")
        if c != 200 or gstop.get("ws_game_active"):
            errors.append(f"game stop failed: {gstop}")

        # 6. Clean up hello_ide & verify strict dual-screen independence!
        c, del_ok = http_call("DELETE", "/api/programs/hello_ide")
        if c != 200 or not del_ok.get("ok"):
            errors.append(f"delete hello_ide failed: {del_ok}")

        c, st = http_call("GET", "/api/state")
        ws = st.get("ws", {})
        if ws.get("epd_screen") != expected_epd_screen or ws.get("epd_running_app") != expected_epd_app:
            errors.append(f"mini e-ink hijacked: screen={ws.get('epd_screen')} app={ws.get('epd_running_app')}")

        c, epd = http_call("GET", "/api/epd/frame")
        if c != 200 or epd.get("screen") != expected_epd_screen:
            errors.append(f"epd frame screen mismatch: {epd}")
        if expected_frame_hash and epd.get("sha256") != expected_frame_hash:
            errors.append(f"epd framebuffer mutated during second-screen use: {epd.get('sha256')} != {expected_frame_hash}")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "ack": {
            "cmd": "web_screen_http",
            "ok": len(errors) == 0,
            "screen": expected_epd_screen,
            "epd_running_app": expected_epd_app,
            "epd_unchanged": len(errors) == 0,
            "errors": errors,
        },
        "new_frames": [],
        "latest_frame": sess.latest_frame,
        "latest_snapshot": sess.latest_snapshot,
    }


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
        {"name": "web_screen_browser_bridge_and_epd_independence", "web_screen_http": {"epd_screen": "APPS", "epd_app": "live_ble"}, "expect": {"ok": True, "screen": "APPS", "epd_running_app": "live_ble", "epd_unchanged": True}},
        {"name": "back_home_3", "cmd": "btn back", "expect": {"ok": True, "screen": "HOME", "cursor": 0}, "expect_frame_change": True},
        {"name": "enc_to_ota_menu", "cmd": "enc 3", "expect": {"ok": True, "screen": "HOME", "cursor": 3}, "expect_frame_change": True},
        {"name": "open_ota", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA"}, "expect_frame_change": True},

        # --- Real flash-slot OTA (ota_0 -> ota_1), real esp_restart(), bootloader rollback & confirm ---
        # --- Native Xtensa machine-code programs (HOSX) loaded from external W25Q128 flash into IRAM ---
        {"name": "native_build_and_load_all", "native": {"action": "load_all"}, "expect": {"ok": True, "loaded": 12, "native_count": 12}},
        {"name": "native_bad_magic_refused", "native": {"action": "load_bad", "program": "01_draw_screen"}, "expect": {"ok": False, "error": "bad_magic"}},
        {"name": "native_1_draw_screen", "native": {"action": "run", "program": "01_draw_screen"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0, "native_reason": "return", "iram_exec": True, "native_screen": True}, "contains": {"native_output": "draw: frame written"}, "min": {"epd_pixels": 100}, "expect_frame_change": True},
        {"name": "native_release_screen_1", "cmd": "native release", "expect": {"ok": True}},
        {"name": "native_2_press_action", "cmd": "btn action", "expect": {"ok": True}},
        {"name": "native_2_encoder", "cmd": "enc 3", "expect": {"ok": True}},
        {"name": "native_2_buttons_encoder", "native": {"action": "run", "program": "02_buttons_encoder"}, "expect": {"ok": True, "native_state": "exited"}, "contains": {"native_output": "action_presses="}},
        {"name": "native_3_sensors", "native": {"action": "run", "program": "03_sensors"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0}, "contains": {"native_output": "pressure_pa="}},
        {"name": "native_4_haptic", "native": {"action": "run", "program": "04_haptic"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0}, "contains": {"native_output": "haptic_ok=1"}},
        {"name": "native_5_asm_compute", "native": {"action": "run", "program": "05_asm_compute"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0, "iram_exec": True}, "contains": {"native_output": "asm_result=813"}},
        {"name": "native_6_self_exit", "native": {"action": "run", "program": "06_self_exit"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 42, "native_reason": "exit"}, "contains": {"native_output": "leaving from nested call"}, "not_contains": {"native_output": "returned after exit"}},
        {"name": "native_7_hang_start", "native": {"action": "start_only", "program": "07_hang", "timeout_ms": 6000}, "expect": {"ok": True, "native_state": "running"}},
        {"name": "native_7_os_alive_while_hung", "cmd": "ping", "expect": {"ok": True, "pong": True}},
        {"name": "native_7_still_running", "native": {"action": "status"}, "expect": {"ok": True, "native_state": "running"}},
        {"name": "native_7_button_recovers", "cmd": "btn back", "expect": {"ok": True, "native_aborted": True, "native_state": "aborted", "native_reason": "button"}},
        {"name": "native_7_os_alive_after_button", "cmd": "ping", "expect": {"ok": True, "pong": True}},
        {"name": "native_7_hang_again", "native": {"action": "start_only", "program": "07_hang", "timeout_ms": 1500}, "expect": {"ok": True, "native_state": "running"}},
        {"name": "native_7_watchdog_recovers", "native": {"action": "run_wait"}, "expect": {"ok": True, "native_state": "aborted", "native_reason": "watchdog"}},
        {"name": "native_7_os_alive_after_watchdog", "cmd": "state", "expect": {"ok": True}},
        {"name": "native_9_memory", "native": {"action": "run", "program": "09_mem"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0}, "contains": {"native_output": "mem_ok=1"}},
        {"name": "native_10_files", "native": {"action": "run", "program": "10_files"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0}, "contains": {"native_output": "fs: foundation-file"}},
        {"name": "native_10_fs_list", "cmd": "fs list", "expect": {"ok": True, "count": 1, "open_fds": 0}},
        {"name": "native_10_fs_read", "cmd": "fs read note.txt", "expect": {"ok": True, "size": 15, "text": "foundation-file"}},
        {"name": "native_11_pipe", "native": {"action": "pipe", "first": "11_pipe_src", "second": "12_pipe_dst"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0}, "contains": {"native_output": "hello-pipe"}},
        {"name": "native_8_web_monitor_load_start_debug", "native": {"action": "web", "program": "08_web_hello"}, "expect": {"ok": True, "web_loaded_ok": True, "web_started_ok": True, "web_listed": True, "native_state": "exited", "native_exit": 8, "executed_in_browser": False, "web_errors": ""}, "contains": {"native_output": "web_hello: native Xtensa program running on device"}},
        # --- Handheld OS C compiler (hosc) -> native Xtensa BASIC interpreter + BK/Spectrum game ---
        {"name": "hosc_compile_and_load_basic", "native": {"action": "load_hosc"}, "expect": {"ok": True, "loaded": 3, "native_count": 15}},
        {"name": "hosc_basic_compute_pipe", "native": {"action": "pipe", "first": "feed_compute", "second": "basic"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0, "iram_exec": True}, "contains": {"native_output": "FACT6=720"}},
        {"name": "hosc_basic_bk_game_pipe", "native": {"action": "pipe", "first": "feed_game", "second": "basic"}, "expect": {"ok": True, "native_state": "exited", "native_exit": 0, "iram_exec": True, "native_screen": True}, "contains": {"native_output": "BK-GAME SCORE=260"}, "min": {"epd_pixels": 500}, "expect_frame_change": True},
        {"name": "native_release_screen_end", "cmd": "native release", "expect": {"ok": True}},
        {"name": "native_os_screen_responsive", "cmd": "btn back", "expect": {"ok": True}},

        {"name": "native_return_home_for_ota", "cmd": "btn back", "expect": {"ok": True, "screen": "HOME", "cursor": 0}},
        {"name": "native_enc_to_ota_menu", "cmd": "enc 3", "expect": {"ok": True, "screen": "HOME", "cursor": 3}},
        {"name": "native_reopen_ota", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA"}},

        {"name": "ota_status_initial", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.0.0", "active_slot": 0, "state": "CONFIRMED", "real_flash": True}},
        {"name": "ota_wifi_off", "cmd": "periph wifi off", "expect": {"ok": True, "enabled": False}},
        {"name": "ota_begin_wifi_refused", "cmd": "ota begin wifi 1.2.0 4096", "expect": {"ok": False, "error": "radio_disabled"}},
        {"name": "ota_wifi_on", "cmd": "periph wifi on", "expect": {"ok": True, "enabled": True}},
        {"name": "ota_downgrade_refused", "cmd": "ota begin wifi 1.0.0 4096", "expect": {"ok": False, "error": "version_not_newer"}},
        {"name": "ota_bad_magic_flash_refused", "ota_flash": {"transport": "wifi", "version": "1.2.0", "bad_magic": True}, "expect": {"ok": False, "error": "ota_write_failed"}},
        {"name": "ota_bad_sha_flash_refused", "ota_flash": {"transport": "wifi", "version": "1.2.0", "bad_sha": True, "small_test": True}, "expect": {"ok": False, "error": "sha256_mismatch"}},

        # 1. Stream real v1.2.0 firmware .bin into ota_1 and real-reboot via UI -> PENDING_VERIFY
        {"name": "ota_flash_120_wifi", "ota_flash": {"transport": "wifi", "version": "1.2.0"}, "expect": {"ok": True, "staged_version": "1.2.0", "staged_slot": 1, "state": "STAGED", "verified": True, "real_flash": True, "flash_boot_pending": True}, "expect_frame_change": True},
        {"name": "ota_apply_real_reboot_120", "cmd": "btn action", "wait_reboot": True, "expect": {"ok": True, "rebooting": True}},
        {"name": "ota_status_pending_120", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.2.0", "active_slot": 1, "state": "PENDING_VERIFY", "real_flash": True}},

        # 2. Automatic ESP-IDF bootloader rollback: reboot WITHOUT confirming -> boots back into ota_0 v1.0.0!
        {"name": "ota_unconfirmed_reboot", "cmd": "reboot", "wait_reboot": True, "expect": {"ok": True, "rebooting": True, "real_flash": True}},
        {"name": "ota_status_auto_rolled_back", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.0.0", "active_slot": 0, "state": "ROLLED_BACK", "real_flash": True}},

        # 3. Explicit rollback (esp_ota_mark_app_invalid_rollback + esp_restart): flash v1.2.0 -> reboot -> ota rollback -> back to ota_0 v1.0.0
        {"name": "ota_flash_120_again", "ota_flash": {"transport": "wifi", "version": "1.2.0"}, "expect": {"ok": True, "staged_version": "1.2.0", "staged_slot": 1, "state": "STAGED", "real_flash": True, "flash_boot_pending": True}},
        {"name": "ota_reboot_to_120_explicit", "cmd": "ota reboot", "wait_reboot": True, "expect": {"ok": True, "rebooting": True, "real_flash": True}},
        {"name": "ota_status_pending_120_explicit", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.2.0", "active_slot": 1, "state": "PENDING_VERIFY", "real_flash": True}},
        {"name": "ota_explicit_rollback", "cmd": "ota rollback", "wait_reboot": True, "expect": {"ok": True, "rebooting": True, "real_flash": True}},
        {"name": "ota_status_explicit_rolled_back", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.0.0", "active_slot": 0, "state": "ROLLED_BACK", "real_flash": True}},

        # 4. Permanent confirmed upgrade: flash v1.2.1 over BLE -> reboot -> ota confirm -> reboot again -> STILL on ota_1 v1.2.1!
        {"name": "ota_flash_121_ble", "ota_flash": {"transport": "ble", "version": "1.2.1"}, "expect": {"ok": True, "staged_version": "1.2.1", "staged_slot": 1, "state": "STAGED", "real_flash": True, "flash_boot_pending": True}},
        {"name": "ota_reboot_to_121", "cmd": "ota reboot", "wait_reboot": True, "expect": {"ok": True, "rebooting": True, "real_flash": True}},
        {"name": "ota_status_pending_121", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.2.1", "active_slot": 1, "state": "PENDING_VERIFY", "real_flash": True}},
        {"name": "ota_confirm_121", "cmd": "ota confirm", "expect": {"ok": True, "running_version": "1.2.1", "active_slot": 1, "state": "CONFIRMED", "real_flash": True}},
        {"name": "ota_reboot_after_confirm", "cmd": "reboot", "wait_reboot": True, "expect": {"ok": True, "rebooting": True, "real_flash": True}},
        {"name": "ota_status_persisted_121", "cmd": "ota status", "expect": {"ok": True, "running_version": "1.2.1", "active_slot": 1, "state": "CONFIRMED", "real_flash": True}},
        {"name": "open_ota_final", "cmd": "enc 3", "expect": {"ok": True, "screen": "HOME", "cursor": 3}},
        {"name": "enter_ota_final", "cmd": "btn action", "expect": {"ok": True, "screen": "OTA"}},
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
    for k, sub in step.get("contains", {}).items():
        actual = ack.get(k)
        if actual is None or str(sub) not in str(actual):
            errors.append(f"{k}={actual!r} does not contain {sub!r}")
    for k, sub in step.get("not_contains", {}).items():
        actual = ack.get(k)
        if actual is not None and str(sub) in str(actual):
            errors.append(f"{k}={actual!r} unexpectedly contains {sub!r}")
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


def run_scenario(
    sess,
    steps: list[dict],
    save_pbm_dir: Path | None = None,
    base_app_bin: bytes | None = None,
) -> dict:
    results = []
    prev_hash = sess.latest_frame["sha256"] if sess.latest_frame else None
    all_ok = True
    patched_cache: dict[str, bytes] = {}
    native_images: dict[str, bytes] | None = None

    for idx, step in enumerate(steps, 1):
        if "web_screen_http" in step:
            spec = step["web_screen_http"]
            res = run_web_screen_http_check(sess, str(spec["epd_screen"]), str(spec["epd_app"]), prev_hash)
            cmd_label = "web_screen_http(ide+programs+games+epd_independence)"
        elif "native" in step:
            if native_images is None:
                native_images = build_native_apps()
            spec = step["native"]
            if spec.get("action") == "run_wait":
                res = wait_native_done(sess, 12.0)
            else:
                res = run_native_step(sess, spec, native_images)
            cmd_label = "native(" + str(spec.get("action")) + ("," + spec["program"] if spec.get("program") else "") + ")"
        elif "ota_flash" in step:
            spec = step["ota_flash"]
            ver = str(spec["version"])
            transport = str(spec.get("transport", "wifi"))
            bad_sha = bool(spec.get("bad_sha", False))
            if spec.get("bad_magic"):
                img = b"A2179_INVALID_MAGIC_PAYLOAD___" * 64
            elif spec.get("small_test"):
                img = b"\xe9" + (b"A2179_INVALID_SHA_TEST_PAYLOAD" * 64)
            else:
                if base_app_bin is None:
                    raise RuntimeError("ota_flash step requires base_app_bin")
                if ver not in patched_cache:
                    patched_cache[ver] = patch_app_bin_version(base_app_bin, ver)
                img = patched_cache[ver]
            res = stream_ota_image(sess, transport, ver, img, bad_sha=bad_sha)
            cmd_label = f"ota_flash({transport}, v{ver}, {len(img)}B)"
        elif step.get("wait_reboot"):
            res = sess.send_and_wait_reboot(
                step["cmd"],
                ack_timeout=float(step.get("timeout", 15.0)),
                boot_timeout=float(step.get("boot_timeout", 60.0)),
            )
            cmd_label = step["cmd"]
        else:
            res = sess.send(step["cmd"], timeout=float(step.get("timeout", 10.0)))
            cmd_label = step["cmd"]

        ok, errs, cur_hash = check_step_result(step, res, prev_hash)
        if not ok:
            all_ok = False
        results.append({
            "step": idx,
            "name": step.get("name", cmd_label),
            "cmd": cmd_label,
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
    ap.add_argument("--ota-bin", help="Optional base ESP32 app .bin for OTA streaming (default: extracted from ota_0)")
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

    base_app_bin: bytes | None = None
    if a.ota_bin:
        base_app_bin = Path(a.ota_bin).expanduser().read_bytes()
    elif a.flash_image:
        base_app_bin = extract_app_bin_from_flash(Path(a.flash_image).expanduser())

    if a.connect:
        host, port_s = a.connect.rsplit(":", 1)
        ctx = qemu_session.RemoteSession(host, int(port_s)).start()
    else:
        # Work on a mutable copy of flash_image so real OTA flash writes & reboots
        # never mutate the pristine build artifact.
        work_flash = out / "session_flash.bin"
        shutil.copy2(Path(a.flash_image).expanduser(), work_flash)
        ctx = qemu_session.QemuSession(work_flash, out_dir=out, allow_reboot=True).start()

    with ctx as sess:
        summary = run_scenario(sess, steps, save_pbm_dir=out / "session_epd_frames", base_app_bin=base_app_bin)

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
