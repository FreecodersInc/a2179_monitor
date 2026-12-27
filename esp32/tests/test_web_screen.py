#!/usr/bin/env python3
"""Unit & HTTP integration tests for the browser second-screen host bridge (web_screen.py)."""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ESP32_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = ESP32_DIR / "tools"
WEB_DIR = ESP32_DIR / "web"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import web_screen  # noqa: E402


class FakeFirmwareSession:
    """In-memory model of the Handheld OS control channel for fast HTTP bridge tests."""

    def __init__(self) -> None:
        self.wifi_on = True
        self.epd_screen = "SENSORS"
        self.epd_running_idx = 0
        self.ws_connected = False
        self.ws_client = ""
        self.ws_transport = ""
        self.ws_view = "ide"
        self.ws_running_idx = -1
        self.ws_running_app = ""
        self.ws_game_active = False
        self.ws_game_id = ""
        self.ws_game_score = 0
        self.ws_game_level = 1
        self.ws_game_tick = 0
        self.ws_output = ""
        self.ws_syncs = 0
        self.programs: list[dict] = [
            {
                "app_id": "compass",
                "version": "1.0.0",
                "kind": "app",
                "transport": "wifi",
                "code": b"EINK_COMPASS_BIN",
            }
        ]
        fb = bytes([0xAA] * 4736)
        self.latest_frame = {
            "frame": 3,
            "screen": self.epd_screen,
            "w": 296,
            "h": 128,
            "fb": fb,
            "sha256": hashlib.sha256(fb).hexdigest()[:16],
        }
        self.latest_snapshot = {"vbat_mv": 3980, "soc_pct": 85, "baro_pa": 101325, "ota_version": "1.0.0", "ota_slot": 0}
        self.epd_touch_count = 0

    def is_alive(self) -> bool:
        return True

    def _find(self, key: str) -> int:
        for i, p in enumerate(self.programs):
            if p["app_id"] == key:
                return i
        if key.isdigit() and int(key) < len(self.programs):
            return int(key)
        return -1

    def _ws_ack(self, subcmd: str) -> dict:
        epd_app = self.programs[self.epd_running_idx]["app_id"] if 0 <= self.epd_running_idx < len(self.programs) else ""
        return {
            "cmd": "ws",
            "ok": True,
            "subcmd": subcmd,
            "screen": self.epd_screen,
            "ws_connected": self.ws_connected,
            "ws_client": self.ws_client,
            "ws_transport": self.ws_transport,
            "ws_view": self.ws_view,
            "ws_running_idx": self.ws_running_idx,
            "ws_running_app": self.ws_running_app,
            "ws_game_active": self.ws_game_active,
            "ws_game_id": self.ws_game_id,
            "ws_game_score": self.ws_game_score,
            "ws_game_level": self.ws_game_level,
            "ws_game_tick": self.ws_game_tick,
            "ws_output": self.ws_output,
            "ws_syncs": self.ws_syncs,
            "epd_screen": self.epd_screen,
            "epd_running_idx": self.epd_running_idx,
            "epd_running_app": epd_app,
            "apps_count": len(self.programs),
            "wifi_on": self.wifi_on,
        }

    def send(self, cmd: str, timeout: float = 10.0) -> dict:
        parts = cmd.strip().split()
        verb = parts[0].lower()
        ack: dict = {"cmd": verb, "ok": False, "error": "unknown_cmd", "screen": self.epd_screen}

        if verb == "ping":
            ack = {"cmd": "ping", "ok": True, "pong": True, "screen": self.epd_screen}
        elif verb == "periph" and parts[1] == "wifi":
            self.wifi_on = parts[2] == "on"
            ack = {"cmd": "periph", "ok": True, "enabled": self.wifi_on, "screen": self.epd_screen}
        elif verb == "ws":
            sub = parts[1]
            if sub == "connect":
                if not self.wifi_on:
                    ack = {"cmd": "ws", "ok": False, "error": "wifi_disabled", "screen": self.epd_screen}
                else:
                    self.ws_connected = True
                    self.ws_client = parts[2] if len(parts) > 2 else "browser"
                    self.ws_transport = parts[3] if len(parts) > 3 else "wifi"
                    self.ws_syncs += 1
                    ack = self._ws_ack("connect")
            elif sub == "status":
                ack = self._ws_ack("status")
            elif sub == "view":
                self.ws_view = parts[2]
                self.ws_syncs += 1
                ack = self._ws_ack("view")
            elif sub == "game":
                gact = parts[2]
                if gact == "start":
                    self.ws_game_active = True
                    self.ws_game_id = parts[3]
                    self.ws_game_score = 0
                    self.ws_game_level = 1
                    self.ws_game_tick = 0
                    self.ws_view = "games"
                    self.ws_syncs += 1
                    ack = self._ws_ack("game_start")
                elif gact == "input":
                    self.ws_game_tick += 1
                    self.ws_game_score += int(parts[4]) if len(parts) > 4 else 0
                    self.ws_game_level = 1 + self.ws_game_score // 50
                    self.ws_syncs += 1
                    ack = self._ws_ack("game_input")
                elif gact == "stop":
                    self.ws_game_active = False
                    self.ws_syncs += 1
                    ack = self._ws_ack("game_stop")
        elif verb == "prog":
            sub = parts[1]
            if sub == "list":
                items = []
                for i, p in enumerate(self.programs):
                    items.append({
                        "index": i,
                        "app_id": p["app_id"],
                        "version": p["version"],
                        "kind": p["kind"],
                        "size": len(p["code"]),
                        "transport": p["transport"],
                        "sha256": hashlib.sha256(p["code"]).hexdigest()[:16],
                        "epd_running": i == self.epd_running_idx,
                        "ws_running": i == self.ws_running_idx,
                    })
                ack = {"cmd": "prog", "ok": True, "subcmd": "list", "count": len(items), "programs": items}
            elif sub == "save":
                app_id, ver, kind, b64 = parts[2], parts[3], parts[4], parts[5]
                tr = parts[6] if len(parts) > 6 else "wifi"
                raw = base64.b64decode(b64)
                idx = self._find(app_id)
                entry = {"app_id": app_id, "version": ver, "kind": kind, "transport": tr, "code": raw}
                if idx >= 0:
                    self.programs[idx] = entry
                else:
                    idx = len(self.programs)
                    self.programs.append(entry)
                ack = {"cmd": "prog", "ok": True, "subcmd": "save", "index": idx, "app_id": app_id, "version": ver, "kind": kind, "size": len(raw), "apps": len(self.programs)}
            elif sub == "read":
                idx = self._find(parts[2])
                if idx < 0:
                    ack = {"cmd": "prog", "ok": False, "error": "not_found"}
                else:
                    p = self.programs[idx]
                    ack = {"cmd": "prog", "ok": True, "subcmd": "read", "index": idx, "app_id": p["app_id"], "version": p["version"], "kind": p["kind"], "size": len(p["code"]), "payload_b64": base64.b64encode(p["code"]).decode("ascii")}
            elif sub == "run":
                idx = self._find(parts[2])
                if idx < 0:
                    ack = {"cmd": "prog", "ok": False, "error": "not_found"}
                else:
                    p = self.programs[idx]
                    self.ws_running_idx = idx
                    self.ws_running_app = p["app_id"]
                    self.ws_output = p["code"].decode("utf-8", errors="replace").strip()
                    self.ws_syncs += 1
                    ack = self._ws_ack("run")
                    ack["cmd"] = "prog"
            elif sub == "stop":
                self.ws_running_idx = -1
                self.ws_running_app = ""
                ack = self._ws_ack("stop")
                ack["cmd"] = "prog"
            elif sub == "delete":
                idx = self._find(parts[2])
                if idx < 0:
                    ack = {"cmd": "prog", "ok": False, "error": "not_found"}
                elif idx == self.epd_running_idx:
                    ack = {"cmd": "prog", "ok": False, "error": "app_running_on_epd"}
                else:
                    removed = self.programs.pop(idx)
                    if self.epd_running_idx > idx:
                        self.epd_running_idx -= 1
                    if self.ws_running_idx == idx:
                        self.ws_running_idx = -1
                        self.ws_running_app = ""
                    ack = {"cmd": "prog", "ok": True, "subcmd": "delete", "app_id": removed["app_id"], "apps": len(self.programs)}
        elif verb in ("btn", "enc"):
            self.epd_touch_count += 1
            if cmd == "btn back":
                self.epd_screen = "HOME"
                self.latest_frame["screen"] = "HOME"
            ack = {"cmd": verb, "ok": True, "screen": self.epd_screen}

        return {
            "ack": ack,
            "new_frames": [],
            "latest_frame": self.latest_frame,
            "latest_snapshot": self.latest_snapshot,
        }


class WebScreenHttpTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sess = FakeFirmwareSession()
        self.bridge = web_screen.WebScreenBridge(self.sess, transport="qemu_bridge")
        self.srv = web_screen.create_server(self.bridge, host="127.0.0.1", port=0, web_dir=WEB_DIR)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                ct = resp.headers.get("Content-Type", "")
                return resp.status, json.loads(raw) if "application/json" in ct else raw
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8")
            return e.code, json.loads(raw) if raw.startswith("{") else raw

    def test_static_ui_served(self) -> None:
        for path, needle in [
            ("/", "A2179 Handheld OS"),
            ("/style.css", "--accent"),
            ("/app.js", "/api/programs"),
        ]:
            code, body = self._req("GET", path)
            self.assertEqual(code, 200)
            self.assertIn(needle, body)

    def test_programming_managing_games_and_epd_independence(self) -> None:
        frame_hash_before = self.sess.latest_frame["sha256"]

        code, health = self._req("GET", "/api/health")
        self.assertEqual(code, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["transport"], "qemu_bridge")

        code, conn = self._req("POST", "/api/connect", {"client_id": "browser"})
        self.assertEqual(code, 200)
        self.assertTrue(conn["ws_connected"])

        # Create & update a program
        code, saved = self._req("POST", "/api/programs", {
            "app_id": "hello_ide",
            "version": "1.0.0",
            "kind": "script",
            "code": "PRINT Hello IDE\nSENSOR\n",
        })
        self.assertEqual(code, 200)
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["app_id"], "hello_ide")

        code, readback = self._req("GET", "/api/programs/hello_ide")
        self.assertEqual(code, 200)
        self.assertIn("PRINT Hello IDE", readback["code"])

        # Run on second screen
        code, run_res = self._req("POST", "/api/programs/hello_ide/run")
        self.assertEqual(code, 200)
        self.assertEqual(run_res["ws_running_app"], "hello_ide")
        self.assertEqual(run_res["epd_screen"], "SENSORS")
        self.assertEqual(run_res["epd_running_app"], "compass")

        # Launch & play game on second screen
        code, gstart = self._req("POST", "/api/game/start", {"game_id": "snake"})
        self.assertEqual(code, 200)
        self.assertTrue(gstart["ws_game_active"])

        code, gin = self._req("POST", "/api/game/input", {"action": "eat", "score_delta": 60})
        self.assertEqual(code, 200)
        self.assertEqual(gin["ws_game_score"], 60)
        self.assertEqual(gin["ws_game_level"], 2)

        code, gstop = self._req("POST", "/api/game/stop")
        self.assertEqual(code, 200)
        self.assertFalse(gstop["ws_game_active"])

        # Deleting the program running on Mini E-Ink must be refused
        code, del_err = self._req("DELETE", "/api/programs/compass")
        self.assertEqual(code, 400)
        self.assertEqual(del_err["error"], "app_running_on_epd")

        # Deleting second-screen script succeeds
        code, del_ok = self._req("DELETE", "/api/programs/hello_ide")
        self.assertEqual(code, 200)
        self.assertTrue(del_ok["ok"])

        # Mini E-Ink stayed completely untouched throughout
        code, epd = self._req("GET", "/api/epd/frame")
        self.assertEqual(code, 200)
        self.assertEqual(epd["screen"], "SENSORS")
        self.assertEqual(epd["sha256"], frame_hash_before)
        self.assertEqual(self.sess.epd_touch_count, 0)

        # Disallowed EPD command is rejected
        code, bad_epd = self._req("POST", "/api/epd/input", {"cmd": "reboot"})
        self.assertEqual(code, 400)
        self.assertEqual(bad_epd["error"], "disallowed_epd_cmd")


if __name__ == "__main__":
    unittest.main(verbosity=2)
