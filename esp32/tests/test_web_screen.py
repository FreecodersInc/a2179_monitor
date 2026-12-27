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


class FakeNativeSession(FakeFirmwareSession):
    """FakeFirmwareSession plus native program slots, flash files and pipe output."""

    def __init__(self) -> None:
        super().__init__()
        self.native_programs: list[dict] = []
        self.native_state = "idle"
        self.native_id = ""
        self.native_output = ""
        self.runs = 0
        self.files = {"notes.txt": b"first line\nsecond line\n"}
        self.outputs = {
            "08_web_hello": "web_hello: native Xtensa program running on device|millis=12",
            "11_pipe_src": "pipe_src: sent",
            "12_pipe_dst": "pipe_in:|hello-pipe",
        }

    def send(self, cmd: str, timeout: float = 10.0) -> dict:
        parts = cmd.strip().split()
        verb = parts[0].lower()
        if verb == "native":
            sub = parts[1].lower()
            ack: dict = {"cmd": "native", "ok": True, "subcmd": sub}
            if sub == "begin":
                self._pending = parts[2]
            elif sub == "commit":
                pid = self._pending
                slot = next((p for p in self.native_programs if p["id"] == pid), None)
                if slot is None:
                    slot = {"slot": len(self.native_programs), "id": pid, "flash_addr": 65536, "size": 100}
                    self.native_programs.append(slot)
                ack.update({"id": pid, "slot": slot["slot"], "bytes": slot["size"]})
            elif sub == "list":
                ack.update({"native_count": len(self.native_programs), "programs": list(self.native_programs)})
            elif sub in ("start", "pipe"):
                pid = parts[-1] if sub == "pipe" else parts[2]
                self.native_id = pid
                self.native_state = "exited"
                self.runs += 1
                self.native_output = self.outputs.get(pid, "done")
                ack.update(self._native_status())
            elif sub == "stop":
                if self.native_state == "running":
                    self.native_state = "aborted"
                ack.update(self._native_status())
            elif sub in ("status", "debug"):
                ack.update(self._native_status())
            return {"ack": ack, "new_frames": [], "latest_frame": self.latest_frame, "latest_snapshot": self.latest_snapshot}
        if verb == "fs":
            sub = parts[1].lower()
            if sub == "list":
                ack = {"cmd": "fs", "ok": True, "count": len(self.files),
                       "files": [{"name": n, "size": len(d)} for n, d in self.files.items()]}
            elif sub == "read":
                data = self.files.get(parts[2])
                if data is None:
                    ack = {"cmd": "fs", "ok": False, "error": "not_found"}
                else:
                    ack = {"cmd": "fs", "ok": True, "name": parts[2], "size": len(data),
                           "data_b64": base64.b64encode(data).decode("ascii")}
            else:
                ack = {"cmd": "fs", "ok": False, "error": "unknown_subcmd"}
            return {"ack": ack, "new_frames": [], "latest_frame": self.latest_frame, "latest_snapshot": self.latest_snapshot}
        return super().send(cmd, timeout=timeout)

    def _native_status(self) -> dict:
        return {
            "native_state": self.native_state,
            "native_id": self.native_id,
            "native_exit": 8 if self.native_id == "08_web_hello" else 0,
            "native_reason": "return",
            "native_output": self.native_output,
            "iram_addr": "0x40080000",
            "iram_exec": True,
            "runs": self.runs,
            "executed_in_browser": False,
        }


class MonitorConsoleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sess = FakeNativeSession()
        self.bridge = web_screen.WebScreenBridge(self.sess, transport="qemu_bridge")
        self.srv = web_screen.create_server(self.bridge, host="127.0.0.1", port=0, web_dir=WEB_DIR)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()

    def _req(self, method: str, path: str, body: dict | None = None):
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

    def _console_texts(self, since: int = 0) -> tuple[list[str], dict]:
        code, data = self._req("GET", f"/api/console?since={since}")
        self.assertEqual(code, 200)
        return [ln["text"] for ln in data["lines"]], data

    def test_page_reads_as_handheld_os_monitor(self) -> None:
        code, html = self._req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("<title>Handheld OS Monitor</title>", html)
        self.assertIn("Handheld OS Monitor", html)
        self.assertNotIn("Second Screen", html)
        self.assertNotIn("second screen", html.lower())
        self.assertIn("Native Xtensa", html)
        self.assertIn("Live Console", html)
        self.assertIn("Load &amp; Run", html)
        self.assertIn("executed by Handheld OS on the ESP32", html)
        for needle in ('id="liveConsoleOut"', 'id="consoleCmdInput"', 'id="btnConsoleClear"',
                       'id="btnNativeLoadRun"', 'id="btnNativePipe"', 'id="nativeSlot"', 'id="nativeBuiltin"',
                       'id="epdCanvas"', 'id="progTableBody"', 'id="gameCanvas"', 'id="telemetryGrid"'):
            self.assertIn(needle, html)
        code, js = self._req("GET", "/app.js")
        self.assertEqual(code, 200)
        self.assertIn("/api/console", js)
        self.assertNotIn("JSON.stringify(obj, null, 2)", js)
        self.assertNotIn("second screen", js.lower())

    def test_split_native_output_lines(self) -> None:
        lines = web_screen.WebScreenBridge.split_native_output("pipe_in:|hello-pipe|millis=12")
        self.assertEqual(lines, ["pipe_in:", "hello-pipe", "millis=12"])
        self.assertEqual(web_screen.WebScreenBridge.split_native_output(""), [])

    def test_console_shows_program_output_as_lines_not_pipe_glued_json(self) -> None:
        image = b"HOSX" + bytes(64)
        code, loaded = self._req("POST", "/api/native/load", {"id": "08_web_hello", "hos_b64": base64.b64encode(image).decode()})
        self.assertEqual(code, 200)
        self.assertTrue(loaded["ok"])
        code, res = self._req("POST", "/api/console/cmd", {"line": "run 0 3000"})
        self.assertEqual(code, 200, res)
        texts, data = self._console_texts()
        self.assertIn("hos> run 0 3000".replace("hos> ", ""), texts)
        self.assertIn("web_hello: native Xtensa program running on device", texts)
        self.assertIn("millis=12", texts)
        joined = "\n".join(texts)
        self.assertNotIn("|", joined)
        self.assertNotIn("native_output", joined)
        self.assertTrue(any("exit code 8" in t for t in texts), texts)
        self.assertEqual(data["native"]["native_state"], "exited")
        self.assertFalse(data["native"]["executed_in_browser"])
        for ln in data["lines"]:
            self.assertIn("seq", ln)
            self.assertRegex(ln["time"], r"^\d\d:\d\d:\d\d$")
        # incremental cursor: nothing new after the latest cursor
        later, _ = self._console_texts(data["cursor"])
        self.assertEqual(later, [])

    def test_console_commands_help_ls_cat_pipe_status(self) -> None:
        self._req("POST", "/api/console/cmd", {"line": "help"})
        texts, _ = self._console_texts()
        self.assertTrue(any(t.startswith("Monitor commands") for t in texts))
        self._req("POST", "/api/console/cmd", {"line": "ls"})
        self._req("POST", "/api/console/cmd", {"line": "cat notes.txt"})
        texts, _ = self._console_texts()
        self.assertTrue(any(t.startswith("notes.txt  ") for t in texts), texts)
        self.assertIn("first line", texts)
        self.assertIn("second line", texts)
        for pid in ("11_pipe_src", "12_pipe_dst"):
            self._req("POST", "/api/native/load", {"id": pid, "hos_b64": base64.b64encode(b"HOSX" + bytes(32)).decode()})
        code, res = self._req("POST", "/api/console/cmd", {"line": "pipe 0 1"})
        self.assertEqual(code, 200, res)
        self._req("POST", "/api/console/cmd", {"line": "status"})
        self._req("POST", "/api/console/cmd", {"line": "progs"})
        texts, _ = self._console_texts()
        self.assertIn("pipe 11_pipe_src -> 12_pipe_dst started on the ESP32", texts)
        self.assertIn("hello-pipe", texts)
        self.assertTrue(any(t.startswith("slot 0  11_pipe_src") for t in texts), texts)
        code, missing = self._req("POST", "/api/console/cmd", {"line": "run 9"})
        self.assertEqual(code, 400)
        texts, _ = self._console_texts()
        self.assertIn("no program in slot 9", texts)

    def test_builtins_endpoint_lists_host_programs(self) -> None:
        code, data = self._req("GET", "/api/native/builtins")
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertIsInstance(data["programs"], list)

    def test_existing_endpoints_still_work(self) -> None:
        for path in ("/api/health", "/api/state", "/api/programs", "/api/native", "/api/native/status", "/style.css"):
            code, _ = self._req("GET", path)
            self.assertEqual(code, 200, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
