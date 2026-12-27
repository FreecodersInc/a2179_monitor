#!/usr/bin/env python3
"""Virtual browser second-screen host bridge for A2179 Handheld OS.

No separate GPU/video chip: the browser renders the rich second screen
(programming IDE, program manager, interactive games, telemetry), while the
handheld's mini 2.9" e-ink screen stays on its active program and modes.

On real hardware, ESP32 exchanges second-screen state over Wi-Fi.
In QEMU emulation, this bridge relays state over the existing UART0 / TCP
control channel (qemu_session.py) rather than pretending RF exists.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import socket
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

TOOLS_DIR = Path(__file__).resolve().parent
WEB_DIR = TOOLS_DIR.parent / "web"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import qemu_session  # noqa: E402


class WifiTcpSession(qemu_session._BaseSession):
    """Line-oriented TCP session for talking to a real ESP32 over Wi-Fi."""

    def __init__(self, host: str, port: int, timeout: float = 10.0) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(None)
        self._write_lock = threading.Lock()
        self._ready_ev.set()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        try:
            fh = self._sock.makefile("r", encoding="utf-8", errors="replace")
            for raw in fh:
                self._on_line(raw)
        except OSError:
            pass
        finally:
            self._closed.set()

    def _write_line(self, cmd: str) -> None:
        with self._write_lock:
            self._sock.sendall((cmd + "\n").encode("utf-8"))

    def close(self) -> None:
        super().close()
        try:
            self._sock.close()
        except OSError:
            pass


class WebScreenBridge:
    """Thread-safe bridge between HTTP browser clients and Handheld OS."""

    def __init__(self, session: Any, transport: str = "qemu_bridge") -> None:
        self.session = session
        self.transport = transport
        self._lock = threading.Lock()

    def send_cmd(self, cmd: str, timeout: float = 10.0) -> dict:
        with self._lock:
            return self.session.send(cmd, timeout=timeout)

    def ensure_connected(self, client_id: str = "browser") -> dict:
        res = self.send_cmd(f"ws connect {client_id} {self.transport}")
        if not res["ack"].get("ok") and res["ack"].get("error") == "wifi_disabled":
            self.send_cmd("periph wifi on")
            res = self.send_cmd(f"ws connect {client_id} {self.transport}")
        return res["ack"]

    def get_state(self) -> dict:
        res = self.send_cmd("ws status")
        ack = dict(res["ack"])
        frame = res.get("latest_frame")
        frame_meta = None
        if frame:
            frame_meta = {
                "frame": frame["frame"],
                "screen": frame["screen"],
                "w": frame["w"],
                "h": frame["h"],
                "sha256": frame["sha256"],
            }
        return {
            "ok": bool(ack.get("ok")),
            "bridge_transport": self.transport,
            "ws": ack,
            "epd_frame": frame_meta,
            "snapshot": res.get("latest_snapshot"),
        }

    def get_epd_frame(self) -> dict:
        with self._lock:
            frame = getattr(self.session, "latest_frame", None)
        if not frame:
            res = self.send_cmd("render")
            frame = res.get("latest_frame")
        if not frame:
            return {"ok": False, "error": "no_frame"}
        return {
            "ok": True,
            "frame": frame["frame"],
            "screen": frame["screen"],
            "w": frame["w"],
            "h": frame["h"],
            "sha256": frame["sha256"],
            "fb_b64": base64.b64encode(frame["fb"]).decode("ascii"),
        }

    def epd_input(self, cmd: str) -> dict:
        allowed = {"btn action", "btn back", "btn enc_sw", "enc 1", "enc -1", "render"}
        clean = cmd.strip()
        if clean not in allowed:
            return {"ok": False, "error": "disallowed_epd_cmd"}
        res = self.send_cmd(clean)
        return res["ack"]

    def set_view(self, view: str) -> dict:
        return self.send_cmd(f"ws view {view.strip()}")["ack"]

    def list_programs(self) -> dict:
        return self.send_cmd("prog list")["ack"]

    def read_program(self, app_id: str) -> dict:
        ack = dict(self.send_cmd(f"prog read {app_id.strip()}")["ack"])
        if ack.get("ok") and "payload_b64" in ack:
            raw = base64.b64decode(ack["payload_b64"])
            ack["code"] = raw.decode("utf-8", errors="replace")
        return ack

    def save_program(
        self,
        app_id: str,
        version: str,
        kind: str,
        code: str,
        transport: str = "wifi",
    ) -> dict:
        clean_id = "".join(c for c in app_id.strip() if c.isalnum() or c in "_-")[:23]
        clean_ver = "".join(c for c in version.strip() if c.isalnum() or c in "._-")[:15] or "1.0.0"
        clean_kind = kind.strip().lower()
        clean_tr = "ble" if transport.strip().lower() == "ble" else "wifi"
        if not clean_id:
            return {"ok": False, "error": "invalid_app_id"}
        raw = code.encode("utf-8")
        if len(raw) == 0:
            return {"ok": False, "error": "empty_code"}
        if len(raw) > 1500:
            return {"ok": False, "error": "code_too_large"}
        b64 = base64.b64encode(raw).decode("ascii")
        return self.send_cmd(f"prog save {clean_id} {clean_ver} {clean_kind} {b64} {clean_tr}")["ack"]

    def run_program(self, app_id: str) -> dict:
        return self.send_cmd(f"prog run {app_id.strip()}")["ack"]

    def stop_program(self) -> dict:
        return self.send_cmd("prog stop")["ack"]

    def delete_program(self, app_id: str) -> dict:
        return self.send_cmd(f"prog delete {app_id.strip()}")["ack"]

    def epd_launch_program(self, app_id: str) -> dict:
        return self.send_cmd(f"prog epd_launch {app_id.strip()}")["ack"]

    def epd_stop_program(self) -> dict:
        return self.send_cmd("prog epd_stop")["ack"]

    def game_start(self, game_id: str) -> dict:
        clean = "".join(c for c in game_id.strip() if c.isalnum() or c in "_-")[:23]
        if not clean:
            return {"ok": False, "error": "invalid_game_id"}
        return self.send_cmd(f"ws game start {clean}")["ack"]

    def game_input(self, action: str, score_delta: int = 0) -> dict:
        clean = "".join(c for c in action.strip() if c.isalnum() or c in "_-")[:15]
        if not clean:
            return {"ok": False, "error": "invalid_action"}
        return self.send_cmd(f"ws game input {clean} {int(score_delta)}")["ack"]

    def game_stop(self) -> dict:
        return self.send_cmd("ws game stop")["ack"]


    # ---- Native Xtensa programs -------------------------------------------
    # The browser never executes native code. These calls only forward load,
    # start, debug and stop requests to Handheld OS on the ESP32, which loads
    # the HOSX binary from external flash into IRAM and runs it there.

    def native_load(self, prog_id: str, hos_b64: str) -> dict:
        clean_id = "".join(c for c in prog_id.strip() if c.isalnum() or c in "_-")[:23]
        if not clean_id:
            return {"ok": False, "error": "invalid_id"}
        try:
            raw = base64.b64decode(hos_b64, validate=True)
        except Exception:
            return {"ok": False, "error": "bad_base64"}
        if not raw.startswith(b"HOSX"):
            return {"ok": False, "error": "not_hosx_binary"}
        ack = self.send_cmd(f"native begin {clean_id} {len(raw)}")["ack"]
        if not ack.get("ok"):
            return ack
        chunk = 1200
        for i in range(0, len(raw), chunk):
            part = base64.b64encode(raw[i : i + chunk]).decode("ascii")
            ack = self.send_cmd(f"native chunk {part}")["ack"]
            if not ack.get("ok"):
                return ack
        return self.send_cmd("native commit")["ack"]

    def native_list(self) -> dict:
        return self.send_cmd("native list")["ack"]

    def native_start(self, prog_id: str, timeout_ms: int = 0) -> dict:
        cmd = f"native start {prog_id.strip()}"
        if timeout_ms:
            cmd += f" {int(timeout_ms)}"
        return self.send_cmd(cmd)["ack"]

    def native_status(self) -> dict:
        return self.send_cmd("native status")["ack"]

    def native_debug(self) -> dict:
        ack = dict(self.send_cmd("native debug")["ack"])
        ack["executed_in_browser"] = False
        return ack

    def native_stop(self) -> dict:
        return self.send_cmd("native stop")["ack"]

    def raw_cmd(self, cmd: str) -> dict:
        clean = cmd.strip()
        if not clean or "\n" in clean or "\r" in clean:
            return {"ok": False, "error": "invalid_cmd"}
        return self.send_cmd(clean)["ack"]


def make_handler(bridge: WebScreenBridge, web_dir: Path):
    web_root = web_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 65536))
            try:
                obj = json.loads(raw.decode("utf-8"))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}

        def _serve_static(self, req_path: str) -> None:
            rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
            target = (web_root / rel).resolve()
            if not str(target).startswith(str(web_root)) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/health":
                self._send_json({"ok": True, "alive": bridge.session.is_alive(), "transport": bridge.transport})
                return
            if path == "/api/state":
                self._send_json(bridge.get_state())
                return
            if path == "/api/epd/frame":
                self._send_json(bridge.get_epd_frame())
                return
            if path == "/api/native":
                self._send_json(bridge.native_list())
                return
            if path == "/api/native/status":
                self._send_json(bridge.native_status())
                return
            if path == "/api/native/debug":
                self._send_json(bridge.native_debug())
                return
            if path == "/api/programs":
                self._send_json(bridge.list_programs())
                return
            if path.startswith("/api/programs/"):
                app_id = unquote(path[len("/api/programs/"):]).strip("/")
                if app_id and "/" not in app_id:
                    res = bridge.read_program(app_id)
                    self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND)
                    return
            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            body = self._read_json()

            if path == "/api/native/load":
                res = bridge.native_load(str(body.get("id", "")), str(body.get("hos_b64", "")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/native/start":
                res = bridge.native_start(str(body.get("id", "")), int(body.get("timeout_ms", 0) or 0))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/native/stop":
                res = bridge.native_stop()
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/connect":
                res = bridge.ensure_connected(str(body.get("client_id", "browser")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/view":
                res = bridge.set_view(str(body.get("view", "ide")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/epd/input":
                res = bridge.epd_input(str(body.get("cmd", "")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/programs":
                res = bridge.save_program(
                    str(body.get("app_id", "")),
                    str(body.get("version", "1.0.0")),
                    str(body.get("kind", "script")),
                    str(body.get("code", "")),
                    str(body.get("transport", "wifi")),
                )
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/programs/stop":
                self._send_json(bridge.stop_program())
                return
            if path == "/api/programs/epd_stop":
                self._send_json(bridge.epd_stop_program())
                return
            if path.startswith("/api/programs/") and path.endswith("/run"):
                app_id = unquote(path[len("/api/programs/") : -len("/run")]).strip("/")
                res = bridge.run_program(app_id)
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path.startswith("/api/programs/") and path.endswith("/epd_launch"):
                app_id = unquote(path[len("/api/programs/") : -len("/epd_launch")]).strip("/")
                res = bridge.epd_launch_program(app_id)
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/game/start":
                res = bridge.game_start(str(body.get("game_id", "snake")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/game/input":
                res = bridge.game_input(str(body.get("action", "")), int(body.get("score_delta", 0)))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/game/stop":
                self._send_json(bridge.game_stop())
                return
            if path == "/api/cmd":
                res = bridge.raw_cmd(str(body.get("cmd", "")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": False, "error": "not_found"}, HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path.startswith("/api/programs/"):
                app_id = unquote(path[len("/api/programs/"):]).strip("/")
                res = bridge.delete_program(app_id)
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": False, "error": "not_found"}, HTTPStatus.NOT_FOUND)

    return Handler


def create_server(
    bridge: WebScreenBridge,
    host: str = "127.0.0.1",
    port: int = 8179,
    web_dir: Path = WEB_DIR,
) -> ThreadingHTTPServer:
    handler_cls = make_handler(bridge, web_dir)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flash-image", help="Path to merged 4MB flash_image.bin (spawns QEMU)")
    ap.add_argument("--connect", help="Attach to running qemu_session.py TCP host:port")
    ap.add_argument("--wifi-host", help="Connect directly to a real ESP32 over Wi-Fi host:port")
    ap.add_argument("--out-dir", help="Optional output dir for QEMU UART log")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8179, help="HTTP port (default 8179)")
    a = ap.parse_args(argv)

    if not a.flash_image and not a.connect and not a.wifi_host:
        ap.error("Provide --flash-image, --connect host:port, or --wifi-host host:port")

    if a.wifi_host:
        h, p = a.wifi_host.rsplit(":", 1)
        sess: Any = WifiTcpSession(h, int(p))
        transport = "wifi"
    elif a.connect:
        h, p = a.connect.rsplit(":", 1)
        sess = qemu_session.RemoteSession(h, int(p)).connect()
        transport = "qemu_bridge"
    else:
        sess = qemu_session.QemuSession(a.flash_image, out_dir=a.out_dir).start()
        transport = "qemu_bridge"

    bridge = WebScreenBridge(sess, transport=transport)
    bridge.ensure_connected("browser")
    srv = create_server(bridge, host=a.host, port=a.port)
    actual_host, actual_port = srv.server_address
    print(f"[web-screen] Handheld OS browser second screen ready at http://{actual_host}:{actual_port}/ ({transport})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        sess.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
