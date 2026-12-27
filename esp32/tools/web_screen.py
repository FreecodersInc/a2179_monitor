#!/usr/bin/env python3
"""Handheld OS Monitor host bridge for A2179 Handheld OS.

No separate GPU/video chip: the browser renders the Handheld OS Monitor
(live console, Load & Run for native programs, programming IDE, program
manager, games, telemetry), while the handheld's mini 2.9" e-ink screen
stays on its active program and modes.

On real hardware, ESP32 exchanges monitor state over Wi-Fi.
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
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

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

    # ---- Handheld OS Monitor live console ---------------------------------
    # The firmware stores native program output as chunks joined by "|" (and
    # turns newlines into spaces). The console turns that back into one
    # readable line per chunk, adds OS events, command echoes and replies,
    # and serves them incrementally through /api/console?since=<cursor>.

    CONSOLE_MAX_LINES = 4000

    def _console_init(self) -> None:
        if hasattr(self, "_console_lines"):
            return
        self._console_lock = threading.Lock()
        self._console_lines: list[dict] = []
        self._console_seq = 0
        self._console_seen_output = ""
        self._console_seen_key: tuple | None = None
        self._console_seen_state = ""
        self._console_last_native: dict = {}
        self._console_seen_ws_output = ""
        self._console_cmd_lock = threading.RLock()
        self.console_add("system", "Handheld OS Monitor ready. Type help for commands.")

    def console_add(self, kind: str, text: str) -> None:
        self._console_init()
        text = str(text).replace("\r", "")
        with self._console_lock:
            for part in text.split("\n"):
                self._console_seq += 1
                self._console_lines.append({
                    "seq": self._console_seq,
                    "time": time.strftime("%H:%M:%S"),
                    "kind": kind,
                    "text": part,
                })
            if len(self._console_lines) > self.CONSOLE_MAX_LINES:
                del self._console_lines[: len(self._console_lines) - self.CONSOLE_MAX_LINES]

    @staticmethod
    def split_native_output(raw: str) -> list[str]:
        """Split the firmware's "|"-joined native output into clean lines."""
        if not raw:
            return []
        text = raw.replace("\\n", "\n").replace("\\r", "").replace("\\t", " ")
        lines: list[str] = []
        for chunk in text.split("|"):
            for line in chunk.split("\n"):
                line = line.strip()
                if line:
                    lines.append(line)
        return lines

    def _console_track_native(self, st: dict) -> None:
        if not isinstance(st, dict) or "native_state" not in st:
            return
        self._console_init()
        state = str(st.get("native_state", ""))
        pid = str(st.get("native_id", ""))
        runs = st.get("runs")
        output = str(st.get("native_output", "") or "")
        key = (pid, runs)
        prev_out = self._console_seen_output
        new_run = key != self._console_seen_key
        if new_run:
            if self._console_seen_key is not None and state == "running":
                self.console_add("event", f"program {pid} started on the ESP32")
            fresh = output
        elif output.startswith(prev_out):
            fresh = output[len(prev_out):]
            if fresh.startswith("|"):
                fresh = fresh[1:]
        else:
            fresh = output
        for line in self.split_native_output(fresh):
            self.console_add("program", line)
        prev_state = self._console_seen_state
        if state != prev_state and state not in ("running", "") and prev_state in ("running", "starting"):
            reason = st.get("native_reason", "")
            self.console_add("event", f"program {pid} {state}: exit code {st.get('native_exit', 0)}"
                             + (f", reason {reason}" if reason else "")
                             + (f", IRAM {st.get('iram_addr')}" if st.get("iram_addr") else ""))
        elif state == "running" and prev_state == "starting":
            pass
        elif state == "running" and prev_state not in ("running", "") and not new_run:
            self.console_add("event", f"program {pid} running on the ESP32")
        self._console_seen_output = output
        self._console_seen_key = key
        self._console_seen_state = state
        self._console_last_native = {
            k: st.get(k) for k in (
                "native_state", "native_id", "native_exit", "native_reason", "iram_addr",
                "iram_exec", "runs", "elapsed_ms", "timeout_ms", "executed_in_browser")
            if k in st
        }

    def _console_track_ws(self, ws: dict) -> None:
        out = ws.get("ws_output") if isinstance(ws, dict) else None
        if not isinstance(out, str):
            return
        self._console_init()
        prev = self._console_seen_ws_output
        if out == prev:
            return
        fresh = out[len(prev):] if out.startswith(prev) else out
        for line in fresh.replace("\\n", "\n").split("\n"):
            if line.strip():
                self.console_add("os", line.rstrip())
        self._console_seen_ws_output = out

    def console_poll_device(self) -> dict:
        self._console_init()
        try:
            st = self.native_status()
        except Exception:
            st = {}
        self._console_track_native(st)
        try:
            ws = self.send_cmd("ws status").get("ack", {})
        except Exception:
            ws = {}
        self._console_track_ws(ws)
        return st if isinstance(st, dict) else {}

    def console_read(self, since: int = 0) -> dict:
        self._console_init()
        st = self.console_poll_device()
        with self._console_lock:
            lines = [dict(ln) for ln in self._console_lines if ln["seq"] > since]
            cursor = self._console_seq
        native = dict(self._console_last_native)
        if isinstance(st, dict) and "native_state" in st:
            native = {k: st.get(k) for k in (
                "native_state", "native_id", "native_exit", "native_reason", "iram_addr",
                "iram_exec", "runs", "elapsed_ms", "timeout_ms") if k in st}
        native["executed_in_browser"] = False
        return {
            "ok": True,
            "cursor": cursor,
            "lines": lines,
            "text": "\n".join(ln["text"] for ln in lines),
            "native": native,
        }

    def native_builtins(self) -> dict:
        dirs: list[Path] = []
        env_dir = __import__("os").environ.get("A2179_NATIVE_BUILD_DIR")
        if env_dir:
            dirs.append(Path(env_dir))
        dirs += [Path("/tmp/a2179_native_apps"), Path("/tmp/a2179_native_py_test"), TOOLS_DIR.parent / "apps" / "build"]
        found: dict[str, dict] = {}
        for d in dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.hos")):
                if f.stem in found:
                    continue
                try:
                    size = f.stat().st_size
                    magic_ok = f.read_bytes()[:4] == b"HOSX"
                except OSError:
                    continue
                if magic_ok:
                    found[f.stem] = {"id": f.stem, "size": size, "path": str(f)}
        return {"ok": True, "programs": [found[k] for k in sorted(found)]}

    def _builtin_path(self, name: str) -> Path | None:
        clean = "".join(c for c in name.strip() if c.isalnum() or c in "_-")
        for p in self.native_builtins()["programs"]:
            if p["id"] == clean:
                return Path(p["path"])
        return None

    def _resolve_native_ref(self, ref: str) -> str | None:
        ref = ref.strip()
        if ref.isdigit():
            listing = self.native_list()
            for p in listing.get("programs", []) or []:
                if int(p.get("slot", -1)) == int(ref):
                    return str(p.get("id"))
            return None
        return ref

    def console_mark_launch(self) -> None:
        """Forget the previous run's output so a rerun with identical output is shown again."""
        self._console_init()
        self.console_poll_device()
        self._console_seen_output = ""
        self._console_seen_key = None
        self._console_seen_state = "starting"

    def native_pipe(self, first: str, second: str, timeout_ms: int = 0) -> dict:
        cmd = f"native pipe {first.strip()} {second.strip()}"
        if timeout_ms:
            cmd += f" {int(timeout_ms)}"
        return self.send_cmd(cmd)["ack"]

    def _reply_lines(self, ack: dict) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if not isinstance(ack, dict):
            return [("reply", str(ack))]
        if ack.get("ok") is False:
            out.append(("error", "error: " + str(ack.get("error", "failed"))))
        if "programs" in ack and isinstance(ack["programs"], list):
            if not ack["programs"]:
                out.append(("reply", "(no programs)"))
            for p in ack["programs"]:
                if "slot" in p and "id" in p and "app_id" not in p:
                    out.append(("reply", f"slot {p.get('slot')}  {p.get('id')}  {p.get('size', '?')} B"))
                else:
                    out.append(("reply", f"{p.get('app_id', p.get('id'))}  v{p.get('version', '?')}  {p.get('kind', '')}  {p.get('size', '?')} B"))
        if "files" in ack and isinstance(ack["files"], list):
            if not ack["files"]:
                out.append(("reply", "(no files)"))
            for f in ack["files"]:
                out.append(("reply", f"{f.get('name')}  {f.get('size', '?')} B"))
        if "text" in ack and isinstance(ack["text"], str):
            for line in ack["text"].split("\n"):
                out.append(("reply", line))
        if "native_state" in ack:
            state = ack.get("native_state")
            line = f"native {ack.get('native_id') or '-'}: {state}"
            if state != "running":
                line += f", exit code {ack.get('native_exit', 0)}"
                if ack.get("native_reason"):
                    line += f", reason {ack.get('native_reason')}"
            if ack.get("iram_addr"):
                line += f", IRAM {ack.get('iram_addr')}"
            out.append(("reply", line))
        if "slot" in ack and "id" in ack and "native_state" not in ack:
            out.append(("reply", f"loaded {ack.get('id')} into slot {ack.get('slot')} ({ack.get('size', ack.get('bytes', '?'))} B)"))
        skip = {"ok", "error", "programs", "files", "text", "native_output", "payload_b64", "data_b64",
                "v", "seq", "t_us", "src", "event", "cursor",
                "native_state", "native_id", "native_exit", "native_reason", "iram_addr", "cmd", "screen"}
        if not out:
            extras = [f"{k}={v}" for k, v in ack.items()
                      if k not in skip and not isinstance(v, (dict, list))]
            if extras and not ("programs" in ack or "files" in ack):
                out.append(("reply", " ".join(extras[:14])))
        if not out:
            out.append(("reply", "ok"))
        return out

    CONSOLE_HELP = [
        "Monitor commands:",
        "  help                 show this help",
        "  ls | fs list         list files on external flash",
        "  cat <file>           show a file from external flash",
        "  progs                list native programs loaded on the device (slot, id, size)",
        "  builtins             list built-in .hos programs available on the host",
        "  load <app>           load a built-in .hos program onto the device",
        "  run <slot|id> [ms]   run a loaded native program on the ESP32",
        "  pipe <a> <b> [ms]    run program a, feed its stdout into program b",
        "  stop                 stop the running native program",
        "  status               show native program state, exit code and IRAM address",
        "  clear                clear the console view",
        "  <device command>     any other line is sent to Handheld OS as a control command",
        "Native programs run on the ESP32, never in the browser.",
    ]

    def console_command(self, line: str) -> dict:
        self._console_init()
        with self._console_cmd_lock:
            return self._console_command_locked(line)

    def _console_command_locked(self, line: str) -> dict:
        clean = str(line).strip()
        if not clean or "\n" in clean or "\r" in clean:
            return {"ok": False, "error": "invalid_cmd"}
        self.console_add("cmd", clean)
        parts = clean.split()
        verb = parts[0].lower()
        replies: list[tuple[str, str]] = []
        ok = True

        def dev(cmd: str) -> dict:
            return self.send_cmd(cmd)["ack"]

        try:
            if verb == "help":
                replies = [("reply", h) for h in self.CONSOLE_HELP]
            elif verb == "ls" or (verb == "fs" and len(parts) > 1 and parts[1].lower() == "list"):
                ack = dev("fs list")
                ok = bool(ack.get("ok"))
                replies = self._reply_lines(ack)
            elif verb == "cat" or (verb == "fs" and len(parts) > 1 and parts[1].lower() == "read"):
                if len(parts) < 2 or (verb == "fs" and len(parts) < 3):
                    ok, replies = False, [("error", "usage: cat <file>")]
                else:
                    name = parts[2] if verb == "fs" else parts[1]
                    ack = dev(f"fs read {name}")
                    ok = bool(ack.get("ok"))
                    if ok and "text" not in ack and "data_b64" in ack:
                        ack = dict(ack)
                        ack["text"] = base64.b64decode(ack["data_b64"]).decode("utf-8", errors="replace")
                    replies = self._reply_lines(ack)
            elif verb == "progs" or (verb == "native" and len(parts) > 1 and parts[1].lower() == "list"):
                ack = self.native_list()
                ok = bool(ack.get("ok"))
                replies = self._reply_lines(ack)
            elif verb == "builtins":
                b = self.native_builtins()["programs"]
                replies = [("reply", f"{p['id']}  {p['size']} B") for p in b] or [("reply", "(no built-in .hos files found on host)")]
            elif verb == "load":
                if len(parts) < 2:
                    ok, replies = False, [("error", "usage: load <app>")]
                else:
                    path = self._builtin_path(parts[1])
                    if path is None:
                        listing = self.native_list().get("programs", []) or []
                        if any(p.get("id") == parts[1] for p in listing):
                            replies = [("reply", f"{parts[1]} is already loaded on the device")]
                        else:
                            ok = False
                            replies = [("error", f"no built-in program named {parts[1]} (upload a .hos file from the Load & Run panel)")]
                    else:
                        ack = self.native_load(path.stem, base64.b64encode(path.read_bytes()).decode("ascii"))
                        ok = bool(ack.get("ok"))
                        replies = self._reply_lines(ack)
            elif verb == "run" or (verb == "native" and len(parts) > 1 and parts[1].lower() in ("start", "run")):
                args = parts[2:] if verb == "native" else parts[1:]
                if not args:
                    ok, replies = False, [("error", "usage: run <slot|id> [timeout_ms]")]
                else:
                    pid = self._resolve_native_ref(args[0])
                    if pid is None:
                        ok, replies = False, [("error", f"no program in slot {args[0]}")]
                    else:
                        timeout = int(args[1]) if len(args) > 1 and args[1].isdigit() else 0
                        self.console_mark_launch()
                        ack = self.native_start(pid, timeout)
                        ok = bool(ack.get("ok"))
                        if ok:
                            replies = [("event", f"started {pid} on the ESP32")]
                        else:
                            replies = self._reply_lines(ack)
            elif verb == "pipe" or (verb == "native" and len(parts) > 1 and parts[1].lower() == "pipe"):
                args = parts[2:] if verb == "native" else parts[1:]
                if len(args) < 2:
                    ok, replies = False, [("error", "usage: pipe <slotA|idA> <slotB|idB> [timeout_ms]")]
                else:
                    a = self._resolve_native_ref(args[0])
                    b = self._resolve_native_ref(args[1])
                    if a is None or b is None:
                        ok, replies = False, [("error", "no program in the requested slot")]
                    else:
                        timeout = int(args[2]) if len(args) > 2 and args[2].isdigit() else 0
                        self.console_mark_launch()
                        ack = self.native_pipe(a, b, timeout)
                        ok = bool(ack.get("ok"))
                        replies = [("event", f"pipe {a} -> {b} started on the ESP32")] if ok else self._reply_lines(ack)
            elif verb == "stop" or (verb == "native" and len(parts) > 1 and parts[1].lower() == "stop"):
                ack = self.native_stop()
                ok = bool(ack.get("ok"))
                self._console_track_native(ack)
                replies = [("event", "stop requested")] if ok else self._reply_lines(ack)
            elif verb == "status" or (verb == "native" and len(parts) > 1 and parts[1].lower() in ("status", "debug")):
                ack = self.native_status()
                ok = bool(ack.get("ok", True))
                self._console_track_native(ack)
                replies = self._reply_lines(ack)
            elif verb == "clear":
                replies = []
            else:
                ack = self.raw_cmd(clean)
                ok = bool(ack.get("ok", False))
                if "native_state" in ack:
                    self._console_track_native(ack)
                replies = self._reply_lines(ack)
        except Exception as exc:  # device timeout etc.
            ok = False
            replies = [("error", f"error: {exc}")]
        for kind, text in replies:
            self.console_add(kind, text)
        self.console_poll_device()
        return {"ok": ok, "line": clean, "replies": [{"kind": k, "text": t} for k, t in replies]}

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
            if path == "/api/native/builtins":
                self._send_json(bridge.native_builtins())
                return
            if path == "/api/console":
                qs = parse_qs(urlparse(self.path).query)
                try:
                    since = int((qs.get("since") or ["0"])[0] or 0)
                except ValueError:
                    since = 0
                self._send_json(bridge.console_read(max(0, since)))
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

            if path == "/api/console/cmd":
                res = bridge.console_command(str(body.get("line", "")))
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/native/load":
                pid = str(body.get("id", ""))
                res = bridge.native_load(pid, str(body.get("hos_b64", "")))
                if res.get("ok"):
                    bridge.console_add("event", f"loaded {res.get('id', pid)} into slot {res.get('slot', '?')} ({res.get('size', res.get('bytes', '?'))} B) from upload or monitor")
                else:
                    bridge.console_add("error", f"load {pid} failed: {res.get('error', 'unknown')}")
                self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/native/start":
                bridge.console_mark_launch()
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
    print(f"[web-screen] Handheld OS Monitor ready at http://{actual_host}:{actual_port}/ ({transport})", flush=True)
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
