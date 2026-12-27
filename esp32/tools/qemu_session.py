#!/usr/bin/env python3
"""Long-lived Espressif QEMU session + unified external control channel.

Boots the Handheld OS once in QEMU and keeps it running until closed.
Both scripted checks (scenario_check.py) and the interactive desktop window
(handheld_gui.py) send the exact same line-oriented commands over this channel
and receive parsed A2179TRACE events and decoded 296x128 EPD frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import epd_viewer  # noqa: E402
import run_qemu    # noqa: E402

PREFIX = "A2179TRACE "


def parse_trace_line(line: str) -> dict | None:
    idx = line.find(PREFIX)
    if idx < 0:
        return None
    payload = line[idx + len(PREFIX):].strip()
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def decode_epd_event(obj: dict) -> dict | None:
    if obj.get("event") != "epd_frame" or "rle" not in obj:
        return None
    w = int(obj.get("w", 296))
    h = int(obj.get("h", 128))
    fb = epd_viewer.decode_rle(obj["rle"], w, h)
    return {
        "frame": int(obj.get("frame", 0)),
        "screen": str(obj.get("screen", "UNKNOWN")),
        "w": w,
        "h": h,
        "fb": fb,
        "sha256": hashlib.sha256(fb).hexdigest()[:16],
    }


class _BaseSession:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ack_q: queue.Queue[dict] = queue.Queue()
        self._ready_ev = threading.Event()
        self._closed = threading.Event()
        self.events: list[dict] = []
        self.frames: list[dict] = []
        self.latest_frame: dict | None = None
        self.latest_snapshot: dict | None = None
        self._listeners: list[Callable[[str, dict | None, dict | None], None]] = []

    def add_listener(self, cb: Callable[[str, dict | None, dict | None], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def _on_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        obj = parse_trace_line(line)
        frame = None
        if obj is not None:
            with self._lock:
                self.events.append(obj)
            ev = obj.get("event")
            if ev == "session_ready":
                self._ready_ev.set()
            elif ev == "epd_frame":
                try:
                    frame = decode_epd_event(obj)
                except ValueError:
                    frame = None
                if frame is not None:
                    with self._lock:
                        self.frames.append(frame)
                        self.latest_frame = frame
            elif ev == "sensors_snapshot":
                with self._lock:
                    self.latest_snapshot = obj
            elif ev == "ctrl_ack":
                self._ack_q.put(obj)

        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(line, obj, frame)
            except Exception:
                pass

    def wait_ready(self, timeout: float = 45.0) -> bool:
        return self._ready_ev.wait(timeout=timeout)

    def prepare_reboot(self) -> None:
        self._ready_ev.clear()

    def wait_reboot(self, timeout: float = 45.0) -> bool:
        return self._ready_ev.wait(timeout=timeout)

    def send_and_wait_reboot(self, cmd: str, ack_timeout: float = 10.0, boot_timeout: float = 45.0) -> dict:
        self.prepare_reboot()
        res = self.send(cmd, timeout=ack_timeout)
        if not self.wait_reboot(timeout=boot_timeout):
            raise TimeoutError(f"QEMU did not emit session_ready after reboot from {cmd!r} within {boot_timeout}s")
        res["rebooted"] = True
        return res

    def _write_line(self, cmd: str) -> None:
        raise NotImplementedError

    def send(self, cmd: str, timeout: float = 10.0) -> dict:
        """Send one control command and wait for its A2179TRACE ctrl_ack."""
        # Drain any stale acks before issuing command
        while not self._ack_q.empty():
            try:
                self._ack_q.get_nowait()
            except queue.Empty:
                break
        frame_count_before = len(self.frames)
        self._write_line(cmd.strip())
        try:
            ack = self._ack_q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"Timed out waiting for ctrl_ack to {cmd!r}") from exc
        with self._lock:
            new_frames = list(self.frames[frame_count_before:])
            latest = self.latest_frame
            snap = self.latest_snapshot
        return {
            "ack": ack,
            "new_frames": new_frames,
            "latest_frame": latest,
            "latest_snapshot": snap,
        }

    def is_alive(self) -> bool:
        return not self._closed.is_set()

    def close(self) -> None:
        self._closed.set()

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class QemuSession(_BaseSession):
    """Spawns and owns one long-lived Espressif QEMU process."""

    def __init__(
        self,
        flash_image: str | Path,
        out_dir: str | Path | None = None,
        qemu_bin: str | None = None,
        allow_reboot: bool = True,
    ) -> None:
        super().__init__()
        self.allow_reboot = allow_reboot
        self.flash_image = Path(flash_image).expanduser()
        if not self.flash_image.is_file():
            raise FileNotFoundError(f"Flash image missing: {self.flash_image}")
        self.out_dir = Path(out_dir).expanduser() if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.uart_log = (self.out_dir / "session_uart.log") if self.out_dir else None
        self.qemu_log = (self.out_dir / "session_qemu.log") if self.out_dir else None
        self.qemu_bin = qemu_bin or run_qemu.find_qemu()
        self._proc: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._uart_fh = None
        self._write_lock = threading.Lock()
        self._tcp_clients: list[socket.socket] = []
        self._tcp_server: socket.socket | None = None

    def start(self, wait_ready_s: float = 45.0) -> "QemuSession":
        cmd = [
            self.qemu_bin,
            "-nographic",
            "-machine", "esp32",
            "-drive", f"file={self.flash_image},if=mtd,format=raw",
            "-serial", "stdio",
            "-monitor", "none",
        ]
        if not self.allow_reboot:
            cmd.append("-no-reboot")
        if self.qemu_log:
            cmd.extend(["-d", "guest_errors", "-D", str(self.qemu_log)])
        if self.out_dir:
            (self.out_dir / "session_qemu.cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
        if self.uart_log:
            self._uart_fh = self.uart_log.open("w", encoding="utf-8")

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        if wait_ready_s > 0 and not self.wait_ready(timeout=wait_ready_s):
            self.close()
            raise TimeoutError(f"QEMU did not emit session_ready within {wait_ready_s}s")
        return self

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for raw in self._proc.stdout:
                if self._uart_fh is not None:
                    self._uart_fh.write(raw)
                    self._uart_fh.flush()
                self._on_line(raw)
                self._broadcast_tcp(raw)
        finally:
            self._closed.set()

    def _broadcast_tcp(self, raw: str) -> None:
        if not self._tcp_clients:
            return
        data = raw.encode("utf-8", errors="replace")
        dead = []
        for c in list(self._tcp_clients):
            try:
                c.sendall(data)
            except OSError:
                dead.append(c)
        for c in dead:
            try:
                self._tcp_clients.remove(c)
                c.close()
            except Exception:
                pass

    def serve_tcp(self, host: str = "127.0.0.1", port: int = 9179) -> tuple[str, int]:
        """Expose this running QEMU session over local TCP for remote scripts/GUI."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
        self._tcp_server = srv
        actual = srv.getsockname()

        def accept_loop() -> None:
            while not self._closed.is_set():
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                self._tcp_clients.append(conn)
                threading.Thread(target=self._handle_tcp_client, args=(conn,), daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        return actual[0], actual[1]

    def _handle_tcp_client(self, conn: socket.socket) -> None:
        try:
            # Replay ready marker + latest frame so newly attached GUI renders immediately
            if self._ready_ev.is_set():
                conn.sendall(b'A2179TRACE {"v":1,"event":"session_ready","replayed":true}\n')
            fh = conn.makefile("r", encoding="utf-8", errors="replace")
            for line in fh:
                cmd = line.strip()
                if cmd:
                    self._write_line(cmd)
        except OSError:
            pass
        finally:
            if conn in self._tcp_clients:
                self._tcp_clients.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _write_line(self, cmd: str) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise RuntimeError("QEMU session is not running")
        with self._write_lock:
            self._proc.stdin.write(cmd + "\n")
            self._proc.stdin.flush()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._closed.is_set()

    def close(self) -> None:
        self._closed.set()
        if self._tcp_server is not None:
            try:
                self._tcp_server.close()
            except OSError:
                pass
            self._tcp_server = None
        for c in list(self._tcp_clients):
            try:
                c.close()
            except OSError:
                pass
        self._tcp_clients.clear()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGTERM)
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        if self._uart_fh is not None:
            try:
                self._uart_fh.close()
            except OSError:
                pass
            self._uart_fh = None


class RemoteSession(_BaseSession):
    """Attaches to an already-running QemuSession started with --listen."""

    def __init__(self, host: str, port: int) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._write_lock = threading.Lock()

    def start(self, wait_ready_s: float = 15.0) -> "RemoteSession":
        self._sock = socket.create_connection((self.host, self.port), timeout=10.0)
        self._sock.settimeout(None)
        threading.Thread(target=self._read_loop, daemon=True).start()
        if wait_ready_s > 0 and not self.wait_ready(timeout=wait_ready_s):
            self.close()
            raise TimeoutError(f"Remote session {self.host}:{self.port} not ready")
        return self

    def _read_loop(self) -> None:
        assert self._sock is not None
        try:
            fh = self._sock.makefile("r", encoding="utf-8", errors="replace")
            for raw in fh:
                self._on_line(raw)
        except OSError:
            pass
        finally:
            self._closed.set()

    def _write_line(self, cmd: str) -> None:
        if self._sock is None or self._closed.is_set():
            raise RuntimeError("Remote session closed")
        with self._write_lock:
            self._sock.sendall((cmd + "\n").encode("utf-8"))

    def close(self) -> None:
        self._closed.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flash-image", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--listen", default="127.0.0.1:9179", help="host:port for TCP control channel")
    a = ap.parse_args(argv)

    host, port_s = a.listen.rsplit(":", 1)
    with QemuSession(a.flash_image, out_dir=a.out_dir).start() as sess:
        h, p = sess.serve_tcp(host, int(port_s))
        print(f"QEMU Handheld OS session running on tcp://{h}:{p} (Ctrl-C to stop)", flush=True)
        try:
            while sess.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
