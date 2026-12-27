#!/usr/bin/env python3
"""Run classic ESP32 firmware in Espressif QEMU and capture UART + QEMU logs."""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def find_qemu() -> str:
    found = shutil.which("qemu-system-xtensa")
    if found:
        return found
    root = Path(os.environ.get("A2179_ESP32_HOME", Path.home() / ".a2179_monitor" / "esp32"))
    tools = Path(os.environ.get("IDF_TOOLS_PATH", root / "tools"))
    candidates = [
        root / "qemu-xtensa-x86_64" / "qemu" / "bin" / "qemu-system-xtensa",
        *sorted(tools.glob("qemu-xtensa/*/qemu/bin/qemu-system-xtensa"), reverse=True),
        *sorted(tools.glob("tools/qemu-xtensa/*/qemu/bin/qemu-system-xtensa"), reverse=True),
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    raise SystemExit("qemu-system-xtensa not found")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flash-image", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seconds", type=int, default=25)
    ap.add_argument("--expect", default="blink done")
    a = ap.parse_args(argv)

    image = Path(a.flash_image).expanduser()
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    uart = out / "uart.log"
    qlog = out / "qemu.log"
    if not image.is_file():
        print(f"flash image missing: {image}", file=sys.stderr)
        return 2

    qemu = find_qemu()
    cmd = [
        qemu,
        "-nographic",
        "-machine", "esp32",
        "-drive", f"file={image},if=mtd,format=raw",
        "-serial", f"file:{uart}",
        "-monitor", "none",
        "-d", "guest_errors",
        "-D", str(qlog),
        "-no-reboot",
    ]
    (out / "qemu.cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + max(5, a.seconds)
    seen = False
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            if uart.is_file() and a.expect and a.expect in uart.read_text(encoding="utf-8", errors="replace"):
                seen = True
                break
            time.sleep(0.4)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    extra = ""
    if proc.stdout is not None:
        extra = proc.stdout.read() or ""
    if extra:
        with qlog.open("a", encoding="utf-8") as fh:
            fh.write(extra)
    if not uart.is_file():
        uart.write_text(extra, encoding="utf-8")
    print(f"qemu finished seen_expect={seen} uart={uart}")
    if uart.is_file():
        print("--- uart excerpt ---")
        print(uart.read_text(encoding="utf-8", errors="replace")[-1200:])
    if qlog.is_file():
        print("--- qemu log excerpt ---")
        print(qlog.read_text(encoding="utf-8", errors="replace")[-1200:])
    if sys.platform == "darwin":
        linked = subprocess.run(["otool", "-L", qemu], check=False, capture_output=True, text=True)
        print("--- otool -L ---")
        print(linked.stdout or linked.stderr)
        with qlog.open("a", encoding="utf-8") as fh:
            fh.write("\n--- otool -L ---\n")
            fh.write(linked.stdout or linked.stderr or "")
    return 0 if uart.is_file() and uart.stat().st_size > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
