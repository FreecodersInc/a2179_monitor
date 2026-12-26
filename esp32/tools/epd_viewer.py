#!/usr/bin/env python3
"""Local E-Ink Screen Emulator Viewer (296x128 1-bit monochrome).

Decodes A2179TRACE epd_frame lines from a UART log, trace.jsonl, or live stdin
and displays them in a desktop window (--gui), terminal (--ascii), or PBM files (--save-pbm).
Zero external dependencies (Python 3 stdlib only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PREFIX = "A2179TRACE "


def decode_rle(rle_hex: str, width: int, height: int) -> bytes:
    expected = (width * height) // 8
    out = bytearray()
    if len(rle_hex) % 4 != 0:
        raise ValueError("Invalid RLE hex length")
    for i in range(0, len(rle_hex), 4):
        count = int(rle_hex[i:i + 2], 16)
        val = int(rle_hex[i + 2:i + 4], 16)
        out.extend(bytes([val]) * count)
    if len(out) != expected:
        raise ValueError(f"Decoded {len(out)} bytes, expected {expected}")
    return bytes(out)


def extract_frames(lines) -> list[dict]:
    frames: list[dict] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if PREFIX in line:
            payload = line[line.find(PREFIX) + len(PREFIX):].strip()
        elif line.startswith("{"):
            payload = line
        else:
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("event") == "epd_frame" and "rle" in obj:
            w = int(obj.get("w", 296))
            h = int(obj.get("h", 128))
            fb = decode_rle(obj["rle"], w, h)
            frames.append({
                "frame": obj.get("frame", len(frames) + 1),
                "screen": obj.get("screen", "UNKNOWN"),
                "w": w,
                "h": h,
                "fb": fb,
            })
    return frames


def get_pixel(fb: bytes, w: int, x: int, y: int) -> bool:
    idx = (y * w + x) // 8
    bit = 7 - (x & 7)
    return bool(fb[idx] & (1 << bit))


def render_ascii(frame: dict, scale_x: int = 2, scale_y: int = 4) -> str:
    w, h, fb = frame["w"], frame["h"], frame["fb"]
    header = f"=== EPD FRAME #{frame['frame']} [{frame['screen']}] ({w}x{h}) ==="
    rows = [header, "+" + "-" * (w // scale_x) + "+"]
    for y in range(0, h, scale_y):
        chars = []
        for x in range(0, w, scale_x):
            top = any(get_pixel(fb, w, min(w - 1, x + dx), min(h - 1, y + dy))
                      for dx in range(scale_x) for dy in range(scale_y // 2))
            bot = any(get_pixel(fb, w, min(w - 1, x + dx), min(h - 1, y + dy))
                      for dx in range(scale_x) for dy in range(scale_y // 2, scale_y))
            if top and bot:
                chars.append("#")
            elif top:
                chars.append("^")
            elif bot:
                chars.append(".")
            else:
                chars.append(" ")
        rows.append("|" + "".join(chars) + "|")
    rows.append("+" + "-" * (w // scale_x) + "+")
    return "\n".join(rows)


def save_pbm(frame: dict, out_path: Path) -> None:
    w, h, fb = frame["w"], frame["h"], frame["fb"]
    header = f"P4\n{w} {h}\n".encode("ascii")
    out_path.write_bytes(header + fb)


def show_gui(frames: list[dict], scale: int = 3) -> int:
    import tkinter as tk  # stdlib on macOS/Linux desktop Python

    if not frames:
        print("No epd_frame events found to display.", file=sys.stderr)
        return 1

    root = tk.Tk()
    root.title("A2179 ESP32 E-Ink Screen Emulator (296x128)")
    idx = {"i": len(frames) - 1}

    w, h = frames[0]["w"], frames[0]["h"]
    lbl = tk.Label(root, text="", font=("Courier", 12, "bold"))
    lbl.pack(pady=4)

    canvas = tk.Canvas(root, width=w * scale, height=h * scale, bg="#f4f1e8", highlightthickness=2)
    canvas.pack(padx=8, pady=4)
    img_ref = {"img": None}

    def draw() -> None:
        fr = frames[idx["i"]]
        lbl.config(text=f"Frame #{fr['frame']} / {len(frames)}  |  Screen: {fr['screen']}  |  {fr['w']}x{fr['h']} Monochrome EPD")
        photo = tk.PhotoImage(width=fr["w"], height=fr["h"])
        rows = []
        for y in range(fr["h"]):
            row = " ".join("#1c1c1c" if get_pixel(fr["fb"], fr["w"], x, y) else "#f4f1e8" for x in range(fr["w"]))
            rows.append("{" + row + "}")
        photo.put(" ".join(rows))
        zoomed = photo.zoom(scale, scale)
        img_ref["img"] = zoomed
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=zoomed)

    btns = tk.Frame(root)
    btns.pack(pady=6)

    def prev_f() -> None:
        idx["i"] = (idx["i"] - 1) % len(frames)
        draw()

    def next_f() -> None:
        idx["i"] = (idx["i"] + 1) % len(frames)
        draw()

    tk.Button(btns, text="< Prev Frame", command=prev_f).pack(side="left", padx=6)
    tk.Button(btns, text="Next Frame >", command=next_f).pack(side="left", padx=6)
    draw()
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", help="Path to uart.log or trace.jsonl (defaults to stdin)")
    ap.add_argument("--ascii", action="store_true", help="Render frames in terminal ASCII")
    ap.add_argument("--gui", action="store_true", help="Open interactive Tkinter E-Ink window")
    ap.add_argument("--scale", type=int, default=3, help="GUI pixel scale (default 3)")
    ap.add_argument("--save-pbm", help="Directory to export raw PBM (P4) images")
    a = ap.parse_args(argv)

    if a.log:
        lines = Path(a.log).expanduser().read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = sys.stdin.read().splitlines()

    frames = extract_frames(lines)
    if not frames:
        print("No epd_frame events found.", file=sys.stderr)
        return 1

    if a.save_pbm:
        out_dir = Path(a.save_pbm).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        for fr in frames:
            p = out_dir / f"frame_{fr['frame']:02d}_{fr['screen'].lower()}.pbm"
            save_pbm(fr, p)
        print(f"Saved {len(frames)} PBM frame(s) to {out_dir}")

    if a.ascii or (not a.gui and not a.save_pbm):
        for fr in frames:
            print(render_ascii(fr))

    if a.gui:
        return show_gui(frames, scale=max(1, a.scale))

    return 0


if __name__ == "__main__":
    sys.exit(main())
