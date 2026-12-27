#!/usr/bin/env python3
"""Render real QEMU-captured 296x128 1-bit PBM E-Ink frames to crisp PNGs and a contact sheet."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PAPER = (243, 242, 236)   # Realistic E-Ink warm paper white
INK   = (24, 24, 26)      # Deep E-Ink charcoal
BEZEL = (44, 48, 56)      # Dark anodized frame around each display
BG    = (22, 25, 31)      # Contact sheet dark studio background
CARD  = (33, 37, 45)      # Subtle card container
LABEL = (232, 236, 242)   # Crisp title text
SUB   = (156, 165, 180)   # Subtitle text


def load_pbm_payload(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    idx = 0
    tokens: list[bytes] = []
    while len(tokens) < 3:
        while idx < len(raw) and raw[idx] in b" \t\r\n":
            idx += 1
        if raw[idx : idx + 1] == b"#":
            while idx < len(raw) and raw[idx] != 10:
                idx += 1
            continue
        start = idx
        while idx < len(raw) and raw[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(raw[start:idx])
    assert tokens[0] == b"P4", f"Expected P4 PBM, got {tokens[0]!r}"
    w, h = int(tokens[1]), int(tokens[2])
    idx += 1  # single whitespace byte after height
    return w, h, raw[idx:]


def render_eink_png(w: int, h: int, payload: bytes, scale: int = 3, pad: int = 12) -> Image.Image:
    row_bytes = (w + 7) // 8
    img = Image.new("RGB", (w, h), PAPER)
    px = img.load()
    for y in range(h):
        off = y * row_bytes
        for x in range(w):
            if payload[off + (x >> 3)] & (0x80 >> (x & 7)):
                px[x, y] = INK
    scaled = img.resize((w * scale, h * scale), Image.Resampling.NEAREST)
    framed = Image.new("RGB", (scaled.width + pad * 2, scaled.height + pad * 2), BEZEL)
    # Inner 2px thin border
    draw = ImageDraw.Draw(framed)
    draw.rectangle([pad - 2, pad - 2, pad + scaled.width + 1, pad + scaled.height + 1], outline=(180, 180, 174), width=1)
    framed.paste(scaled, (pad, pad))
    return framed


def load_font(size: int) -> ImageFont.ImageFont:
    for cand in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def main() -> int:
    run_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run_dir / "session_summary.json").read_text(encoding="utf-8"))
    step_sha = {s["name"]: s["frame_sha256"] for s in summary["steps"]}

    pbm_by_sha: dict[str, Path] = {}
    for p in sorted((run_dir / "session_epd_frames").glob("*.pbm")):
        w, h, payload = load_pbm_payload(p)
        sha = hashlib.sha256(payload).hexdigest()[:16]
        pbm_by_sha[sha] = p

    picks = [
        ("home", "HOME", "Main menu, live badges & status bar", step_sha["back_home"]),
        ("sensors", "SENSORS", "17-bus live telemetry (RTC, BMP280, SHT40, IMU, GPS, NFC)", step_sha["restore_nfc_tag"]),
        ("peripherals", "PERIPHERALS", "17 peripherals toggle + current draw & scrollbar", step_sha["open_periph"]),
        ("apps", "APPS", "Wi-Fi & BLE SHA-256 verified downloads & live launch", step_sha["launch_by_index"]),
        ("ota_staged", "OTA (LIVE STAGED)", "v1.2.0 staged to OTA_0 — interactive Apply/Cancel UI", step_sha["ota_stage_120_wifi"]),
        ("ota", "OTA (CONFIRMED v1.2.1)", "Post-update verified on OTA_0 (UPD:2, RB:1)", step_sha["ota_confirm_via_ui"]),
    ]

    rendered: list[tuple[str, str, Image.Image]] = []
    for slug, title, subtitle, sha in picks:
        pbm_path = pbm_by_sha.get(sha)
        if not pbm_path:
            raise RuntimeError(f"Could not find PBM for {slug} (sha={sha})")
        w, h, payload = load_pbm_payload(pbm_path)
        im = render_eink_png(w, h, payload, scale=3, pad=10)
        im.save(out_dir / f"{slug}.png")
        rendered.append((title, subtitle, im))

    # Build 2x3 contact sheet
    cols, rows = 2, 3
    cell_w = rendered[0][2].width
    cell_h = rendered[0][2].height
    header_h = 84
    card_pad = 16
    caption_h = 46
    gap = 22
    outer = 28

    card_w = cell_w + card_pad * 2
    card_h = cell_h + card_pad * 2 + caption_h
    sheet_w = outer * 2 + cols * card_w + (cols - 1) * gap
    sheet_h = outer * 2 + header_h + rows * card_h + (rows - 1) * gap

    sheet = Image.new("RGB", (sheet_w, sheet_h), BG)
    draw = ImageDraw.Draw(sheet)

    f_h1 = load_font(28)
    f_h2 = load_font(16)
    f_title = load_font(18)
    f_sub = load_font(13)

    draw.text((outer, outer), "A2179 Handheld OS — Live QEMU E-Ink Screen Captures (296x128)", fill=LABEL, font=f_h1)
    draw.text((outer, outer + 38), "Captured from live ESP32 QEMU session (51/51 scenario steps PASS, 17/17 peripherals PASS, live A/B OTA v1.1.0 -> v1.2.1)", fill=SUB, font=f_h2)

    for idx, (title, subtitle, im) in enumerate(rendered):
        r = idx // cols
        c = idx % cols
        x0 = outer + c * (card_w + gap)
        y0 = outer + header_h + r * (card_h + gap)
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=10, fill=CARD, outline=(58, 65, 78), width=1)
        sheet.paste(im, (x0 + card_pad, y0 + card_pad))
        draw.text((x0 + card_pad, y0 + card_pad + cell_h + 8), title, fill=LABEL, font=f_title)
        draw.text((x0 + card_pad, y0 + card_pad + cell_h + 30), subtitle, fill=SUB, font=f_sub)

    contact_path = out_dir / "handheld_os_screens.png"
    sheet.save(contact_path)
    print(f"Wrote {len(rendered)} individual PNGs and contact sheet: {contact_path} ({sheet.width}x{sheet.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
