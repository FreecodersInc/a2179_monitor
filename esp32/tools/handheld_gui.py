#!/usr/bin/env python3
"""Interactive desktop window for the long-lived ESP32 Handheld OS QEMU session.

Displays the live 296x128 E-Ink framebuffer and provides BACK, ACTION, rotary
encoder, and hardware controls (pressure, accelerometer, magnetometer, gyroscope,
DS3231 RTC + backup battery, SHT40 humidity, DRV2605L vibration feedback, battery,
GPS, NFC) that send the exact same protocol commands as scenario_check.py.

Zero external dependencies (Python 3 stdlib + tkinter).
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import epd_viewer    # noqa: E402
import qemu_session  # noqa: E402


# ---- Pure command builders (unit-tested headlessly in test_hardware.py) ----

def build_button_cmd(name: str) -> str:
    n = name.strip().lower()
    if n not in ("back", "action", "enc_sw"):
        raise ValueError(f"Unknown button: {name}")
    return f"btn {n}"


def build_encoder_cmd(delta: int) -> str:
    return f"enc {int(delta)}"


def build_pressure_cmd(pa: int, temp_cc: int) -> str:
    return f"pressure {int(pa)} {int(temp_cc)}"


def build_accel_cmd(ax: int, ay: int, az: int) -> str:
    return f"accel {int(ax)} {int(ay)} {int(az)}"


def build_mag_cmd(mx: int, my: int, mz: int) -> str:
    return f"mag {int(mx)} {int(my)} {int(mz)}"


def build_gyro_cmd(gx: int, gy: int, gz: int) -> str:
    return f"gyro {int(gx)} {int(gy)} {int(gz)}"


def build_rtc_cmd(date_ymd: str, time_hms: str, vbat_ok: bool = True) -> str:
    return f"rtc {date_ymd.strip()} {time_hms.strip()} {1 if vbat_ok else 0}"


def build_humidity_cmd(rh_cc: int, temp_cc: int) -> str:
    return f"humidity {int(rh_cc)} {int(temp_cc)}"


def build_vibrate_cmd(effect_id: int) -> str:
    eff = max(1, min(123, int(effect_id)))
    return f"vibrate {eff}"


def build_battery_cmd(mv: int, ma: int, charging: bool) -> str:
    return f"battery {int(mv)} {int(ma)} {1 if charging else 0}"


def build_gps_fix_cmd(lat: float, lon: float, alt_m: float, sats: int) -> str:
    return f"gps fix {float(lat):.5f} {float(lon):.5f} {float(alt_m):.1f} {int(sats)}"


def build_nfc_cmd(uid_hex: str | None) -> str:
    if not uid_hex or uid_hex.strip().lower() in ("none", "clear"):
        return "nfc none"
    return f"nfc {uid_hex.strip().upper()}"


def launch_gui(sess, scale: int = 3) -> int:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("A2179 ESP32 Handheld OS — Live QEMU Emulator")
    ui_q: queue.Queue[tuple[str, object]] = queue.Queue()

    def on_line(line: str, obj: dict | None, frame: dict | None) -> None:
        if frame is not None:
            ui_q.put(("frame", frame))
        if obj is not None and obj.get("event") in ("ctrl_ack", "session_ready", "sensors_snapshot", "power_mode"):
            ui_q.put(("log", line))

    sess.add_listener(on_line)

    # Top layout: left = E-Ink + physical controls + log; right = hardware fields
    main_f = ttk.Frame(root, padding=8)
    main_f.pack(fill="both", expand=True)

    left = ttk.Frame(main_f)
    left.pack(side="left", fill="both", expand=True, padx=(0, 10))
    right = ttk.LabelFrame(main_f, text="Virtual Hardware (Control Channel)", padding=8)
    right.pack(side="right", fill="y")

    status_var = tk.StringVar(value="Session ready — waiting for frame...")
    ttk.Label(left, textvariable=status_var, font=("Courier", 11, "bold")).pack(anchor="w", pady=(0, 4))

    w, h = 296, 128
    canvas = tk.Canvas(left, width=w * scale, height=h * scale, bg="#f4f1e8", highlightthickness=2)
    canvas.pack(pady=4)
    img_ref = {"img": None}

    def send_async(cmd: str) -> None:
        def worker() -> None:
            try:
                sess.send(cmd, timeout=10.0)
            except Exception as exc:
                ui_q.put(("log", f"[ERROR] {cmd}: {exc}"))
        threading.Thread(target=worker, daemon=True).start()

    # Physical buttons + encoder bar
    ctrl_bar = ttk.LabelFrame(left, text="Handheld Inputs (Keys: Esc=Back, Enter=Action, Left/Right=Enc)", padding=6)
    ctrl_bar.pack(fill="x", pady=6)
    ttk.Button(ctrl_bar, text="BACK", command=lambda: send_async(build_button_cmd("back"))).pack(side="left", padx=4)
    ttk.Button(ctrl_bar, text="ACTION", command=lambda: send_async(build_button_cmd("action"))).pack(side="left", padx=4)
    ttk.Separator(ctrl_bar, orient="vertical").pack(side="left", fill="y", padx=8)
    ttk.Button(ctrl_bar, text="ENC -1", command=lambda: send_async(build_encoder_cmd(-1))).pack(side="left", padx=3)
    ttk.Button(ctrl_bar, text="ENC SW", command=lambda: send_async(build_button_cmd("enc_sw"))).pack(side="left", padx=3)
    ttk.Button(ctrl_bar, text="ENC +1", command=lambda: send_async(build_encoder_cmd(1))).pack(side="left", padx=3)
    ttk.Separator(ctrl_bar, orient="vertical").pack(side="left", fill="y", padx=8)
    ttk.Button(ctrl_bar, text="Refresh State", command=lambda: send_async("state")).pack(side="left", padx=4)

    # Raw command & trace log
    log_box = tk.Text(left, height=10, width=96, font=("Courier", 9), state="disabled")
    log_box.pack(fill="both", expand=True, pady=(4, 4))

    raw_f = ttk.Frame(left)
    raw_f.pack(fill="x")
    raw_var = tk.StringVar()
    raw_entry = ttk.Entry(raw_f, textvariable=raw_var)
    raw_entry.pack(side="left", fill="x", expand=True, padx=(0, 4))

    def send_raw(_ev=None) -> None:
        c = raw_var.get().strip()
        if c:
            raw_var.set("")
            send_async(c)

    raw_entry.bind("<Return>", send_raw)
    ttk.Button(raw_f, text="Send Raw", command=send_raw).pack(side="right")

    # Hardware input rows on the right
    row_i = {"r": 0}

    def add_row(label: str, fields: list[tuple[str, str, int]], on_apply, extra_btn=None) -> None:
        r = row_i["r"]
        row_i["r"] += 1
        ttk.Label(right, text=label, font=("TkDefaultFont", 9, "bold")).grid(row=r, column=0, sticky="w", pady=3, padx=(0, 6))
        box = ttk.Frame(right)
        box.grid(row=r, column=1, sticky="w", pady=3)
        vars_map: dict[str, tk.StringVar] = {}
        for name, default, width in fields:
            ttk.Label(box, text=name).pack(side="left", padx=(2, 1))
            v = tk.StringVar(value=default)
            vars_map[name] = v
            ttk.Entry(box, textvariable=v, width=width).pack(side="left", padx=(0, 4))
        ttk.Button(box, text="Apply", command=lambda: on_apply(vars_map)).pack(side="left", padx=2)
        if extra_btn:
            ttk.Button(box, text=extra_btn[0], command=extra_btn[1]).pack(side="left", padx=2)

    add_row("Pressure (BMP280)", [("Pa", "100653", 7), ("T*100", "2508", 5)],
            lambda v: send_async(build_pressure_cmd(int(v["Pa"].get()), int(v["T*100"].get()))))
    add_row("Humidity (SHT40)", [("RH*100", "4820", 6), ("T*100", "2250", 5)],
            lambda v: send_async(build_humidity_cmd(int(v["RH*100"].get()), int(v["T*100"].get()))))
    add_row("Accel (mg)", [("X", "12", 5), ("Y", "-8", 5), ("Z", "1000", 5)],
            lambda v: send_async(build_accel_cmd(int(v["X"].get()), int(v["Y"].get()), int(v["Z"].get()))))
    add_row("Mag (mG)", [("X", "210", 5), ("Y", "120", 5), ("Z", "-420", 5)],
            lambda v: send_async(build_mag_cmd(int(v["X"].get()), int(v["Y"].get()), int(v["Z"].get()))))
    add_row("Gyro (dps)", [("X", "15", 5), ("Y", "-10", 5), ("Z", "5", 5)],
            lambda v: send_async(build_gyro_cmd(int(v["X"].get()), int(v["Y"].get()), int(v["Z"].get()))))
    add_row("Battery (INA219)", [("mV", "3980", 5), ("mA", "120", 5), ("Chg", "0", 2)],
            lambda v: send_async(build_battery_cmd(int(v["mV"].get()), int(v["mA"].get()), int(v["Chg"].get()) != 0)))
    add_row("RTC (DS3231)", [("Date", "2026-12-27", 10), ("Time", "12:00:00", 8), ("VBAT", "1", 2)],
            lambda v: send_async(build_rtc_cmd(v["Date"].get(), v["Time"].get(), int(v["VBAT"].get()) != 0)))
    add_row("GPS (NEO-M8N)", [("Lat", "49.6117", 8), ("Lon", "6.1319", 8), ("Alt", "304", 5), ("Sat", "8", 3)],
            lambda v: send_async(build_gps_fix_cmd(float(v["Lat"].get()), float(v["Lon"].get()), float(v["Alt"].get()), int(v["Sat"].get()))),
            extra_btn=("NoFix", lambda: send_async("gps nofix")))
    add_row("NFC (PN532)", [("UID", "04A2179F", 12)],
            lambda v: send_async(build_nfc_cmd(v["UID"].get())),
            extra_btn=("Clear", lambda: send_async(build_nfc_cmd(None))))
    add_row("Vibration (DRV2605L)", [("Effect", "14", 4)],
            lambda v: send_async(build_vibrate_cmd(int(v["Effect"].get()))))

    def draw_frame(fr: dict) -> None:
        status_var.set(f"Frame #{fr['frame']}  |  Screen: {fr['screen']}  |  {fr['w']}x{fr['h']} EPD  |  SHA {fr['sha256']}")
        photo = tk.PhotoImage(width=fr["w"], height=fr["h"])
        rows = []
        for y in range(fr["h"]):
            row = " ".join("#1c1c1c" if epd_viewer.get_pixel(fr["fb"], fr["w"], x, y) else "#f4f1e8" for x in range(fr["w"]))
            rows.append("{" + row + "}")
        photo.put(" ".join(rows))
        zoomed = photo.zoom(scale, scale)
        img_ref["img"] = zoomed
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=zoomed)

    def poll_queue() -> None:
        while True:
            try:
                kind, payload = ui_q.get_nowait()
            except queue.Empty:
                break
            if kind == "frame":
                draw_frame(payload)  # type: ignore[arg-type]
            elif kind == "log":
                log_box.configure(state="normal")
                log_box.insert("end", str(payload) + "\n")
                log_box.see("end")
                log_box.configure(state="disabled")
        root.after(40, poll_queue)

    # Keyboard shortcuts when not typing in an entry box
    def on_key(ev) -> None:
        if isinstance(root.focus_get(), (tk.Entry, ttk.Entry)):
            return
        if ev.keysym == "Left":
            send_async(build_encoder_cmd(-1))
        elif ev.keysym == "Right":
            send_async(build_encoder_cmd(1))
        elif ev.keysym in ("Return", "space"):
            send_async(build_button_cmd("action"))
        elif ev.keysym in ("Escape", "BackSpace"):
            send_async(build_button_cmd("back"))

    root.bind("<Key>", on_key)

    if sess.latest_frame is not None:
        draw_frame(sess.latest_frame)
    else:
        send_async("render")

    root.after(40, poll_queue)
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flash-image", help="Path to merged 4MB flash_image.bin (spawns long-lived QEMU)")
    ap.add_argument("--connect", help="Attach to running qemu_session.py TCP host:port")
    ap.add_argument("--out-dir", default=None, help="Optional directory for session UART/QEMU logs")
    ap.add_argument("--scale", type=int, default=3, help="E-Ink display pixel scale (default 3)")
    a = ap.parse_args(argv)

    if not a.flash_image and not a.connect:
        print("Either --flash-image or --connect is required", file=sys.stderr)
        return 2

    if a.connect:
        host, port_s = a.connect.rsplit(":", 1)
        ctx = qemu_session.RemoteSession(host, int(port_s)).start()
    else:
        ctx = qemu_session.QemuSession(a.flash_image, out_dir=a.out_dir).start()

    with ctx as sess:
        return launch_gui(sess, scale=a.scale)


if __name__ == "__main__":
    sys.exit(main())
