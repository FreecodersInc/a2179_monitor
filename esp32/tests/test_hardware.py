#!/usr/bin/env python3
"""Validate ESP32 handheld hardware pinout, KiCad schematic, Wokwi diagram, and EPD viewer."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ESP32_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ESP32_DIR / "tools"))

import epd_viewer     # noqa: E402
import handheld_gui   # noqa: E402
import qemu_session   # noqa: E402
import scenario_check # noqa: E402
import trace_collect  # noqa: E402


class TestHardwareAndTooling(unittest.TestCase):
    def test_pinout_no_conflicts(self) -> None:
        pinout = json.loads((ESP32_DIR / "hardware" / "pinout.json").read_text(encoding="utf-8"))
        reserved = set(pinout["reserved_gpios"])
        input_only = set(pinout["input_only_gpios"])
        seen_gpios: set[int] = set()

        for entry in pinout["gpios"]:
            g = int(entry["gpio"])
            self.assertNotIn(g, seen_gpios, f"Duplicate GPIO {g}")
            seen_gpios.add(g)
            self.assertNotIn(g, reserved, f"GPIO {g} conflicts with reserved flash/PSRAM")
            self.assertNotEqual(g, 12, "GPIO 12 (MTDI) should remain unused")
            if g in input_only:
                self.assertEqual(entry["direction"], "input", f"Input-only GPIO {g} used as {entry['direction']}")

        i2c_addrs = [d["address"].lower() for d in pinout["i2c_devices"]]
        self.assertEqual(len(i2c_addrs), len(set(i2c_addrs)), "Duplicate I2C addresses")
        subsystems = {d["subsystem"] for d in pinout["i2c_devices"]}
        self.assertTrue({"power_monitor", "nfc", "accelerometer", "magnetometer", "pressure", "gyroscope", "rtc", "humidity", "haptic"}.issubset(subsystems))

    def test_kicad_schematic_balanced_and_complete(self) -> None:
        sch = (ESP32_DIR / "hardware" / "handheld.kicad_sch").read_text(encoding="utf-8")
        self.assertEqual(sch.count("("), sch.count(")"), "Unbalanced S-expression parentheses in handheld.kicad_sch")
        for token in [
            "ESP32-WROVER-E", "EPD_2.9in_SSD1680", "W25Q128JV_16MB", "INA219_0x40",
            "BMP280_0x76", "LSM303AGR_0x19_0x1E", "PN532_NFC_0x24", "NEO-M8N_GPS",
            "EC11_RotaryEncoder", "AO3401A_3V3_SENS", "AO3401A_3V3_AUX",
        ]:
            self.assertIn(token, sch)

    def test_wokwi_diagram_valid(self) -> None:
        diag = json.loads((ESP32_DIR / "diagram.json").read_text(encoding="utf-8"))
        part_ids = {p["id"] for p in diag["parts"]}
        self.assertIn("esp", part_ids)
        self.assertIn("enc1", part_ids)
        self.assertIn("btn_back", part_ids)
        self.assertIn("btn_action", part_ids)
        for src, dst, *_ in diag["connections"]:
            for ep in (src, dst):
                pid = ep.split(":")[0]
                if not pid.startswith("$"):
                    self.assertIn(pid, part_ids, f"Unknown Wokwi part {pid}")
        toml = (ESP32_DIR / "wokwi.toml").read_text(encoding="utf-8")
        self.assertIn("build/handheld_os.bin", toml)
        self.assertIn("build/handheld_os.elf", toml)

    def test_partitions_fit_4mb(self) -> None:
        lines = [
            l.strip() for l in (ESP32_DIR / "partitions.csv").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        names = set()
        max_end = 0
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            names.add(parts[0])
            off = int(parts[3], 0)
            sz = int(parts[4], 0)
            max_end = max(max_end, off + sz)
        self.assertTrue({"otadata", "ota_0", "ota_1"}.issubset(names))
        self.assertLessEqual(max_end, 4 * 1024 * 1024)

    def test_epd_rle_decode_and_render(self) -> None:
        # 296x128 = 4736 bytes -> 18 runs of 255 + 1 run of 146 = 4736 bytes
        rle = ("ffaa" * 18) + "92aa"
        fb = epd_viewer.decode_rle(rle, 296, 128)
        self.assertEqual(len(fb), 4736)
        self.assertEqual(fb[0], 0xAA)
        frame = {"frame": 1, "screen": "HOME", "w": 296, "h": 128, "fb": fb}
        art = epd_viewer.render_ascii(frame)
        self.assertIn("EPD FRAME #1 [HOME]", art)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f1.pbm"
            epd_viewer.save_pbm(frame, p)
            raw = p.read_bytes()
            self.assertTrue(raw.startswith(b"P4\n296 128\n"))
            self.assertEqual(len(raw), len(b"P4\n296 128\n") + 4736)

    def test_trace_collector_os_verdict(self) -> None:
        sample = "\n".join([
            'A2179TRACE {"v":1,"seq":1,"t_us":1,"src":"fw","event":"hello","msg":"hello world"}',
            'A2179TRACE {"v":1,"seq":2,"t_us":2,"src":"fw","event":"gpio","pin":2,"level":1}',
            'A2179TRACE {"v":1,"seq":3,"t_us":3,"src":"fw","event":"gpio","pin":2,"level":0}',
            'A2179TRACE {"v":1,"seq":4,"t_us":4,"src":"fw","event":"blink","cycle":1,"pin":2}',
            'A2179TRACE {"v":1,"seq":5,"t_us":5,"src":"fw","event":"periph_init","count":13}',
            'A2179TRACE {"v":1,"seq":6,"t_us":6,"src":"fw","event":"sensors_snapshot","gps_fix":true,"nfc_tag":true}',
            'A2179TRACE {"v":1,"seq":7,"t_us":7,"src":"fw","event":"input_encoder","pos":4}',
            'A2179TRACE {"v":1,"seq":8,"t_us":8,"src":"fw","event":"epd_frame","frame":1,"rle":"0100"}',
            'A2179TRACE {"v":1,"seq":9,"t_us":9,"src":"fw","event":"epd_frame","frame":2,"rle":"0100"}',
            'A2179TRACE {"v":1,"seq":10,"t_us":10,"src":"fw","event":"app_dl_complete","transport":"wifi","verified":true}',
            'A2179TRACE {"v":1,"seq":11,"t_us":11,"src":"fw","event":"app_dl_complete","transport":"ble","verified":true}',
            'A2179TRACE {"v":1,"seq":12,"t_us":12,"src":"fw","event":"ota_confirm","confirmed":true}',
            'A2179TRACE {"v":1,"seq":13,"t_us":13,"src":"fw","event":"power_mode","mode":"LOW_POWER"}',
            'A2179TRACE {"v":1,"seq":14,"t_us":14,"src":"fw","event":"power_mode","mode":"DEEP_SLEEP"}',
            'A2179TRACE {"v":1,"seq":15,"t_us":15,"src":"fw","event":"power_mode","mode":"ACTIVE"}',
            'A2179TRACE {"v":1,"seq":16,"t_us":16,"src":"fw","event":"os_ready","version":"1.1.0"}',
        ])
        ev, plain = trace_collect.parse_lines(sample)
        res = trace_collect.verdict(ev, plain, min_blink_cycles=1, require_os=True)
        self.assertTrue(res["ok"], res)


    def test_control_channel_and_gui_builders(self) -> None:
        self.assertEqual(handheld_gui.build_button_cmd("back"), "btn back")
        self.assertEqual(handheld_gui.build_button_cmd("ACTION"), "btn action")
        self.assertEqual(handheld_gui.build_encoder_cmd(-2), "enc -2")
        self.assertEqual(handheld_gui.build_pressure_cmd(98500, 1850), "pressure 98500 1850")
        self.assertEqual(handheld_gui.build_accel_cmd(10, -20, 1000), "accel 10 -20 1000")
        self.assertEqual(handheld_gui.build_mag_cmd(0, 300, -150), "mag 0 300 -150")
        self.assertEqual(handheld_gui.build_gyro_cmd(120, -45, 30), "gyro 120 -45 30")
        self.assertEqual(handheld_gui.build_rtc_cmd("2027-01-15", "08:45:12", True), "rtc 2027-01-15 08:45:12 1")
        self.assertEqual(handheld_gui.build_humidity_cmd(6250, 2310), "humidity 6250 2310")
        self.assertEqual(handheld_gui.build_vibrate_cmd(47), "vibrate 47")
        self.assertEqual(handheld_gui.build_battery_cmd(3720, -180, True), "battery 3720 -180 1")
        self.assertEqual(handheld_gui.build_gps_fix_cmd(48.8566, 2.3522, 35.0, 11), "gps fix 48.85660 2.35220 35.0 11")
        self.assertEqual(handheld_gui.build_nfc_cmd("deadbeef"), "nfc DEADBEEF")
        self.assertEqual(handheld_gui.build_nfc_cmd(None), "nfc none")

        # Verify trace parser + scenario step checker on synthetic ack/frame
        obj = qemu_session.parse_trace_line('A2179TRACE {"v":1,"event":"ctrl_ack","cmd":"gyro","ok":true,"gx":120,"gy":-45,"gz":30}')
        self.assertIsNotNone(obj)
        step = {"name": "gyro", "cmd": "gyro 120 -45 30", "expect": {"ok": True}, "approx": {"gx": [120, 2]}}
        ok, errs, _ = scenario_check.check_step_result(step, {"ack": obj, "new_frames": [], "latest_frame": None}, None)
        self.assertTrue(ok, errs)
        self.assertEqual(len(trace_collect.PERIPH_NAMES), 17)
        self.assertGreaterEqual(len(scenario_check.default_scenario()), 18)


if __name__ == "__main__":
    unittest.main(verbosity=2)
