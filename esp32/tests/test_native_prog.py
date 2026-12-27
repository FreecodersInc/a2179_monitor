#!/usr/bin/env python3
"""Python tests for the HOSX packager and the web monitor native endpoints."""
from __future__ import annotations

import struct
import sys
import unittest
import zlib
from pathlib import Path

ESP32 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ESP32 / "apps"))
sys.path.insert(0, str(ESP32 / "tools"))

import build_apps  # noqa: E402
import hosx_pack  # noqa: E402
import web_screen  # noqa: E402


def parse(image: bytes):
    f = struct.unpack_from("<4sHHHHIIIIIIIII16s", image, 0)
    keys = ["magic", "abi", "flags", "header_size", "reloc_entry_size", "entry", "iram", "rodata",
            "data", "bss", "reloc_offset", "reloc_count", "image_size", "crc32", "name"]
    return dict(zip(keys, f))


class HosxPackagerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not build_apps.find_tool("xtensa-esp32-elf-gcc"):
            raise unittest.SkipTest("xtensa-esp32-elf-gcc not installed")
        cls.out = Path("/tmp/a2179_native_py_test")
        cls.built = build_apps.build(cls.out)

    def test_eight_programs_built(self):
        names = sorted(p.stem for p in self.built)
        self.assertEqual(len(names), 12, names)
        for expected in ["01_draw_screen", "02_buttons_encoder", "03_sensors", "04_haptic",
                         "05_asm_compute", "06_self_exit", "07_hang", "08_web_hello",
                         "09_mem", "10_files", "11_pipe_src", "12_pipe_dst"]:
            self.assertIn(expected, names)

    def test_header_crc_and_relocations(self):
        for p in self.built:
            img = p.read_bytes()
            h = parse(img)
            self.assertEqual(h["magic"], b"HOSX", p.name)
            self.assertEqual(h["abi"], 2)
            self.assertEqual(h["header_size"], 64)
            self.assertEqual(h["image_size"], len(img))
            zeroed = bytearray(img)
            zeroed[44:48] = b"\0\0\0\0"
            self.assertEqual(zlib.crc32(bytes(zeroed)) & 0xFFFFFFFF, h["crc32"], p.name)
            self.assertLess(h["entry"], h["iram"])
            self.assertEqual(h["reloc_offset"], 64 + h["iram"] + h["rodata"] + h["data"])
            self.assertGreater(h["reloc_count"], 0, p.name)
            body_end = h["iram"] + h["rodata"] + h["data"]
            for i in range(h["reloc_count"]):
                off, patch, target, kind, _ = struct.unpack_from("<IBBBB", img, h["reloc_offset"] + 8 * i)
                self.assertEqual(kind, 1)
                self.assertEqual(off % 4, 0)
                self.assertLessEqual(patch, 2)
                self.assertLessEqual(target, 3)
            self.assertEqual(h["reloc_offset"] + 8 * h["reloc_count"], len(img))
            self.assertLessEqual(body_end + 64, len(img))

    def test_programs_are_real_xtensa_windowed_code(self):
        img = (self.out / "05_asm_compute.hos").read_bytes()
        h = parse(img)
        code = img[64 + h["entry"]: 64 + h["iram"]]
        # entry a1, N is encoded with low bytes 0x36 in the windowed ABI
        self.assertIn(0x36, code[:3])

    def test_rejects_non_xtensa(self):
        with self.assertRaises(hosx_pack.ElfError):
            hosx_pack.pack(b"\x7fELF" + b"\0" * 60, "x")

    def test_syscall_only_flag_set(self):
        for p in self.built:
            h = parse(p.read_bytes())
            self.assertTrue(h["flags"] & 0x0002, f"{p.name} missing HOSX_FLAG_SYSCALL_ONLY")

    def test_rejects_direct_mmio_access(self):
        import subprocess, tempfile
        gcc = build_apps.find_tool("xtensa-esp32-elf-gcc")
        ld = build_apps.find_tool("xtensa-esp32-elf-ld")
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "bad_mmio.c"
            obj = Path(td) / "bad_mmio.o"
            elf = Path(td) / "bad_mmio.elf"
            src.write_text(
                '#include "hos_abi.h"\n'
                'int entry(const hos_api_t *api, void *ctx) {\n'
                '  (void)api; (void)ctx;\n'
                '  volatile uint32_t *gpio = (volatile uint32_t *)0x3FF44004u;\n'
                '  *gpio = 1u;\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            subprocess.run([gcc, *build_apps.CFLAGS, "-c", str(src), "-o", str(obj)], check=True)
            subprocess.run([ld, "-T", str(ESP32 / "apps" / "hosx.ld"), "--emit-relocs", "-e", "entry",
                            "-o", str(elf), str(obj)], check=True, stderr=subprocess.DEVNULL)
            with self.assertRaises(hosx_pack.ElfError):
                hosx_pack.pack(elf.read_bytes(), "bad_mmio")

    def test_rejects_external_symbol_import(self):
        import subprocess, tempfile
        gcc = build_apps.find_tool("xtensa-esp32-elf-gcc")
        ld = build_apps.find_tool("xtensa-esp32-elf-ld")
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "bad_ext.c"
            obj = Path(td) / "bad_ext.o"
            elf = Path(td) / "bad_ext.elf"
            src.write_text(
                '#include "hos_abi.h"\n'
                'extern void gpio_set_level(int pin, int lvl);\n'
                'int entry(const hos_api_t *api, void *ctx) {\n'
                '  (void)api; (void)ctx;\n'
                '  gpio_set_level(2, 1);\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            subprocess.run([gcc, *build_apps.CFLAGS, "-c", str(src), "-o", str(obj)], check=True)
            res = subprocess.run([ld, "-T", str(ESP32 / "apps" / "hosx.ld"), "--emit-relocs", "-e", "entry",
                                  "-o", str(elf), str(obj)], capture_output=True)
            self.assertNotEqual(res.returncode, 0, "linker must reject unresolved external symbols")


class FakeSession:
    def __init__(self):
        self.cmds = []

    def send(self, cmd, timeout=10.0):
        self.cmds.append(cmd)
        return {"ack": {"ok": True, "native_state": "exited"}, "latest_frame": None}


class WebNativeBridgeTest(unittest.TestCase):
    def test_load_chunks_and_forwards_to_device(self):
        sess = FakeSession()
        bridge = web_screen.WebScreenBridge(sess)
        import base64
        image = b"HOSX" + bytes(range(256)) * 12
        res = bridge.native_load("web_hello", base64.b64encode(image).decode())
        self.assertTrue(res["ok"])
        self.assertTrue(sess.cmds[0].startswith(f"native begin web_hello {len(image)}"))
        self.assertEqual(sess.cmds[-1], "native commit")
        joined = b"".join(base64.b64decode(c.split()[2]) for c in sess.cmds[1:-1])
        self.assertEqual(joined, image)

    def test_rejects_non_hosx_without_touching_device(self):
        sess = FakeSession()
        bridge = web_screen.WebScreenBridge(sess)
        import base64
        res = bridge.native_load("x", base64.b64encode(b"PRINT hello").decode())
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "not_hosx_binary")
        self.assertEqual(sess.cmds, [])

    def test_debug_marks_not_executed_in_browser(self):
        sess = FakeSession()
        bridge = web_screen.WebScreenBridge(sess)
        res = bridge.native_debug()
        self.assertFalse(res["executed_in_browser"])
        bridge.native_start("web_hello", 3000)
        bridge.native_stop()
        self.assertIn("native start web_hello 3000", sess.cmds)
        self.assertIn("native stop", sess.cmds)


if __name__ == "__main__":
    unittest.main(verbosity=2)
