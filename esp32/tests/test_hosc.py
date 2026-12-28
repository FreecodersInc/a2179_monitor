#!/usr/bin/env python3
"""Unit tests for the Handheld OS C compiler (hosc) and compiled BASIC interpreter."""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ESP32 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ESP32))

from hosc.compiler import CompileError, compile_source  # noqa: E402
from hosc.xtensa import (  # noqa: E402
    ABI_VERSION,
    FLAG_SYSCALL_ONLY,
    FLAG_WINDOWED,
    HEADER_SIZE,
    MAGIC,
    XtensaError,
)


def parse_hosx(image: bytes) -> dict:
    f = struct.unpack_from("<4sHHHHIIIIIIIII16s", image, 0)
    keys = [
        "magic", "abi", "flags", "header_size", "reloc_entry_size",
        "entry", "iram", "rodata", "data", "bss",
        "reloc_offset", "reloc_count", "image_size", "crc32", "name",
    ]
    return dict(zip(keys, f))


def verify_hosx_image(tc: unittest.TestCase, image: bytes, max_size: int = 8192) -> dict:
    h = parse_hosx(image)
    tc.assertEqual(h["magic"], MAGIC)
    tc.assertEqual(h["abi"], ABI_VERSION)
    tc.assertEqual(h["flags"], FLAG_WINDOWED | FLAG_SYSCALL_ONLY)
    tc.assertEqual(h["header_size"], HEADER_SIZE)
    tc.assertEqual(h["reloc_entry_size"], 8)
    tc.assertEqual(h["image_size"], len(image))
    tc.assertLessEqual(len(image), max_size)
    tc.assertEqual(h["iram"] % 4, 0)
    tc.assertEqual(h["rodata"] % 4, 0)
    tc.assertEqual(h["data"] % 4, 0)
    tc.assertEqual(h["entry"] % 4, 0)
    tc.assertLess(h["entry"], h["iram"])
    tc.assertEqual(h["reloc_offset"], HEADER_SIZE + h["iram"] + h["rodata"] + h["data"])
    tc.assertEqual(h["reloc_offset"] + 8 * h["reloc_count"], len(image))

    zeroed = bytearray(image)
    zeroed[44:48] = b"\x00\x00\x00\x00"
    tc.assertEqual(zlib.crc32(bytes(zeroed)) & 0xFFFFFFFF, h["crc32"])

    for i in range(h["reloc_count"]):
        off, patch, target, kind, res = struct.unpack_from("<IBBBB", image, h["reloc_offset"] + i * 8)
        tc.assertEqual(kind, 1)
        tc.assertEqual(res, 0)
        tc.assertEqual(off % 4, 0)
        tc.assertLessEqual(patch, 2)
        tc.assertLessEqual(target, 3)

    # Windowed ABI entry opcode low byte is 0x36
    code = image[HEADER_SIZE + h["entry"] : HEADER_SIZE + h["iram"]]
    tc.assertEqual(code[0], 0x36)
    return h


class HoscCompilerTest(unittest.TestCase):
    def test_minimal_main(self):
        img, stats = compile_source("int main() { return 42; }", name="min")
        h = verify_hosx_image(self, img)
        self.assertGreater(stats["code_bytes"], 0)
        self.assertEqual(h["name"].rstrip(b"\x00"), b"min")

    def test_language_features_and_syscalls(self):
        src = """
        #define LIMIT 10
        int g_init = 7;
        int g_arr[8];
        char g_buf[32];

        int fib(int n) {
            if (n <= 1) return n;
            return fib(n - 1) + fib(n - 2);
        }

        int main() {
            int sum = g_init;
            for (int i = 0; i < LIMIT; i++) {
                if (i == 3) continue;
                if (i == 8) break;
                g_arr[i] = i * 2 + (i & 1);
                sum += g_arr[i];
            }
            int x = fib(6);
            int y = (x << 1) ^ (sum >> 1);
            char *p = hos_mem_alloc(64);
            if (p && (y > 0 || !x)) {
                p[0] = 'O';
                p[1] = 'K';
                p[2] = 0;
                hos_stdout_write(p, 2);
                hos_mem_free(p);
            }
            hos_screen_clear(0);
            hos_screen_pixel(10, 10, 1);
            hos_screen_rect(2, 2, 20, 10, 1);
            hos_screen_text(4, 20, "HOSC");
            hos_screen_flush();
            hos_haptic_pulse(14);
            return 0;
        }
        """
        img, stats = compile_source(src, name="features")
        h = verify_hosx_image(self, img)
        self.assertGreater(h["data"], 0)
        self.assertGreater(h["bss"], 0)
        self.assertGreater(h["rodata"], 0)
        self.assertGreater(stats["reloc_count"], 2)

    def test_rejects_direct_mmio_literal(self):
        src = """
        int main() {
            int *gpio = 0x3FF44004;
            *gpio = 1;
            return 0;
        }
        """
        with self.assertRaises(XtensaError):
            compile_source(src, name="bad_mmio")

    def test_rejects_undefined_external_symbol(self):
        src = """
        int main() {
            gpio_set_level(2, 1);
            return 0;
        }
        """
        with self.assertRaises(CompileError):
            compile_source(src, name="bad_ext")

    def test_compile_basic_interpreter_and_feeders(self):
        progs = ESP32 / "hosc" / "programs"
        for stem in ("basic", "feed_compute", "feed_game"):
            src = (progs / f"{stem}.hc").read_text(encoding="utf-8")
            img, stats = compile_source(src, name=stem)
            h = verify_hosx_image(self, img, max_size=8192)
            self.assertEqual(h["name"].rstrip(b"\x00"), stem.encode("ascii"))
            self.assertGreater(stats["iram_size"], 64)

    def test_objdump_validates_entry_instruction_when_available(self):
        objdump = shutil.which("xtensa-esp32-elf-objdump")
        if not objdump:
            candidates = list(
                Path.home().glob(".a2179_monitor/esp32/tools/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32-elf-objdump")
            )
            objdump = str(candidates[0]) if candidates else None
        if not objdump:
            self.skipTest("xtensa-esp32-elf-objdump not installed")

        img, _ = compile_source("int main() { hos_log(\"hi\"); return 0; }", name="dis")
        h = parse_hosx(img)
        with tempfile.TemporaryDirectory() as td:
            code_path = Path(td) / "code.bin"
            code_path.write_bytes(img[HEADER_SIZE + h["entry"] : HEADER_SIZE + h["iram"]])
            res = subprocess.run(
                [objdump, "-D", "-b", "binary", "-m", "xtensa", str(code_path)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("entry\ta1,", res.stdout)
            self.assertIn("callx8\ta8", res.stdout)
            self.assertIn("retw.n", res.stdout)


if __name__ == "__main__":
    unittest.main()
