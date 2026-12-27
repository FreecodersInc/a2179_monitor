#!/usr/bin/env python3
"""Build native Xtensa Handheld OS programs (.hos) with xtensa-esp32-elf-gcc.

Each esp32/apps/checks/*.c is compiled as freestanding C (inline Xtensa
assembler allowed), linked at address 0 with hosx.ld keeping relocations,
and packed into build/<name>.hos by hosx_pack.py.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hosx_pack  # noqa: E402

CFLAGS = [
    "-Os", "-ffreestanding", "-fno-pic", "-fno-builtin", "-mtext-section-literals",
    "-mlongcalls", "-mabi=windowed", "-Wall", "-Wextra", "-Werror",
    "-I", str(HERE / "include"),
]


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    roots = []
    if os.environ.get("IDF_TOOLS_PATH"):
        roots.append(Path(os.environ["IDF_TOOLS_PATH"]))
    roots.append(Path.home() / ".a2179_monitor" / "esp32" / "tools")
    for root in roots:
        for cand in sorted(root.glob(f"xtensa-esp-elf/*/xtensa-esp-elf/bin/{name}")):
            return str(cand)
    return None


def build(out_dir: Path, sources: list[Path] | None = None) -> list[Path]:
    gcc = find_tool("xtensa-esp32-elf-gcc")
    ld = find_tool("xtensa-esp32-elf-ld")
    if not gcc or not ld:
        raise SystemExit("xtensa-esp32-elf-gcc / ld not found")
    out_dir.mkdir(parents=True, exist_ok=True)
    srcs = sources or sorted((HERE / "checks").glob("*.c"))
    built = []
    for src in srcs:
        obj = out_dir / (src.stem + ".o")
        elf = out_dir / (src.stem + ".elf")
        hos = out_dir / (src.stem + ".hos")
        subprocess.run([gcc, *CFLAGS, "-c", str(src), "-o", str(obj)], check=True)
        subprocess.run([ld, "-T", str(HERE / "hosx.ld"), "--emit-relocs", "-e", "entry",
                        "-o", str(elf), str(obj)], check=True, stderr=subprocess.DEVNULL)
        image = hosx_pack.pack(elf.read_bytes(), src.stem)
        hos.write_bytes(image)
        print("HOSX " + hosx_pack.describe(image))
        built.append(hos)
    return built


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(HERE / "build"))
    ap.add_argument("sources", nargs="*")
    a = ap.parse_args(argv)
    build(Path(a.out_dir), [Path(s) for s in a.sources] or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
