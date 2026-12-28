# Handheld OS C Compiler (`hosc`) & BASIC Interpreter

## Overview

`hosc` (`esp32/hosc/`) is a self-contained compiler for Handheld OS's C-like language that emits **native Xtensa LX6 `HOSX` v2 binaries** directly—no external C compiler, assembler, or linker required. Every hardware, memory, file, and stream operation goes strictly through the `hos_api_t` OS call table, and direct ESP32 MMIO literal addresses are rejected at compile time.

## Components

- `esp32/hosc/xtensa.py` — Xtensa LX6 windowed-ABI binary assembler & `HOSX` v2 packer (24-bit and 16-bit narrow instructions, IRAM offset-0 literal pool, direct PC-relative `call8`, automatic branch relaxation, `HOSX_RELOC_ABS32` table, IEEE CRC32, MMIO literal rejection).
- `esp32/hosc/compiler.py` — Preprocessor (`#define`), lexer, recursive-descent parser, and Xtensa LX6 code generator supporting `int`/`char`/`void`, pointers, 1D arrays, globals (`.data`/`.bss`), locals, recursion, `if`/`else`, `while`, `for`, `break`/`continue`, full C arithmetic/bitwise/comparison/logical operators, string literals, and all 32 `hos_api_t` OS calls (`hos_*`).
- `esp32/hosc/hosc.py` — CLI compiler:
  ```bash
  python3 esp32/hosc/hosc.py esp32/hosc/programs/basic.hc -o /tmp/basic.hos --name basic --stats
  ```
- `esp32/hosc/programs/basic.hc` — Classic BK-0010 / ZX Spectrum-style BASIC interpreter written in Handheld OS C and compiled by `hosc` into `basic.hos` (~7.8 KB, fits inside a single 8 KB W25Q128 native slot).
- `esp32/hosc/programs/basic_compute.bas` & `bk_arcade.bas` — BASIC test programs (loops, `GOSUB`/`RETURN`, `IF`/`THEN`, and a BK/Spectrum Starfield Arcade drawing on the 296×128 mini e-ink screen with `CLS`/`DRAW`/`PLOT`/`AT`/`SHOW` and `BEEP`).

## Supported BASIC Statements & Functions

- **Program input**: reads BASIC source from `stdin` (via `native pipe`) or falls back to `program.bas` on W25Q128 flash.
- **Statements**: `REM`, `LET` (or bare `A = expr`), `PRINT`, `IF expr THEN stmt|line`, `GOTO`, `GOSUB`/`RETURN`, `FOR ... TO ... [STEP ...] / NEXT`, `CLS`, `PLOT x, y`, `DRAW x, y, w, h`, `AT x, y, text|expr`, `SHOW`, `BEEP effect`, `WAIT ms`, `END`/`STOP`.
- **Functions**: `RND(n)`, `ABS(x)`, `INKEY(id)` (buttons/encoder), `MILLIS()`.
