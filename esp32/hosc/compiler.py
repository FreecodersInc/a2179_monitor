#!/usr/bin/env python3
"""Handheld OS C-like compiler (hosc) -> native Xtensa LX6 HOSX v2 binaries.

Compiles a clean C subset (int/char/void, pointers, 1D arrays, globals, locals,
functions, recursion, if/else, while, for, break/continue, full C expression
operators, #define constants, string literals, and all hos_api_t OS calls)
directly to freestanding windowed-ABI Xtensa LX6 machine code packed in HOSX v2.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from typing import Any

from .xtensa import (
    SEG_BSS,
    SEG_DATA,
    SEG_RODATA,
    XtensaAssembler,
    align4,
    align16,
    enc_add_n,
    enc_addx4,
    enc_and,
    enc_callx8,
    enc_entry,
    enc_l8ui,
    enc_l32i,
    enc_l32i_n,
    enc_mov_n,
    enc_movi_n,
    enc_mull,
    enc_neg,
    enc_or,
    enc_quos,
    enc_rems,
    enc_retw_n,
    enc_s8i,
    enc_s32i_n,
    enc_sll,
    enc_slli,
    enc_sra,
    enc_ssl,
    enc_ssr,
    enc_sub,
    enc_xor,
)


class CompileError(Exception):
    pass


# ---------------- hos_api_t syscall table (offsets in bytes) ----------------
# Matches esp32/apps/include/hos_abi.h (HOSX v2, 32-bit Xtensa LX6 pointers)
HOS_SYSCALLS: dict[str, tuple[int, int, str]] = {
    "hos_screen_clear": (8, 1, "void"),
    "hos_screen_pixel": (12, 3, "void"),
    "hos_screen_rect": (16, 5, "void"),
    "hos_screen_text": (20, 3, "void"),
    "hos_screen_flush": (24, 0, "void"),
    "hos_button_pressed": (28, 1, "int"),
    "hos_button_presses": (32, 1, "int"),
    "hos_encoder_position": (36, 0, "int"),
    "hos_sensors_read": (40, 1, "int"),
    "hos_haptic_pulse": (44, 1, "int"),
    "hos_haptic_triggers": (48, 0, "int"),
    "hos_log": (52, 1, "void"),
    "hos_log_int": (56, 2, "void"),
    "hos_millis": (60, 0, "int"),
    "hos_sleep_ms": (64, 1, "void"),
    "hos_yield": (68, 0, "void"),
    "hos_exit": (72, 1, "void"),
    "hos_mem_alloc": (76, 1, "char*"),
    "hos_mem_realloc": (80, 2, "char*"),
    "hos_mem_free": (84, 1, "void"),
    "hos_mem_stats": (88, 1, "void"),
    "hos_fs_open": (92, 2, "int"),
    "hos_fs_read": (96, 3, "int"),
    "hos_fs_write": (100, 3, "int"),
    "hos_fs_seek": (104, 3, "int"),
    "hos_fs_close": (108, 1, "int"),
    "hos_fs_list": (112, 2, "int"),
    "hos_fs_delete": (116, 1, "int"),
    "hos_fs_stat": (120, 2, "int"),
    "hos_stdin_read": (124, 2, "int"),
    "hos_stdin_avail": (128, 0, "int"),
    "hos_stdout_write": (132, 2, "int"),
}


# ---------------- Type representation ----------------

@dataclass(frozen=True)
class CType:
    base: str  # "int", "char", "void"
    ptr: int = 0
    array_len: int | None = None

    def elem_size(self) -> int:
        if self.ptr > 0:
            return 4
        if self.base == "char":
            return 1
        if self.base == "int":
            return 4
        return 0

    def storage_size(self) -> int:
        if self.array_len is not None:
            return self.array_len * self.elem_size()
        return 4 if (self.ptr > 0 or self.base == "int") else 1

    def decayed(self) -> CType:
        if self.array_len is not None:
            return CType(self.base, self.ptr + 1, None)
        return self

    def deref(self) -> CType:
        d = self.decayed()
        if d.ptr <= 0:
            raise CompileError(f"cannot dereference non-pointer type {self}")
        return CType(d.base, d.ptr - 1, None)

    def is_byte(self) -> bool:
        return self.base == "char" and self.ptr == 0 and self.array_len is None

    def ptr_stride(self) -> int:
        d = self.decayed()
        if d.ptr == 0:
            return 1
        return CType(d.base, d.ptr - 1, None).elem_size()


TYPE_INT = CType("int")
TYPE_CHAR = CType("char")
TYPE_VOID = CType("void")
TYPE_CHAR_PTR = CType("char", 1)


def parse_type_str(s: str) -> CType:
    if s == "char*":
        return TYPE_CHAR_PTR
    if s == "int*":
        return CType("int", 1)
    return CType(s)


# ---------------- Lexer ----------------

KEYWORDS = {
    "int", "char", "void", "if", "else", "while", "for",
    "return", "break", "continue", "const", "unsigned", "signed",
}

MULTI_OPS = (
    "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
    "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
)


@dataclass
class Token:
    kind: str  # "KW", "ID", "INT", "STR", "OP", "EOF"
    val: Any
    line: int


def preprocess(src: str) -> tuple[str, dict[str, str]]:
    """Strip comments and collect simple #define NAME VALUE directives."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1

    cleaned = "".join(out)
    defines: dict[str, str] = {}
    lines_out: list[str] = []
    for line in cleaned.splitlines():
        st = line.strip()
        if st.startswith("#define "):
            parts = st[8:].strip().split(None, 1)
            if len(parts) == 2:
                defines[parts[0]] = parts[1].strip()
            lines_out.append("")
        elif st.startswith("#"):
            lines_out.append("")
        else:
            lines_out.append(line)
    return "\n".join(lines_out), defines


def _unescape(s: str, line: int) -> bytes:
    res = bytearray()
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            nxt = s[i + 1]
            esc = {"n": 10, "r": 13, "t": 9, "0": 0, "\\": 92, "'": 39, '"': 34}
            if nxt in esc:
                res.append(esc[nxt])
                i += 2
            elif nxt == "x" and i + 3 < len(s):
                res.append(int(s[i + 2 : i + 4], 16))
                i += 4
            else:
                res.append(ord(nxt))
                i += 2
        else:
            res.extend(c.encode("utf-8"))
            i += 1
    return bytes(res)


def tokenize(src: str) -> list[Token]:
    body, defines = preprocess(src)
    tokens: list[Token] = []

    def _lex_chunk(text: str, start_line: int, depth: int = 0) -> None:
        if depth > 8:
            raise CompileError(f"line {start_line}: recursive #define expansion")
        i = 0
        n = len(text)
        line = start_line
        while i < n:
            c = text[i]
            if c == "\n":
                line += 1
                i += 1
            elif c in " \t\r":
                i += 1
            elif c.isdigit():
                j = i
                if c == "0" and i + 1 < n and text[i + 1] in "xX":
                    j = i + 2
                    while j < n and text[j] in "0123456789abcdefABCDEF":
                        j += 1
                    val = int(text[i:j], 16)
                else:
                    while j < n and text[j].isdigit():
                        j += 1
                    val = int(text[i:j], 10)
                if j < n and text[j] in "uUlL":
                    while j < n and text[j] in "uUlL":
                        j += 1
                tokens.append(Token("INT", val, line))
                i = j
            elif c.isalpha() or c == "_":
                j = i + 1
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
                word = text[i:j]
                if word in defines:
                    _lex_chunk(defines[word], line, depth + 1)
                elif word in KEYWORDS:
                    tokens.append(Token("KW", word, line))
                else:
                    tokens.append(Token("ID", word, line))
                i = j
            elif c == '"':
                j = i + 1
                buf = []
                while j < n and text[j] != '"':
                    if text[j] == "\\" and j + 1 < n:
                        buf.append(text[j : j + 2])
                        j += 2
                    else:
                        buf.append(text[j])
                        j += 1
                if j >= n:
                    raise CompileError(f"line {line}: unterminated string literal")
                raw = _unescape("".join(buf), line)
                if tokens and tokens[-1].kind == "STR":
                    tokens[-1] = Token("STR", tokens[-1].val + raw, tokens[-1].line)
                else:
                    tokens.append(Token("STR", raw, line))
                i = j + 1
            elif c == "'":
                j = i + 1
                buf = []
                while j < n and text[j] != "'":
                    if text[j] == "\\" and j + 1 < n:
                        buf.append(text[j : j + 2])
                        j += 2
                    else:
                        buf.append(text[j])
                        j += 1
                if j >= n:
                    raise CompileError(f"line {line}: unterminated char literal")
                raw = _unescape("".join(buf), line)
                if len(raw) != 1:
                    raise CompileError(f"line {line}: invalid char literal")
                tokens.append(Token("INT", raw[0], line))
                i = j + 1
            else:
                if i + 1 < n and text[i : i + 2] in MULTI_OPS:
                    tokens.append(Token("OP", text[i : i + 2], line))
                    i += 2
                elif c in "+-*/%&|^~!<>=(){}[];,:":
                    tokens.append(Token("OP", c, line))
                    i += 1
                else:
                    raise CompileError(f"line {line}: unexpected character {c!r}")

    _lex_chunk(body, 1)
    tokens.append(Token("EOF", None, body.count("\n") + 1))
    return tokens


# ---------------- AST Nodes ----------------

@dataclass
class Program:
    globals: list[GlobalDecl]
    funcs: list[FuncDecl]


@dataclass
class GlobalDecl:
    name: str
    ctype: CType
    init_int: int | None
    line: int


@dataclass
class Param:
    name: str
    ctype: CType


@dataclass
class FuncDecl:
    name: str
    ret_type: CType
    params: list[Param]
    body: Block
    line: int


@dataclass
class Block:
    stmts: list[Any]


@dataclass
class VarDecl:
    name: str
    ctype: CType
    init: Any | None
    line: int


@dataclass
class IfStmt:
    cond: Any
    then_b: Any
    else_b: Any | None


@dataclass
class WhileStmt:
    cond: Any
    body: Any


@dataclass
class ForStmt:
    init: Any | None
    cond: Any | None
    post: Any | None
    body: Any


@dataclass
class ReturnStmt:
    expr: Any | None


@dataclass
class BreakStmt:
    pass


@dataclass
class ContinueStmt:
    pass


@dataclass
class ExprStmt:
    expr: Any


@dataclass
class IntLit:
    val: int


@dataclass
class StrLit:
    raw: bytes


@dataclass
class VarRef:
    name: str
    line: int


@dataclass
class UnaryOp:
    op: str
    expr: Any
    line: int


@dataclass
class PostfixOp:
    op: str
    expr: Any
    line: int


@dataclass
class BinOp:
    op: str
    lhs: Any
    rhs: Any
    line: int


@dataclass
class AssignOp:
    op: str
    lhs: Any
    rhs: Any
    line: int


@dataclass
class IndexExpr:
    base: Any
    index: Any
    line: int


@dataclass
class CallExpr:
    name: str
    args: list[Any]
    line: int


# ---------------- Recursive Descent Parser ----------------

class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.toks = tokens
        self.pos = 0

    def cur(self) -> Token:
        return self.toks[self.pos]

    def peek(self, off: int = 1) -> Token:
        idx = min(self.pos + off, len(self.toks) - 1)
        return self.toks[idx]

    def eat(self, kind: str | None = None, val: Any = None) -> Token:
        t = self.cur()
        if kind is not None and t.kind != kind:
            raise CompileError(f"line {t.line}: expected {kind} {val or ''}, got {t.kind} {t.val!r}")
        if val is not None and t.val != val:
            raise CompileError(f"line {t.line}: expected {val!r}, got {t.val!r}")
        self.pos += 1
        return t

    def match(self, kind: str, val: Any = None) -> bool:
        t = self.cur()
        if t.kind == kind and (val is None or t.val == val):
            self.pos += 1
            return True
        return False

    def is_type_start(self) -> bool:
        t = self.cur()
        return t.kind == "KW" and t.val in ("int", "char", "void", "const", "unsigned", "signed")

    def parse_type(self) -> CType:
        while self.cur().kind == "KW" and self.cur().val in ("const", "unsigned", "signed"):
            self.pos += 1
        t = self.cur()
        if t.kind == "KW" and t.val in ("int", "char", "void"):
            base = t.val
            self.pos += 1
        else:
            base = "int"
        ptr = 0
        while self.match("OP", "*"):
            ptr += 1
        return CType(base, ptr, None)

    def parse_program(self) -> Program:
        globs: list[GlobalDecl] = []
        funcs: list[FuncDecl] = []
        while self.cur().kind != "EOF":
            line = self.cur().line
            ctype = self.parse_type()
            name = self.eat("ID").val
            if self.match("OP", "("):
                params: list[Param] = []
                if not self.match("OP", ")"):
                    if self.cur().kind == "KW" and self.cur().val == "void" and self.peek().val == ")":
                        self.pos += 1
                        self.eat("OP", ")")
                    else:
                        while True:
                            pt = self.parse_type()
                            pn = self.eat("ID").val
                            if self.match("OP", "["):
                                self.eat("OP", "]")
                                pt = CType(pt.base, pt.ptr + 1, None)
                            params.append(Param(pn, pt))
                            if not self.match("OP", ","):
                                break
                        self.eat("OP", ")")
                if self.match("OP", ";"):
                    continue
                body = self.parse_block()
                funcs.append(FuncDecl(name, ctype, params, body, line))
            else:
                arr_len: int | None = None
                if self.match("OP", "["):
                    arr_len = self.eat("INT").val
                    self.eat("OP", "]")
                init_int: int | None = None
                if self.match("OP", "="):
                    neg = self.match("OP", "-")
                    val = self.eat("INT").val
                    init_int = -val if neg else val
                self.eat("OP", ";")
                globs.append(GlobalDecl(name, CType(ctype.base, ctype.ptr, arr_len), init_int, line))
        return Program(globs, funcs)

    def parse_block(self) -> Block:
        self.eat("OP", "{")
        stmts: list[Any] = []
        while not self.match("OP", "}"):
            if self.cur().kind == "EOF":
                raise CompileError(f"line {self.cur().line}: unexpected EOF inside block")
            stmts.append(self.parse_stmt())
        return Block(stmts)

    def parse_var_decl(self, consume_semi: bool = True) -> VarDecl:
        line = self.cur().line
        ctype = self.parse_type()
        name = self.eat("ID").val
        arr_len: int | None = None
        if self.match("OP", "["):
            arr_len = self.eat("INT").val
            self.eat("OP", "]")
        init = None
        if self.match("OP", "="):
            init = self.parse_expr()
        if consume_semi:
            self.eat("OP", ";")
        return VarDecl(name, CType(ctype.base, ctype.ptr, arr_len), init, line)

    def parse_stmt(self) -> Any:
        t = self.cur()
        if t.kind == "OP" and t.val == "{":
            return self.parse_block()
        if t.kind == "OP" and t.val == ";":
            self.pos += 1
            return Block([])
        if self.is_type_start():
            return self.parse_var_decl(True)
        if t.kind == "KW" and t.val == "if":
            self.pos += 1
            self.eat("OP", "(")
            cond = self.parse_expr()
            self.eat("OP", ")")
            then_b = self.parse_stmt()
            else_b = None
            if self.match("KW", "else"):
                else_b = self.parse_stmt()
            return IfStmt(cond, then_b, else_b)
        if t.kind == "KW" and t.val == "while":
            self.pos += 1
            self.eat("OP", "(")
            cond = self.parse_expr()
            self.eat("OP", ")")
            body = self.parse_stmt()
            return WhileStmt(cond, body)
        if t.kind == "KW" and t.val == "for":
            self.pos += 1
            self.eat("OP", "(")
            init = None
            if not self.match("OP", ";"):
                if self.is_type_start():
                    init = self.parse_var_decl(True)
                else:
                    init = ExprStmt(self.parse_expr())
                    self.eat("OP", ";")
            cond = None
            if not self.match("OP", ";"):
                cond = self.parse_expr()
                self.eat("OP", ";")
            post = None
            if not self.match("OP", ")"):
                post = self.parse_expr()
                self.eat("OP", ")")
            body = self.parse_stmt()
            return ForStmt(init, cond, post, body)
        if t.kind == "KW" and t.val == "return":
            self.pos += 1
            expr = None
            if not self.match("OP", ";"):
                expr = self.parse_expr()
                self.eat("OP", ";")
            return ReturnStmt(expr)
        if t.kind == "KW" and t.val == "break":
            self.pos += 1
            self.eat("OP", ";")
            return BreakStmt()
        if t.kind == "KW" and t.val == "continue":
            self.pos += 1
            self.eat("OP", ";")
            return ContinueStmt()
        expr = self.parse_expr()
        self.eat("OP", ";")
        return ExprStmt(expr)

    def parse_expr(self) -> Any:
        return self.parse_assign()

    def parse_assign(self) -> Any:
        lhs = self.parse_or()
        t = self.cur()
        if t.kind == "OP" and t.val in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="):
            op = t.val
            line = t.line
            self.pos += 1
            rhs = self.parse_assign()
            return AssignOp(op, lhs, rhs, line)
        return lhs

    def parse_or(self) -> Any:
        e = self.parse_and()
        while self.cur().kind == "OP" and self.cur().val == "||":
            line = self.cur().line
            self.pos += 1
            e = BinOp("||", e, self.parse_and(), line)
        return e

    def parse_and(self) -> Any:
        e = self.parse_bitor()
        while self.cur().kind == "OP" and self.cur().val == "&&":
            line = self.cur().line
            self.pos += 1
            e = BinOp("&&", e, self.parse_bitor(), line)
        return e

    def parse_bitor(self) -> Any:
        e = self.parse_bitxor()
        while self.cur().kind == "OP" and self.cur().val == "|":
            line = self.cur().line
            self.pos += 1
            e = BinOp("|", e, self.parse_bitxor(), line)
        return e

    def parse_bitxor(self) -> Any:
        e = self.parse_bitand()
        while self.cur().kind == "OP" and self.cur().val == "^":
            line = self.cur().line
            self.pos += 1
            e = BinOp("^", e, self.parse_bitand(), line)
        return e

    def parse_bitand(self) -> Any:
        e = self.parse_eq()
        while self.cur().kind == "OP" and self.cur().val == "&":
            line = self.cur().line
            self.pos += 1
            e = BinOp("&", e, self.parse_eq(), line)
        return e

    def parse_eq(self) -> Any:
        e = self.parse_rel()
        while self.cur().kind == "OP" and self.cur().val in ("==", "!="):
            op = self.cur().val
            line = self.cur().line
            self.pos += 1
            e = BinOp(op, e, self.parse_rel(), line)
        return e

    def parse_rel(self) -> Any:
        e = self.parse_shift()
        while self.cur().kind == "OP" and self.cur().val in ("<", "<=", ">", ">="):
            op = self.cur().val
            line = self.cur().line
            self.pos += 1
            e = BinOp(op, e, self.parse_shift(), line)
        return e

    def parse_shift(self) -> Any:
        e = self.parse_add()
        while self.cur().kind == "OP" and self.cur().val in ("<<", ">>"):
            op = self.cur().val
            line = self.cur().line
            self.pos += 1
            e = BinOp(op, e, self.parse_add(), line)
        return e

    def parse_add(self) -> Any:
        e = self.parse_mul()
        while self.cur().kind == "OP" and self.cur().val in ("+", "-"):
            op = self.cur().val
            line = self.cur().line
            self.pos += 1
            e = BinOp(op, e, self.parse_mul(), line)
        return e

    def parse_mul(self) -> Any:
        e = self.parse_unary()
        while self.cur().kind == "OP" and self.cur().val in ("*", "/", "%"):
            op = self.cur().val
            line = self.cur().line
            self.pos += 1
            e = BinOp(op, e, self.parse_unary(), line)
        return e

    def parse_unary(self) -> Any:
        t = self.cur()
        if t.kind == "OP" and t.val in ("-", "!", "~", "*", "&", "++", "--"):
            self.pos += 1
            sub = self.parse_unary()
            if t.val == "-" and isinstance(sub, IntLit):
                return IntLit(-sub.val)
            return UnaryOp(t.val, sub, t.line)
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        e = self.parse_primary()
        while True:
            t = self.cur()
            if t.kind == "OP" and t.val == "[":
                self.pos += 1
                idx = self.parse_expr()
                self.eat("OP", "]")
                e = IndexExpr(e, idx, t.line)
            elif t.kind == "OP" and t.val in ("++", "--"):
                self.pos += 1
                e = PostfixOp(t.val, e, t.line)
            else:
                break
        return e

    def parse_primary(self) -> Any:
        t = self.cur()
        if t.kind == "INT":
            self.pos += 1
            return IntLit(t.val)
        if t.kind == "STR":
            self.pos += 1
            return StrLit(t.val)
        if t.kind == "ID":
            self.pos += 1
            if self.match("OP", "("):
                args: list[Any] = []
                if not self.match("OP", ")"):
                    while True:
                        args.append(self.parse_expr())
                        if not self.match("OP", ","):
                            break
                    self.eat("OP", ")")
                return CallExpr(t.val, args, t.line)
            return VarRef(t.val, t.line)
        if t.kind == "OP" and t.val == "(":
            self.pos += 1
            e = self.parse_expr()
            self.eat("OP", ")")
            return e
        raise CompileError(f"line {t.line}: unexpected token {t.kind} {t.val!r}")


# ---------------- Code Generator (Xtensa LX6 Windowed ABI) ----------------

@dataclass
class GlobalSym:
    name: str
    ctype: CType
    seg: int
    off: int


@dataclass
class LocalSym:
    name: str
    ctype: CType
    sp_off: int


class CodeGen:
    def __init__(self, prog: Program) -> None:
        self.prog = prog
        self.asm = XtensaAssembler()
        self.globals: dict[str, GlobalSym] = {}
        self.funcs: dict[str, FuncDecl] = {}
        self.hos_api_bss_off = self.asm.alloc_bss(4, align=4)

        self._scopes: list[dict[str, LocalSym]] = []
        self._decl_offs: dict[int, int] = {}
        self._local_bytes = 0
        self._temp_depth = 0
        self._max_temp_depth = 0
        self._loop_stack: list[tuple[str, str]] = []
        self._ret_label = ""
        self._cur_fn_name = ""

    def compile(self, name: str) -> tuple[bytes, dict]:
        for g in self.prog.globals:
            if g.name in self.globals:
                raise CompileError(f"line {g.line}: duplicate global {g.name}")
            size = g.ctype.storage_size()
            align = 4 if (g.ctype.elem_size() == 4 or g.ctype.array_len is None) else 1
            if g.init_int is not None and g.init_int != 0:
                if g.ctype.array_len is not None:
                    raise CompileError(f"line {g.line}: global array initializers not supported")
                if g.ctype.is_byte():
                    off = self.asm.alloc_data(bytes([g.init_int & 0xFF]), align=1)
                else:
                    off = self.asm.alloc_data(struct.pack("<i", g.init_int), align=4)
                self.globals[g.name] = GlobalSym(g.name, g.ctype, SEG_DATA, off)
            else:
                off = self.asm.alloc_bss(size, align=align)
                self.globals[g.name] = GlobalSym(g.name, g.ctype, SEG_BSS, off)

        for fn in self.prog.funcs:
            if fn.name in self.funcs or fn.name in HOS_SYSCALLS:
                raise CompileError(f"line {fn.line}: duplicate or reserved function {fn.name}")
            if len(fn.params) > 6:
                raise CompileError(f"line {fn.line}: max 6 function parameters supported")
            self.funcs[fn.name] = fn

        if "main" not in self.funcs:
            raise CompileError("program must define int main()")

        # Entry trampoline: entry(const hos_api_t *api, void *ctx)
        self.asm.align4()
        self.asm.label("entry")
        self.asm.emit(enc_entry(1, 32))
        self.asm.load_addr(8, SEG_BSS, self.hos_api_bss_off)
        self.asm.emit(enc_s32i_n(2, 8, 0))
        self.asm.call8("fn_main")
        self.asm.emit(enc_mov_n(2, 10))
        self.asm.emit(enc_retw_n())

        for fn in self.prog.funcs:
            self._emit_func(fn)

        return self.asm.assemble_hosx(name, entry_label="entry")

    def _pre_scan_locals(self, fn: FuncDecl) -> tuple[int, dict[int, int]]:
        off = 0
        decl_offs: dict[int, int] = {}
        for _p in fn.params:
            off += 4

        def walk(node: Any) -> None:
            nonlocal off
            if isinstance(node, Block):
                for s in node.stmts:
                    walk(s)
            elif isinstance(node, VarDecl):
                sz = align4(node.ctype.storage_size())
                decl_offs[id(node)] = off
                off += sz
            elif isinstance(node, IfStmt):
                walk(node.then_b)
                if node.else_b:
                    walk(node.else_b)
            elif isinstance(node, WhileStmt):
                walk(node.body)
            elif isinstance(node, ForStmt):
                if node.init:
                    walk(node.init)
                walk(node.body)

        walk(fn.body)
        return off, decl_offs

    def _lookup_var(self, name: str, line: int) -> LocalSym | GlobalSym:
        for sc in reversed(self._scopes):
            if name in sc:
                return sc[name]
        if name in self.globals:
            return self.globals[name]
        raise CompileError(f"line {line}: undefined variable '{name}'")

    def _push_temp(self) -> int:
        sp_off = self._local_bytes + self._temp_depth * 4
        self._temp_depth += 1
        if self._temp_depth > self._max_temp_depth:
            self._max_temp_depth = self._temp_depth
        return sp_off

    def _pop_temp(self) -> None:
        self._temp_depth -= 1
        assert self._temp_depth >= 0

    def _emit_func(self, fn: FuncDecl) -> None:
        self._cur_fn_name = fn.name
        self._local_bytes, self._decl_offs = self._pre_scan_locals(fn)
        self._temp_depth = 0
        self._max_temp_depth = 0
        self._loop_stack = []
        self._ret_label = self.asm.new_label(f"ret_{fn.name}")

        # Emit body into temporary buffer to discover max temp stack depth before entry
        saved_items = self.asm.items
        body_items: list = []
        self.asm.items = body_items

        scope0: dict[str, LocalSym] = {}
        for i, p in enumerate(fn.params):
            sp_off = i * 4
            scope0[p.name] = LocalSym(p.name, p.ctype, sp_off)
            self.asm.store_sp_word(2 + i, sp_off)
        self._scopes = [scope0]

        for s in fn.body.stmts:
            self._emit_stmt(s)

        self.asm.emit(enc_movi_n(8, 0))
        self.asm.label(self._ret_label)
        self.asm.emit(enc_mov_n(2, 8))
        self.asm.emit(enc_retw_n())

        self.asm.items = saved_items
        frame_size = align16(self._local_bytes + self._max_temp_depth * 4 + 32)
        self.asm.align4()
        self.asm.label(f"fn_{fn.name}")
        self.asm.emit(enc_entry(1, frame_size))
        self.asm.items.extend(body_items)

    def _emit_stmt(self, stmt: Any) -> None:
        if isinstance(stmt, Block):
            self._scopes.append({})
            for s in stmt.stmts:
                self._emit_stmt(s)
            self._scopes.pop()
        elif isinstance(stmt, VarDecl):
            sp_off = self._decl_offs[id(stmt)]
            sym = LocalSym(stmt.name, stmt.ctype, sp_off)
            self._scopes[-1][stmt.name] = sym
            if stmt.init is not None:
                self._emit_expr(stmt.init)
                self.asm.store_sp_word(8, sp_off)
        elif isinstance(stmt, ExprStmt):
            self._emit_expr(stmt.expr)
        elif isinstance(stmt, ReturnStmt):
            if stmt.expr is not None:
                self._emit_expr(stmt.expr)
            else:
                self.asm.emit(enc_movi_n(8, 0))
            self.asm.j(self._ret_label)
        elif isinstance(stmt, IfStmt):
            l_else = self.asm.new_label("else")
            l_end = self.asm.new_label("endif")
            self._emit_expr(stmt.cond)
            self.asm.bz("beqz", 8, l_else if stmt.else_b else l_end)
            self._emit_stmt(stmt.then_b)
            if stmt.else_b:
                self.asm.j(l_end)
                self.asm.label(l_else)
                self._emit_stmt(stmt.else_b)
            self.asm.label(l_end)
        elif isinstance(stmt, WhileStmt):
            l_cond = self.asm.new_label("wcond")
            l_end = self.asm.new_label("wend")
            self._loop_stack.append((l_cond, l_end))
            self.asm.label(l_cond)
            self._emit_expr(stmt.cond)
            self.asm.bz("beqz", 8, l_end)
            self._emit_stmt(stmt.body)
            self.asm.j(l_cond)
            self.asm.label(l_end)
            self._loop_stack.pop()
        elif isinstance(stmt, ForStmt):
            self._scopes.append({})
            if stmt.init is not None:
                self._emit_stmt(stmt.init)
            l_cond = self.asm.new_label("fcond")
            l_post = self.asm.new_label("fpost")
            l_end = self.asm.new_label("fend")
            self._loop_stack.append((l_post, l_end))
            self.asm.label(l_cond)
            if stmt.cond is not None:
                self._emit_expr(stmt.cond)
                self.asm.bz("beqz", 8, l_end)
            self._emit_stmt(stmt.body)
            self.asm.label(l_post)
            if stmt.post is not None:
                self._emit_expr(stmt.post)
            self.asm.j(l_cond)
            self.asm.label(l_end)
            self._loop_stack.pop()
            self._scopes.pop()
        elif isinstance(stmt, BreakStmt):
            if not self._loop_stack:
                raise CompileError("break outside loop")
            self.asm.j(self._loop_stack[-1][1])
        elif isinstance(stmt, ContinueStmt):
            if not self._loop_stack:
                raise CompileError("continue outside loop")
            self.asm.j(self._loop_stack[-1][0])
        else:
            raise CompileError(f"unsupported statement {stmt}")

    def _expr_type(self, expr: Any) -> CType:
        if isinstance(expr, IntLit):
            return TYPE_INT
        if isinstance(expr, StrLit):
            return TYPE_CHAR_PTR
        if isinstance(expr, VarRef):
            return self._lookup_var(expr.name, expr.line).ctype
        if isinstance(expr, UnaryOp):
            if expr.op == "*":
                return self._expr_type(expr.expr).deref()
            if expr.op == "&":
                t = self._expr_type(expr.expr)
                return CType(t.base, t.ptr + 1, None)
            return TYPE_INT
        if isinstance(expr, PostfixOp):
            return self._expr_type(expr.expr).decayed()
        if isinstance(expr, IndexExpr):
            return self._expr_type(expr.base).deref()
        if isinstance(expr, AssignOp):
            return self._expr_type(expr.lhs).decayed()
        if isinstance(expr, CallExpr):
            if expr.name in HOS_SYSCALLS:
                return parse_type_str(HOS_SYSCALLS[expr.name][2])
            if expr.name in self.funcs:
                return self.funcs[expr.name].ret_type
            raise CompileError(f"line {expr.line}: undefined function '{expr.name}'")
        if isinstance(expr, BinOp):
            if expr.op in ("+", "-"):
                lt = self._expr_type(expr.lhs).decayed()
                rt = self._expr_type(expr.rhs).decayed()
                if lt.ptr > 0 and rt.ptr == 0:
                    return lt
                if expr.op == "+" and rt.ptr > 0 and lt.ptr == 0:
                    return rt
            return TYPE_INT
        return TYPE_INT

    def _emit_lvalue_addr(self, expr: Any) -> CType:
        if isinstance(expr, VarRef):
            sym = self._lookup_var(expr.name, expr.line)
            if isinstance(sym, LocalSym):
                self.asm.add_imm(8, 1, sym.sp_off)
            else:
                self.asm.load_addr(8, sym.seg, sym.off)
            return sym.ctype
        if isinstance(expr, UnaryOp) and expr.op == "*":
            pt = self._expr_type(expr.expr).decayed()
            self._emit_expr(expr.expr)
            return pt.deref()
        if isinstance(expr, IndexExpr):
            bt = self._expr_type(expr.base)
            elem_t = bt.deref()
            if isinstance(expr.base, VarRef) and self._is_simple_rhs(expr.index):
                self._emit_expr(expr.base)
                self._emit_simple_into(expr.index, 9)
                if elem_t.elem_size() == 4:
                    self.asm.emit(enc_addx4(8, 9, 8))
                else:
                    self.asm.emit(enc_add_n(8, 8, 9))
                return elem_t
            self._emit_expr(expr.base)
            t = self._push_temp()
            self.asm.store_sp_word(8, t)
            self._emit_expr(expr.index)
            self.asm.load_sp_word(9, t)
            self._pop_temp()
            if elem_t.elem_size() == 4:
                self.asm.emit(enc_addx4(8, 8, 9))
            else:
                self.asm.emit(enc_add_n(8, 9, 8))
            return elem_t
        raise CompileError("expression is not assignable (not an lvalue)")

    def _is_simple_rhs(self, expr: Any) -> bool:
        if isinstance(expr, IntLit):
            return True
        if isinstance(expr, VarRef):
            sym = self._lookup_var(expr.name, expr.line)
            return isinstance(sym, LocalSym) and sym.ctype.array_len is None
        return False

    def _emit_simple_into(self, expr: Any, reg: int) -> None:
        if isinstance(expr, IntLit):
            self.asm.load_imm(reg, expr.val)
        elif isinstance(expr, VarRef):
            sym = self._lookup_var(expr.name, expr.line)
            assert isinstance(sym, LocalSym)
            self.asm.load_sp_word(reg, sym.sp_off)
        else:
            raise AssertionError("not simple rhs")

    def _emit_expr(self, expr: Any) -> None:
        if isinstance(expr, IntLit):
            self.asm.load_imm(8, expr.val)
            return

        if isinstance(expr, StrLit):
            off = self.asm.add_rodata_string(expr.raw)
            self.asm.load_addr(8, SEG_RODATA, off)
            return

        if isinstance(expr, VarRef):
            sym = self._lookup_var(expr.name, expr.line)
            if isinstance(sym, LocalSym):
                if sym.ctype.array_len is not None:
                    self.asm.add_imm(8, 1, sym.sp_off)
                else:
                    self.asm.load_sp_word(8, sym.sp_off)
            else:
                self.asm.load_addr(8, sym.seg, sym.off)
                if sym.ctype.array_len is None:
                    if sym.ctype.is_byte():
                        self.asm.emit(enc_l8ui(8, 8, 0))
                    else:
                        self.asm.emit(enc_l32i_n(8, 8, 0))
            return

        if isinstance(expr, IndexExpr):
            et = self._emit_lvalue_addr(expr)
            if et.is_byte():
                self.asm.emit(enc_l8ui(8, 8, 0))
            else:
                self.asm.emit(enc_l32i_n(8, 8, 0))
            return

        if isinstance(expr, UnaryOp):
            if expr.op == "-":
                self._emit_expr(expr.expr)
                self.asm.emit(enc_neg(8, 8))
                return
            if expr.op == "~":
                self._emit_expr(expr.expr)
                self.asm.emit(enc_movi_n(9, -1))
                self.asm.emit(enc_xor(8, 8, 9))
                return
            if expr.op == "!":
                self._emit_expr(expr.expr)
                l_done = self.asm.new_label("not")
                self.asm.emit(enc_movi_n(10, 1))
                self.asm.bz("beqz", 8, l_done)
                self.asm.emit(enc_movi_n(10, 0))
                self.asm.label(l_done)
                self.asm.emit(enc_mov_n(8, 10))
                return
            if expr.op == "*":
                et = self._expr_type(expr.expr).deref()
                self._emit_expr(expr.expr)
                if et.is_byte():
                    self.asm.emit(enc_l8ui(8, 8, 0))
                else:
                    self.asm.emit(enc_l32i_n(8, 8, 0))
                return
            if expr.op == "&":
                self._emit_lvalue_addr(expr.expr)
                return
            if expr.op in ("++", "--"):
                delta = 1 if expr.op == "++" else -1
                self._emit_incdec(expr.expr, delta, prefix=True)
                return
            raise CompileError(f"line {expr.line}: unsupported unary op {expr.op}")

        if isinstance(expr, PostfixOp):
            delta = 1 if expr.op == "++" else -1
            self._emit_incdec(expr.expr, delta, prefix=False)
            return

        if isinstance(expr, AssignOp):
            self._emit_assign(expr)
            return

        if isinstance(expr, BinOp):
            self._emit_binop(expr)
            return

        if isinstance(expr, CallExpr):
            self._emit_call(expr)
            return

        raise CompileError(f"unsupported expression {expr}")

    def _emit_incdec(self, target: Any, delta: int, prefix: bool) -> None:
        t = self._expr_type(target).decayed()
        step = delta * t.ptr_stride()
        if isinstance(target, VarRef):
            sym = self._lookup_var(target.name, target.line)
            if isinstance(sym, LocalSym) and sym.ctype.array_len is None:
                self.asm.load_sp_word(8, sym.sp_off)
                if prefix:
                    self.asm.add_imm(8, 8, step)
                    self.asm.store_sp_word(8, sym.sp_off)
                else:
                    self.asm.add_imm(9, 8, step)
                    self.asm.store_sp_word(9, sym.sp_off)
                return
        et = self._emit_lvalue_addr(target)
        self.asm.emit(enc_mov_n(9, 8))
        if et.is_byte():
            self.asm.emit(enc_l8ui(8, 9, 0))
            self.asm.add_imm(10, 8, step)
            self.asm.emit(enc_s8i(10, 9, 0))
        else:
            self.asm.emit(enc_l32i_n(8, 9, 0))
            self.asm.add_imm(10, 8, step)
            self.asm.emit(enc_s32i_n(10, 9, 0))
        if prefix:
            self.asm.emit(enc_mov_n(8, 10))

    def _emit_assign(self, expr: AssignOp) -> None:
        if expr.op == "=" and isinstance(expr.lhs, VarRef):
            sym = self._lookup_var(expr.lhs.name, expr.lhs.line)
            if isinstance(sym, LocalSym) and sym.ctype.array_len is None:
                self._emit_expr(expr.rhs)
                self.asm.store_sp_word(8, sym.sp_off)
                return
            if isinstance(sym, GlobalSym) and sym.ctype.array_len is None:
                self._emit_expr(expr.rhs)
                self.asm.load_addr(9, sym.seg, sym.off)
                if sym.ctype.is_byte():
                    self.asm.emit(enc_s8i(8, 9, 0))
                else:
                    self.asm.emit(enc_s32i_n(8, 9, 0))
                return

        if expr.op == "=":
            et = self._emit_lvalue_addr(expr.lhs)
            t = self._push_temp()
            self.asm.store_sp_word(8, t)
            self._emit_expr(expr.rhs)
            self.asm.load_sp_word(9, t)
            self._pop_temp()
            if et.is_byte():
                self.asm.emit(enc_s8i(8, 9, 0))
            else:
                self.asm.emit(enc_s32i_n(8, 9, 0))
            return

        base_op = expr.op[:-1]
        et = self._emit_lvalue_addr(expr.lhs)
        t_addr = self._push_temp()
        self.asm.store_sp_word(8, t_addr)
        if et.is_byte():
            self.asm.emit(enc_l8ui(8, 8, 0))
        else:
            self.asm.emit(enc_l32i_n(8, 8, 0))
        t_lhs = self._push_temp()
        self.asm.store_sp_word(8, t_lhs)
        self._emit_expr(expr.rhs)
        self.asm.emit(enc_mov_n(9, 8))
        self.asm.load_sp_word(8, t_lhs)
        self._pop_temp()
        self._emit_alu(base_op, et.decayed(), TYPE_INT)
        self.asm.load_sp_word(9, t_addr)
        self._pop_temp()
        if et.is_byte():
            self.asm.emit(enc_s8i(8, 9, 0))
        else:
            self.asm.emit(enc_s32i_n(8, 9, 0))

    def _emit_binop(self, expr: BinOp) -> None:
        if expr.op == "&&":
            l_false = self.asm.new_label("and_f")
            l_end = self.asm.new_label("and_e")
            self._emit_expr(expr.lhs)
            self.asm.bz("beqz", 8, l_false)
            self._emit_expr(expr.rhs)
            self.asm.bz("beqz", 8, l_false)
            self.asm.emit(enc_movi_n(8, 1))
            self.asm.j(l_end)
            self.asm.label(l_false)
            self.asm.emit(enc_movi_n(8, 0))
            self.asm.label(l_end)
            return

        if expr.op == "||":
            l_true = self.asm.new_label("or_t")
            l_end = self.asm.new_label("or_e")
            self._emit_expr(expr.lhs)
            self.asm.bz("bnez", 8, l_true)
            self._emit_expr(expr.rhs)
            self.asm.bz("bnez", 8, l_true)
            self.asm.emit(enc_movi_n(8, 0))
            self.asm.j(l_end)
            self.asm.label(l_true)
            self.asm.emit(enc_movi_n(8, 1))
            self.asm.label(l_end)
            return

        lt = self._expr_type(expr.lhs).decayed()
        rt = self._expr_type(expr.rhs).decayed()

        if self._is_simple_rhs(expr.rhs):
            self._emit_expr(expr.lhs)
            self._emit_simple_into(expr.rhs, 9)
        else:
            self._emit_expr(expr.lhs)
            t = self._push_temp()
            self.asm.store_sp_word(8, t)
            self._emit_expr(expr.rhs)
            self.asm.emit(enc_mov_n(9, 8))
            self.asm.load_sp_word(8, t)
            self._pop_temp()

        self._emit_alu(expr.op, lt, rt)

    def _emit_alu(self, op: str, lt: CType, rt: CType) -> None:
        if op == "+":
            if lt.ptr > 0 and rt.ptr == 0 and lt.ptr_stride() == 4:
                self.asm.emit(enc_addx4(8, 9, 8))
            elif rt.ptr > 0 and lt.ptr == 0 and rt.ptr_stride() == 4:
                self.asm.emit(enc_addx4(8, 8, 9))
            else:
                self.asm.emit(enc_add_n(8, 8, 9))
        elif op == "-":
            if lt.ptr > 0 and rt.ptr == 0 and lt.ptr_stride() == 4:
                self.asm.emit(enc_slli(9, 9, 2))
                self.asm.emit(enc_sub(8, 8, 9))
            else:
                self.asm.emit(enc_sub(8, 8, 9))
        elif op == "*":
            self.asm.emit(enc_mull(8, 8, 9))
        elif op == "/":
            self.asm.emit(enc_quos(8, 8, 9))
        elif op == "%":
            self.asm.emit(enc_rems(8, 8, 9))
        elif op == "&":
            self.asm.emit(enc_and(8, 8, 9))
        elif op == "|":
            self.asm.emit(enc_or(8, 8, 9))
        elif op == "^":
            self.asm.emit(enc_xor(8, 8, 9))
        elif op == "<<":
            self.asm.emit(enc_ssl(9))
            self.asm.emit(enc_sll(8, 8))
        elif op == ">>":
            self.asm.emit(enc_ssr(9))
            self.asm.emit(enc_sra(8, 8))
        elif op in ("==", "!=", "<", "<=", ">", ">="):
            l_done = self.asm.new_label("cmp")
            self.asm.emit(enc_movi_n(10, 1))
            if op == "==":
                self.asm.bcc("beq", 8, 9, l_done)
            elif op == "!=":
                self.asm.bcc("bne", 8, 9, l_done)
            elif op == "<":
                self.asm.bcc("blt", 8, 9, l_done)
            elif op == ">=":
                self.asm.bcc("bge", 8, 9, l_done)
            elif op == ">":
                self.asm.bcc("blt", 9, 8, l_done)
            elif op == "<=":
                self.asm.bcc("bge", 9, 8, l_done)
            self.asm.emit(enc_movi_n(10, 0))
            self.asm.label(l_done)
            self.asm.emit(enc_mov_n(8, 10))
        else:
            raise CompileError(f"unsupported binary op {op}")

    def _emit_call(self, expr: CallExpr) -> None:
        is_sys = expr.name in HOS_SYSCALLS
        if is_sys:
            sys_off, expected_n, _ = HOS_SYSCALLS[expr.name]
            if len(expr.args) != expected_n:
                raise CompileError(
                    f"line {expr.line}: {expr.name} expects {expected_n} args, got {len(expr.args)}"
                )
        else:
            if expr.name not in self.funcs:
                raise CompileError(f"line {expr.line}: undefined function '{expr.name}'")
            fn = self.funcs[expr.name]
            if len(expr.args) != len(fn.params):
                raise CompileError(
                    f"line {expr.line}: {expr.name} expects {len(fn.params)} args, got {len(expr.args)}"
                )

        nargs = len(expr.args)
        if nargs == 1:
            self._emit_expr(expr.args[0])
            self.asm.emit(enc_mov_n(10, 8))
        elif nargs > 1:
            slots: list[int] = []
            for a in expr.args:
                self._emit_expr(a)
                t = self._push_temp()
                self.asm.store_sp_word(8, t)
                slots.append(t)
            for i, t in enumerate(slots):
                self.asm.load_sp_word(10 + i, t)
            for _ in slots:
                self._pop_temp()

        if is_sys:
            self.asm.load_addr(8, SEG_BSS, self.hos_api_bss_off)
            self.asm.emit(enc_l32i_n(8, 8, 0))
            self.asm.emit(enc_l32i(8, 8, sys_off))
            self.asm.emit(enc_callx8(8))
        else:
            self.asm.call8(f"fn_{expr.name}")
        self.asm.emit(enc_mov_n(8, 10))


def compile_source(source: str, name: str = "prog") -> tuple[bytes, dict]:
    """Compile Handheld OS C source string directly to a HOSX v2 binary."""
    tokens = tokenize(source)
    prog = Parser(tokens).parse_program()
    return CodeGen(prog).compile(name)
