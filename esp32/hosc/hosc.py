#!/usr/bin/env python3
"""hosc: compiler for the Handheld OS C-like language.

Reads one C source file (plus includes), and writes a HOSX v2 native Xtensa
program that the Handheld OS loader can run. Output goes through the local
Xtensa assembler in xtensa.py.

Supported subset, enough for a BASIC interpreter written in this language:
functions, recursion, globals, locals, pointers, arrays, structs, typedef,
enum, sizeof, casts, if/else, while, do, for, switch, break, continue,
integer arithmetic, comparisons, bitwise ops, shifts, string and char literals,
#include, #define constants, include guards and simple conditionals.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from xtensa import (  # noqa: E402
    SEG_BSS,
    SEG_DATA,
    SEG_IRAM,
    SEG_RODATA,
    XtensaAssembler,
    XtensaError,
    enc_add_n,
    enc_and,
    enc_callx8,
    enc_entry,
    enc_l16si,
    enc_l32i,
    enc_l8ui,
    enc_mov_n,
    enc_mull,
    enc_neg,
    enc_or,
    enc_quos,
    enc_rems,
    enc_retw_n,
    enc_s16i,
    enc_s32i,
    enc_s8i,
    enc_sext,
    enc_sll,
    enc_sra,
    enc_srl,
    enc_ssl,
    enc_ssr,
    enc_sub,
    enc_xor,
)


class CompileError(Exception):
    pass


# ---------------------------------------------------------------- types

class Type:
    def __init__(self, kind, size=4, signed=True, base=None, length=None, name=None, fields=None, ret=None, params=None):
        self.kind = kind  # void, int, ptr, array, struct, func
        self.size = size
        self.signed = signed
        self.base = base
        self.length = length
        self.name = name
        self.fields = fields if fields is not None else []
        self.ret = ret
        self.params = params if params is not None else []

    def is_int(self):
        return self.kind == "int"

    def is_ptr(self):
        return self.kind in ("ptr", "array", "func")

    def decay(self):
        if self.kind == "array":
            return Type("ptr", 4, base=self.base)
        if self.kind == "func":
            return Type("ptr", 4, base=self)
        return self

    def __repr__(self):
        return f"<{self.kind} {self.name or ''} {self.size}>"


VOID = Type("void", 0)
CHAR = Type("int", 1, True)
UCHAR = Type("int", 1, False)
SHORT = Type("int", 2, True)
USHORT = Type("int", 2, False)
INT = Type("int", 4, True)
UINT = Type("int", 4, False)


def ptr_to(t):
    return Type("ptr", 4, base=t)


# ---------------------------------------------------------------- preprocessor

import re

STDINT = """
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef int intptr_t;
typedef unsigned int uintptr_t;
typedef unsigned int size_t;
"""


def strip_comments(src: str) -> str:
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


class Preprocessor:
    def __init__(self, include_dirs):
        self.include_dirs = [Path(p) for p in include_dirs]
        self.macros = {}
        self.once = set()

    def find_include(self, name, current: Path | None):
        cands = []
        if current is not None:
            cands.append(current.parent / name)
        for d in self.include_dirs:
            cands.append(d / name)
        for c in cands:
            if c.is_file():
                return c
        return None

    def process_file(self, path: Path) -> str:
        text = path.read_text()
        return self.process(text, path)

    def process(self, text: str, current: Path | None) -> str:
        text = strip_comments(text)
        lines = text.splitlines()
        out = []
        # stack of (parent_active, this_active, seen_true)
        stack = []

        def active():
            return all(s[1] for s in stack)

        i = 0
        while i < len(lines):
            line = lines[i]
            while line.endswith("\\") and i + 1 < len(lines):
                line = line[:-1] + lines[i + 1]
                i += 1
            s = line.strip()
            if s.startswith("#"):
                body = s[1:].strip()
                parts = body.split(None, 1)
                cmd = parts[0] if parts else ""
                rest = parts[1].strip() if len(parts) > 1 else ""
                if cmd in ("ifdef", "ifndef", "if"):
                    parent = active()
                    cond = False
                    if cmd == "ifdef":
                        cond = rest.split()[0] in self.macros if rest else False
                    elif cmd == "ifndef":
                        cond = rest.split()[0] not in self.macros if rest else False
                    else:
                        cond = self.eval_if(rest)
                    stack.append([parent, parent and cond, cond])
                elif cmd == "elif":
                    if not stack:
                        raise CompileError("#elif without #if")
                    parent, _, seen = stack[-1]
                    cond = self.eval_if(rest)
                    stack[-1][1] = parent and (not seen) and cond
                    stack[-1][2] = seen or cond
                elif cmd == "else":
                    if not stack:
                        raise CompileError("#else without #if")
                    parent, _, seen = stack[-1]
                    stack[-1][1] = parent and (not seen)
                    stack[-1][2] = True
                elif cmd == "endif":
                    if not stack:
                        raise CompileError("#endif without #if")
                    stack.pop()
                elif not active():
                    pass
                elif cmd == "define":
                    m = re.match(r"([A-Za-z_]\w*)(\([^)]*\))?\s*(.*)$", rest)
                    if not m:
                        raise CompileError("bad #define")
                    name, args, repl = m.group(1), m.group(2), m.group(3)
                    if args is not None:
                        raise CompileError(f"function-like macro {name} is not supported")
                    self.macros[name] = repl.strip()
                elif cmd == "undef":
                    self.macros.pop(rest.split()[0], None)
                elif cmd == "include":
                    m = re.match(r'[<"]([^>"]+)[>"]', rest)
                    if not m:
                        raise CompileError("bad #include")
                    name = m.group(1)
                    if name in ("stdint.h", "stddef.h", "stdbool.h"):
                        out.append(STDINT)
                        if name == "stdbool.h":
                            out.append("typedef int bool;\n")
                            self.macros.setdefault("true", "1")
                            self.macros.setdefault("false", "0")
                    else:
                        found = self.find_include(name, current)
                        if found is None:
                            raise CompileError(f"include not found: {name}")
                        out.append(self.process_file(found))
                elif cmd in ("pragma", "error"):
                    if cmd == "error":
                        raise CompileError("#error " + rest)
                else:
                    raise CompileError(f"unsupported directive #{cmd}")
                out.append("\n")
            else:
                if active():
                    out.append(self.expand(line) + "\n")
                else:
                    out.append("\n")
            i += 1
        if stack:
            raise CompileError("unterminated #if")
        return "".join(out)

    def eval_if(self, expr: str) -> bool:
        expr = expr.strip()
        m = re.match(r"defined\s*\(?\s*([A-Za-z_]\w*)\s*\)?$", expr)
        if m:
            return m.group(1) in self.macros
        m = re.match(r"!\s*defined\s*\(?\s*([A-Za-z_]\w*)\s*\)?$", expr)
        if m:
            return m.group(1) not in self.macros
        expanded = self.expand(expr)
        expanded = expanded.replace("&&", " and ").replace("||", " or ")
        expanded = re.sub(r"!(?!=)", " not ", expanded)
        expanded = re.sub(r"\b([0-9]+)[uUlL]+\b", r"\1", expanded)
        if not re.fullmatch(r"[0-9a-fxA-FX\s\(\)\+\-\*\/\%\<\>\=\!\&\|\~notandor]*", expanded):
            # identifiers left become 0
            expanded = re.sub(r"\b[A-Za-z_]\w*\b", lambda mm: mm.group(0) if mm.group(0) in ("and", "or", "not") else "0", expanded)
        try:
            return bool(eval(expanded, {"__builtins__": {}}, {}))
        except Exception as e:
            raise CompileError(f"bad #if expression: {expr}") from e

    def expand(self, line: str) -> str:
        # expand macros outside strings
        for _ in range(16):
            changed = False
            out = []
            i = 0
            n = len(line)
            while i < n:
                c = line[i]
                if c == '"' or c == "'":
                    q = c
                    out.append(c)
                    i += 1
                    while i < n:
                        out.append(line[i])
                        if line[i] == "\\" and i + 1 < n:
                            out.append(line[i + 1])
                            i += 2
                            continue
                        if line[i] == q:
                            i += 1
                            break
                        i += 1
                    continue
                if c.isalpha() or c == "_":
                    j = i + 1
                    while j < n and (line[j].isalnum() or line[j] == "_"):
                        j += 1
                    word = line[i:j]
                    if word in self.macros:
                        out.append(self.macros[word])
                        changed = True
                    else:
                        out.append(word)
                    i = j
                    continue
                out.append(c)
                i += 1
            line = "".join(out)
            if not changed:
                break
        return line


# ---------------------------------------------------------------- lexer

KEYWORDS = {
    "void", "char", "short", "int", "long", "signed", "unsigned", "float", "double",
    "struct", "union", "enum", "typedef", "static", "extern", "const", "volatile",
    "if", "else", "while", "do", "for", "switch", "case", "default", "break",
    "continue", "return", "sizeof", "goto", "inline", "register", "auto",
}

TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
  | (?P<num>0[xX][0-9a-fA-F]+|\d+)(?P<suf>[uUlL]*)
  | (?P<id>[A-Za-z_]\w*)
  | (?P<str>"(?:\\.|[^"\\])*")
  | (?P<chr>'(?:\\.|[^'\\])*')
  | (?P<op><<=|>>=|\.\.\.|<<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|[{}()\[\];,.:?~!+\-*/%&|^<>=])
    """,
    re.VERBOSE,
)


class Tok:
    def __init__(self, kind, val, line):
        self.kind = kind
        self.val = val
        self.line = line

    def __repr__(self):
        return f"{self.kind}:{self.val}"


def unescape(s: str) -> bytes:
    out = bytearray()
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            n = s[i + 1]
            mapping = {"n": 10, "t": 9, "r": 13, "0": 0, "\\": 92, "'": 39, '"': 34, "a": 7, "b": 8, "f": 12, "v": 11}
            if n in mapping:
                out.append(mapping[n])
                i += 2
                continue
            if n == "x":
                j = i + 2
                while j < len(s) and s[j] in "0123456789abcdefABCDEF":
                    j += 1
                out.append(int(s[i + 2:j], 16) & 0xFF)
                i = j
                continue
            out.append(ord(n))
            i += 2
            continue
        out.extend(s[i].encode("utf-8"))
        i += 1
    return bytes(out)


def lex(src: str):
    toks = []
    i = 0
    line = 1
    n = len(src)
    while i < n:
        m = TOKEN_RE.match(src, i)
        if not m:
            raise CompileError(f"line {line}: unexpected character {src[i]!r}")
        i = m.end()
        if m.group("space"):
            line += m.group("space").count("\n")
            continue
        if m.group("num"):
            raw = m.group("num")
            val = int(raw, 16) if raw.lower().startswith("0x") else int(raw, 10)
            toks.append(Tok("num", val, line))
            continue
        if m.group("id"):
            w = m.group("id")
            toks.append(Tok("kw" if w in KEYWORDS else "id", w, line))
            continue
        if m.group("str"):
            toks.append(Tok("str", unescape(m.group("str")[1:-1]), line))
            continue
        if m.group("chr"):
            b = unescape(m.group("chr")[1:-1])
            toks.append(Tok("num", b[0] if b else 0, line))
            continue
        toks.append(Tok("op", m.group("op"), line))
    toks.append(Tok("eof", "", line))
    return toks


# ---------------------------------------------------------------- parser

class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0
        self.typedefs = set()
        self.structs = {}
        self.enums = {}

    def peek(self, k=0):
        return self.toks[self.i + k]

    def get(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def accept(self, val):
        t = self.peek()
        if t.val == val and t.kind in ("op", "kw", "id"):
            self.i += 1
            return True
        return False

    def expect(self, val):
        t = self.get()
        if t.val != val:
            raise CompileError(f"line {t.line}: expected {val!r}, got {t.val!r}")
        return t

    def is_type_start(self, t=None):
        t = t or self.peek()
        if t.kind == "kw" and t.val in (
            "void", "char", "short", "int", "long", "signed", "unsigned",
            "struct", "union", "enum", "typedef", "static", "extern", "const",
            "volatile", "inline", "register", "auto", "float", "double",
        ):
            return True
        if t.kind == "id" and t.val in self.typedefs:
            return True
        return False

    def parse_program(self):
        items = []
        while self.peek().kind != "eof":
            items.append(self.parse_external())
        return items

    def parse_external(self):
        specs = self.parse_specs()
        if self.accept(";"):
            return ("empty",)
        base, name, typ = self.parse_declarator(specs["type"])
        if specs["typedef"]:
            self.typedefs.add(name)
            while self.accept(","):
                _, name2, typ2 = self.parse_declarator(specs["type"])
                self.typedefs.add(name2)
            self.expect(";")
            return ("empty",)
        if self.peek().val == "(" and False:
            pass
        if self.peek().val == "{":
            if typ.kind != "func":
                raise CompileError(f"line {self.peek().line}: function body without function type")
            body = self.parse_compound()
            return ("func", name, typ, body)
        # prototypes and globals
        decls = [(name, typ, None)]
        if self.accept("="):
            decls[0] = (name, typ, self.parse_initializer())
        while self.accept(","):
            _, n2, t2 = self.parse_declarator(specs["type"])
            init = None
            if self.accept("="):
                init = self.parse_initializer()
            decls.append((n2, t2, init))
        self.expect(";")
        out = []
        for n, t, init in decls:
            if t.kind == "func":
                out.append(("proto", n, t))
            else:
                out.append(("global", n, t, init))
        return ("decls", out)

    def skip_attributes(self):
        while self.peek().kind == "id" and self.peek().val in ("__attribute__", "__attribute"):
            self.get()
            if self.accept("("):
                depth = 1
                while depth:
                    tok = self.get()
                    if tok.kind == "eof":
                        raise CompileError("unterminated __attribute__")
                    if tok.val == "(":
                        depth += 1
                    elif tok.val == ")":
                        depth -= 1

    def parse_specs(self):
        self.skip_attributes()
        typedef = False
        signed = None
        longs = 0
        shorts = 0
        base = None
        seen = False
        while True:
            t = self.peek()
            if t.kind == "kw" and t.val in ("static", "extern", "const", "volatile", "inline", "register", "auto"):
                self.get()
                continue
            if t.kind == "kw" and t.val == "typedef":
                typedef = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "signed":
                signed = True
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "unsigned":
                signed = False
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "long":
                longs += 1
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "short":
                shorts += 1
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "int":
                base = "int"
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "char":
                base = "char"
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val == "void":
                base = "void"
                seen = True
                self.get()
                continue
            if t.kind == "kw" and t.val in ("float", "double"):
                raise CompileError(f"line {t.line}: floating point is not supported yet")
            if t.kind == "kw" and t.val in ("struct", "union"):
                base = self.parse_struct()
                seen = True
                continue
            if t.kind == "kw" and t.val == "enum":
                base = self.parse_enum()
                seen = True
                continue
            if t.kind == "id" and t.val in self.typedefs and not seen:
                base = self.typedefs_types[t.val] if hasattr(self, "typedefs_types") else None
                # handled below
                break
            break
        if isinstance(base, Type):
            typ = base
        elif t.kind == "id" and t.val in self.typedefs and not seen:
            self.get()
            typ = self.typedef_map[t.val]
        else:
            if base is None:
                base = "int"
            if base == "void":
                typ = VOID
            elif base == "char":
                typ = UCHAR if signed is False else CHAR
            elif shorts:
                typ = USHORT if signed is False else SHORT
            else:
                typ = UINT if signed is False else INT
        # record typedef later by caller; store typedef flag
        return {"type": typ, "typedef": typedef}

    def parse_struct(self):
        kw = self.get().val
        self.skip_attributes()
        if kw == "union":
            raise CompileError(f"line {self.peek().line}: union is not supported")
        name = None
        if self.peek().kind == "id":
            name = self.get().val
        if self.accept("{"):
            fields = []
            while not self.accept("}"):
                specs = self.parse_specs()
                while True:
                    _, fname, ftyp = self.parse_declarator(specs["type"])
                    fields.append([fname, ftyp, 0])
                    if self.accept(","):
                        continue
                    break
                self.expect(";")
            st = Type("struct", 0, name=name or "", fields=fields)
            self.layout_struct(st)
            if name:
                self.structs[name] = st
            return st
        if name is None:
            raise CompileError("anonymous struct without body")
        if name not in self.structs:
            st = Type("struct", 0, name=name, fields=[])
            self.structs[name] = st
        return self.structs[name]

    def layout_struct(self, st):
        off = 0
        maxa = 1
        for f in st.fields:
            t = f[1]
            al = self.align_of(t)
            maxa = max(maxa, al)
            if off % al:
                off += al - (off % al)
            f[2] = off
            off += self.sizeof(t)
        if maxa > 1 and off % maxa:
            off += maxa - (off % maxa)
        st.size = off

    def align_of(self, t):
        if t.kind == "array":
            return self.align_of(t.base)
        if t.kind == "struct":
            a = 1
            for f in t.fields:
                a = max(a, self.align_of(f[1]))
            return a
        if t.kind == "int":
            return t.size
        return 4 if t.kind != "void" else 1

    def sizeof(self, t):
        if t.kind == "array":
            if t.length is None:
                raise CompileError("sizeof incomplete array")
            return self.sizeof(t.base) * t.length
        if t.kind == "struct":
            return t.size
        if t.kind == "void":
            return 1
        return t.size

    def parse_enum(self):
        if self.peek().kind == "id":
            self.get()
        if self.accept("{"):
            val = 0
            while not self.accept("}"):
                name = self.get().val
                if self.accept("="):
                    val = self.parse_const_expr()
                self.enums[name] = val
                val += 1
                if self.accept(","):
                    continue
                self.expect("}")
                break
        return INT

    def parse_const_expr(self):
        # small constant expression: number or enum or unary minus
        sign = 1
        if self.accept("-"):
            sign = -1
        t = self.get()
        if t.kind == "num":
            return sign * t.val
        if t.kind == "id" and t.val in self.enums:
            return sign * self.enums[t.val]
        raise CompileError(f"line {t.line}: expected constant")

    def parse_declarator(self, base):
        ptrs = 0
        while self.accept("*"):
            ptrs += 1
            while self.peek().kind == "kw" and self.peek().val in ("const", "volatile"):
                self.get()
        name = None
        fptr = False
        if self.peek().kind == "id":
            name = self.get().val
        elif self.peek().val == "(" and self.peek(1).val == "*":
            self.get()
            self.expect("*")
            if self.peek().kind != "id":
                raise CompileError(f"line {self.peek().line}: expected function pointer name")
            name = self.get().val
            self.expect(")")
            fptr = True
        elif self.peek().val == "(":
            raise CompileError(f"line {self.peek().line}: nested declarator is not supported")
        typ = base
        for _ in range(ptrs):
            typ = ptr_to(typ)
        # arrays and function
        if self.peek().val == "(":
            self.get()
            params = []
            if not (self.peek().val == "void" and self.peek(1).val == ")"):
                if self.peek().val != ")":
                    while True:
                        specs = self.parse_specs()
                        pname = None
                        if self.peek().val not in (")", ","):
                            _, pname, ptyp = self.parse_declarator(specs["type"])
                        else:
                            ptyp = specs["type"]
                        if ptyp.kind == "array":
                            ptyp = ptyp.decay()
                        params.append((pname, ptyp))
                        if self.accept(","):
                            if self.accept("..."):
                                raise CompileError("varargs not supported")
                            continue
                        break
            else:
                self.get()
            self.expect(")")
            typ = Type("func", 4, ret=typ, params=params)
            if fptr:
                typ = ptr_to(typ)
        while self.peek().val == "[":
            self.get()
            length = None
            if self.peek().val != "]":
                length = self.parse_array_len()
            self.expect("]")
            typ = Type("array", 0, base=typ, length=length)
            typ.size = self.sizeof(typ) if length is not None else 0
        return base, name, typ

    def parse_array_len(self):
        # constant integer, maybe enum
        return self.parse_const_expr()

    def parse_initializer(self):
        if self.accept("{"):
            items = []
            while not self.accept("}"):
                items.append(self.parse_initializer())
                if self.accept(","):
                    continue
                self.expect("}")
                break
            return ("list", items)
        return ("expr", self.parse_assign())

    def parse_compound(self):
        self.expect("{")
        items = []
        while not self.accept("}"):
            if self.is_type_start():
                items.append(self.parse_local_decl())
            else:
                items.append(self.parse_stmt())
        return ("block", items)

    def parse_local_decl(self):
        specs = self.parse_specs()
        if specs["typedef"]:
            _, name, typ = self.parse_declarator(specs["type"])
            self.typedefs.add(name)
            self.typedef_map[name] = typ
            self.expect(";")
            return ("empty",)
        decls = []
        while True:
            _, name, typ = self.parse_declarator(specs["type"])
            init = None
            if self.accept("="):
                init = self.parse_initializer()
            decls.append((name, typ, init))
            if self.accept(","):
                continue
            break
        self.expect(";")
        return ("decl", decls)

    def parse_stmt(self):
        t = self.peek()
        if t.val == "{":
            return self.parse_compound()
        if t.val == ";":
            self.get()
            return ("empty",)
        if t.val == "if":
            self.get()
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            then = self.parse_stmt()
            els = None
            if self.accept("else"):
                els = self.parse_stmt()
            return ("if", cond, then, els)
        if t.val == "while":
            self.get()
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            return ("while", cond, self.parse_stmt())
        if t.val == "do":
            self.get()
            body = self.parse_stmt()
            self.expect("while")
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            self.expect(";")
            return ("do", body, cond)
        if t.val == "for":
            self.get()
            self.expect("(")
            init = None
            if self.is_type_start():
                init = self.parse_local_decl()
            elif not self.accept(";"):
                init = ("exprstmt", self.parse_expr())
                self.expect(";")
            cond = None
            if self.peek().val != ";":
                cond = self.parse_expr()
            self.expect(";")
            step = None
            if self.peek().val != ")":
                step = self.parse_expr()
            self.expect(")")
            return ("for", init, cond, step, self.parse_stmt())
        if t.val == "switch":
            self.get()
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            body = self.parse_stmt()
            return ("switch", cond, body)
        if t.val == "case":
            self.get()
            val = self.parse_const_expr()
            self.expect(":")
            return ("case", val, self.parse_stmt())
        if t.val == "default":
            self.get()
            self.expect(":")
            return ("default", self.parse_stmt())
        if t.val == "break":
            self.get()
            self.expect(";")
            return ("break",)
        if t.val == "continue":
            self.get()
            self.expect(";")
            return ("continue",)
        if t.val == "return":
            self.get()
            expr = None
            if self.peek().val != ";":
                expr = self.parse_expr()
            self.expect(";")
            return ("return", expr)
        if t.val == "goto":
            raise CompileError(f"line {t.line}: goto is not supported")
        expr = self.parse_expr()
        self.expect(";")
        return ("exprstmt", expr)

    def parse_expr(self):
        node = self.parse_assign()
        while self.accept(","):
            node = ("comma", node, self.parse_assign())
        return node

    def parse_assign(self):
        node = self.parse_cond()
        t = self.peek()
        if t.val in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
            op = self.get().val
            rhs = self.parse_assign()
            return ("assign", op, node, rhs)
        return node

    def parse_cond(self):
        node = self.parse_lor()
        if self.accept("?"):
            a = self.parse_expr()
            self.expect(":")
            b = self.parse_cond()
            return ("cond", node, a, b)
        return node

    def parse_lor(self):
        node = self.parse_land()
        while self.accept("||"):
            node = ("lor", node, self.parse_land())
        return node

    def parse_land(self):
        node = self.parse_bor()
        while self.accept("&&"):
            node = ("land", node, self.parse_bor())
        return node

    def parse_bor(self):
        node = self.parse_bxor()
        while self.accept("|"):
            node = ("bin", "|", node, self.parse_bxor())
        return node

    def parse_bxor(self):
        node = self.parse_band()
        while self.accept("^"):
            node = ("bin", "^", node, self.parse_band())
        return node

    def parse_band(self):
        node = self.parse_eq()
        while self.accept("&"):
            node = ("bin", "&", node, self.parse_eq())
        return node

    def parse_eq(self):
        node = self.parse_rel()
        while self.peek().val in ("==", "!="):
            op = self.get().val
            node = ("bin", op, node, self.parse_rel())
        return node

    def parse_rel(self):
        node = self.parse_shift()
        while self.peek().val in ("<", ">", "<=", ">="):
            op = self.get().val
            node = ("bin", op, node, self.parse_shift())
        return node

    def parse_shift(self):
        node = self.parse_add()
        while self.peek().val in ("<<", ">>"):
            op = self.get().val
            node = ("bin", op, node, self.parse_add())
        return node

    def parse_add(self):
        node = self.parse_mul()
        while self.peek().val in ("+", "-"):
            op = self.get().val
            node = ("bin", op, node, self.parse_mul())
        return node

    def parse_mul(self):
        node = self.parse_unary()
        while self.peek().val in ("*", "/", "%"):
            op = self.get().val
            node = ("bin", op, node, self.parse_unary())
        return node

    def parse_unary(self):
        t = self.peek()
        if t.val in ("+", "-", "!", "~", "*", "&", "++", "--"):
            op = self.get().val
            return ("unary", op, self.parse_unary())
        if t.val == "sizeof":
            self.get()
            if self.peek().val == "(" and self.is_type_start(self.peek(1)):
                self.get()
                specs = self.parse_specs()
                typ = specs["type"]
                if self.peek().val != ")":
                    _, _, typ = self.parse_declarator(typ)
                self.expect(")")
                return ("sizeof_type", typ)
            return ("sizeof_expr", self.parse_unary())
        if t.val == "(" and self.is_type_start(self.peek(1)):
            self.get()
            specs = self.parse_specs()
            typ = specs["type"]
            while self.peek().val == "*":
                self.get()
                typ = ptr_to(typ)
            self.expect(")")
            return ("cast", typ, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        node = self.parse_primary()
        while True:
            if self.accept("["):
                idx = self.parse_expr()
                self.expect("]")
                node = ("index", node, idx)
                continue
            if self.accept("("):
                args = []
                if self.peek().val != ")":
                    while True:
                        args.append(self.parse_assign())
                        if self.accept(","):
                            continue
                        break
                self.expect(")")
                node = ("call", node, args)
                continue
            if self.accept("."):
                node = ("member", node, self.get().val, False)
                continue
            if self.accept("->"):
                node = ("member", node, self.get().val, True)
                continue
            if self.accept("++"):
                node = ("post", "++", node)
                continue
            if self.accept("--"):
                node = ("post", "--", node)
                continue
            break
        return node

    def parse_primary(self):
        t = self.get()
        if t.kind == "num":
            return ("num", t.val)
        if t.kind == "str":
            parts = [t.val]
            while self.peek().kind == "str":
                parts.append(self.get().val)
            return ("str", b"".join(parts))
        if t.kind == "id":
            if t.val in self.enums:
                return ("num", self.enums[t.val])
            return ("var", t.val)
        if t.val == "(":
            node = self.parse_expr()
            self.expect(")")
            return node
        raise CompileError(f"line {t.line}: unexpected {t.val!r}")


# ---------------------------------------------------------------- codegen

class Symbol:
    def __init__(self, name, typ, kind, offset=0, seg=None):
        self.name = name
        self.typ = typ
        self.kind = kind  # local, global, func
        self.offset = offset
        self.seg = seg
        self.label = None


class Codegen:
    def __init__(self, parser: Parser):
        self.p = parser
        self.asm = XtensaAssembler()
        self.globals = {}
        self.functions = {}
        self.strings = {}
        self.scopes = []
        self.func = None
        self.local_size = 0
        self.eval_depth = 0
        self.max_eval = 0
        self.breaks = []
        self.continues = []
        self.frame_patches = []
        self.global_inits = []

    def lookup(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        if name in self.globals:
            return self.globals[name]
        if name in self.functions:
            return self.functions[name]
        raise CompileError(f"unknown identifier {name}")

    def align_local(self, size, align):
        if align > 1 and self.local_size % align:
            self.local_size += align - (self.local_size % align)
        off = self.local_size
        self.local_size += size
        return off

    def push(self):
        off = self.eval_base_placeholder()
        self.asm.store_sp_word(2, off)
        self.eval_depth += 1
        self.max_eval = max(self.max_eval, self.eval_depth)

    def eval_base_placeholder(self):
        # eval slots are placed after locals; patched later by using negative marker?
        # We record patch positions by emitting a placeholder store that we cannot patch easily.
        # Instead reserve a fixed eval area known after function is generated? 
        # Use a large fixed base computed later is impossible after emit.
        # So store using a relocation list of emitted instructions is hard.
        # Simpler approach: reserve EVAL_SLOTS * 4 at the start, locals after that.
        return self.eval_slot_off(self.eval_depth)

    def eval_slot_off(self, depth):
        return 16 + depth * 4  # leave 16 bytes? window save is not in positive area. start at 0 is ok.
        # overwritten below

    def pop_into(self, reg):
        self.eval_depth -= 1
        off = 0 + self.eval_depth * 4
        self.asm.load_sp_word(reg, off)

    def compile(self, items, name):
        # collect globals and functions
        for it in items:
            if it[0] == "decls":
                for d in it[1]:
                    if d[0] == "global":
                        self.declare_global(d[1], d[2], d[3])
                    elif d[0] == "proto":
                        self.functions.setdefault(d[1], Symbol(d[1], d[2], "func"))
            elif it[0] == "func":
                sym = self.functions.get(it[1]) or Symbol(it[1], it[2], "func")
                sym.typ = it[2]
                sym.label = it[1]
                self.functions[it[1]] = sym
        if "entry" not in self.functions:
            raise CompileError("program has no entry function")

        for it in items:
            if it[0] == "func":
                self.gen_function(it[1], it[2], it[3])
        return self.asm.assemble_hosx(name, "entry")

    def declare_global(self, name, typ, init):
        size = self.p.sizeof(typ)
        al = self.p.align_of(typ)
        sym = Symbol(name, typ, "global")
        if init is None:
            sym.seg = SEG_BSS
            sym.offset = self.asm.alloc_bss(size, al)
        else:
            blob = self.eval_init(typ, init)
            sym.seg = SEG_DATA
            sym.offset = self.asm.alloc_data(blob, al)
        self.globals[name] = sym

    def eval_init(self, typ, init):
        size = self.p.sizeof(typ)
        buf = bytearray(size)
        self.fill_init(typ, init, buf, 0)
        return bytes(buf)

    def fill_init(self, typ, init, buf, off):
        if init[0] == "list":
            items = init[1]
            if typ.kind == "array":
                es = self.p.sizeof(typ.base)
                for i, item in enumerate(items):
                    self.fill_init(typ.base, item, buf, off + i * es)
                return
            if typ.kind == "struct":
                for i, item in enumerate(items):
                    f = typ.fields[i]
                    self.fill_init(f[1], item, buf, off + f[2])
                return
            if len(items) == 1:
                self.fill_init(typ, items[0], buf, off)
                return
            raise CompileError("bad initializer list")
        expr = init[1]
        if typ.kind == "array" and typ.base.kind == "int" and typ.base.size == 1 and expr[0] == "str":
            raw = expr[1] + b"\0"
            buf[off:off + min(len(raw), typ.length or len(raw))] = raw[: typ.length or len(raw)]
            return
        if typ.kind == "ptr" and expr[0] == "str":
            raise CompileError("string initializer for pointer global is not supported; assign at runtime")
        val = self.const_value(expr)
        size = self.p.sizeof(typ)
        if size == 1:
            buf[off] = val & 0xFF
        elif size == 2:
            buf[off:off + 2] = int(val & 0xFFFF).to_bytes(2, "little")
        else:
            buf[off:off + 4] = int(val & 0xFFFFFFFF).to_bytes(4, "little")

    def const_value(self, expr):
        if expr[0] == "num":
            return expr[1]
        if expr[0] == "unary" and expr[1] == "-":
            return -self.const_value(expr[2])
        if expr[0] == "unary" and expr[1] == "+":
            return self.const_value(expr[2])
        if expr[0] == "cast":
            return self.const_value(expr[2])
        if expr[0] == "bin":
            a = self.const_value(expr[2])
            b = self.const_value(expr[3])
            op = expr[1]
            return {
                "+": a + b, "-": a - b, "*": a * b,
                "/": int(a / b) if b else 0, "%": a % b if b else 0,
                "&": a & b, "|": a | b, "^": a ^ b,
                "<<": a << b, ">>": a >> b,
            }[op]
        raise CompileError("initializer is not a constant")

    def gen_function(self, name, typ, body):
        self.func = typ
        self.scopes = [{}]
        self.local_size = 0
        self.eval_depth = 0
        self.max_eval = 0
        self.breaks = []
        self.continues = []
        # reserve eval stack first: 64 slots
        self.eval_reserved = 64
        self.local_size = self.eval_reserved * 4
        self.asm.align4()
        self.asm.label(name)
        # entry frame patched after we know size
        patch_index = len(self.asm.items)
        self.asm.emit(enc_entry(1, 32))
        params = typ.params
        for i, (pname, ptyp) in enumerate(params):
            if i >= 6:
                raise CompileError("more than 6 parameters")
            if pname is None:
                continue
            size = self.p.sizeof(ptyp)
            off = self.align_local(max(size, 4), 4)
            sym = Symbol(pname, ptyp, "local", off)
            self.scopes[-1][pname] = sym
            self.store_local(2 + i, sym)
        self.gen_stmt(body)
        self.asm.emit(enc_retw_n())
        frame = self.local_size
        frame = (frame + 31) & ~31
        if frame < 32:
            frame = 32
        if frame > 32760:
            raise CompileError("stack frame too large")
        self.asm.items[patch_index].data = enc_entry(1, frame)
        if self.max_eval > self.eval_reserved:
            raise CompileError("expression too deep")
        self.scopes = []

    def store_local(self, reg, sym):
        self.store_mem(reg, sym.offset, sym.typ, base_sp=True)

    def load_local(self, reg, sym):
        self.load_mem(reg, sym.offset, sym.typ, base_sp=True)

    def store_mem(self, reg, off, typ, base_sp=False, base_reg=1):
        size = 4 if typ.kind != "int" else typ.size
        if typ.kind in ("ptr", "array", "func"):
            size = 4
        if base_sp:
            if size == 4:
                self.asm.store_sp_word(reg, off)
                return
            self.asm.add_imm(11, 1, off)
            base_reg = 11
            if size == 1:
                self.asm.emit(enc_s8i(reg, base_reg, 0))
            elif size == 2:
                self.asm.emit(enc_s16i(reg, base_reg, 0))
            return
        if size == 4 and off <= 1020 and off % 4 == 0:
            self.asm.emit(enc_s32i(reg, base_reg, off))
        elif size == 1 and off <= 255:
            self.asm.emit(enc_s8i(reg, base_reg, off))
        elif size == 2 and off <= 510 and off % 2 == 0:
            self.asm.emit(enc_s16i(reg, base_reg, off))
        else:
            self.asm.add_imm(11, base_reg, off)
            if size == 1:
                self.asm.emit(enc_s8i(reg, 11, 0))
            elif size == 2:
                self.asm.emit(enc_s16i(reg, 11, 0))
            else:
                self.asm.emit(enc_s32i(reg, 11, 0))

    def load_mem(self, reg, off, typ, base_sp=False, base_reg=1):
        size = typ.size if typ.kind == "int" else 4
        signed = typ.signed if typ.kind == "int" else False
        if base_sp:
            if size == 4:
                self.asm.load_sp_word(reg, off)
                return
            self.asm.add_imm(11, 1, off)
            base_reg = 11
            off = 0
        if size == 4 and 0 <= off <= 1020 and off % 4 == 0:
            self.asm.emit(enc_l32i(reg, base_reg, off))
        elif size == 1 and 0 <= off <= 255:
            self.asm.emit(enc_l8ui(reg, base_reg, off))
            if signed:
                self.asm.emit(enc_sext(reg, reg, 7))
        elif size == 2 and 0 <= off <= 510 and off % 2 == 0:
            self.asm.emit(enc_l16si(reg, base_reg, off))
            if not signed:
                self.asm.load_imm(11, 0xFFFF)
                self.asm.emit(enc_and(reg, reg, 11))
        else:
            self.asm.add_imm(11, base_reg, off)
            if size == 1:
                self.asm.emit(enc_l8ui(reg, 11, 0))
                if signed:
                    self.asm.emit(enc_sext(reg, reg, 7))
            elif size == 2:
                self.asm.emit(enc_l16si(reg, 11, 0))
            else:
                self.asm.emit(enc_l32i(reg, 11, 0))

    def gen_stmt(self, st):
        k = st[0]
        if k == "empty":
            return
        if k == "block":
            self.scopes.append({})
            for it in st[1]:
                if it[0] == "decl":
                    self.gen_local_decl(it[1])
                else:
                    self.gen_stmt(it)
            self.scopes.pop()
            return
        if k == "decl":
            self.gen_local_decl(st[1])
            return
        if k == "exprstmt":
            self.gen_expr(st[1])
            return
        if k == "return":
            if st[1] is not None:
                self.gen_expr(st[1])
            self.asm.emit(enc_retw_n())
            return
        if k == "if":
            lelse = self.asm.new_label("else")
            lend = self.asm.new_label("endif")
            self.gen_expr(st[1])
            self.asm.bz("beqz", 2, lelse if st[3] is not None else lend)
            self.gen_stmt(st[2])
            if st[3] is not None:
                self.asm.j(lend)
                self.asm.label(lelse)
                self.gen_stmt(st[3])
            self.asm.label(lend)
            return
        if k == "while":
            ltop = self.asm.new_label("while")
            lend = self.asm.new_label("endwhile")
            self.asm.label(ltop)
            self.gen_expr(st[1])
            self.asm.bz("beqz", 2, lend)
            self.breaks.append(lend)
            self.continues.append(ltop)
            self.gen_stmt(st[2])
            self.breaks.pop()
            self.continues.pop()
            self.asm.j(ltop)
            self.asm.label(lend)
            return
        if k == "do":
            ltop = self.asm.new_label("do")
            lcond = self.asm.new_label("docond")
            lend = self.asm.new_label("enddo")
            self.asm.label(ltop)
            self.breaks.append(lend)
            self.continues.append(lcond)
            self.gen_stmt(st[1])
            self.breaks.pop()
            self.continues.pop()
            self.asm.label(lcond)
            self.gen_expr(st[2])
            self.asm.bz("bnez", 2, ltop)
            self.asm.label(lend)
            return
        if k == "for":
            self.scopes.append({})
            if st[1] is not None:
                if st[1][0] == "decl":
                    self.gen_local_decl(st[1][1])
                else:
                    self.gen_stmt(st[1])
            ltop = self.asm.new_label("for")
            lstep = self.asm.new_label("forstep")
            lend = self.asm.new_label("endfor")
            self.asm.label(ltop)
            if st[2] is not None:
                self.gen_expr(st[2])
                self.asm.bz("beqz", 2, lend)
            self.breaks.append(lend)
            self.continues.append(lstep)
            self.gen_stmt(st[4])
            self.breaks.pop()
            self.continues.pop()
            self.asm.label(lstep)
            if st[3] is not None:
                self.gen_expr(st[3])
            self.asm.j(ltop)
            self.asm.label(lend)
            self.scopes.pop()
            return
        if k == "break":
            if not self.breaks:
                raise CompileError("break outside loop")
            self.asm.j(self.breaks[-1])
            return
        if k == "continue":
            if not self.continues:
                raise CompileError("continue outside loop")
            self.asm.j(self.continues[-1])
            return
        if k == "switch":
            self.gen_switch(st)
            return
        if k in ("case", "default"):
            raise CompileError("case outside switch")
        raise CompileError(f"unsupported statement {k}")

    def gen_local_decl(self, decls):
        for name, typ, init in decls:
            size = self.p.sizeof(typ)
            off = self.align_local(size if size else 4, self.p.align_of(typ))
            sym = Symbol(name, typ, "local", off)
            self.scopes[-1][name] = sym
            if init is None:
                continue
            if init[0] == "list" or (typ.kind == "array"):
                blob_items = init
                self.init_local_aggregate(sym, typ, init)
            else:
                self.gen_expr(init[1])
                self.store_local_sym(sym)

    def store_local_sym(self, sym):
        self.store_mem(2, sym.offset, sym.typ, base_sp=True)

    def init_local_aggregate(self, sym, typ, init):
        # zero then assign elements
        # simple: if string
        if init[0] == "expr" and init[1][0] == "str" and typ.kind == "array":
            raw = init[1][1] + b"\0"
            for i, b in enumerate(raw):
                if typ.length is not None and i >= typ.length:
                    break
                self.asm.load_imm(2, b)
                self.asm.add_imm(3, 1, sym.offset + i)
                self.asm.emit(enc_s8i(2, 3, 0))
            return
        if init[0] != "list":
            raise CompileError("bad local initializer")
        items = init[1]
        if typ.kind == "array":
            es = self.p.sizeof(typ.base)
            for i, item in enumerate(items):
                if item[0] == "list":
                    sub = Symbol(sym.name, typ.base, "local", sym.offset + i * es)
                    self.init_local_aggregate(sub, typ.base, item)
                else:
                    self.gen_expr(item[1])
                    self.store_mem(2, sym.offset + i * es, typ.base, base_sp=True)
            return
        raise CompileError("unsupported local aggregate initializer")

    def collect_cases(self, st, cases, default):
        k = st[0]
        if k == "case":
            cases.append((st[1], st))
            self.collect_cases(st[2], cases, default)
        elif k == "default":
            default.append(st)
            self.collect_cases(st[1], cases, default)
        elif k == "block":
            for it in st[1]:
                self.collect_cases(it, cases, default)
        elif k == "if":
            self.collect_cases(st[2], cases, default)
            if st[3] is not None:
                self.collect_cases(st[3], cases, default)
        elif k in ("while",):
            self.collect_cases(st[2], cases, default)
        elif k == "do":
            self.collect_cases(st[1], cases, default)
        elif k == "for":
            self.collect_cases(st[4], cases, default)

    def gen_switch(self, st):
        cases = []
        default = []
        self.collect_cases(st[2], cases, default)
        labels = {}
        for val, node in cases:
            labels[id(node)] = self.asm.new_label("case")
        dlabel = self.asm.new_label("default") if default else None
        if default:
            labels[id(default[0])] = dlabel
        lend = self.asm.new_label("endswitch")
        self.gen_expr(st[1])
        for val, node in cases:
            self.asm.load_imm(3, val)
            skip = self.asm.new_label("cskip")
            self.asm.bcc("bne", 2, 3, skip)
            self.asm.j(labels[id(node)])
            self.asm.label(skip)
        if dlabel:
            self.asm.j(dlabel)
        else:
            self.asm.j(lend)
        self.case_labels = labels
        self.breaks.append(lend)
        self.gen_switch_body(st[2])
        self.breaks.pop()
        self.asm.label(lend)

    def gen_switch_body(self, st):
        k = st[0]
        if k == "case":
            self.asm.label(self.case_labels[id(st)])
            self.gen_switch_body(st[2])
            return
        if k == "default":
            self.asm.label(self.case_labels[id(st)])
            self.gen_switch_body(st[1])
            return
        if k == "block":
            self.scopes.append({})
            for it in st[1]:
                if it[0] == "decl":
                    self.gen_local_decl(it[1])
                else:
                    self.gen_switch_body(it)
            self.scopes.pop()
            return
        self.gen_stmt(st)

    # expressions
    def gen_expr(self, e):
        k = e[0]
        if k == "num":
            self.asm.load_imm(2, e[1])
            return INT
        if k == "str":
            off = self.asm.add_rodata_string(e[1])
            self.asm.load_addr(2, SEG_RODATA, off)
            return ptr_to(CHAR)
        if k == "var":
            sym = self.lookup(e[1])
            if sym.kind == "func":
                raise CompileError(f"function {e[1]} used without call or address")
            self.gen_addr_of_sym(sym)
            if sym.typ.kind == "array":
                return sym.typ.decay()
            self.load_from_addr(sym.typ)
            return sym.typ
        if k == "unary":
            return self.gen_unary(e)
        if k == "bin":
            return self.gen_bin(e)
        if k == "assign":
            return self.gen_assign(e)
        if k == "call":
            return self.gen_call(e)
        if k == "index":
            self.gen_addr(e)
            typ = self.addr_type(e)
            self.load_from_addr(typ)
            return typ
        if k == "member":
            self.gen_addr(e)
            typ = self.addr_type(e)
            self.load_from_addr(typ)
            return typ
        if k == "land" or k == "lor":
            return self.gen_logic(e)
        if k == "cond":
            lelse = self.asm.new_label("condelse")
            lend = self.asm.new_label("condend")
            self.gen_expr(e[1])
            self.asm.bz("beqz", 2, lelse)
            t = self.gen_expr(e[2])
            self.asm.j(lend)
            self.asm.label(lelse)
            self.gen_expr(e[3])
            self.asm.label(lend)
            return t
        if k == "comma":
            self.gen_expr(e[1])
            return self.gen_expr(e[2])
        if k == "cast":
            self.gen_expr(e[2])
            return e[1]
        if k == "sizeof_type":
            self.asm.load_imm(2, self.p.sizeof(e[1]))
            return UINT
        if k == "sizeof_expr":
            self.asm.load_imm(2, self.p.sizeof(self.type_of(e[1])))
            return UINT
        if k == "post":
            return self.gen_post(e)
        raise CompileError(f"unsupported expression {k}")

    def gen_addr_of_sym(self, sym):
        if sym.kind == "local":
            self.asm.add_imm(2, 1, sym.offset)
            return
        if sym.kind == "global":
            self.asm.load_addr(2, sym.seg, sym.offset)
            return
        raise CompileError("cannot take address")

    def load_from_addr(self, typ):
        if typ.kind == "struct":
            return
        size = typ.size if typ.kind == "int" else 4
        signed = typ.signed if typ.kind == "int" else False
        if size == 1:
            self.asm.emit(enc_l8ui(2, 2, 0))
            if signed:
                self.asm.emit(enc_sext(2, 2, 7))
        elif size == 2:
            self.asm.emit(enc_l16si(2, 2, 0))
            if not signed:
                self.asm.load_imm(3, 0xFFFF)
                self.asm.emit(enc_and(2, 2, 3))
        else:
            self.asm.emit(enc_l32i(2, 2, 0))

    def store_to_addr(self, addr_reg, val_reg, typ):
        size = typ.size if typ.kind == "int" else 4
        if size == 1:
            self.asm.emit(enc_s8i(val_reg, addr_reg, 0))
        elif size == 2:
            self.asm.emit(enc_s16i(val_reg, addr_reg, 0))
        else:
            self.asm.emit(enc_s32i(val_reg, addr_reg, 0))

    def gen_addr(self, e):
        k = e[0]
        if k == "var":
            sym = self.lookup(e[1])
            if sym.typ.kind == "func" or sym.kind == "func":
                raise CompileError("address of function is not supported")
            self.gen_addr_of_sym(sym)
            return sym.typ
        if k == "unary" and e[1] == "*":
            return self.gen_expr(e[2])
        if k == "index":
            bt = self.gen_expr(e[1])
            bt = bt.decay()
            self.push_a2()
            self.gen_expr(e[2])
            elem = bt.base
            es = self.p.sizeof(elem)
            self.scale(2, es)
            self.pop_into_reg(3)
            self.asm.emit(enc_add_n(2, 2, 3))
            return elem
        if k == "member":
            if e[3]:
                bt = self.gen_expr(e[1]).decay()
                st = bt.base
            else:
                self.gen_addr(e[1])
                st = self.addr_type(e[1])
            if st.kind != "struct":
                raise CompileError("member of non-struct")
            for f in st.fields:
                if f[0] == e[2]:
                    if f[2]:
                        self.asm.add_imm(2, 2, f[2])
                    return f[1]
            raise CompileError(f"no member {e[2]}")
        raise CompileError("expression is not assignable")

    def addr_type(self, e):
        k = e[0]
        if k == "var":
            return self.lookup(e[1]).typ
        if k == "unary" and e[1] == "*":
            t = self.type_of(e[2]).decay()
            return t.base
        if k == "index":
            t = self.type_of(e[1]).decay()
            return t.base
        if k == "member":
            if e[3]:
                st = self.type_of(e[1]).decay().base
            else:
                st = self.addr_type(e[1])
            for f in st.fields:
                if f[0] == e[2]:
                    return f[1]
            raise CompileError(f"no member {e[2]}")
        raise CompileError("no address type")

    def type_of(self, e):
        k = e[0]
        if k == "num":
            return INT
        if k == "str":
            return ptr_to(CHAR)
        if k == "var":
            sym = self.lookup(e[1])
            return sym.typ.decay() if sym.typ.kind == "array" else sym.typ
        if k == "cast":
            return e[1]
        if k == "sizeof_type" or k == "sizeof_expr":
            return UINT
        if k == "unary":
            if e[1] == "*":
                return self.type_of(e[2]).decay().base
            if e[1] == "&":
                return ptr_to(self.addr_type(e[2]) if e[2][0] != "var" else self.lookup(e[2][1]).typ)
            return self.type_of(e[2])
        if k == "index":
            return self.type_of(e[1]).decay().base
        if k == "member":
            return self.addr_type(e)
        if k == "call":
            ft = self.callee_type(e[1])
            return ft.ret
        if k == "assign":
            return self.addr_type(e[2])
        if k == "bin":
            lt = self.type_of(e[2])
            rt = self.type_of(e[3])
            if e[1] in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"):
                return INT
            if e[1] in ("+", "-") and lt.is_ptr():
                return lt.decay()
            if e[1] == "+" and rt.is_ptr():
                return rt.decay()
            return lt
        if k in ("land", "lor"):
            return INT
        if k == "cond":
            return self.type_of(e[2])
        if k == "comma":
            return self.type_of(e[2])
        if k == "post":
            return self.addr_type(e[2])
        return INT

    def callee_type(self, e):
        if e[0] == "var":
            sym = self.lookup(e[1])
            t = sym.typ
            if t.kind == "func":
                return t
            if t.kind == "ptr" and t.base and t.base.kind == "func":
                return t.base
        t = self.type_of(e).decay()
        if t.kind == "func":
            return t
        if t.kind == "ptr" and t.base and t.base.kind == "func":
            return t.base
        raise CompileError("called object is not a function")

    def push_a2(self):
        off = self.eval_depth * 4
        self.asm.store_sp_word(2, off)
        self.eval_depth += 1
        self.max_eval = max(self.max_eval, self.eval_depth)
        if self.eval_depth > 64:
            raise CompileError("expression stack overflow")

    def pop_into_reg(self, reg):
        self.eval_depth -= 1
        off = self.eval_depth * 4
        self.asm.load_sp_word(reg, off)

    def scale(self, reg, es):
        if es == 1:
            return
        if es == 2:
            self.asm.emit(enc_add_n(reg, reg, reg))
            return
        if es == 4:
            self.asm.load_imm(4, 4)
            self.asm.emit(enc_mull(reg, reg, 4))
            return
        self.asm.load_imm(4, es)
        self.asm.emit(enc_mull(reg, reg, 4))

    def gen_unary(self, e):
        op = e[1]
        if op == "&":
            return ptr_to(self.gen_addr(e[2]))
        if op == "*":
            t = self.gen_expr(e[2]).decay()
            self.load_from_addr(t.base)
            return t.base
        if op == "+":
            return self.gen_expr(e[2])
        if op == "-":
            t = self.gen_expr(e[2])
            self.asm.emit(enc_neg(2, 2))
            return t
        if op == "~":
            t = self.gen_expr(e[2])
            self.asm.load_imm(3, -1)
            self.asm.emit(enc_xor(2, 2, 3))
            return t
        if op == "!":
            self.gen_expr(e[2])
            self.asm.load_imm(3, 0)
            # a2 = (a2 == 0)
            self.asm.emit(enc_sub(2, 2, 3))
            # if a2 == 0 then 1 else 0. Use branch.
            lzero = self.asm.new_label("not")
            lend = self.asm.new_label("notend")
            self.asm.bz("beqz", 2, lzero)
            self.asm.load_imm(2, 0)
            self.asm.j(lend)
            self.asm.label(lzero)
            self.asm.load_imm(2, 1)
            self.asm.label(lend)
            return INT
        if op in ("++", "--"):
            self.gen_addr(e[2])
            typ = self.addr_type(e[2])
            self.push_a2()
            self.load_from_addr(typ)
            step = self.p.sizeof(typ.base) if typ.kind == "ptr" else 1
            if op == "++":
                self.asm.add_imm(2, 2, step)
            else:
                self.asm.add_imm(2, 2, -step)
            self.pop_into_reg(3)
            self.store_to_addr(3, 2, typ)
            return typ
        raise CompileError(f"bad unary {op}")

    def gen_post(self, e):
        self.gen_addr(e[2])
        typ = self.addr_type(e[2])
        self.push_a2()
        self.load_from_addr(typ)
        self.push_a2()  # old value
        step = self.p.sizeof(typ.base) if typ.kind == "ptr" else 1
        if e[1] == "++":
            self.asm.add_imm(2, 2, step)
        else:
            self.asm.add_imm(2, 2, -step)
        # stack: addr, old
        # pop old into... we need addr
        self.eval_depth -= 1
        old_off = self.eval_depth * 4
        self.eval_depth -= 1
        addr_off = self.eval_depth * 4
        self.asm.load_sp_word(3, addr_off)
        self.store_to_addr(3, 2, typ)
        self.asm.load_sp_word(2, old_off)
        return typ

    def gen_logic(self, e):
        lend = self.asm.new_label("logic")
        self.gen_expr(e[1])
        if e[0] == "land":
            self.asm.bz("beqz", 2, lend)
            self.gen_expr(e[2])
            self.asm.label(lend)
            # normalize to 0/1
        else:
            ltrue = self.asm.new_label("lortrue")
            self.asm.bz("bnez", 2, ltrue)
            self.gen_expr(e[2])
            self.asm.j(lend)
            self.asm.label(ltrue)
            self.asm.load_imm(2, 1)
            self.asm.label(lend)
            return INT
        lzero = self.asm.new_label("landz")
        ldone = self.asm.new_label("landd")
        # if left was false we jumped to lend with 0. if right, normalize
        self.asm.bz("beqz", 2, ldone)
        self.asm.load_imm(2, 1)
        self.asm.label(ldone)
        return INT

    def gen_bin(self, e):
        op = e[1]
        lt = self.gen_expr(e[2])
        self.push_a2()
        rt = self.gen_expr(e[3])
        self.asm.emit(enc_mov_n(4, 2))
        self.pop_into_reg(3)
        # left in a3, right in a4
        if op in ("+", "-"):
            if lt.is_ptr() and rt.is_int():
                es = self.p.sizeof(lt.decay().base)
                self.scale(4, es)
                if op == "+":
                    self.asm.emit(enc_add_n(2, 3, 4))
                else:
                    self.asm.emit(enc_sub(2, 3, 4))
                return lt.decay()
            if op == "+" and rt.is_ptr() and lt.is_int():
                es = self.p.sizeof(rt.decay().base)
                self.scale(3, es)
                self.asm.emit(enc_add_n(2, 3, 4))
                return rt.decay()
            if op == "-" and lt.is_ptr() and rt.is_ptr():
                self.asm.emit(enc_sub(2, 3, 4))
                es = self.p.sizeof(lt.decay().base)
                if es != 1:
                    self.asm.load_imm(4, es)
                    self.asm.emit(enc_quos(2, 2, 4))
                return INT
            if op == "+":
                self.asm.emit(enc_add_n(2, 3, 4))
            else:
                self.asm.emit(enc_sub(2, 3, 4))
            return INT
        if op == "*":
            self.asm.emit(enc_mull(2, 3, 4))
            return INT
        if op == "/":
            self.asm.emit(enc_quos(2, 3, 4))
            return INT
        if op == "%":
            self.asm.emit(enc_rems(2, 3, 4))
            return INT
        if op == "&":
            self.asm.emit(enc_and(2, 3, 4))
            return INT
        if op == "|":
            self.asm.emit(enc_or(2, 3, 4))
            return INT
        if op == "^":
            self.asm.emit(enc_xor(2, 3, 4))
            return INT
        if op == "<<":
            self.asm.emit(enc_ssl(4))
            self.asm.emit(enc_sll(2, 3))
            return INT
        if op == ">>":
            self.asm.emit(enc_ssr(4))
            if lt.kind == "int" and not lt.signed:
                self.asm.emit(enc_srl(2, 3))
            else:
                self.asm.emit(enc_sra(2, 3))
            return INT
        if op in ("==", "!=", "<", ">", "<=", ">="):
            unsigned = (lt.kind == "int" and not lt.signed) or (rt.kind == "int" and not rt.signed) or lt.is_ptr() or rt.is_ptr()
            return self.gen_compare(op, unsigned)
        raise CompileError(f"bad binary {op}")

    def gen_compare(self, op, unsigned):
        # left a3, right a4. produce 0/1 in a2
        ltrue = self.asm.new_label("cmp")
        lend = self.asm.new_label("cmpend")
        if op == "==":
            self.asm.bcc("beq", 3, 4, ltrue)
        elif op == "!=":
            self.asm.bcc("bne", 3, 4, ltrue)
        elif op == "<":
            self.asm.bcc("bltu" if unsigned else "blt", 3, 4, ltrue)
        elif op == ">":
            self.asm.bcc("bltu" if unsigned else "blt", 4, 3, ltrue)
        elif op == "<=":
            self.asm.bcc("bgeu" if unsigned else "bge", 4, 3, ltrue)
        elif op == ">=":
            self.asm.bcc("bgeu" if unsigned else "bge", 3, 4, ltrue)
        self.asm.load_imm(2, 0)
        self.asm.j(lend)
        self.asm.label(ltrue)
        self.asm.load_imm(2, 1)
        self.asm.label(lend)
        return INT

    def gen_assign(self, e):
        op = e[1]
        if op == "=":
            self.gen_expr(e[3])
            self.push_a2()
            typ = self.gen_addr(e[2])
            self.pop_into_reg(3)
            self.store_to_addr(2, 3, typ)
            self.asm.emit(enc_mov_n(2, 3))
            return typ
        # compound
        self.gen_addr(e[2])
        typ = self.addr_type(e[2])
        self.push_a2()
        self.load_from_addr(typ)
        self.push_a2()
        self.gen_expr(e[3])
        self.asm.emit(enc_mov_n(4, 2))
        self.pop_into_reg(3)
        bop = op[:-1]
        # reuse binary on a3 op a4
        fake_lt = typ
        if bop in ("+", "-") and typ.kind == "ptr":
            es = self.p.sizeof(typ.base)
            self.scale(4, es)
        if bop == "+":
            self.asm.emit(enc_add_n(2, 3, 4))
        elif bop == "-":
            self.asm.emit(enc_sub(2, 3, 4))
        elif bop == "*":
            self.asm.emit(enc_mull(2, 3, 4))
        elif bop == "/":
            self.asm.emit(enc_quos(2, 3, 4))
        elif bop == "%":
            self.asm.emit(enc_rems(2, 3, 4))
        elif bop == "&":
            self.asm.emit(enc_and(2, 3, 4))
        elif bop == "|":
            self.asm.emit(enc_or(2, 3, 4))
        elif bop == "^":
            self.asm.emit(enc_xor(2, 3, 4))
        elif bop == "<<":
            self.asm.emit(enc_ssl(4))
            self.asm.emit(enc_sll(2, 3))
        elif bop == ">>":
            self.asm.emit(enc_ssr(4))
            self.asm.emit(enc_sra(2, 3))
        else:
            raise CompileError(f"bad assign {op}")
        self.pop_into_reg(3)
        self.store_to_addr(3, 2, typ)
        return typ

    def gen_call(self, e):
        callee = e[1]
        args = e[2]
        direct = None
        if callee[0] == "var":
            sym = None
            try:
                sym = self.lookup(callee[1])
            except CompileError:
                sym = None
            if sym is not None and (sym.kind == "func" or sym.typ.kind == "func"):
                direct = callee[1]
        ft = self.callee_type(callee)
        if direct is None:
            self.gen_expr(callee)
            self.push_a2()
        for a in args:
            self.gen_expr(a)
            self.push_a2()
        n = len(args)
        if n > 6:
            raise CompileError("more than 6 arguments")
        for i in range(n - 1, -1, -1):
            self.pop_into_reg(10 + i)
        if direct is not None:
            if direct not in self.functions:
                raise CompileError(f"unknown function {direct}")
            self.functions[direct].label = direct
            self.asm.call8(direct)
        else:
            self.pop_into_reg(8)
            self.asm.emit(enc_callx8(8))
        self.asm.emit(enc_mov_n(2, 10))
        return ft.ret if ft.ret is not None else INT


def compile_source(path: Path, out: Path, include_dirs):
    pp = Preprocessor(include_dirs)
    text = pp.process_file(path)
    toks = lex(text)
    parser = Parser(toks)
    parser.typedef_map = {}
    # typedef recording: parse_specs returns type, but typedef names stored only as set.
    # Need map. Patch by wrapping.
    items = parse_with_typedefs(parser)
    cg = Codegen(parser)
    image, stats = cg.compile(items, path.stem[:15])
    out.write_bytes(image)
    return stats


def parse_with_typedefs(parser: Parser):
    # monkeypatch: after declarator of typedef, store type
    orig = parser.parse_external

    def parse_external():
        specs = parser.parse_specs()
        if parser.accept(";"):
            return ("empty",)
        base, name, typ = parser.parse_declarator(specs["type"])
        if specs["typedef"]:
            parser.typedefs.add(name)
            parser.typedef_map[name] = typ
            while parser.accept(","):
                _, name2, typ2 = parser.parse_declarator(specs["type"])
                parser.typedefs.add(name2)
                parser.typedef_map[name2] = typ2
            parser.expect(";")
            return ("empty",)
        if parser.peek().val == "{":
            if typ.kind != "func":
                raise CompileError(f"line {parser.peek().line}: function body without function type")
            body = parser.parse_compound()
            return ("func", name, typ, body)
        decls = [(name, typ, None)]
        if parser.accept("="):
            decls[0] = (name, typ, parser.parse_initializer())
        while parser.accept(","):
            _, n2, t2 = parser.parse_declarator(specs["type"])
            init = None
            if parser.accept("="):
                init = parser.parse_initializer()
            decls.append((n2, t2, init))
        parser.expect(";")
        out = []
        for n, t, init in decls:
            if t.kind == "func":
                out.append(("proto", n, t))
            else:
                out.append(("global", n, t, init))
        return ("decls", out)

    parser.parse_external = parse_external
    return parser.parse_program()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compile Handheld OS C-like source to HOSX")
    ap.add_argument("source")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("-I", "--include", action="append", default=[])
    a = ap.parse_args(argv)
    src = Path(a.source)
    incs = list(a.include)
    incs.append(str(src.parent))
    incs.append(str(HERE.parent / "apps" / "include"))
    try:
        stats = compile_source(src, Path(a.out), incs)
    except (CompileError, XtensaError) as e:
        print(f"hosc: {e}", file=sys.stderr)
        return 1
    print("hosc_ok", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
