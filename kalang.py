#!/usr/bin/env python3
"""kalang: the seed interpreter, written in Python.

Implements the core subset of SPEC.md: rules/patterns, values, kana,
files, lists/dicts, strings, modules, tests, REPL.
Full-spec extras (HTTP, regex, actors, hardware, audio, WASM, debugger)
are deliberately not here yet; they come after the core self-hosts.
"""
import sys, os, re, math, time, random, difflib, datetime
sys.setrecursionlimit(100000)

NAP = object()          # the empty value: nap

class KalangError(Exception):
    def __init__(self, msg, line=None):
        super().__init__(msg)
        self.msg, self.line = msg, line
    def render(self):
        where = f" at line {self.line}" if self.line else ""
        return f"kalang: {self.msg}{where}"

class ErrPropagate(Exception):
    """Raised by `expr?` when expr is err; caught at function boundaries."""
    def __init__(self, value):
        self.value = value

class TailCall:
    __slots__ = ("func", "args", "kwargs")
    def __init__(self, func, args, kwargs):
        self.func, self.args, self.kwargs = func, args, kwargs

class Tagged:
    """ok x / err msg values."""
    __slots__ = ("tag", "value")
    def __init__(self, tag, value):
        self.tag, self.value = tag, value

class Duration:
    __slots__ = ("seconds",)
    def __init__(self, seconds):
        self.seconds = seconds

def type_name(v):
    if v is NAP: return "nap"
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "string"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    if isinstance(v, Tagged): return v.tag
    if isinstance(v, (Function, Builtin)): return "function"
    if isinstance(v, Duration): return "duration"
    return "value"

def show(v):
    if v is NAP: return "nap"
    if v is True: return "true"
    if v is False: return "false"
    if isinstance(v, str): return v
    if isinstance(v, float):
        return repr(v) if v not in (math.inf, -math.inf) else ("inf" if v > 0 else "-inf")
    if isinstance(v, list):
        return "[" + " ".join(show_quoted(e) for e in v) + "]"
    if isinstance(v, dict):
        return "{" + " ".join(f'"{k}" {show_quoted(val)}' for k, val in v.items()) + "}"
    if isinstance(v, Tagged):
        return f"{v.tag} {show_quoted(v.value)}"
    if isinstance(v, (Function, Builtin)):
        return f"<function {v.name}>"
    if isinstance(v, Duration):
        return f"{v.seconds}s"
    return str(v)

def show_quoted(v):
    return f'"{v}"' if isinstance(v, str) else show(v)

def strict_equal(a, b):
    if a is b:
        return True
    if type(a) is not type(b):
        # bool/int and int/float are distinct kinds; Tagged ok vs err too
        if not (isinstance(a, Tagged) and isinstance(b, Tagged)):
            return False
    if isinstance(a, Tagged) and a.tag != b.tag:
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, Tagged):
        return a.tag == b.tag and strict_equal(a.value, b.value)
    if a is NAP:
        return True
    return a == b

# ---------------- tokenizer ----------------
KEYWORDS = {"if", "then", "else", "and", "or", "not", "true", "false",
            "nap", "use", "preset", "test"}
SYMBOLS = ["~>", "++", "//", "..", "<=", ">=", "=", "<", ">", "+", "-",
           "*", "/", "%", "|", ":", "[", "]", "{", "}", "(", ")", "?", "."]

class Token:
    __slots__ = ("kind", "value", "line", "start", "end")
    def __init__(self, kind, value, line, start, end):
        self.kind, self.value, self.line = kind, value, line
        self.start, self.end = start, end
    def __repr__(self):
        return f"<{self.kind} {self.value!r}>"

def split_interpolation(s, line):
    parts, buf, i = [], [], 0
    while i < len(s):
        if s[i] == "{" and i + 1 < len(s) and s[i+1] == "{":
            buf.append("{"); i += 2
        elif s[i] == "}" and i + 1 < len(s) and s[i+1] == "}":
            buf.append("}"); i += 2
        elif s[i] == "{":
            j = s.find("}", i)
            if j < 0:
                raise KalangError("unterminated { in string", line)
            if buf:
                parts.append(("text", "".join(buf))); buf = []
            parts.append(("expr", s[i+1:j]))
            i = j + 1
        else:
            buf.append(s[i]); i += 1
    if buf:
        parts.append(("text", "".join(buf)))
    return parts

def tokenize(src, line):
    toks, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1; continue
        if c == "#":
            break
        start = i
        if src.startswith('"""', i):
            j = src.find('"""', i + 3)
            if j < 0:
                raise KalangError("unterminated triple-quoted string", line)
            toks.append(Token("str", split_interpolation(src[i+3:j], line), line, start, j + 3))
            i = j + 3; continue
        if c == '"':
            j, buf = i + 1, []
            while j < n and src[j] != '"':
                if src[j] == "\\" and j + 1 < n:
                    buf.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(src[j+1], src[j+1]))
                    j += 2
                else:
                    buf.append(src[j]); j += 1
            if j >= n:
                raise KalangError("unterminated string", line)
            toks.append(Token("str", split_interpolation("".join(buf), line), line, start, j + 1))
            i = j + 1; continue
        if c.isdigit():
            m = re.match(r"\d[\d_]*(\.\d[\d_]*)?", src[i:])
            text = m.group(0)
            j = i + len(text)
            unit = re.match(r"(ms|s|m|h)(?![A-Za-z0-9_])", src[j:])
            if unit and "." not in text or (unit and text.replace("_", "").replace(".", "").isdigit()):
                if unit:
                    mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit.group(1)]
                    toks.append(Token("duration", float(text.replace("_", "")) * mult,
                                      line, start, j + len(unit.group(1))))
                    i = j + len(unit.group(1)); continue
            value = float(text.replace("_", "")) if "." in text else int(text.replace("_", ""))
            toks.append(Token("num", value, line, start, j))
            i = j; continue
        if c.isalpha() or c == "_":
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", src[i:])
            text = m.group(0)
            toks.append(Token("ident", text, line, start, i + len(text)))
            i += len(text); continue
        for sym in SYMBOLS:
            if src.startswith(sym, i):
                toks.append(Token("sym", sym, line, start, i + len(sym)))
                i += len(sym); break
        else:
            raise KalangError(f"unexpected character: {c}", line)
    toks.append(Token("eof", None, line, n, n))
    return toks

# ---------------- logical lines ----------------
class Line:
    __slots__ = ("indent", "text", "no")
    def __init__(self, indent, text, no):
        self.indent, self.text, self.no = indent, text, no

def logical_lines(src):
    """Join bracket-continuations and triple-quoted strings; strip comments."""
    raw = src.split("\n")
    out, i = [], 0
    while i < len(raw):
        start_no = i + 1
        text = raw[i].expandtabs(2)
        # triple-quoted string spanning lines
        while text.count('"""') % 2 == 1 and i + 1 < len(raw):
            i += 1
            text += "\n" + raw[i]
        # bracket continuation (outside strings, approximately)
        def depth(s):
            s2 = re.sub(r'"""(?:.|\n)*?"""', '""', s)
            s2 = re.sub(r'"(?:\\.|[^"\\])*"', '""', s2)
            s2 = s2.split("#")[0]
            return sum(s2.count(c) for c in "([{") - sum(s2.count(c) for c in ")]}")
        while depth(text) > 0 and i + 1 < len(raw):
            i += 1
            text += " " + raw[i].strip()
        stripped = text.strip()
        if stripped and not stripped.startswith("#"):
            indent = len(text) - len(text.lstrip(" "))
            out.append(Line(indent, stripped, start_no))
        i += 1
    return out

# ---------------- expression parser ----------------
# AST nodes are tuples; last element is usually the line number where useful.
class ExprParser:
    def __init__(self, toks, line):
        self.toks, self.pos, self.line = toks, 0, line

    def peek(self, ahead=0):
        return self.toks[min(self.pos + ahead, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def at_sym(self, sym):
        t = self.peek()
        return t.kind == "sym" and t.value == sym

    def at_kw(self, kw):
        t = self.peek()
        return t.kind == "ident" and t.value == kw

    def expect_sym(self, sym):
        if not self.at_sym(sym):
            raise KalangError(f"expected {sym}, got {self.peek().value!r}", self.line)
        return self.next()

    def parse(self):
        node = self.parse_pipe()
        if self.peek().kind != "eof":
            raise KalangError(f"unexpected {self.peek().value!r}", self.line)
        return node

    def parse_pipe(self):
        node = self.parse_or()
        while self.at_sym("~>"):
            self.next()
            rhs = self.parse_or()
            node = ("pipe", node, rhs, self.line)
        return node

    def parse_or(self):
        node = self.parse_and()
        while self.at_kw("or"):
            self.next()
            node = ("bin", "or", node, self.parse_and(), self.line)
        return node

    def parse_and(self):
        node = self.parse_cmp()
        while self.at_kw("and"):
            self.next()
            node = ("bin", "and", node, self.parse_cmp(), self.line)
        return node

    def parse_cmp(self):
        node = self.parse_concat()
        while self.peek().kind == "sym" and self.peek().value in ("=", "<", ">", "<=", ">="):
            op = self.next().value
            node = ("bin", op, node, self.parse_concat(), self.line)
        return node

    def parse_concat(self):
        node = self.parse_add()
        while self.at_sym("++"):
            self.next()
            node = ("bin", "++", node, self.parse_add(), self.line)
        return node

    def parse_add(self):
        node = self.parse_mul()
        while self.peek().kind == "sym" and self.peek().value in ("+", "-"):
            op = self.next().value
            node = ("bin", op, node, self.parse_mul(), self.line)
        return node

    def parse_mul(self):
        node = self.parse_unary()
        while self.peek().kind == "sym" and self.peek().value in ("*", "/", "//", "%"):
            op = self.next().value
            node = ("bin", op, node, self.parse_unary(), self.line)
        return node

    def parse_unary(self):
        if self.at_kw("not"):
            self.next()
            return ("un", "not", self.parse_unary(), self.line)
        if self.at_sym("-"):
            self.next()
            return ("un", "-", self.parse_unary(), self.line)
        return self.parse_postfix()

    def parse_postfix(self):
        node = self.parse_call()
        while True:
            t = self.peek()
            if t.kind == "sym" and t.value == "[" and t.start == self.toks[self.pos - 1].end:
                self.next()
                idx = self.parse_pipe()
                self.expect_sym("]")
                node = ("index", node, idx, self.line)
            elif t.kind == "sym" and t.value == "?" and t.start == self.toks[self.pos - 1].end:
                self.next()
                node = ("propagate", node, self.line)
            elif t.kind == "sym" and t.value == "..":
                self.next()
                node = ("range", node, self.parse_unary(), self.line)
            else:
                return node

    def starts_argument(self, t):
        if t.kind in ("num", "str", "duration"):
            return True
        if t.kind == "ident" and t.value not in ("then", "else", "and", "or"):
            return True
        if t.kind == "sym" and t.value in ("[", "{", "("):
            return True
        return False

    def parse_call(self):
        node = self.parse_primary()
        if node[0] in ("lit", "list", "dict", "interp", "range"):
            return node        # literals are not called: [1 2] is a list
        args, kwargs = [], {}
        while True:
            t = self.peek()
            # named argument: name=value with no spaces
            if (t.kind == "ident" and t.value not in KEYWORDS
                    and self.peek(1).kind == "sym" and self.peek(1).value == "="
                    and self.peek(1).start == t.end
                    and self.peek(2).start == self.peek(1).end):
                name = self.next().value
                self.next()
                kwargs[name] = self.parse_argument()
                continue
            if self.starts_argument(t):
                # args[0] is indexing, not a call with a list argument:
                # a bracket glued to the previous token is postfix
                if t.kind == "sym" and t.value in ("[", "{", "(") \
                        and t.start == self.toks[self.pos - 1].end:
                    break
                args.append(self.parse_argument())
                continue
            break
        if args or kwargs:
            return ("call", node, args, kwargs, self.line)
        return node

    def parse_argument(self):
        node = self.parse_primary()
        # postfix on arguments: index, ?, range
        while True:
            t = self.peek()
            if t.kind == "sym" and t.value == "[" and t.start == self.toks[self.pos - 1].end:
                self.next()
                idx = self.parse_pipe()
                self.expect_sym("]")
                node = ("index", node, idx, self.line)
            elif t.kind == "sym" and t.value == "..":
                self.next()
                node = ("range", node, self.parse_primary(), self.line)
            else:
                return node

    def parse_primary(self):
        t = self.next()
        if t.kind == "num":
            return ("lit", t.value, self.line)
        if t.kind == "duration":
            return ("lit", Duration(t.value), self.line)
        if t.kind == "str":
            parts = []
            for kind, val in t.value:
                if kind == "text":
                    parts.append(("text", val))
                else:
                    sub = ExprParser(tokenize(val, self.line), self.line)
                    parts.append(("expr", sub.parse()))
            if all(k == "text" for k, _ in parts):
                return ("lit", "".join(v for _, v in parts), self.line)
            return ("interp", parts, self.line)
        if t.kind == "ident":
            if t.value == "true": return ("lit", True, self.line)
            if t.value == "false": return ("lit", False, self.line)
            if t.value == "nap": return ("lit", NAP, self.line)
            if t.value == "if":
                cond = self.parse_pipe()
                if not self.at_kw("then"):
                    raise KalangError("expected then", self.line)
                self.next()
                yes = self.parse_pipe()
                if not self.at_kw("else"):
                    raise KalangError("expected else", self.line)
                self.next()
                no = self.parse_pipe()
                return ("if", cond, yes, no, self.line)
            if t.value in KEYWORDS:
                raise KalangError(f"unexpected {t.value}", self.line)
            # module access: math.fact
            if self.at_sym(".") and self.peek(1).kind == "ident":
                self.next()
                member = self.next().value
                return ("member", t.value, member, self.line)
            return ("var", t.value, self.line)
        if t.kind == "sym" and t.value == "(":
            # anonymous function? (x ~> body) / (x y ~> body)
            save = self.pos
            try:
                params = []
                while self.peek().kind == "ident" and self.peek().value not in KEYWORDS:
                    params.append(self.next().value)
                if params and self.at_sym("~>"):
                    self.next()
                    body = self.parse_pipe()
                    self.expect_sym(")")
                    pats = [(("pvar", p), None) for p in params]
                    return ("lambda", pats, body, self.line)
                raise KalangError("not a lambda", self.line)
            except KalangError:
                self.pos = save
            node = self.parse_pipe()
            self.expect_sym(")")
            return node
        if t.kind == "sym" and t.value == "[":
            elems = []
            while not self.at_sym("]"):
                elems.append(self.parse_pipe())
                if self.peek().kind == "eof":
                    raise KalangError("unterminated list", self.line)
            self.next()
            return ("list", elems, self.line)
        if t.kind == "sym" and t.value == "{":
            pairs = []
            while not self.at_sym("}"):
                key = self.parse_argument()
                val = self.parse_pipe()
                pairs.append((key, val))
                if self.peek().kind == "eof":
                    raise KalangError("unterminated dict", self.line)
            self.next()
            return ("dict", pairs, self.line)
        raise KalangError(f"unexpected {t.value!r}", self.line)

def parse_expr_text(text, line):
    return ExprParser(tokenize(text, line), line).parse()

def parse_expr_tokens(toks, line):
    if not toks or toks[-1].kind != "eof":
        toks = toks + [Token("eof", None, line, 0, 0)]
    return ExprParser(toks, line).parse()

# ---------------- pattern parser ----------------
class PatternParser:
    def __init__(self, toks, line):
        self.toks, self.pos, self.line = toks, 0, line

    def peek(self, ahead=0):
        return self.toks[min(self.pos + ahead, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def at_sym(self, sym):
        t = self.peek()
        return t.kind == "sym" and t.value == sym

    def parse_params(self):
        """Sequence of patterns (with optional name=literal defaults)."""
        params = []
        while self.peek().kind != "eof":
            pat = self.parse_pattern()
            default = None
            # default: name=literal, no spaces (checked via token positions
            # in the original line; here adjacency was preserved)
            if (pat[0] == "pvar" and self.at_sym("=")
                    and self.peek().start == self.toks[self.pos - 1].end):
                self.next()
                default = self.parse_literal_expr()
            params.append((pat, default))
        return params

    def parse_literal_expr(self):
        t = self.next()
        if t.kind == "num":
            return ("lit", t.value, self.line)
        if t.kind == "str":
            return ("lit", "".join(v for k, v in t.value if k == "text"), self.line)
        if t.kind == "ident" and t.value in ("true", "false", "nap"):
            return ("lit", {"true": True, "false": False, "nap": NAP}[t.value], self.line)
        if t.kind == "sym" and t.value == "-":
            inner = self.parse_literal_expr()
            return ("lit", -inner[1], self.line)
        raise KalangError("default value must be a literal", self.line)

    def parse_pattern(self):
        pat = self.parse_pattern_primary()
        if self.at_sym(":"):
            self.next()
            return ("pcons", pat, self.parse_pattern())
        if self.at_sym("++"):
            self.next()
            return ("pstrhead", pat, self.parse_pattern())
        return pat

    def parse_pattern_primary(self):
        t = self.next()
        if t.kind == "num":
            if self.at_sym(".."):
                self.next()
                hi = self.next()
                if hi.kind != "num":
                    raise KalangError("range pattern needs numbers", self.line)
                return ("prange", t.value, hi.value)
            return ("plit", t.value)
        if t.kind == "str":
            return ("plit", "".join(v for k, v in t.value if k == "text"))
        if t.kind == "ident":
            if t.value == "_":
                return ("pwild",)
            if t.value == "true": return ("plit", True)
            if t.value == "false": return ("plit", False)
            if t.value == "nap": return ("plit", NAP)
            if t.value in ("ok", "err"):
                return ("ptag", t.value, self.parse_pattern_primary())
            return ("pvar", t.value)
        if t.kind == "sym" and t.value == "-":
            inner = self.parse_pattern_primary()
            if inner[0] == "plit" and isinstance(inner[1], (int, float)):
                return ("plit", -inner[1])
            raise KalangError("bad pattern", self.line)
        if t.kind == "sym" and t.value == "[":
            pats = []
            while not self.at_sym("]"):
                pats.append(self.parse_pattern())
                if self.peek().kind == "eof":
                    raise KalangError("unterminated list pattern", self.line)
            self.next()
            return ("plist", pats)
        if t.kind == "sym" and t.value == "{":
            pairs = []
            while not self.at_sym("}"):
                key = self.next()
                if key.kind != "str":
                    raise KalangError("dict pattern keys must be strings", self.line)
                key = "".join(v for k, v in key.value if k == "text")
                pairs.append((key, self.parse_pattern()))
            self.next()
            return ("pdict", pairs)
        if t.kind == "sym" and t.value == "(":
            pat = self.parse_pattern()
            if not self.at_sym(")"):
                raise KalangError("expected ) in pattern", self.line)
            self.next()
            return pat
        raise KalangError(f"bad pattern: {t.value!r}", self.line)

# ---------------- program parser ----------------
def find_top(toks, sym):
    depth = 0
    for i, t in enumerate(toks):
        if t.kind == "sym":
            if t.value in ("[", "{", "("): depth += 1
            elif t.value in ("]", "}", ")"): depth -= 1
            elif t.value == sym and depth == 0:
                return i
    return -1

def parse_block(lines, start, parent_indent):
    """Indented statement block; returns (node, next_index)."""
    stmts = []
    i = start
    block_indent = None
    while i < len(lines) and lines[i].indent > parent_indent:
        ln = lines[i]
        if block_indent is None:
            block_indent = ln.indent
        if ln.indent < block_indent:
            break
        toks = tokenize(ln.text, ln.no)
        eq = find_top(toks, "=")
        arrow = find_top(toks, "~>")
        # an if/logic/comparison before the = means this is an expression
        # statement (e.g. `if src[i] = "\n" then ...`), not a binding
        left_is_expr = eq > 0 and any(
            (t.kind == "ident" and t.value in ("if", "and", "or", "not", "then", "else"))
            or (t.kind == "sym" and t.value in ("<", ">", "<=", ">="))
            for t in toks[:eq])
        if eq > 0 and (arrow < 0 or eq < arrow) and not left_is_expr:
            left, right = toks[:eq], toks[eq+1:]
            # mutation: d["age"] = 4  /  xs[0] = 9
            # but `t["kind"] = "sym" and ...` is an equality expression
            right_has_logic = any(t.kind == "ident" and t.value in ("and", "or")
                                  for t in right)
            if left and left[-1].kind == "sym" and left[-1].value == "]" \
                    and not right_has_logic:
                obj = parse_expr_tokens(left, ln.no)
                if obj[0] == "index":
                    stmts.append(("mutate", obj[1], obj[2],
                                  parse_expr_tokens(right, ln.no), ln.no))
                    i += 1
                    continue
            pat = PatternParser(left + [Token("eof", None, ln.no, 0, 0)], ln.no)
            try:
                pattern = pat.parse_pattern()
                if pat.peek().kind != "eof":
                    raise KalangError("bad binding pattern", ln.no)
            except KalangError:
                # not a binding after all (e.g. named arguments: greet punct="?")
                stmts.append(("expr", parse_expr_tokens(toks, ln.no), ln.no))
                i += 1
                continue
            stmts.append(("bind", pattern, parse_expr_tokens(right, ln.no), ln.no))
        else:
            stmts.append(("expr", parse_expr_tokens(toks, ln.no), ln.no))
        i += 1
    if not stmts:
        raise KalangError("expected an indented block", lines[start-1].no if start else 1)
    return ("block", stmts, stmts[0][-1]), i

def parse_rule_line(ln, lines, i):
    """One rule: patterns [| guard] ~> body-or-block. Returns (rule, next_i)."""
    toks = tokenize(ln.text, ln.no)
    arrow = find_top(toks, "~>")
    if arrow < 0:
        raise KalangError("expected ~> in rule", ln.no)
    left, right = toks[:arrow], toks[arrow+1:]
    guard = None
    bar = find_top(left, "|")
    if bar >= 0:
        guard = parse_expr_tokens(left[bar+1:], ln.no)
        left = left[:bar]
    params = PatternParser(left + [Token("eof", None, ln.no, 0, 0)], ln.no).parse_params()
    if right and right[0].kind != "eof":
        body = parse_expr_tokens(right, ln.no)
        return (params, guard, body, ln.no), i + 1
    body, nxt = parse_block(lines, i + 1, ln.indent)
    return (params, guard, body, ln.no), nxt

def parse_program(src, allow_expr=False, known_names=()):
    lines = logical_lines(src)
    items, i = [], 0
    pending_annotation = None
    while i < len(lines):
        ln = lines[i]
        if ln.indent != 0:
            raise KalangError("unexpected indentation", ln.no)
        toks = tokenize(ln.text, ln.no)
        first = toks[0]
        # preset key = value
        if first.kind == "ident" and first.value == "preset":
            eq = find_top(toks, "=")
            if eq != 2:
                raise KalangError("preset looks like: preset string_index = byte", ln.no)
            key = toks[1].value
            val = toks[3].value if toks[3].kind in ("ident", "num") else None
            items.append(("preset", key, val, ln.no)); i += 1; continue
        # use "path"
        if first.kind == "ident" and first.value == "use":
            if toks[1].kind != "str":
                raise KalangError('use looks like: use "lib/math.kalang"', ln.no)
            path = "".join(v for k, v in toks[1].value if k == "text")
            items.append(("use", path, ln.no)); i += 1; continue
        # test "name" ~> expr
        if first.kind == "ident" and first.value == "test":
            arrow = find_top(toks, "~>")
            if toks[1].kind != "str" or arrow < 0:
                raise KalangError('test looks like: test "fact" ~> fact 5 = 120', ln.no)
            name = "".join(v for k, v in toks[1].value if k == "text")
            items.append(("test", name, parse_expr_tokens(toks[arrow+1:], ln.no), ln.no))
            i += 1; continue
        # annotation: name : int int ~> int
        if (first.kind == "ident" and len(toks) > 2
                and toks[1].kind == "sym" and toks[1].value == ":"):
            arrow = find_top(toks, "~>")
            if arrow < 0:
                raise KalangError("annotation looks like: fact : int ~> int", ln.no)
            arg_types = [t.value for t in toks[2:arrow] if t.kind == "ident"]
            ret = [t.value for t in toks[arrow+1:] if t.kind == "ident"]
            ann = (first.value, arg_types, ret[0] if ret else "any")
            # annotation may itself head a rule group:
            #   fact : int ~> int
            #     0 ~> 1
            if i + 1 < len(lines) and lines[i+1].indent > 0:
                rules, i = [], i + 1
                while i < len(lines) and lines[i].indent > 0:
                    rule, i = parse_rule_line(lines[i], lines, i)
                    rules.append(rule)
                items.append(("def", first.value, rules, ann, ln.no))
                continue
            pending_annotation = ann
            i += 1; continue
        # rule group header: name alone, rules indented below
        if first.kind == "ident" and toks[1].kind == "eof":
            name = first.value
            rules, i = [], i + 1
            while i < len(lines) and lines[i].indent > 0:
                rule, i = parse_rule_line(lines[i], lines, i)
                rules.append(rule)
            if not rules:
                raise KalangError(f"expected rules under {name}", ln.no)
            ann = pending_annotation if pending_annotation and pending_annotation[0] == name else None
            pending_annotation = None
            items.append(("def", name, rules, ann, ln.no))
            continue
        arrow = find_top(toks, "~>")
        eq = find_top(toks, "=")
        # one-line definition: name patterns ~> body
        if first.kind == "ident" and arrow > 0 and (eq < 0 or arrow < eq or
                (eq > 0 and toks[eq-1].end == toks[eq].start)):
            if allow_expr and first.value in known_names:
                items.append(("expr", parse_expr_tokens(toks, ln.no), ln.no)); i += 1; continue
            name = first.value
            fake = Line(0, ln.text[len(name):].strip(), ln.no)
            # re-tokenize the rest so positions stay relative; defaults
            # need adjacency, which the substring preserves
            rule, nxt = parse_rule_line(fake, lines, i)
            ann = pending_annotation if pending_annotation and pending_annotation[0] == name else None
            pending_annotation = None
            items.append(("def", name, [rule], ann, ln.no))
            i = nxt if nxt > i + 1 else i + 1
            continue
        # constant / destructuring binding: pattern = expr
        if eq > 0 and (arrow < 0 or eq < arrow):
            left = toks[:eq]
            pat = PatternParser(left + [Token("eof", None, ln.no, 0, 0)], ln.no)
            pattern = pat.parse_pattern()
            if pat.peek().kind != "eof":
                raise KalangError("bad binding pattern", ln.no)
            items.append(("const", pattern, parse_expr_tokens(toks[eq+1:], ln.no), ln.no))
            i += 1; continue
        if allow_expr:
            items.append(("expr", parse_expr_tokens(toks, ln.no), ln.no)); i += 1; continue
        raise KalangError("top-level expressions are not allowed; put them in main", ln.no)
    return items

# ---------------- runtime values ----------------
class Function:
    __slots__ = ("name", "rules", "module", "annotation", "env", "arity",
                 "param_names", "defaults", "simple")
    def __init__(self, name, rules, module, annotation=None, env=None):
        self.name, self.rules, self.module = name, rules, module
        self.annotation = annotation
        self.env = env          # captured scope for lambdas (closures)
        arities = {len(r[0]) for r in rules}
        if len(arities) != 1:
            raise KalangError(f"{name} has rules with different numbers of parameters",
                              rules[0][3])
        self.arity = arities.pop()
        first = rules[0][0]
        self.param_names = [p[0][1] if p[0][0] == "pvar" else None for p in first]
        self.defaults = {idx: p[1] for idx, p in enumerate(first) if p[1] is not None}
        names = [n for n in self.param_names if n and n != "_"]
        self.simple = (len(rules) == 1 and rules[0][1] is None
                       and all(p[0][0] in ("pvar", "pwild") for p in first)
                       and len(names) == len(set(names)))
        # unreachable-rule warning
        for idx, (params, guard, _body, line) in enumerate(rules[:-1]):
            if guard is None and all(p[0][0] in ("pvar", "pwild") for p in params):
                print(f"kalang: warning: unreachable rule in {name} at line {rules[idx+1][3]}",
                      file=sys.stderr)
                break

class Builtin:
    __slots__ = ("name", "param_names", "func", "arity", "defaults")
    def __init__(self, name, param_names, func):
        self.name, self.param_names, self.func = name, param_names, func
        self.arity = len(param_names)
        self.defaults = {}

class Env:
    __slots__ = ("vars", "parent", "module")
    def __init__(self, vars=None, parent=None, module=None):
        self.vars = vars or {}
        self.parent = parent
        self.module = module or (parent.module if parent else None)

    def lookup(self, name, line):
        env = self
        while env is not None:
            if name in env.vars:
                return env.vars[name]
            env = env.parent
        if self.module and name in self.module.globals:
            return self.module.globals[name]
        if name in BUILTINS:
            return BUILTINS[name]
        candidates = list(self.module.globals) + list(BUILTINS) if self.module else list(BUILTINS)
        near = difflib.get_close_matches(name, candidates, n=1, cutoff=0.6)
        hint = f", did you mean {near[0]}?" if near else ""
        raise KalangError(f"unbound name: {name}{hint}", line)

class Module:
    def __init__(self, name, path=None):
        self.name, self.path = name, path
        self.globals = {}
        self.namespaces = {}
        self.presets = {}
        self.tests = []

def match_pattern(pat, value, bindings):
    kind = pat[0]
    if kind == "pwild":
        return True
    if kind == "pvar":
        if pat[1] in bindings:
            return strict_equal(bindings[pat[1]], value)
        bindings[pat[1]] = value
        return True
    if kind == "plit":
        return strict_equal(pat[1], value)
    if kind == "prange":
        return isinstance(value, (int, float)) and not isinstance(value, bool) \
            and pat[1] <= value <= pat[2]
    if kind == "plist":
        return isinstance(value, list) and len(value) == len(pat[1]) and \
            all(match_pattern(p, v, bindings) for p, v in zip(pat[1], value))
    if kind == "pcons":
        return isinstance(value, list) and len(value) > 0 and \
            match_pattern(pat[1], value[0], bindings) and \
            match_pattern(pat[2], value[1:], bindings)
    if kind == "pdict":
        if not isinstance(value, dict):
            return False
        return all(k in value and match_pattern(p, value[k], bindings) for k, p in pat[1])
    if kind == "pstrhead":
        prefix = pat[1]
        if prefix[0] != "plit" or not isinstance(prefix[1], str) \
                or not isinstance(value, str) or not value.startswith(prefix[1]):
            return False
        return match_pattern(pat[2], value[len(prefix[1]):], bindings)
    if kind == "ptag":
        return isinstance(value, Tagged) and value.tag == pat[1] and \
            match_pattern(pat[2], value.value, bindings)
    return False

def pattern_names(pat):
    kind = pat[0]
    if kind == "pvar": return {pat[1]}
    if kind == "plist": return set().union(*[pattern_names(p) for p in pat[1]]) if pat[1] else set()
    if kind == "pcons": return pattern_names(pat[1]) | pattern_names(pat[2])
    if kind == "pdict": return set().union(*[pattern_names(p) for _, p in pat[1]]) if pat[1] else set()
    if kind == "pstrhead": return pattern_names(pat[2])
    if kind == "ptag": return pattern_names(pat[2])
    return set()

def collect_vars(node, acc):
    if isinstance(node, tuple):
        if node and node[0] == "var":
            acc.add(node[1])
        for part in node[1:]:
            collect_vars(part, acc)
    elif isinstance(node, list):
        for part in node:
            collect_vars(part, acc)
    elif isinstance(node, dict):
        for part in node.values():
            collect_vars(part, acc)

# ---------------- evaluator ----------------
def check_type(value, type_name_wanted, what, line):
    if type_name_wanted in (None, "any"):
        return
    if type_name(value) != type_name_wanted:
        raise KalangError(
            f"type mismatch for {what}: expected {type_name_wanted}, got {type_name(value)}", line)

def fill_args(func, args, kwargs, env, line):
    if not kwargs and len(args) == func.arity:
        return args
    args = list(args)
    if len(args) > func.arity:
        raise KalangError(f"{func.name} takes {func.arity} arguments, got {len(args)}", line)
    slots = args + [None] * (func.arity - len(args))
    filled = [True] * len(args) + [False] * (func.arity - len(args))
    for key, val in kwargs.items():
        if key not in func.param_names:
            raise KalangError(f"{func.name} has no parameter named {key}", line)
        idx = func.param_names.index(key)
        if filled[idx]:
            raise KalangError(f"{func.name} got {key} twice", line)
        slots[idx], filled[idx] = val, True
    for idx in range(func.arity):
        if not filled[idx]:
            if idx in func.defaults:
                slots[idx] = eval_node(func.defaults[idx], env)
            else:
                pname = func.param_names[idx] or f"argument {idx + 1}"
                raise KalangError(f"missing argument: {pname}", line)
    return slots

def apply_function(func, args, kwargs, env, line):
    while True:
        args = fill_args(func, args, kwargs, env, line)
        if isinstance(func, Builtin):
            return func.func(args, line, env)
        if func.annotation:
            _, arg_types, _ret = func.annotation
            for val, wanted in zip(args, arg_types):
                check_type(val, wanted, func.name, line)
        if func.simple:
            bindings = {name: val for name, val in zip(func.param_names, args)
                        if name and name != "_"}
            local = Env(bindings, func.env, func.module)
            try:
                result = eval_node(func.rules[0][2], local, tail=True)
            except ErrPropagate as e:
                return Tagged("err", e.value)
            if isinstance(result, TailCall):
                func, args, kwargs, env, line = \
                    result.func, result.args, result.kwargs, local, line
                continue
            if func.annotation:
                check_type(result, func.annotation[2], func.name, line)
            return result
        matched = False
        for params, guard, body, rule_line in func.rules:
            bindings = {}
            if all(match_pattern(pat, val, bindings)
                   for (pat, _d), val in zip(params, args)):
                local = Env(bindings, func.env, func.module)
                if guard is not None:
                    g = eval_node(guard, local)
                    if g is not True and g is not False:
                        raise KalangError("guard must be true or false", rule_line)
                    if g is False:
                        continue
                try:
                    result = eval_node(body, local, tail=True)
                except ErrPropagate as e:
                    return Tagged("err", e.value)
                if isinstance(result, TailCall):
                    func, args, kwargs, env, line = \
                        result.func, result.args, result.kwargs, local, rule_line
                    matched = True
                    break
                if func.annotation:
                    check_type(result, func.annotation[2], func.name, line)
                return result
        if not matched:
            shown = " ".join(show_quoted(a) for a in args)
            raise KalangError(f"no matching rule for {func.name}({shown})", line)

def eval_call(node, env, tail=False):
    _, func_node, arg_nodes, kwarg_nodes, line = node
    func = eval_node(func_node, env)
    if not isinstance(func, (Function, Builtin)):
        raise KalangError(f"{show(func)} is not a function", line)
    args = [eval_node(a, env) for a in arg_nodes]
    kwargs = {k: eval_node(v, env) for k, v in kwarg_nodes.items()}
    if tail and isinstance(func, Function):
        return TailCall(func, args, kwargs)
    return apply_function(func, args, kwargs, env, line)

_WARNED_BLOCKS = set()

def eval_block(node, env, tail=False):
    _, stmts, _line = node
    if id(node) not in _WARNED_BLOCKS:
        _WARNED_BLOCKS.add(id(node))
        for idx, stmt in enumerate(stmts):
            if stmt[0] == "bind":
                used = set()
                for rest in stmts[idx+1:]:
                    collect_vars(rest, used)
                for name in pattern_names(stmt[1]):
                    if not name.startswith("_") and name not in used:
                        print(f"kalang: warning: unused name: {name} at line {stmt[3]}",
                              file=sys.stderr)
    local = Env({}, env, env.module)
    result = NAP
    for idx, stmt in enumerate(stmts):
        last = idx == len(stmts) - 1
        if stmt[0] == "bind":
            _, pattern, expr, line = stmt
            value = eval_node(expr, local)
            bindings = {}
            if not match_pattern(pattern, value, bindings):
                raise KalangError(f"pattern does not match {show_quoted(value)}", line)
            for name in bindings:
                if name in local.vars:
                    raise KalangError(f"cannot rebind {name}", line)
            local.vars.update(bindings)
            result = NAP
        elif stmt[0] == "mutate":
            _, obj_node, idx_node, val_node, line = stmt
            obj = eval_node(obj_node, local)
            key = eval_node(idx_node, local)
            value = eval_node(val_node, local)
            if isinstance(obj, dict) and isinstance(key, str):
                obj[key] = value
            elif isinstance(obj, list) and isinstance(key, int) and not isinstance(key, bool):
                if not -len(obj) <= key < len(obj):
                    raise KalangError(f"index out of range: {key}", line)
                obj[key] = value
            else:
                raise KalangError(f"cannot assign into {type_name(obj)}", line)
            result = NAP
        else:
            result = eval_node(stmt[1], local, tail=tail and last)
    return result

def eval_node(node, env, tail=False):
    kind = node[0]
    if kind == "lit":
        return node[1]
    if kind == "interp":
        out = []
        for part_kind, part in node[1]:
            out.append(part if part_kind == "text" else show(eval_node(part, env)))
        return "".join(out)
    if kind == "var":
        return env.lookup(node[1], node[2])
    if kind == "member":
        _, ns, member, line = node
        module = env.module.namespaces.get(ns) if env.module else None
        if module is None:
            raise KalangError(f"unbound name: {ns}", line)
        if member.startswith("_"):
            raise KalangError(f"{ns}.{member} is private", line)
        if member not in module.globals:
            near = difflib.get_close_matches(member, list(module.globals), n=1, cutoff=0.6)
            hint = f", did you mean {ns}.{near[0]}?" if near else ""
            raise KalangError(f"unbound name: {ns}.{member}{hint}", line)
        return module.globals[member]
    if kind == "list":
        return [eval_node(e, env) for e in node[1]]
    if kind == "dict":
        out = {}
        for key_node, val_node in node[1]:
            key = eval_node(key_node, env)
            if not isinstance(key, str):
                raise KalangError("dict keys must be strings", node[2])
            out[key] = eval_node(val_node, env)
        return out
    if kind == "range":
        lo, hi = eval_node(node[1], env), eval_node(node[2], env)
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in (lo, hi)):
            raise KalangError("range needs integers", node[3])
        step = 1 if hi >= lo else -1
        return list(range(lo, hi + step, step))
    if kind == "lambda":
        rule = (node[1], None, node[2], node[3])
        return Function("<lambda>", [rule], env.module, env=env)
    if kind == "if":
        cond = eval_node(node[1], env)
        if cond is not True and cond is not False:
            raise KalangError("if condition must be true or false", node[4])
        return eval_node(node[2] if cond else node[3], env, tail=tail)
    if kind == "block":
        return eval_block(node, env, tail=tail)
    if kind == "call":
        return eval_call(node, env, tail=tail)
    if kind == "pipe":
        _, lhs, rhs, line = node
        value = eval_node(lhs, env)
        if rhs[0] == "call":
            # xs ~> map f  ==  map f xs (piped value goes last)
            func = eval_node(rhs[1], env)
            args = [eval_node(a, env) for a in rhs[2]] + [value]
            kwargs = {k: eval_node(v, env) for k, v in rhs[3].items()}
            if tail and isinstance(func, Function):
                return TailCall(func, args, kwargs)
            return apply_function(func, args, kwargs, env, line)
        func = eval_node(rhs, env)
        if not isinstance(func, (Function, Builtin)):
            raise KalangError(f"{show(func)} is not a function", line)
        if tail and isinstance(func, Function):
            return TailCall(func, [value], {})
        return apply_function(func, [value], {}, env, line)
    if kind == "propagate":
        value = eval_node(node[1], env)
        if isinstance(value, Tagged) and value.tag == "ok":
            return value.value
        if isinstance(value, Tagged) and value.tag == "err":
            raise ErrPropagate(value.value)
        raise KalangError("? needs an ok/err value", node[2])
    if kind == "index":
        obj = eval_node(node[1], env)
        key = eval_node(node[2], env)
        line = node[3]
        if isinstance(obj, dict):
            if key not in obj:
                raise KalangError(f"no such key: {show_quoted(key)}", line)
            return obj[key]
        if isinstance(obj, (list, str)):
            if not isinstance(key, int) or isinstance(key, bool):
                raise KalangError("index must be an integer", line)
            if isinstance(obj, str) and env.module \
                    and env.module.presets.get("string_index") == "byte":
                data = obj.encode("utf-8")
                if not -len(data) <= key < len(data):
                    raise KalangError(f"index out of range: {key}", line)
                return data[key]
            if not -len(obj) <= key < len(obj):
                raise KalangError(f"index out of range: {key}", line)
            return obj[key]
        raise KalangError(f"cannot index {type_name(obj)}", line)
    if kind == "un":
        _, op, sub, line = node
        value = eval_node(sub, env)
        if op == "not":
            if value is not True and value is not False:
                raise KalangError("not needs true or false", line)
            return not value
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise KalangError(f"- needs a number, got {type_name(value)}", line)
        return -value
    if kind == "bin":
        _, op, left_node, right_node, line = node
        if op == "and":
            left = eval_node(left_node, env)
            if left is not True and left is not False:
                raise KalangError("and needs true or false", line)
            if left is False:
                return False
            right = eval_node(right_node, env)
            if right is not True and right is not False:
                raise KalangError("and needs true or false", line)
            return right
        if op == "or":
            left = eval_node(left_node, env)
            if left is not True and left is not False:
                raise KalangError("or needs true or false", line)
            if left is True:
                return True
            right = eval_node(right_node, env)
            if right is not True and right is not False:
                raise KalangError("or needs true or false", line)
            return right
        left = eval_node(left_node, env)
        right = eval_node(right_node, env)
        return eval_binary(op, left, right, line)
    raise KalangError(f"internal: unknown node {kind}", node[-1] if node else None)

def eval_binary(op, left, right, line):
    if op == "=":
        return strict_equal(left, right)
    if op == "++":
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        if isinstance(left, list) and isinstance(right, list):
            return left + right
        raise KalangError(f"++ needs two strings or two lists, got "
                          f"{type_name(left)} and {type_name(right)}", line)
    if op in ("<", ">", "<=", ">="):
        if type(left) is not type(right) or type(left) not in (int, float, str):
            raise KalangError(f"cannot compare {type_name(left)} and {type_name(right)}", line)
        if op == "<": return left < right
        if op == ">": return left > right
        if op == "<=": return left <= right
        return left >= right
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (left, right)):
        raise KalangError(f"{op} needs numbers, got {type_name(left)} and {type_name(right)}", line)
    try:
        if op == "+": return left + right
        if op == "-": return left - right
        if op == "*": return left * right
        if op == "/": return left / right
        if op == "//": return left // right
        if op == "%": return left % right
    except ZeroDivisionError:
        raise KalangError("division by zero", line)
    raise KalangError(f"unknown operator {op}", line)

# ---------------- built-ins ----------------
def _need(value, kinds, what, line):
    if type_name(value) not in kinds:
        raise KalangError(f"{what} needs {' or '.join(kinds)}, got {type_name(value)}", line)
    return value

def b_kana(args, line, env):
    print(show(args[0]))
    return NAP

def b_ask(args, line, env):
    _need(args[0], ("string",), "ask", line)
    try:
        return input(args[0])
    except EOFError:
        return ""

def b_read(args, line, env):
    _need(args[0], ("string",), "read", line)
    try:
        with open(args[0], encoding="utf-8") as f:
            return Tagged("ok", f.read())
    except OSError as e:
        return Tagged("err", str(e))

def b_write(args, line, env):
    _need(args[0], ("string",), "write", line)
    _need(args[1], ("string",), "write", line)
    try:
        with open(args[0], "w", encoding="utf-8") as f:
            f.write(args[1])
        return Tagged("ok", NAP)
    except OSError as e:
        return Tagged("err", str(e))

def b_env(args, line, env):
    _need(args[0], ("string",), "env", line)
    if args[0] in os.environ:
        return Tagged("ok", os.environ[args[0]])
    return Tagged("err", f"no such environment variable: {args[0]}")

def b_now(args, line, env):
    now = datetime.datetime.now()
    return {"year": now.year, "month": now.month, "day": now.day,
            "hour": now.hour, "minute": now.minute, "second": now.second}

def b_rand(args, line, env):
    _need(args[0], ("int",), "rand", line)
    if args[0] <= 0:
        raise KalangError("rand needs a positive integer", line)
    return random.randrange(args[0])

def b_sleep(args, line, env):
    value = args[0]
    if isinstance(value, Duration):
        time.sleep(value.seconds)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        time.sleep(value)
    else:
        raise KalangError("sleep needs a duration like 1s or 500ms", line)
    return NAP

def b_sort(args, line, env):
    xs = _need(args[0], ("list",), "sort", line)
    kinds = {type_name(x) for x in xs}
    if len(kinds) > 1 or (kinds and kinds.pop() not in ("int", "float", "string", "bool")):
        raise KalangError("sort needs a list of one comparable type", line)
    return sorted(xs)

def b_sort_by(args, line, env):
    func, xs = args
    _need(xs, ("list",), "sort_by", line)
    return sorted(xs, key=lambda x: _sort_key(apply_function(func, [x], {}, env, line)))

def _sort_key(v):
    return (type_name(v), v if isinstance(v, (int, float, str, bool)) else show(v))

BUILTINS = {name: Builtin(name, params, func) for name, params, func in [
    ("kana", ["value"], b_kana),
    ("ask", ["prompt"], b_ask),
    ("read", ["path"], b_read),
    ("write", ["path", "text"], b_write),
    ("env", ["name"], b_env),
    ("now", [], b_now),
    ("rand", ["n"], b_rand),
    ("sleep", ["duration"], b_sleep),
    ("chars", ["s"], lambda a, l, e: list(_need(a[0], ("string",), "chars", l))),
    ("contains", ["s", "sub"], lambda a, l, e: _need(a[1], ("string",), "contains", l) in _need(a[0], ("string",), "contains", l)),
    ("split", ["s", "sep"], lambda a, l, e: _need(a[0], ("string",), "split", l).split(_need(a[1], ("string",), "split", l))),
    ("trim", ["s"], lambda a, l, e: _need(a[0], ("string",), "trim", l).strip()),
    ("bytes", ["s"], lambda a, l, e: list(_need(a[0], ("string",), "bytes", l).encode("utf-8"))),
    ("join", ["sep", "xs"], lambda a, l, e: _need(a[0], ("string",), "join", l).join(
        _need(x, ("string",), "join", l) for x in _need(a[1], ("list",), "join", l))),
    ("len", ["x"], lambda a, l, e: len(a[0].encode("utf-8"))
        if isinstance(a[0], str) and e.module and e.module.presets.get("string_index") == "byte"
        else len(_need(a[0], ("string", "list", "dict"), "len", l))),
    ("num", ["s"], lambda a, l, e: _parse_num(a[0], l)),
    ("text", ["x"], lambda a, l, e: show(a[0])),
    ("kind", ["x"], lambda a, l, e: type_name(a[0])),
    ("keys", ["d"], lambda a, l, e: list(_need(a[0], ("dict",), "keys", l).keys())),
    ("has", ["d", "key"], lambda a, l, e: a[1] in _need(a[0], ("dict",), "has", l)),
    ("push", ["xs", "x"], lambda a, l, e: (_need(a[0], ("list",), "push", l).append(a[1]), NAP)[1]),
    ("slice", ["x", "start", "end"], lambda a, l, e: _slice(a, l)),
    ("sort", ["xs"], b_sort),
    ("sort_by", ["f", "xs"], b_sort_by),
    ("ok", ["value"], lambda a, l, e: Tagged("ok", a[0])),
    ("err", ["value"], lambda a, l, e: Tagged("err", a[0])),
]}

def _slice(a, line):
    x, start, end = a
    _need(x, ("string", "list"), "slice", line)
    _need(start, ("int",), "slice", line)
    _need(end, ("int",), "slice", line)
    return x[start:end]

def _parse_num(s, line):
    _need(s, ("string",), "num", line)
    try:
        return Tagged("ok", int(s))
    except ValueError:
        try:
            return Tagged("ok", float(s))
        except ValueError:
            return Tagged("err", f"not a number: {s}")

STDLIB_SOURCE = """
# kalang standard library, written in kalang (seed copy)
map
  f [] ~> []
  f x:xs ~> [f x] ++ map f xs

filter
  f [] ~> []
  f x:xs ~> if f x then [x] ++ filter f xs else filter f xs

fold
  f acc [] ~> acc
  f acc x:xs ~> fold f (f acc x) xs

sum
  [] ~> 0
  x:xs ~> x + sum xs

product
  [] ~> 1
  x:xs ~> x * product xs

_reverse_acc
  acc [] ~> acc
  acc x:xs ~> _reverse_acc ([x] ++ acc) xs

reverse xs ~> _reverse_acc [] xs

any
  f [] ~> false
  f x:xs ~> f x or any f xs

all
  f [] ~> true
  f x:xs ~> f x and all f xs
"""

# ---------------- interpreter / modules ----------------
class Interpreter:
    def __init__(self):
        self.cache = {}
        self.loading = []
        self.stdlib_globals = None

    def stdlib(self):
        if self.stdlib_globals is None:
            self.stdlib_globals = {}      # guard against re-entry
            module = Module("_stdlib")
            self.process_items(module, parse_program(STDLIB_SOURCE),
                               include_stdlib=False)
            self.stdlib_globals = module.globals
        return self.stdlib_globals

    def load_file(self, path):
        apath = os.path.abspath(path)
        if apath in self.cache:
            return self.cache[apath]
        if apath in self.loading:
            raise KalangError(f"circular use: {path}")
        if not os.path.exists(apath):
            raise KalangError(f"no such file: {path}")
        name = os.path.splitext(os.path.basename(apath))[0]
        module = Module(name, apath)
        self.cache[apath] = module
        self.loading.append(apath)
        try:
            with open(apath, encoding="utf-8") as f:
                src = f.read()
            self.process_items(module, parse_program(src))
        finally:
            self.loading.pop()
        return module

    def process_items(self, module, items, repl=False, include_stdlib=True):
        if include_stdlib:
            for name, value in self.stdlib().items():
                module.globals.setdefault(name, value)
        results = []
        # uses and presets first, then definitions, then constants/tests
        for item in items:
            if item[0] == "preset":
                module.presets[item[1]] = item[2]
            elif item[0] == "use":
                base = os.path.dirname(module.path) if module.path else os.getcwd()
                sub = self.load_file(os.path.join(base, item[1]))
                module.namespaces[sub.name] = sub
        for item in items:
            if item[0] == "def":
                _, name, rules, ann, _line = item
                module.globals[name] = Function(name, rules, module, ann)
        env = Env({}, None, module)
        for item in items:
            if item[0] == "const":
                _, pattern, expr, line = item
                value = eval_node(expr, env)
                bindings = {}
                if not match_pattern(pattern, value, bindings):
                    raise KalangError(f"pattern does not match {show_quoted(value)}", line)
                module.globals.update(bindings)
            elif item[0] == "test":
                module.tests.append((item[1], item[2], item[3]))
            elif item[0] == "expr":
                results.append(eval_node(item[1], env))
        return results

    def run_main(self, module, argv):
        main = module.globals.get("main")
        if not isinstance(main, Function):
            raise KalangError("no main function")
        env = Env({}, None, module)
        try:
            result = apply_function(main, [argv], {}, env, None)
        except ErrPropagate as e:
            raise KalangError(f"error: {show(e.value)}")
        if isinstance(result, int) and not isinstance(result, bool):
            return result
        return 0

    def run_tests(self, module):
        env = Env({}, None, module)
        failed = 0
        for name, expr, line in module.tests:
            try:
                result = eval_node(expr, env)
                if result is True:
                    print(f"ok {name}")
                else:
                    failed += 1
                    print(f"FAIL {name}: got {show(result)}")
            except (KalangError, ErrPropagate) as e:
                failed += 1
                msg = e.render() if isinstance(e, KalangError) else f"kalang: error: {show(e.value)}"
                print(f"FAIL {name}: {msg}")
        print(f"{len(module.tests) - failed}/{len(module.tests)} tests passed")
        return 1 if failed else 0

# ---------------- toolchain: fmt / doc / build ----------------
def _is_top_level_start(text):
    return bool(re.match(r"(preset|use|test)\b", text)
                or re.match(r"[A-Za-z_][A-Za-z0-9_]*\s*:", text)
                or re.match(r"[A-Za-z_][A-Za-z0-9_]*(\s+[^=~].*)?\s*~>", text)
                or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text)
                or re.match(r"[A-Za-z_][A-Za-z0-9_]*\s*=[^=]", text)
                or re.match(r"\[.*\]\s*=", text)
                or re.match(r"\{.*\}\s*=", text))

def fmt_source(src):
    """Normalize indentation to 2-space levels, collapse blank lines,
    align rule arrows within a group, blank line between definitions.
    Triple-quoted string contents are left untouched."""
    parse_program(src)          # refuse to format what does not parse
    raw = src.split("\n")
    out = []                    # (indent_level, text, kind)
    stack = []                  # original indents, increasing
    in_triple = False
    pending_blank = False
    for ln in raw:
        expanded = ln.expandtabs(2).rstrip()
        if in_triple:
            out.append((None, expanded, "raw"))
            if expanded.count('"""') % 2 == 1:
                in_triple = False
            continue
        stripped = expanded.strip()
        if not stripped:
            pending_blank = True
            continue
        orig_indent = len(expanded) - len(expanded.lstrip(" "))
        while stack and stack[-1] > orig_indent:
            stack.pop()
        if not stack or stack[-1] < orig_indent:
            stack.append(orig_indent)
        level = len(stack) - 1
        if stripped.startswith("#"):
            kind = "doc" if stripped.startswith("##") else "comment"
            # comments attach to what follows; keep current level, but a
            # comment at column 0 before a definition stays at column 0
            if orig_indent == 0:
                level = 0
            if pending_blank and out and out[-1][2] not in ("blank",):
                out.append((0, "", "blank"))
            pending_blank = False
            out.append((level, stripped, kind))
            continue
        # blank line between top-level definitions
        if level == 0 and out and out[-1][2] not in ("blank", "doc", "comment") \
                and _is_top_level_start(stripped):
            out.append((0, "", "blank"))
        elif pending_blank and out and out[-1][2] != "blank":
            out.append((0, "", "blank"))
        pending_blank = False
        text = re.sub(r"^([A-Za-z_][A-Za-z0-9_]*)\s+:", r"\1:", stripped)
        out.append((level, text, "code"))
        if text.count('"""') % 2 == 1:
            in_triple = True
    # align ~> arrows in consecutive rule lines at the same level
    i = 0
    while i < len(out):
        level, text, kind = out[i]
        if kind == "code" and level and level >= 1 and " ~> " in text:
            j = i
            group = []
            while j < len(out) and out[j][2] == "code" and out[j][0] == level \
                    and " ~> " in out[j][1]:
                group.append(j); j += 1
            if len(group) > 1:
                width = max(len(out[g][1].split(" ~> ", 1)[0]) for g in group)
                if width <= 40:
                    for g in group:
                        left, right = out[g][1].split(" ~> ", 1)
                        out[g] = (out[g][0], left.ljust(width) + " ~> " + right, "code")
            i = j
        else:
            i += 1
    lines = []
    for level, text, kind in out:
        if kind == "blank":
            lines.append("")
        elif kind == "raw":
            lines.append(text)
        else:
            lines.append("  " * level + text)
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"

def fmt_file(path):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    text = fmt_source(src)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text != src

def doc_source(src, module_name):
    """Markdown docs from ## doc comments preceding definitions."""
    items = parse_program(src)
    docs = {}                   # name -> [doc lines]
    pending = []
    for ln in src.split("\n"):
        stripped = ln.strip()
        if stripped.startswith("##"):
            pending.append(stripped[2:].strip())
        elif stripped.startswith("#") or not stripped:
            if not stripped:
                pending = []
        else:
            m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", stripped)
            if m and pending:
                docs.setdefault(m.group(1), pending)
            pending = []
    out = [f"# {module_name}", ""]
    seen = set()
    for item in items:
        if item[0] == "def":
            _, name, rules, ann, _line = item
            if name in seen or name.startswith("_"):
                continue
            seen.add(name)
            out.append(f"## {name}")
            out.append("")
            if ann:
                out.append(f"`{name}: {' '.join(ann[1])} ~> {ann[2]}`")
                out.append("")
            sigs = []
            for params, guard, _body, _l in rules:
                parts = []
                for pat, default in params:
                    parts.append(_pattern_text(pat))
                sig = name + (" " + " ".join(parts) if parts else "")
                if guard is not None:
                    sig += " | ..."
                sigs.append(sig + " ~> ...")
            out.append("```kalang")
            out.extend(sigs)
            out.append("```")
            out.append("")
            for line in docs.get(name, []):
                out.append(line)
            if docs.get(name):
                out.append("")
        elif item[0] == "test":
            out.append(f"- test: {item[1]}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"

def _pattern_text(pat):
    kind = pat[0]
    if kind == "pvar": return pat[1]
    if kind == "pwild": return "_"
    if kind == "plit": return show_quoted(pat[1]) if isinstance(pat[1], str) else show(pat[1])
    if kind == "prange": return f"{pat[1]}..{pat[2]}"
    if kind == "plist": return "[" + " ".join(_pattern_text(p) for p in pat[1]) + "]"
    if kind == "pcons": return f"{_pattern_text(pat[1])}:{_pattern_text(pat[2])}"
    if kind == "pdict":
        return "{" + " ".join(f'"{k}" {_pattern_text(p)}' for k, p in pat[1]) + "}"
    if kind == "pstrhead": return f"{_pattern_text(pat[1])} ++ {_pattern_text(pat[2])}"
    if kind == "ptag": return f"{pat[1]} {_pattern_text(pat[2])}"
    return "_"

def doc_file(path, output=None):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    name = os.path.splitext(os.path.basename(path))[0]
    text = doc_source(src, name)
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(text)
    return text

def build_file(path, output=None):
    """Bundle the interpreter and the program (plus sibling .kalang
    modules) into one executable Python script."""
    import base64, io, zipfile
    program_dir = os.path.dirname(os.path.abspath(path))
    program_rel = os.path.basename(path)
    files = {}
    for root, _dirs, names in os.walk(program_dir):
        for name in names:
            if name.endswith(".kalang"):
                full = os.path.join(root, name)
                rel = os.path.relpath(full, program_dir)
                with open(full, "rb") as f:
                    files[rel] = f.read()
    if program_rel not in files:
        raise KalangError(f"no such file: {path}")
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        interp_src = f.read()
    # strip the __main__ guard; the bundle calls main() itself
    interp_src = interp_src.rsplit('\nif __name__ == "__main__":', 1)[0]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, data in sorted(files.items()):
            z.writestr(rel, data)
    bundle = base64.b85encode(buf.getvalue()).decode()
    chunks = "\n".join(bundle[i:i+76] for i in range(0, len(bundle), 76))
    script = f"""#!/usr/bin/env python3
# built by kalang build from {program_rel}; single-file bundle
import base64, io, os, sys, tempfile, zipfile
_BUNDLE = (
{chr(10).join('    "' + c + '"' for c in chunks.split(chr(10)))}
)
{interp_src}
def _bundled_main():
    tmp = tempfile.mkdtemp(prefix="kalang-build-")
    with zipfile.ZipFile(io.BytesIO(base64.b85decode(_BUNDLE))) as z:
        z.extractall(tmp)
    program = os.path.join(tmp, {program_rel!r})
    return main([sys.argv[0], program] + sys.argv[1:])
if __name__ == "__main__":
    sys.exit(_bundled_main())
"""
    if output is None:
        output = os.path.splitext(program_rel)[0]
    with open(output, "w", encoding="utf-8") as f:
        f.write(script)
    os.chmod(output, 0o755)
    return output

# ---------------- REPL ----------------
def repl(interp):
    module = Module("_repl")
    for name, value in interp.stdlib().items():
        module.globals.setdefault(name, value)
    print("kalang REPL, Ctrl-D to quit")
    while True:
        try:
            first = input("kalang> ")
        except EOFError:
            print()
            return 0
        if not first.strip():
            continue
        chunk = [first]
        # collect indented continuation lines only when the entry needs
        # them: a bare group header, an annotation, or a block after ~>
        needs_more = (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", first.strip())
                      or first.rstrip().endswith("~>")
                      or " : " in first)
        while needs_more:
            try:
                nxt = input("...> ")
            except EOFError:
                nxt = ""
            if nxt.strip() == "":
                break
            chunk.append(nxt)
            if not (nxt.startswith(" ") or nxt.startswith("\t")):
                break
        src = "\n".join(chunk)
        try:
            items = parse_program(src, allow_expr=True,
                                  known_names=set(module.globals) | set(BUILTINS))
            results = interp.process_items(module, items, repl=True)
            for result in results:
                if result is not NAP:
                    print(show(result))
        except KalangError as e:
            print(e.render(), file=sys.stderr)
        except ErrPropagate as e:
            print(f"kalang: error: {show(e.value)}", file=sys.stderr)
        except RecursionError:
            print("kalang: recursion too deep", file=sys.stderr)


def compile_with_kalang_compiler(path, output, emit_c):
    """Compile via compiler.kalang (the compiler written in kalang),
    run on this seed, then gcc. The native compiler binary produced
    by compiling compiler.kalang needs neither seed nor Python."""
    import subprocess, tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    compiler_kalang = os.path.join(here, "compiler.kalang")
    runtime_c = os.path.join(here, "runtime.c")
    if not os.path.exists(compiler_kalang) or not os.path.exists(runtime_c):
        raise KalangError(
            "compiler.kalang/runtime.c not found next to kalang.py")
    if output is None:
        output = os.path.splitext(os.path.basename(path))[0]
    c_path = emit_c
    tmp_c = None
    if c_path is None:
        fd, tmp_c = tempfile.mkstemp(suffix=".c")
        os.close(fd)
        c_path = tmp_c
    try:
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), compiler_kalang,
             path, "--emit-c", c_path, "--runtime", runtime_c],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise KalangError(
                (result.stdout + result.stderr).strip()
                or "kalang compiler failed")
        result = subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-o", output, c_path, "-lm"],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise KalangError(
                f"C compilation failed:\n{result.stderr.strip()}")
    finally:
        if tmp_c:
            os.unlink(tmp_c)
    return output

def main(argv):
    interp = Interpreter()
    try:
        if len(argv) < 2:
            return repl(interp)
        if argv[1] in ("-h", "--help", "help"):
            print("usage: kalang [file.kalang [args...]]")
            print("       kalang test file.kalang")
            print("       kalang fmt file.kalang")
            print("       kalang doc file.kalang [output.md]")
            print("       kalang build file.kalang [-o output]")
            print("       kalang compile file.kalang [-o output] [--emit-c file.c] [--kalang-compiler]")
            print("       kalang            (REPL)")
            return 0
        if argv[1] == "test":
            if len(argv) < 3:
                raise KalangError("usage: kalang test file.kalang")
            return interp.run_tests(interp.load_file(argv[2]))
        if argv[1] == "fmt":
            if len(argv) < 3:
                raise KalangError("usage: kalang fmt file.kalang")
            fmt_file(argv[2])
            return 0
        if argv[1] == "doc":
            if len(argv) < 3:
                raise KalangError("usage: kalang doc file.kalang [output.md]")
            text = doc_file(argv[2], argv[3] if len(argv) > 3 else None)
            if len(argv) <= 3:
                print(text, end="")
            return 0
        if argv[1] == "build":
            if len(argv) < 3:
                raise KalangError("usage: kalang build file.kalang [-o output]")
            output = None
            if "-o" in argv:
                output = argv[argv.index("-o") + 1]
            built = build_file(argv[2], output)
            print(f"built {built}")
            return 0
        if argv[1] == "compile":
            if len(argv) < 3:
                raise KalangError(
                    "usage: kalang compile file.kalang [-o output] "
                    "[--emit-c file.c] [--kalang-compiler]")
            output = None
            emit_c = None
            kalang_compiler = False
            rest = argv[3:]
            i = 0
            while i < len(rest):
                if rest[i] == "-o" and i + 1 < len(rest):
                    output = rest[i + 1]; i += 2
                elif rest[i] == "--emit-c" and i + 1 < len(rest):
                    emit_c = rest[i + 1]; i += 2
                elif rest[i] == "--kalang-compiler":
                    kalang_compiler = True; i += 1
                else:
                    raise KalangError(f"unknown compile argument: {rest[i]}")
            # the compiler lives next to this file; the seed itself
            # needs Python 3, the compiled program does not
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            try:
                import compiler as py_compiler
            except ImportError:
                raise KalangError(
                    "compiler.py not found next to kalang.py")
            if kalang_compiler:
                built = compile_with_kalang_compiler(argv[2], output, emit_c)
            else:
                built = py_compiler.compile_file(argv[2], output, emit_c)
            print(f"compiled {built}")
            return 0
        module = interp.load_file(argv[1])
        return interp.run_main(module, argv[2:])
    except KalangError as e:
        print(e.render(), file=sys.stderr)
        return 1
    except RecursionError:
        print("kalang: recursion too deep", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main(sys.argv))
