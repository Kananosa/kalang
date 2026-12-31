#!/usr/bin/env python3
"""kalang compiler: kalang -> C -> native executable.

This stage is written in Python and reuses the seed parser from
kalang.py, but the programs it produces are native binaries that do
not need Python at run time. The generated C file is the runtime
(runtime.c) followed by generated code, so a future kalang-written
compiler only has to emit the same generated-code section.

Usage:
    ./compiler.py examples/hello.kalang -o hello
    ./kalang.py compile examples/hello.kalang -o hello
    ./compiler.py examples/hello.kalang -o hello --emit-c hello.c
"""
import difflib
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kalang as seed
from kalang import KalangError, parse_program

BUILTIN_NAMES = set(seed.BUILTINS)


def pattern_names_ordered(pat):
    """Pattern variable names in traversal order (deterministic,
    unlike a set), matching compiler.kalang."""
    out = []

    def add(name):
        if name not in out:
            out.append(name)

    def walk(p):
        kind = p[0]
        if kind == "pvar":
            add(p[1])
        elif kind == "plist":
            for sub in p[1]:
                walk(sub)
        elif kind == "pcons":
            walk(p[1]); walk(p[2])
        elif kind == "pdict":
            for _key, sub in p[1]:
                walk(sub)
        elif kind in ("pstrhead", "ptag"):
            walk(p[2])

    walk(pat)
    return out


def c_string(s):
    out = []
    for b in s.encode("utf-8"):
        c = chr(b)
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        elif c == "\r":
            out.append("\\r")
        elif 32 <= b < 127:
            out.append(c)
        else:
            out.append("\\%03o" % b)
    return '"' + "".join(out) + '"'


def c_float(f):
    if f != f:
        return "NAN"
    if f == float("inf"):
        return "INFINITY"
    if f == float("-inf"):
        return "-INFINITY"
    r = repr(f)
    return r


class ModuleInfo:
    def __init__(self, idx, name, path, items):
        self.idx = idx
        self.name = name
        self.path = path
        self.items = items
        self.presets = {}
        self.namespaces = {}
        self.defs = {}          # name -> item (last definition wins)
        self.consts = []        # const items in source order
        self.tests = []
        self.global_names = set()
        for item in items:
            if item[0] == "preset":
                self.presets[item[1]] = item[2]
            elif item[0] == "def":
                self.defs[item[1]] = item
            elif item[0] == "const":
                self.consts.append(item)
            elif item[0] == "test":
                self.tests.append(item)

    @property
    def byte_mode(self):
        return 1 if self.presets.get("string_index") == "byte" else 0

    def global_cname(self, name):
        return f"g_m{self.idx}_{name}"


class Compiler:
    def __init__(self, entry_path):
        self.entry_path = os.path.abspath(entry_path)
        self.modules = []           # post-order, stdlib first
        self.cache = {}
        self.loading = []
        self.stdlib = None
        self.entry = None
        self.prelude = []           # static metadata arrays
        self.prototypes = []
        self.functions = []         # generated C function bodies
        self.used_builtins = set()  # (module idx, name)
        self.temp_counter = 0
        self.lambda_counter = 0
        self.label_counter = 0
        # codegen context
        self.module = None
        self.scopes = []            # list of dict name -> C expression

    # ---------------- module loading ----------------
    def load_stdlib(self):
        items = parse_program(seed.STDLIB_SOURCE)
        module = ModuleInfo(0, "_stdlib", None, items)
        module.global_names = set(module.defs)
        self.stdlib = module
        self.modules.append(module)
        return module

    def load_module(self, path):
        apath = os.path.abspath(path)
        if apath in self.cache:
            return self.cache[apath]
        if apath in self.loading:
            raise KalangError(f"circular use: {path}")
        if not os.path.exists(apath):
            raise KalangError(f"no such file: {path}")
        with open(apath, encoding="utf-8") as f:
            src = f.read()
        name = os.path.splitext(os.path.basename(apath))[0]
        module = ModuleInfo(len(self.modules), name, apath, parse_program(src))
        self.cache[apath] = module
        self.loading.append(apath)
        try:
            for item in module.items:
                if item[0] == "use":
                    base = os.path.dirname(apath)
                    sub = self.load_module(os.path.join(base, item[1]))
                    module.namespaces[sub.name] = sub
        finally:
            self.loading.pop()
        module.idx = len(self.modules)
        self.modules.append(module)
        const_names = set()
        for item in module.consts:
            const_names.update(pattern_names_ordered(item[1]))
        module.global_names = (set(module.defs) | const_names
                               | set(self.stdlib.defs))
        return module

    # ---------------- helpers ----------------
    def temp(self):
        self.temp_counter += 1
        return f"_t{self.temp_counter}"

    def label(self):
        self.label_counter += 1
        return f"_next{self.label_counter}"

    def resolve_global(self, name):
        """C expression for a module global / stdlib / builtin, or None."""
        module = self.module
        if name in module.defs or name in self.const_names(module):
            return f"k_bound({module.global_cname(name)}, {c_string(name)}, LINE)"
        if name in self.stdlib.defs:
            return (f"k_bound({self.stdlib.global_cname(name)}, "
                    f"{c_string(name)}, LINE)")
        if name in BUILTIN_NAMES:
            self.used_builtins.add((module.idx, name))
            return f"g_b_m{module.idx}_{name}"
        return None

    _const_names_cache = {}

    def const_names(self, module):
        if module.idx not in self._const_names_cache:
            names = set()
            for item in module.consts:
                names.update(pattern_names_ordered(item[1]))
            self._const_names_cache[module.idx] = names
        return self._const_names_cache[module.idx]

    def lookup_scope(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def unbound(self, name, line):
        candidates = list(self.module.global_names) + list(BUILTIN_NAMES)
        near = difflib.get_close_matches(name, candidates, n=1, cutoff=0.6)
        hint = f", did you mean {near[0]}?" if near else ""
        raise KalangError(f"unbound name: {name}{hint}", line)

    # ---------------- free variables ----------------
    def free_vars(self, node, bound):
        out = []

        def add(names):
            for n in names:
                if n not in out:
                    out.append(n)

        kind = node[0]
        if kind == "var":
            if node[1] not in bound:
                add([node[1]])
        elif kind == "lambda":
            params = {p[0][1] for p in node[1]}
            add(self.free_vars(node[2], bound | params))
        elif kind == "block":
            inner = set(bound)
            for stmt in node[1]:
                if stmt[0] == "bind":
                    add(self.free_vars(stmt[2], inner))
                    inner.update(pattern_names_ordered(stmt[1]))
                elif stmt[0] == "mutate":
                    add(self.free_vars(stmt[1], inner))
                    add(self.free_vars(stmt[2], inner))
                    add(self.free_vars(stmt[3], inner))
                else:
                    add(self.free_vars(stmt[1], inner))
        elif kind == "call":
            add(self.free_vars(node[1], bound))
            for a in node[2]:
                add(self.free_vars(a, bound))
            for v in node[3].values():
                add(self.free_vars(v, bound))
        elif kind == "pipe":
            add(self.free_vars(node[1], bound))
            add(self.free_vars(node[2], bound))
        elif kind == "interp":
            for part_kind, part in node[1]:
                if part_kind == "expr":
                    add(self.free_vars(part, bound))
        elif kind == "list":
            for e in node[1]:
                add(self.free_vars(e, bound))
        elif kind == "dict":
            for k, v in node[1]:
                add(self.free_vars(k, bound))
                add(self.free_vars(v, bound))
        elif kind in ("range", "index"):
            add(self.free_vars(node[1], bound))
            add(self.free_vars(node[2], bound))
        elif kind == "bin":
            add(self.free_vars(node[2], bound))
            add(self.free_vars(node[3], bound))
        elif kind == "un":
            add(self.free_vars(node[2], bound))
        elif kind == "if":
            for sub in node[1:4]:
                add(self.free_vars(sub, bound))
        elif kind == "propagate":
            add(self.free_vars(node[1], bound))
        # lit, member: no free variables
        return out

    # ---------------- literals ----------------
    def literal_expr(self, value, line):
        if value is seed.NAP:
            return "k_nap()"
        if value is True:
            return "k_bool(1)"
        if value is False:
            return "k_bool(0)"
        if isinstance(value, seed.Duration):
            return f"k_duration({c_float(value.seconds)})"
        if isinstance(value, int):
            return self.int_expr(value, line)
        if isinstance(value, float):
            return f"k_float({c_float(value)})"
        if isinstance(value, str):
            return f"k_string_n({c_string(value)}, {len(value.encode('utf-8'))})"
        raise KalangError(f"cannot compile literal {value!r}", line)

    def int_expr(self, value, line):
        if value == -(2 ** 63):
            return "k_int(INT64_MIN)"
        if not (-(2 ** 63) <= value < 2 ** 63):
            raise KalangError(
                "integer literal out of range for compiled code "
                "(compiled ints are 64-bit)", line)
        return f"k_int({value}LL)"

    def literal_init(self, value, line):
        """Static Value initializer, for default parameter values."""
        if value is seed.NAP:
            return "{K_NAP, 0, 0, NULL}"
        if value is True:
            return "{K_BOOL, 1, 0, NULL}"
        if value is False:
            return "{K_BOOL, 0, 0, NULL}"
        if isinstance(value, int):
            if not (-(2 ** 63) <= value < 2 ** 63):
                raise KalangError("default value out of range", line)
            if value == -(2 ** 63):
                return "{K_INT, INT64_MIN, 0, NULL}"
            return "{K_INT, %dLL, 0, NULL}" % value
        if isinstance(value, float):
            return "{K_FLOAT, 0, %s, NULL}" % c_float(value)
        if isinstance(value, str):
            data = value.encode("utf-8")
            name = f"_defstr{self.temp_counter}"
            self.temp_counter += 1
            ascii_flag = 1 if all(b < 128 for b in data) else 0
            self.prelude.append(
                f"static const struct {{ size_t len; int ascii; "
                f"char data[{len(data) + 1}]; }} {name} = "
                f"{{ {len(data)}, {ascii_flag}, {c_string(value)} }};")
            return "{K_STRING, 0, 0, (void *)&%s}" % name
        raise KalangError("unsupported default value", line)

    # ---------------- pattern matching ----------------
    def emit_match(self, pat, value_expr, var_map, bound, fail_stmt, line):
        """Statements matching pat against value_expr.

        var_map: pattern name -> C variable to assign.
        bound: names already bound in this match (repeated variables
        must be strictly equal, as in the seed).
        fail_stmt: C statement executed on mismatch.
        """
        t = self.temp()
        stmts = [f"Value {t} = {value_expr};"]
        kind = pat[0]
        if kind == "pwild":
            pass
        elif kind == "pvar":
            name = pat[1]
            if name in bound:
                stmts.append(
                    f"if (!k_strict_equal({var_map[name]}, {t})) {{ {fail_stmt} }}")
            else:
                bound.add(name)
                stmts.append(f"{var_map[name]} = {t};")
        elif kind == "plit":
            stmts.append(
                f"if (!k_strict_equal({t}, {self.literal_expr(pat[1], line)})) "
                f"{{ {fail_stmt} }}")
        elif kind == "prange":
            stmts.append(
                f"if (!k_match_range({t}, {c_float(float(pat[1]))}, "
                f"{c_float(float(pat[2]))})) {{ {fail_stmt} }}")
        elif kind == "plist":
            stmts.append(
                f"if ({t}.kind != K_LIST || ((KList *){t}.ptr)->len != "
                f"{len(pat[1])}) {{ {fail_stmt} }}")
            for i, sub in enumerate(pat[1]):
                stmts += self.emit_match(
                    sub, f"((KList *){t}.ptr)->items[{i}]",
                    var_map, bound, fail_stmt, line)
        elif kind == "pcons":
            stmts.append(
                f"if ({t}.kind != K_LIST || ((KList *){t}.ptr)->len == 0) "
                f"{{ {fail_stmt} }}")
            stmts += self.emit_match(
                pat[1], f"((KList *){t}.ptr)->items[0]",
                var_map, bound, fail_stmt, line)
            stmts += self.emit_match(
                pat[2],
                f"k_list_slice_copy((KList *){t}.ptr, 1, "
                f"(long)((KList *){t}.ptr)->len)",
                var_map, bound, fail_stmt, line)
        elif kind == "pdict":
            for key, sub in pat[1]:
                out = self.temp()
                stmts.append(f"Value {out};")
                stmts.append(
                    f"if (!k_dict_get({t}, {c_string(key)}, "
                    f"{len(key.encode('utf-8'))}, &{out})) {{ {fail_stmt} }}")
                stmts += self.emit_match(sub, out, var_map, bound,
                                         fail_stmt, line)
        elif kind == "pstrhead":
            prefix = pat[1]
            if prefix[0] != "plit" or not isinstance(prefix[1], str):
                # seed: non-string head never matches
                stmts.append(f"{{ {fail_stmt} }}")
            else:
                rest = self.temp()
                stmts.append(f"Value {rest};")
                stmts.append(
                    f"if (!k_match_str_head({t}, {c_string(prefix[1])}, "
                    f"{len(prefix[1].encode('utf-8'))}, &{rest})) "
                    f"{{ {fail_stmt} }}")
                stmts += self.emit_match(pat[2], rest, var_map, bound,
                                         fail_stmt, line)
        elif kind == "ptag":
            tag = 0 if pat[1] == "ok" else 1
            stmts.append(
                f"if ({t}.kind != K_TAGGED || "
                f"((KTagged *){t}.ptr)->tag != {tag}) {{ {fail_stmt} }}")
            stmts += self.emit_match(
                pat[2], f"((KTagged *){t}.ptr)->val",
                var_map, bound, fail_stmt, line)
        else:
            raise KalangError(f"cannot compile pattern {kind}", line)
        return stmts

    # ---------------- expressions ----------------
    def seq(self, stmts, result):
        body = " ".join(stmts)
        return "({ " + body + f" {result}; }})"

    def expr(self, node, tail=False):
        kind = node[0]
        if kind == "lit":
            return self.literal_expr(node[1], node[2])
        if kind == "var":
            name, line = node[1], node[2]
            scoped = self.lookup_scope(name)
            if scoped is not None:
                return scoped
            glob = self.resolve_global(name)
            if glob is not None:
                return glob.replace("LINE", str(line))
            self.unbound(name, line)
        if kind == "member":
            _, ns, member, line = node
            module = self.module.namespaces.get(ns)
            if module is None:
                raise KalangError(f"unbound name: {ns}", line)
            if member.startswith("_"):
                raise KalangError(f"{ns}.{member} is private", line)
            if member not in module.global_names:
                near = difflib.get_close_matches(
                    member, list(module.global_names), n=1, cutoff=0.6)
                hint = f", did you mean {ns}.{near[0]}?" if near else ""
                raise KalangError(f"unbound name: {ns}.{member}{hint}", line)
            if member in module.defs or member in self.const_names(module):
                return (f"k_bound({module.global_cname(member)}, "
                        f"{c_string(ns + '.' + member)}, {line})")
            # stdlib name reached through a namespace
            return (f"k_bound({self.stdlib.global_cname(member)}, "
                    f"{c_string(ns + '.' + member)}, {line})")
        if kind == "interp":
            stmts, parts = [], []
            for part_kind, part in node[1]:
                t = self.temp()
                if part_kind == "text":
                    stmts.append(f"Value {t} = {self.literal_expr(part, 0)};")
                else:
                    stmts.append(
                        f"Value {t} = k_string(k_show({self.expr(part)}));")
                parts.append(t)
            if not parts:
                return 'k_string_n("", 0)'
            result = parts[0]
            for part in parts[1:]:
                result = f"k_string_concat({result}, {part})"
            return self.seq(stmts, result)
        if kind == "list":
            stmts, elems = [], []
            for e in node[1]:
                t = self.temp()
                stmts.append(f"Value {t} = {self.expr(e)};")
                elems.append(t)
            arr = self.temp()
            stmts.append(
                f"Value {arr}[] = {{{', '.join(elems) if elems else 'k_nap()'}}};")
            return self.seq(stmts, f"k_list_from({arr}, {len(elems)})")
        if kind == "dict":
            stmts, keys, vals = [], [], []
            for k_node, v_node in node[1]:
                kt, vt = self.temp(), self.temp()
                stmts.append(f"Value {kt} = {self.expr(k_node)};")
                stmts.append(f"Value {vt} = {self.expr(v_node)};")
                keys.append(kt); vals.append(vt)
            ka, va = self.temp(), self.temp()
            stmts.append(
                f"Value {ka}[] = {{{', '.join(keys) if keys else 'k_nap()'}}};")
            stmts.append(
                f"Value {va}[] = {{{', '.join(vals) if vals else 'k_nap()'}}};")
            return self.seq(
                stmts, f"k_dict_from({ka}, {va}, {len(keys)}, {node[2]})")
        if kind == "range":
            lt, ht = self.temp(), self.temp()
            return self.seq(
                [f"Value {lt} = {self.expr(node[1])};",
                 f"Value {ht} = {self.expr(node[2])};"],
                f"k_range({lt}, {ht}, {node[3]})")
        if kind == "lambda":
            return self.lambda_expr(node)
        if kind == "if":
            _, cond, yes, no, line = node
            ct = self.temp()
            return self.seq(
                [f"Value {ct} = {self.expr(cond)};",
                 f"if ({ct}.kind != K_BOOL) k_error({line}, "
                 f"\"if condition must be true or false\");"],
                f"({ct}.i ? {self.expr(yes, tail=tail)} "
                f": {self.expr(no, tail=tail)})")
        if kind == "block":
            return self.block_expr(node, tail=tail)
        if kind == "call":
            return self.call_expr(node[1], node[2], node[3], node[4], tail)
        if kind == "pipe":
            _, lhs, rhs, line = node
            if rhs[0] == "call":
                return self.call_expr(rhs[1], rhs[2], rhs[3], line, tail,
                                      piped=lhs)
            return self.call_expr(rhs, [], {}, line, tail, piped=lhs,
                                  pipe_only=True)
        if kind == "propagate":
            t = self.temp()
            return self.seq([f"Value {t} = {self.expr(node[1])};"],
                            f"k_propagate({t}, {node[2]})")
        if kind == "index":
            ot, kt = self.temp(), self.temp()
            return self.seq(
                [f"Value {ot} = {self.expr(node[1])};",
                 f"Value {kt} = {self.expr(node[2])};"],
                f"k_index({ot}, {kt}, {self.module.byte_mode}, {node[3]})")
        if kind == "un":
            _, op, sub, line = node
            if op == "not":
                t = self.temp()
                return self.seq(
                    [f"Value {t} = {self.expr(sub)};"],
                    f"k_bool(!k_need_bool({t}, \"not\", {line}))")
            if sub[0] == "lit" and isinstance(sub[1], int) \
                    and not isinstance(sub[1], bool):
                return self.int_expr(-sub[1], line)
            t = self.temp()
            return self.seq([f"Value {t} = {self.expr(sub)};"],
                            f"k_negate({t}, {line})")
        if kind == "bin":
            _, op, left, right, line = node
            if op in ("and", "or"):
                lt, rt = self.temp(), self.temp()
                short = "0" if op == "and" else "1"
                return self.seq(
                    [f"Value {lt} = {self.expr(left)};",
                     f"int {rt} = k_need_bool({lt}, {c_string(op)}, {line});"],
                    f"({rt} == {short} ? k_bool({short}) : "
                    f"k_bool(k_need_bool({self.expr(right)}, "
                    f"{c_string(op)}, {line})))")
            op_map = {"+": "KOP_ADD", "-": "KOP_SUB", "*": "KOP_MUL",
                      "/": "KOP_DIV", "//": "KOP_FLOORDIV", "%": "KOP_MOD",
                      "=": "KOP_EQ", "<": "KOP_LT", ">": "KOP_GT",
                      "<=": "KOP_LE", ">=": "KOP_GE", "++": "KOP_CONCAT"}
            lt, rt = self.temp(), self.temp()
            return self.seq(
                [f"Value {lt} = {self.expr(left)};",
                 f"Value {rt} = {self.expr(right)};"],
                f"k_binary({op_map[op]}, {lt}, {rt}, {line})")
        raise KalangError(f"cannot compile node {kind}",
                          node[-1] if node else None)

    def call_expr(self, func_node, arg_nodes, kwarg_nodes, line, tail,
                  piped=None, pipe_only=False):
        stmts = []
        piped_t = None
        if piped is not None:
            piped_t = self.temp()
            stmts.append(f"Value {piped_t} = {self.expr(piped)};")
        func_t = self.temp()
        stmts.append(f"Value {func_t} = {self.expr(func_node)};")
        arg_ts = []
        if not pipe_only:
            for a in arg_nodes:
                t = self.temp()
                stmts.append(f"Value {t} = {self.expr(a)};")
                arg_ts.append(t)
        if piped_t is not None:
            arg_ts.append(piped_t)
        kw_names = list(kwarg_nodes.keys())
        kw_ts = []
        for name in kw_names:
            t = self.temp()
            stmts.append(f"Value {t} = {self.expr(kwarg_nodes[name])};")
            kw_ts.append(t)
        arr = self.temp()
        stmts.append(
            f"Value {arr}[] = {{{', '.join(arg_ts) if arg_ts else 'k_nap()'}}};")
        if kw_names:
            kwn = self.temp()
            kwv = self.temp()
            stmts.append(
                f"static const char *const {kwn}[] = "
                f"{{{', '.join(c_string(n) for n in kw_names)}}};")
            stmts.append(f"Value {kwv}[] = {{{', '.join(kw_ts)}}};")
            kw_args = f"{kwn}, {kwv}, {len(kw_names)}"
        else:
            kw_args = "NULL, NULL, 0"
        fn = "k_tailcall" if tail else "k_apply"
        return self.seq(
            stmts, f"{fn}({func_t}, {arr}, {len(arg_ts)}, {kw_args}, {line})")

    def block_expr(self, node, tail=False):
        _, stmts, _line = node
        scope = {}
        bound_here = set()
        self.scopes.append(scope)
        try:
            out = []
            result = "k_nap()"
            for idx, stmt in enumerate(stmts):
                last = idx == len(stmts) - 1
                if stmt[0] == "bind":
                    _, pattern, expr_node, line = stmt
                    names = pattern_names_ordered(pattern)
                    for name in names:
                        if name in bound_here:
                            raise KalangError(f"cannot rebind {name}", line)
                    vt = self.temp()
                    out.append(f"Value {vt} = {self.expr(expr_node)};")
                    var_map = {}
                    for name in names:
                        cvar = f"v_{name}_{self.temp_counter}"
                        self.temp_counter += 1
                        var_map[name] = cvar
                        out.append(f"Value {cvar} = k_nap();")
                    out += self.emit_match(
                        pattern, vt, var_map, set(),
                        f"k_pattern_fail({vt}, {line});", line)
                    for name in names:
                        scope[name] = var_map[name]
                        bound_here.add(name)
                    result = "k_nap()"
                elif stmt[0] == "mutate":
                    _, obj_node, idx_node, val_node, line = stmt
                    ot, kt, vt = self.temp(), self.temp(), self.temp()
                    out.append(f"Value {ot} = {self.expr(obj_node)};")
                    out.append(f"Value {kt} = {self.expr(idx_node)};")
                    out.append(f"Value {vt} = {self.expr(val_node)};")
                    out.append(f"k_mutate({ot}, {kt}, {vt}, {line});")
                    result = "k_nap()"
                else:
                    if last:
                        result = self.expr(stmt[1], tail=tail)
                    else:
                        out.append(f"(void)({self.expr(stmt[1])});")
                        result = "k_nap()"
            return self.seq(out, result)
        finally:
            self.scopes.pop()

    def lambda_expr(self, node):
        _, params, body, line = node
        param_names = [p[0][1] for p in params]
        free = self.free_vars(body, set(param_names))
        captured = []
        for name in free:
            scoped = self.lookup_scope(name)
            if scoped is not None:
                captured.append((name, scoped))
            elif self.resolve_global(name) is None:
                self.unbound(name, line)
        self.lambda_counter += 1
        cname = f"fn_lambda_{self.lambda_counter}"
        rules = [(params, None, body, line)]
        saved_scopes = self.scopes
        self.scopes = [{name: f"captured[{i}]"
                        for i, (name, _) in enumerate(captured)}]
        try:
            self.function_code(cname, "<lambda>", rules, line)
        finally:
            self.scopes = saved_scopes
        meta = self.metadata(cname, rules, None, line)
        cap_exprs = ", ".join(expr for _, expr in captured)
        return (f"k_make_func({cname}, k_capture({len(captured)}"
                f"{', ' + cap_exprs if cap_exprs else ''}), "
                f"{len(captured)}, \"<lambda>\", {len(params)}, "
                f"{meta['params']}, {meta['defaults']}, {meta['has_default']}, "
                f"NULL, 0, NULL, 0)")

    # ---------------- functions ----------------
    def metadata(self, cname, rules, annotation, line):
        first = rules[0][0]
        param_names = [p[0][1] if p[0][0] == "pvar" else None for p in first]
        params_arr = f"{cname}_params"
        self.prelude.append(
            f"static const char *const {params_arr}[] = "
            f"{{{', '.join(c_string(n) if n else 'NULL' for n in param_names) if param_names else 'NULL'}}};")
        defaults = [p[1] for p in first]
        if any(d is not None for d in defaults):
            defaults_arr = f"{cname}_defaults"
            inits = []
            for d in defaults:
                if d is None:
                    inits.append("{K_NAP, 0, 0, NULL}")
                else:
                    if d[0] != "lit":
                        raise KalangError("default value must be a literal",
                                          line)
                    inits.append(self.literal_init(d[1], line))
            self.prelude.append(
                f"static Value {defaults_arr}[] = {{{', '.join(inits)}}};")
            has_arr = f"{cname}_has_default"
            self.prelude.append(
                f"static const int {has_arr}[] = "
                f"{{{', '.join('1' if d is not None else '0' for d in defaults)}}};")
        else:
            defaults_arr, has_arr = "NULL", "NULL"
        arg_types_arr, n_arg_types, ret_type = "NULL", 0, "NULL"
        if annotation:
            _, arg_types, ret = annotation
            if arg_types:
                arg_types_arr = f"{cname}_arg_types"
                self.prelude.append(
                    f"static const char *const {arg_types_arr}[] = "
                    f"{{{', '.join(c_string(t) for t in arg_types)}}};")
                n_arg_types = len(arg_types)
            ret_type = c_string(ret)
        return {"params": params_arr, "defaults": defaults_arr,
                "has_default": has_arr, "arg_types": arg_types_arr,
                "n_arg_types": n_arg_types, "ret_type": ret_type}

    def function_code(self, cname, name, rules, line):
        arities = {len(r[0]) for r in rules}
        if len(arities) != 1:
            raise KalangError(
                f"{name} has rules with different numbers of parameters",
                rules[0][3])
        arity = arities.pop()
        self.prototypes.append(
            f"static Value {cname}(Value *captured, Value *args);")
        out = [f"static Value {cname}(Value *captured, Value *args) {{"]
        out.append("    (void)captured;")
        for params, guard, body, rule_line in rules:
            next_label = self.label()
            var_map = {}
            for pat, _default in params:
                for var_name in pattern_names_ordered(pat):
                    if var_name not in var_map:
                        cvar = f"v_{var_name}_{self.temp_counter}"
                        self.temp_counter += 1
                        var_map[var_name] = cvar
            out.append("    {")
            for cvar in var_map.values():
                out.append(f"        Value {cvar} = k_nap();")
            bound = set()
            for i, (pat, _default) in enumerate(params):
                for stmt in self.emit_match(pat, f"args[{i}]", var_map,
                                            bound, f"goto {next_label};",
                                            rule_line):
                    out.append(f"        {stmt}")
            self.scopes.append(dict(var_map))
            try:
                if guard is not None:
                    gt = self.temp()
                    out.append("        k_mute_handler();")
                    out.append(f"        Value {gt} = {self.expr(guard)};")
                    out.append("        k_unmute_handler();")
                    out.append(
                        f"        if ({gt}.kind != K_BOOL) "
                        f"k_error({rule_line}, "
                        f"\"guard must be true or false\");")
                    out.append(f"        if (!{gt}.i) goto {next_label};")
                out.append(f"        return {self.expr(body, tail=True)};")
            finally:
                self.scopes.pop()
            out.append("    }")
            out.append(f"    {next_label}: ;")
        out.append(f"    k_no_match({c_string(name)}, args, {arity}, {line});")
        out.append("    return k_nap();")
        out.append("}")
        self.functions.append("\n".join(out))
        return arity

    # ---------------- whole program ----------------
    def compile(self):
        self.load_stdlib()
        self.entry = self.load_module(self.entry_path)

        init = []
        # function definitions for every module
        for module in self.modules:
            self.module = module
            self.scopes = []
            for name, item in module.defs.items():
                _, _name, rules, ann, line = item
                cname = f"fn_m{module.idx}_{name}"
                arity = self.function_code(cname, name, rules, line)
                meta = self.metadata(cname, rules, ann, line)
                init.append(
                    f"{module.global_cname(name)} = k_make_func({cname}, "
                    f"NULL, 0, {c_string(name)}, {arity}, {meta['params']}, "
                    f"{meta['defaults']}, {meta['has_default']}, "
                    f"{meta['arg_types']}, {meta['n_arg_types']}, "
                    f"{meta['ret_type']}, 0);")
        # constants, module by module in load order
        for module in self.modules:
            self.module = module
            self.scopes = []
            for item in module.consts:
                _, pattern, expr_node, line = item
                vt = self.temp()
                init.append(f"Value {vt} = {self.expr(expr_node)};")
                var_map = {name: module.global_cname(name)
                           for name in pattern_names_ordered(pattern)}
                init += self.emit_match(
                    pattern, vt, var_map, set(),
                    f"k_pattern_fail({vt}, {line});", line)
        # entry module tests
        self.module = self.entry
        self.scopes = []
        test_fns = []
        for i, item in enumerate(self.entry.tests):
            _, name, expr_node, line = item
            cname = f"fn_test_{i}"
            self.prototypes.append(
                f"static Value {cname}(Value *captured, Value *args);")
            body = self.expr(expr_node)
            self.functions.append(
                f"static Value {cname}(Value *captured, Value *args) {{\n"
                f"    (void)captured; (void)args;\n"
                f"    return {body};\n}}")
            test_fns.append((name, cname))

        # globals
        globals_decl = []
        for module in self.modules:
            names = set(module.defs) | self.const_names(module)
            for name in sorted(names):
                globals_decl.append(f"static Value {module.global_cname(name)};")
        builtin_init = []
        for module_idx, name in sorted(self.used_builtins):
            module = self.modules[module_idx]
            globals_decl.append(f"static Value g_b_m{module_idx}_{name};")
            builtin_init.append(
                f"g_b_m{module_idx}_{name} = "
                f"k_builtin({c_string(name)}, {module.byte_mode});")

        runtime_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "runtime.c")
        with open(runtime_path, encoding="utf-8") as f:
            runtime = f.read()

        tests_c = self.tests_code(test_fns)
        main_c = self.main_code()
        parts = [
            runtime,
            "\n/* ---- generated by kalang compiler ---- */\n",
            "\n".join(self.prototypes),
            "\n".join(self.prelude),
            "\n".join(globals_decl),
            "\n\n".join(self.functions),
            "static void k_init(void) {",
            "\n".join("    " + line for line in builtin_init + init),
            "}",
            tests_c,
            main_c,
        ]
        return "\n\n".join(parts) + "\n"

    def tests_code(self, test_fns):
        lines = ["static int k_run_tests(void) {",
                 "    int failed = 0;"]
        for name, cname in test_fns:
            lines += [
                "    {",
                "        KHandler h; h.is_function = 0; h.active = 1;",
                "        h.prev = k_handlers; k_handlers = &h;",
                "        if (setjmp(h.buf)) {",
                "            k_handlers = h.prev;",
                f"            printf(\"FAIL %s: kalang: %s\\n\", "
                f"{c_string(name)}, k_error_msg);",
                "            failed++;",
                "        } else {",
                f"            Value r = {cname}(NULL, NULL);",
                "            k_handlers = h.prev;",
                "            if (r.kind == K_BOOL && r.i) {",
                f"                printf(\"ok %s\\n\", {c_string(name)});",
                "            } else {",
                "                char *s = k_show(r);",
                f"                printf(\"FAIL %s: got %s\\n\", "
                f"{c_string(name)}, s);",
                "                failed++;",
                "            }",
                "        }",
                "    }",
            ]
        lines.append(
            f"    printf(\"%d/{len(test_fns)} tests passed\\n\", "
            f"{len(test_fns)} - failed);")
        lines.append("    return failed ? 1 : 0;")
        lines.append("}")
        return "\n".join(lines)

    def main_code(self):
        entry = self.entry
        if "main" in entry.defs or "main" in self.const_names(entry):
            main_global = entry.global_cname("main")
        else:
            main_global = None
        lines = [
            "int main(int argc, char **argv) {",
            "    KHandler h; h.is_function = 0; h.active = 1;",
            "    h.prev = NULL; k_handlers = &h;",
            "    if (setjmp(h.buf)) {",
            "        fprintf(stderr, \"kalang: %s\\n\", k_error_msg);",
            "        return 1;",
            "    }",
            "    k_init();",
            "    if (argc > 1 && strcmp(argv[1], \"--kalang-test\") == 0)",
            "        return k_run_tests();",
        ]
        if main_global is None:
            lines.append("    k_error(0, \"no main function\");")
            lines.append("    return 1;")
        else:
            lines += [
                f"    if ({main_global}.kind != K_FUNC)",
                "        k_error(0, \"no main function\");",
                "    KList *arg_list = k_new_list();",
                "    for (int i = 1; i < argc; i++)",
                "        k_list_push_raw(arg_list, k_string(argv[i]));",
                "    Value args_value = {K_LIST, 0, 0, arg_list};",
                "    Value call_args[1] = {args_value};",
                f"    Value result = k_apply({main_global}, call_args, 1, "
                "NULL, NULL, 0, 0);",
                "    if (result.kind == K_INT) return (int)result.i;",
                "    return 0;",
            ]
        lines.append("}")
        return "\n".join(lines)


def compile_to_c(path):
    return Compiler(path).compile()


def compile_file(path, output=None, emit_c=None, cc="gcc"):
    c_source = compile_to_c(path)
    if emit_c:
        with open(emit_c, "w", encoding="utf-8") as f:
            f.write(c_source)
    if output is None:
        output = os.path.splitext(os.path.basename(path))[0]
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False,
                                     encoding="utf-8") as f:
        f.write(c_source)
        c_path = f.name
    try:
        result = subprocess.run(
            [cc, "-O2", "-std=gnu11", "-o", output, c_path, "-lm"],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise KalangError(
                f"C compilation failed:\n{result.stderr.strip()}")
    finally:
        os.unlink(c_path)
    return output


def main(argv):
    args = argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("usage: compiler.py file.kalang [-o output] [--emit-c file.c]")
        return 0 if args else 1
    path = args[0]
    output = None
    emit_c = None
    i = 1
    while i < len(args):
        if args[i] == "-o" and i + 1 < len(args):
            output = args[i + 1]; i += 2
        elif args[i] == "--emit-c" and i + 1 < len(args):
            emit_c = args[i + 1]; i += 2
        else:
            print(f"compiler: unknown argument {args[i]}", file=sys.stderr)
            return 1
    try:
        built = compile_file(path, output, emit_c)
    except KalangError as e:
        print(e.render(), file=sys.stderr)
        return 1
    print(f"compiled {built}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
