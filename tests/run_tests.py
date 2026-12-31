#!/usr/bin/env python3
"""Smoke tests: run examples and check error behaviour."""
import subprocess, sys, tempfile, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KALANG = [sys.executable, os.path.join(ROOT, "kalang.py")]
failures = []

def run(args, stdin=""):
    return subprocess.run(KALANG + args, input=stdin, capture_output=True,
                          text=True, timeout=20, cwd=ROOT)

def check(name, cond, detail=""):
    print(("ok " if cond else "FAIL ") + name + ("" if cond else f": {detail}"))
    if not cond:
        failures.append(name)

def run_source(src, args=()):
    with tempfile.NamedTemporaryFile("w", suffix=".kalang", delete=False,
                                     encoding="utf-8") as f:
        f.write(src)
        path = f.name
    try:
        return run([path, *args])
    finally:
        os.unlink(path)

r = run(["examples/hello.kalang"])
check("hello", r.stdout == "hello kana, fact 5 = 120\n", r.stdout + r.stderr)
r = run(["examples/hello.kalang", "Kananosa"])
check("hello arg", "hello Kananosa" in r.stdout, r.stdout)
r = run(["test", "examples/features.kalang"])
check("features tests", r.returncode == 0 and "3/3" in r.stdout, r.stdout + r.stderr)
r = run(["examples/use_math.kalang"])
check("module prefix", r.stdout == "720\n[1 4 9 16]\n", r.stdout + r.stderr)

r = run_source('main args ~> 7 / 2 ~> kana\n')
check("float division", r.stdout == "3.5\n", r.stdout + r.stderr)
r = run_source('main args ~> 7 // 2 ~> kana\n')
check("int division", r.stdout == "3\n", r.stdout + r.stderr)
r = run_source('main args ~> (1 = 1.0) ~> kana\n')
check("strict equality", r.stdout == "false\n", r.stdout + r.stderr)
r = run_source('main args ~>\n  x = 1\n  x = 2\n  x ~> kana\n')
check("no rebinding", r.returncode == 1 and "cannot rebind x" in r.stderr, r.stderr)
r = run_source('fact\n  0 ~> 1\n\nmain args ~> fcet 5 ~> kana\n')
check("did you mean", "did you mean fact" in r.stderr, r.stderr)
r = run_source('main args ~> 3\n')
check("exit code", r.returncode == 3, str(r.returncode))
r = run_source('preset string_index = byte\nmain args ~> "喵"[0] ~> kana\n')
check("byte preset", r.stdout == "229\n", r.stdout + r.stderr)
r = run_source('main args ~> "喵喵"[0] ~> kana\n')
check("char index", r.stdout == "喵\n", r.stdout + r.stderr)
r = run_source('main args ~>\n  unused_thing = 1\n  42 ~> kana\n')
check("unused warning", "warning: unused name: unused_thing" in r.stderr, r.stderr)
r = run_source('f\n  x ~> 1\n  0 ~> 2\n\nmain args ~> f 0 ~> kana\n')
check("unreachable warning", "warning: unreachable rule" in r.stderr, r.stderr)
r = run_source('main args ~> sort [3 1 2] ~> kana\n')
check("sort", r.stdout == "[1 2 3]\n", r.stdout + r.stderr)
r = run_source('main args ~> kind [1 2] ~> kana\n')
check("kind", r.stdout == "list\n", r.stdout + r.stderr)
r = run([], stdin='fact\n  0 ~> 1\n  n ~> n * fact (n - 1)\n\nfact 5\n')
check("repl", "120" in r.stdout, r.stdout + r.stderr)

# the interpreter written in kalang, running on the seed
r = run(["kalang.kalang", "examples/hello.kalang", "Kananosa"])
check("self-hosted hello", r.stdout == "hello Kananosa, fact 5 = 120\n", r.stdout + r.stderr)
r = run(["kalang.kalang", "examples/use_math.kalang"])
check("self-hosted module", r.stdout == "720\n[1 4 9 16]\n", r.stdout + r.stderr)
r = run(["kalang.kalang", "test", "examples/hello.kalang"])
check("self-hosted tests", r.returncode == 0 and "1/1" in r.stdout, r.stdout + r.stderr)

# toolchain: fmt / doc / build
with tempfile.NamedTemporaryFile("w", suffix=".kalang", delete=False,
                                 encoding="utf-8") as f:
    f.write('fact : int ~> int\n    0 ~> 1\n    n | n > 0 ~> n * fact (n - 1)\n\n\nmain args ~>\n      fact 5 ~> kana\n')
    messy = f.name
try:
    r = run(["fmt", messy])
    formatted = open(messy, encoding="utf-8").read()
    check("fmt", r.returncode == 0 and "fact: int ~> int\n  0" in formatted
          and "\n\n\n" not in formatted, formatted + r.stderr)
    r = run(["fmt", messy])
    check("fmt idempotent", open(messy, encoding="utf-8").read() == formatted)
finally:
    os.unlink(messy)

r = run(["doc", "examples/hello.kalang"])
check("doc", "## fact" in r.stdout and "Factorial, quietly." in r.stdout,
      r.stdout + r.stderr)

with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, "hello")
    r = run(["build", "examples/hello.kalang", "-o", out])
    built = subprocess.run([out, "Kananosa"], capture_output=True, text=True,
                           timeout=20) if r.returncode == 0 else r
    check("build", built.stdout == "hello Kananosa, fact 5 = 120\n",
          built.stdout + built.stderr)

# compiler: kalang -> C -> native binary (no Python at run time)
import shutil
if shutil.which("gcc"):
    with tempfile.TemporaryDirectory() as tmp:
        def compile_and_run(src, args=()):
            out = os.path.join(tmp, os.path.splitext(os.path.basename(src))[0])
            r = run(["compile", src, "-o", out])
            if r.returncode != 0:
                return r
            return subprocess.run([out, *args], capture_output=True,
                                  text=True, timeout=20)
        r = compile_and_run("examples/hello.kalang", ["Kananosa"])
        check("compile hello", r.stdout == "hello Kananosa, fact 5 = 120\n",
              r.stdout + r.stderr)
        r = compile_and_run("examples/features.kalang")
        seed = run(["examples/features.kalang"])
        check("compile features", r.stdout == seed.stdout,
              r.stdout + r.stderr)
        r = compile_and_run("examples/use_math.kalang")
        check("compile module", r.stdout == "720\n[1 4 9 16]\n",
              r.stdout + r.stderr)
        out = os.path.join(tmp, "hello")
        r = subprocess.run([out, "--kalang-test"], capture_output=True,
                           text=True, timeout=20)
        check("compile test mode", "1/1 tests passed" in r.stdout,
              r.stdout + r.stderr)
        # compiler.kalang: the compiler written in kalang
        kalang_c = os.path.join(tmp, "hello-kalang.c")
        r = run(["compiler.kalang", "examples/hello.kalang",
                 "--emit-c", kalang_c])
        py_c = os.path.join(tmp, "hello-py.c")
        run(["compile", "examples/hello.kalang", "-o",
             os.path.join(tmp, "hello-py"), "--emit-c", py_c])
        same_c = (r.returncode == 0
                  and open(kalang_c, "rb").read() == open(py_c, "rb").read())
        check("compiler.kalang C matches compiler.py", same_c,
              r.stdout + r.stderr)
        out = os.path.join(tmp, "hello-kalang")
        built = subprocess.run(
            ["gcc", "-O2", "-std=gnu11", "-o", out, kalang_c, "-lm"],
            capture_output=True, text=True, timeout=60)
        ran = subprocess.run([out, "Kananosa"], capture_output=True,
                             text=True, timeout=20) \
            if built.returncode == 0 else built
        check("compiler.kalang hello",
              ran.stdout == "hello Kananosa, fact 5 = 120\n",
              ran.stdout + ran.stderr)
        out = os.path.join(tmp, "hello-flag")
        r = run(["compile", "examples/hello.kalang", "-o", out,
                 "--kalang-compiler"])
        ran = subprocess.run([out, "Kananosa"], capture_output=True,
                             text=True, timeout=20) \
            if r.returncode == 0 else r
        check("compile --kalang-compiler",
              ran.stdout == "hello Kananosa, fact 5 = 120\n",
              ran.stdout + ran.stderr)
else:
    print("skip compile tests (no gcc)")

print(f"\n{len(failures)} failures")
sys.exit(1 if failures else 0)
