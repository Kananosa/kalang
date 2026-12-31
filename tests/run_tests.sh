#!/bin/sh
# Smoke tests: run examples, toolchain, and compiler checks.
# Needs only a C compiler; the launcher builds native tools on demand.
set -u

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
KALANG="$ROOT/kalang"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/kalang-tests.XXXXXX")
trap 'rm -rf "$TMP"' EXIT INT TERM

failures=0
checks=0

check() {
    # check <name> <condition...>
    name=$1; shift
    checks=$((checks + 1))
    if "$@"; then
        echo "ok $name"
    else
        echo "FAIL $name"
        failures=$((failures + 1))
    fi
}

out_is() {
    # out_is <expected> <command...>
    expected=$1; shift
    actual=$("$@" 2>&1)
    [ "$actual" = "$expected" ]
}

out_contains() {
    needle=$1; shift
    actual=$("$@" 2>&1)
    case "$actual" in
        *"$needle"*) return 0 ;;
        *) return 1 ;;
    esac
}

run_source() {
    # run_source <source> [args...]
    src=$1; shift
    printf '%s\n' "$src" > "$TMP/prog.kalang"
    "$KALANG" "$TMP/prog.kalang" "$@"
}

check "hello" out_is "hello kana, fact 5 = 120" \
    "$KALANG" examples/hello.kalang
check "hello arg" out_is "hello Kananosa, fact 5 = 120" \
    "$KALANG" examples/hello.kalang Kananosa
check "features tests" out_contains "3/3 tests passed" \
    "$KALANG" test examples/features.kalang
check "module prefix" out_is "720
[1 4 9 16]" "$KALANG" examples/use_math.kalang
check "features tail recursion" out_contains "100000" \
    "$KALANG" examples/features.kalang

check "float division" out_is "3.5" run_source 'main args ~> 7 / 2 ~> kana'
check "int division" out_is "3" run_source 'main args ~> 7 // 2 ~> kana'
check "strict equality" out_is "false" \
    run_source 'main args ~> (1 = 1.0) ~> kana'
check "no rebinding" out_contains "cannot rebind" \
    run_source 'main args ~>
  x = 1
  x = 2
  x ~> kana'
check "unbound name" out_contains "unbound name: fcet" \
    run_source 'main args ~> fcet 5 ~> kana'

printf 'main args ~> 3\n' > "$TMP/exit.kalang"
"$KALANG" "$TMP/exit.kalang" >/dev/null 2>&1
code=$?
check "exit code" test "$code" -eq 3

check "byte preset" out_is "229" \
    run_source 'preset string_index = byte
main args ~> "喵"[0] ~> kana'
check "char index" out_is "喵" run_source 'main args ~> "喵喵"[0] ~> kana'
check "sort" out_is "[1 2 3]" run_source 'main args ~> sort [3 1 2] ~> kana'
check "kind" out_is "list" run_source 'main args ~> kind [1 2] ~> kana'

# the interpreter written in kalang, interpreting programs
check "self-hosted hello" out_is "hello Kananosa, fact 5 = 120" \
    "$KALANG" kalang.kalang examples/hello.kalang Kananosa
check "self-hosted module" out_is "720
[1 4 9 16]" "$KALANG" kalang.kalang examples/use_math.kalang
check "self-hosted tests" out_contains "1/1 tests passed" \
    "$KALANG" kalang.kalang test examples/hello.kalang

# toolchain: fmt / doc / build
cat > "$TMP/messy.kalang" <<'EOF'
fact : int ~> int
    0 ~> 1
    n | n > 0 ~> n * fact (n - 1)


main args ~>
      fact 5 ~> kana
EOF
"$KALANG" fmt "$TMP/messy.kalang" >/dev/null 2>&1
formatted=$(cat "$TMP/messy.kalang")
check "fmt" out_contains "fact: int ~> int
  0" printf '%s' "$formatted"
if awk 'prev && /^$/ { bad=1 } { prev = (/^$/) } END { exit bad }' \
        "$TMP/messy.kalang"; then
    blank_ok=0
else
    blank_ok=1
fi
check "fmt collapses blanks" test "$blank_ok" -eq 0
"$KALANG" fmt "$TMP/messy.kalang" >/dev/null 2>&1
check "fmt idempotent" out_is "$formatted" cat "$TMP/messy.kalang"
printf 'main args ~> (\n' > "$TMP/bad.kalang"
if "$KALANG" fmt "$TMP/bad.kalang" >/dev/null 2>&1; then
    bad_ok=1
else
    bad_ok=0
fi
check "fmt refuses unparseable" test "$bad_ok" -eq 0
check "fmt leaves unparseable untouched" \
    out_is 'main args ~> (' cat "$TMP/bad.kalang"

check "doc" out_contains "## fact" "$KALANG" doc examples/hello.kalang
check "doc text" out_contains "Factorial, quietly." \
    "$KALANG" doc examples/hello.kalang
"$KALANG" doc examples/hello.kalang "$TMP/hello.md" >/dev/null 2>&1
check "doc to file" out_contains "## main" cat "$TMP/hello.md"

"$KALANG" build examples/hello.kalang -o "$TMP/hello-built" >/dev/null 2>&1
check "build" out_is "hello Kananosa, fact 5 = 120" \
    "$TMP/hello-built" Kananosa

# compiler: kalang -> C -> native binary
"$KALANG" compile examples/hello.kalang -o "$TMP/hello" >/dev/null 2>&1
check "compile hello" out_is "hello Kananosa, fact 5 = 120" \
    "$TMP/hello" Kananosa
check "compile test mode" out_contains "1/1 tests passed" \
    "$TMP/hello" --kalang-test

"$KALANG" compile examples/features.kalang -o "$TMP/features" >/dev/null 2>&1
interpreted=$("$KALANG" examples/features.kalang 2>&1)
check "compile features" out_is "$interpreted" "$TMP/features"

"$KALANG" compile examples/use_math.kalang -o "$TMP/use_math" >/dev/null 2>&1
check "compile module" out_is "720
[1 4 9 16]" "$TMP/use_math"

"$KALANG" compile examples/hello.kalang -o "$TMP/hello-flag" \
    --kalang-compiler >/dev/null 2>&1
check "compile --kalang-compiler" out_is "hello Kananosa, fact 5 = 120" \
    "$TMP/hello-flag" Kananosa

printf 'fact\n  0 ~> 1\n\nmain args ~> fcet 5 ~> kana\n' > "$TMP/typo.kalang"
check "compiler did you mean" out_contains "did you mean fact" \
    "$KALANG" compile "$TMP/typo.kalang" -o "$TMP/typo"

# bootstrap C is exactly what the compiler emits for the interpreter
# and for itself (fixed point)
"$KALANG" compile compiler.kalang -o "$TMP/compiler-check" \
    --emit-c "$TMP/compiler-gen.c" >/dev/null 2>&1
check "bootstrap compiler.c fixed point" \
    cmp -s "$TMP/compiler-gen.c" bootstrap/compiler.c
"$KALANG" compile kalang.kalang -o "$TMP/kalang-check" \
    --emit-c "$TMP/kalang-gen.c" >/dev/null 2>&1
check "bootstrap kalang.c matches" \
    cmp -s "$TMP/kalang-gen.c" bootstrap/kalang.c

echo ""
echo "$checks checks, $failures failures"
[ "$failures" -eq 0 ]
