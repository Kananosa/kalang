# kalang

A toy language that interprets and compiles itself.

`kalang.kalang` is the interpreter, written in kalang. `compiler.kalang`
is the compiler, also written in kalang. The interpreter runs itself,
and two generations of the compiler emit byte-identical C:

```sh
./kalang kalang.kalang kalang.kalang examples/hello.kalang Kananosa
```

That double layer takes about 4 seconds. A language quiet enough to
read, deep enough to carry itself.

## Bootstrap

The generated C for the interpreter and compiler lives in `bootstrap/`.
The launcher builds native binaries from it with a C compiler on first
use and caches them in `.kalang-cache/`:

```sh
chmod +x kalang tests/run_tests.sh
./kalang examples/hello.kalang Kananosa
```

That is the whole setup: a C compiler (`cc`, gcc, or clang) and `sh`.
From there the native compiler compiles kalang programs, including
itself, with nothing else in the loop.

## Toolchain

- `kalang fmt` — reindent, align `~>` arrows, collapse blank lines
- `kalang doc` — `##` doc comments to Markdown
- `kalang compile` — native executable (kalang -> C -> cc)
- `kalang build` — same native executable, built in one step
- `kalang test` — run the `test` blocks built into the language

```sh
./kalang examples/hello.kalang Kananosa
./kalang test examples/features.kalang
./kalang fmt file.kalang
./kalang doc examples/hello.kalang
./kalang compile examples/hello.kalang -o hello && ./hello Kananosa
./kalang compile kalang.kalang -o kalang-native
./kalang compile compiler.kalang -o kalang-compiler
./tests/run_tests.sh
```

Compiled programs stand alone.

## The language

Quiet rule groups, pattern matching, and a tail-like arrow: `~>`.

```kalang
## Factorial, quietly.
fact: int ~> int
  0 ~> 1
  n | n > 0 ~> n * fact (n - 1)

main args ~>
  name = if args = [] then "kana" else args[0]
  "hello {name}, fact 5 = {fact 5}" ~> kana
```

`kana` prints. The empty value is `nap`. Errors are `ok` / `err`,
propagated with `?`. Lists are space-separated, calls are juxtaposition.

- Patterns: literals, lists, `x:xs`, dicts, ranges, string heads,
  `ok`/`err`, guards. First match wins.
- Optional type annotations, named arguments, default parameters.
- Modules with `use "path"`, namespaced as `math.fact`.
- Guaranteed tail recursion; the standard library is written in kalang.

Not built yet: HTTP, regex, actors, SQLite, shell, hardware, audio, WASM.

## License

MIT. See `LICENSE`.
