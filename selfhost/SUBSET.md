# The SafeC subset scc compiles

scc compiles one SafeC translation unit (a main file plus its `#include`s)
to a WebAssembly module. It follows the C++ `safec` compiler: the same
grammar, the same type rules and conversions, the same safety checks, and
the same diagnostic wording where scc reports the same error. When the two
compilers disagree on whether a program is valid, that is a bug, and the
differential tests (`tests/difftest.py`) look for exactly that.

This page lists what is in the subset, what is not, and where scc behaves
differently on purpose.

## Supported

**Preprocessor** (safec's `--compat-preprocessor` mode; scc always runs in
it, so `__SAFEC_COMPAT_PREPROCESSOR__` is defined):

- `#include "file"` and `#include <file>`. Bundled headers are listed under
  [Library](#library). The native `scc` also searches the main file's
  directory and `-I` directories.
- Object-like and function-like `#define`, `#` and `##`, `#undef`.
- `#if`, `#ifdef`, `#ifndef`, `#elif`, `#else`, `#endif`, `defined`.
- `#pragma once`, `#error`, `#warning`, `__LINE__` and `__FILE__`.
- Predefined macros: `__SCC__`, `__wasm__`, `__wasm32__` and
  `__SIZEOF_POINTER__` (4). The native `scc` also takes `-D NAME[=VALUE]`.

**Types**:

- `bool`, `char`, `signed char`, `unsigned char`, `short`, `int`, `long`,
  `long long` (signed and unsigned), `float`, `double`, and `int8_t` to
  `uint64_t`.
- Arrays, including multi-dimensional arrays and arrays sized by constant
  expressions.
- Raw pointers `T*`. They are restricted as in safec: dereferencing one,
  doing arithmetic on one, or casting between pointers and integers needs
  `unsafe`.
- References `&stack T`, `&heap T`, `&static T`, `&arena<R> T` and plain
  `&T`, with `const`.
- Nullable references `?&T`, optionals `?T`, tuples `tuple(int, double)`.
- Slices `[]T` in every declaration position (parameters, return types,
  locals, globals, fields), read-only slices `[]const T` (`[]T` converts
  to `[]const T`, not back; their elements can't be assigned), optional
  slices `?[]T`, and byte slices that interconvert across `char`,
  `signed char` and `unsigned char`. `a[i..j]`, `a[i..]` and `a[..]` are
  range-checked outside `unsafe`, and casting a slice to a pointer is an
  error (use `.ptr`), as in safec.
- Function types `fn R(P...)`, nullable function references `?fn R(P...)`
  (checked with `match` / `is_null()`, `!` unwraps to the `fn`), and C-style
  function pointer declarators.
- `struct`, `union`, `enum` (with an underlying type), tagged unions,
  `newtype`, `typedef`, `typeof`.

**Safety checks.** Each of these is a compile-time error, worded as in
safec:

- Integer conversions: implicit conversions only widen. Literals must fit
  the type they convert to. Binary operators need operands of the same type
  (safec's 8-bit promotions are the one exception).
- Region rules: a reference can't escape its region (to a global, to a
  longer-lived local, or in a return value). `&` of a local gives
  `&stack`. Arena references are tied to their region.
- Borrows: a mutable borrow excludes every other borrow while it is live.
- Nullable references can only be used after a check (`match`, `is_null`,
  `default`), and `?T` the same way.
- Use after `arena_reset`, `arena_destroy` or `arena_free_to`, and use
  after `std::dealloc`, through aliases, struct fields and calls, as
  safec's `MemoryFlow` analysis checks them; see [Differences](#differences).
- `unsafe { }` is needed for raw pointer operations and for unchecked
  indexing.
- Definite initialization, as in safec: flow-insensitive, and a global
  read before its declaration counts as "possibly uninitialized".
- `volatile`: an implicit conversion that would drop it (`volatile T*` to
  `T*`, `&x` of a volatile object, a volatile array decaying to a pointer)
  is an error. This is a type check only, because scc emits every memory
  access as written anyway.
- `const` correctness, `must_use`, `noreturn`, `pure`, exhaustive `match`,
  trait bounds, and out-of-line method definitions matching their
  declarations.

**Runtime checks**: array, slice and `Slice<T>` indexing is bounds-checked,
arena allocations are checked against the region's capacity, and the stack
is checked for overflow. A failed check prints `runtime error: ...` and
exits with 134 (139 for stack overflow), the codes a native safec program
gets from the same failures.

**Declarations and statements**:

- Functions, including `inline`, `static` and `extern` ones. Variadic
  functions (`...`) can be declared and called. scc has no `va_list`: the
  runtime reads variadic arguments through the scc-only builtin
  `__va_ptr()`.
- Global variables with constant initializers. Struct, array and string
  initializers, designated initializers, compound literals.
- Methods: instance, `const` and `static`; defined inside the struct or out
  of line (`int S::get() const`).
- Operator overloading (`operator+`, `operator==`, ...).
- `namespace` (nested too), `::` qualification, `static_assert`,
  `const fn` / `consteval` evaluation, `if const`.
- Generics (`generic<T: Trait>`) on functions, structs and methods, compiled
  by monomorphization with safec's instance naming (`__safec_max_int`).
  Type arguments are inferred from the call's arguments or its expected
  type. Variadic packs `generic<T...>` work, with `T... args`, `args[i]`,
  forwarding `args` to another call, and `sizeof...(T)`.
- Traits, including supertraits and trait bounds.
- `if`/`else`, `while`, `do`/`while`, `for`, labeled loops with
  `break label` and `continue label`, and `goto` with statement labels:
  forward and backward, out of loops, and into loop bodies and `switch`
  cases, which is how resumable state machines are written. safec's goto
  rules apply: duplicate labels and jumps over a declaration are errors.
  `switch` (with fallthrough), and
  `match` on enums, tagged unions, optionals, nullable references and
  integers, as a statement and as an expression.
- `defer`, `errdefer`, and `try` on optional-returning calls.
- Regions: `region R { capacity: N }`, `new<R> T`, `arena_mark`,
  `arena_reset`, `arena_free_to`, `arena_destroy`. Heap allocation:
  `new T`, `std::alloc` and `std::dealloc`.
- `spawn(fn, arg)`, `spawn_scoped(fn, arg)` and `join(h)`, and `fn_eval`.
- `__attribute__((export_name("x")))` exports a function from the module.

## Library

These headers are compiled into scc, so `#include` finds them without any
files.

- **C library subsets**, implemented by the scc runtime (`runtime/rt.sc`,
  which is SafeC compiled by scc into every program):
  - `stdio.h`: `printf`, `fprintf`, `sprintf`, `snprintf`, `puts`,
    `putchar`, `fputs`, `fputc`, `getchar`, `fgets` and `scanf`, on
    `stdin`, `stdout` and `stderr`. Number and float formatting are exact:
    `%f`, `%e` and `%g` print the same digits as glibc.
  - `stdlib.h`: `malloc`, `calloc`, `realloc`, `free`, `exit`, `abort`,
    `atoi`, `strtol`, `strtod`, `abs`, `rand` and `srand`.
  - `string.h`, `ctype.h`, `math.h` (fdlibm-style `exp`, `log`, `pow` and
    trigonometry), `stdbool.h`, `stdint.h`, `stddef.h`, `limits.h`,
    `assert.h`, and `time.h`, whose clocks are stubs.
- **SafeC std**: `std/io.h`, `std/str.h`, `std/mem.h`, `std/panic.h`,
  `std/math.h`, `std/fmt.h`, `std/convert.h`,
  `std/collections/{slice,vec,string,map}.h`, `std/stdint.h`,
  `std/limits.h`, `std/float.h`, `std/stdbool.h`, `std/inttypes.h`,
  `std/ctype.h`, `std/assert.h`, `std/stdckdint.h`, `std/cmp.h`,
  `std/traits.h`, `std/bit.h`, `std/result.h`, `std/atomic.h` and
  `std/sys.h`, with everything they include. These are the real std
  sources, embedded when scc is built (`tools/genvfs.py`, `STD_SEED`).
  Each header's `.sc` implementation is compiled into the program, as its
  own translation unit would be natively: the header's function-like
  macros are hidden while it compiles. `std/mem.h` and `std/panic.h` use
  playground implementations instead (`stdshim/`).
- The runtime also provides what those sources need from libc: `sscanf`,
  `qsort` and `bsearch`, `strtok`, the float math variants, a
  `rand()` that matches glibc's sequence, and std/time's calendar
  functions (`gmtime_r`, `localtime_r`, `mktime`, `strftime`, `strptime`;
  exact for any year, but there is no time zone, so local time is UTC)
  and clocks (`clock_gettime` reports the epoch, `nanosleep` returns at
  once). File functions exist, but
  `fopen` always fails because there is no file system. Only
  stdin/stdout/stderr work.

## Not supported

These are rejected with an error that says scc doesn't support them:

- Inline `asm`.
- Bitfields.

These are not implemented, and the error is a parse or name error:

- SIMD vector types, `_Generic`, `thread_local`/`_Thread_local`, atomics,
  calling-convention keywords, `naked`, `section`, `interrupt`, and
  `malloc_defer` (write `std::alloc(n)` and a `defer std::dealloc(p);`).
- The rest of the std library (`std/thread.h`, `std/net/*`, `std/fs/*`,
  `std/gui/*`, `std/prelude.h`, which includes all of it, ...), and
  anything else that needs an operating system: files, sockets, threads.
- More than one translation unit.
- Some C declaration syntax: `unsigned x` without `int`, struct fields and
  globals declared in one list (`int x, *y;`), enumerators given as
  constant expressions, `typedef struct { ... } T;`, nested braces and
  string literals as array initializers, `int a[] = {...}` at file scope,
  octal escapes, `.5` and hex floats.
- Variable-length arrays (`int a[n];` in `unsafe`).

These safec errors are not reported (the program compiles):

- Slices of locals that escape or outlive their block, container slices
  used after the container changed, and writes to `const` objects through
  `&x`, a slice or a non-`const` method.
- A function that can end without returning a value, constant division by
  zero, constant shifts out of range, and casts from `&stack` to a longer
  region.

## Differences

- **Target**: wasm32. Pointers and references are 4 bytes, `long` is 8,
  `size_t` is `unsigned long`. `sizeof` of a type that contains pointers
  differs from a 64-bit native build.
- **Threads**: `spawn` and `spawn_scoped` run the function to completion
  right away, and `join` (or a scoped thread's block ending) does nothing. A program that needs real concurrency (one
  thread waiting for another) won't behave as it does natively.
- **Memory-flow analysis**: scc's `src/memflow.sc` follows the design of
  safec's `MemoryFlow`. It has three allocation tiers per site, per-cell
  "may dangle" bits, field and element cells, condition splitting, defers
  and errdefers, break and continue targets, and call summaries computed
  to a fixpoint (frees, reads, writes, returned values, resets and
  `free_to` through a passed mark). It is smaller than safec's: it tracks
  at most 64 objects and 384 cells per function, and paths 4 deep. Past
  those limits it stops tracking rather than guess, so it can miss an
  error but does not invent one. A backward `goto` is treated as a loop.
  It does not track element references into a container's buffer (what
  `Vec::at`/`get` and the maps' `get` return), so one held across a call
  that reallocates or frees the buffer (a `push`, a rehashing `insert`) is
  not reported; safec reports it. Nor does it follow slices and references
  stored in a container. Apart from that
  (`lifetimes/container_refs_err.sc`), the two compilers agree on accept
  or reject for every test in safec's own `compiler/tests/lifetimes`
  suite; on a few `EXPECT-ERROR` tests there that need aliasing seen only
  through a recursive call (`calls_err.sc`, `recursive_fresh_err.sc`),
  scc reports a subset of safec's diagnostics.
- **Ownership and thread safety**: scc compiles the `Drop` forms — `drop()`
  and `consume` methods, conditional `void drop() if (cond);`, `drop(x)`
  (drop glue: `T::drop()`, else each owning field and constant-length array
  element; an optional's payload is not dropped), `needs_drop(T)` and
  `forget(x)` — and parses the `unsafe impl Send/Sync;` / `impl !Send;`
  markers. It doesn't run safec's ownership checks (leaks, use after drop or
  move, double drops, borrowed drops) or its Send/Sync checks: every type
  satisfies `Send` and `Sync`, so programs safec rejects for those reasons
  compile. Nor does it check what is lent to a `spawn_scoped` thread, or a
  `join(h)` after the thread's block has joined it.
- **Undefined functions**: a function that is declared but never defined,
  and isn't in the runtime, is a compile error (`undefined function 'f'`)
  when the program calls it. Natively that would be a link error.
- **Capacity**: scc keeps everything in fixed-size tables. The browser
  build (`-D SCC_SMALL`) allows about 1 MB of source and 120,000 tokens,
  which is plenty for any playground program. The native build allows 4 MB
  of source and 400,000 tokens. A string literal (adjacent pieces joined)
  can be up to 64 KiB in both. Past a limit, scc reports `internal limit
  exceeded: <table>`.
- **Diagnostics**: scc stops after the first phase that reports errors
  (preprocessing, parsing, semantic analysis), as safec does. After the
  first error in a phase, scc can report a different set of follow-on
  errors than safec.
