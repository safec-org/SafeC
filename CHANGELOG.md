# Changelog

All notable changes to SafeC — the compiler, the standard library,
safeguard and the install scripts. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions are the
release tags.

## [Unreleased]

### Fixed

- **The installers take the newest release.** Without a version they took the
  first one GitHub lists, which isn't in date order: v1.0.0-beta-9 was
  installed after v1.0.0-beta-10 came out the same day.
- `install.sh`: works in fish when it has no configuration directory yet
  (the install stopped before setting up the shell), and says so when the
  shell's file still sets up an install in another directory.
- `--prefix=~/dir` and relative install directories are saved as absolute
  paths; SafeC was found only from the directory it was installed from.
- `install.ps1`: runs from a file in Windows PowerShell 5.1 (it didn't parse
  in Western codepages), `-Std core,collections` works from a PowerShell
  prompt, an error under `irm ... | iex` no longer closes the terminal, and
  the install records only its own release, which `-Std +<sections>` reads.

## [1.0.0-beta-10] - 2026-12-24

### Breaking

- **`clear()` ends a container's elements.** Using a reference from `get()`,
  `at()`, `front()` or `peek()`, or a slice from `as_slice()`, after the `Vec`,
  `HashMap`, `StrMap`, `Queue` or `Stack` it came from was cleared is an error,
  as it already was after a `push` that may grow the container. If the elements
  own memory, it was a use after free. Copy the value out first, or take the
  reference again. It holds for a container of your own that calls
  `std::elements_gone_()`.
- The same goes for a reference from `get()` or `top()` of a `StaticVec`,
  `StaticMap` or `BTree`, and a reference to or slice of part of such an
  element. The storage stays yours: using the array itself, or your own
  references and slices of it, is fine. Not reported for containers that share
  one array (`st[0..2]`, `st[2..4]`) or use a row of a multi-dimensional one.
- **A generic function's body is checked on its own.** It was checked inside
  the function that first called it, so a call in an `unsafe { }` block let the
  body do unsafe things without one of its own, and the body could see the
  caller's variables. Put `unsafe { }` around the unsafe part of the generic
  function.

### Fixed

- `StaticVec`, `StaticMap` and `BTree`: `clear()` zeroes the storage also when
  the elements own something, so a reference or slice taken before it finds
  empty elements, not freed ones.

## [1.0.0-beta-9] - 2026-12-24

### Breaking

- **Slices and references stored in a container are followed.** Pushing a
  slice of a local array into a `Vec`, `HashMap`, `Queue`, `Stack` or your own
  buffer-backed container, on its own or in a struct, and reading it back
  after that array went out of scope is an error; so is returning such a
  container, or storing the slice in a caller's or a global one. The same goes
  for a slice of another container that has since grown or been dropped.
  Dropping the container is always fine. The elements are tracked together,
  so a container reused in a loop is emptied with `clear()` first, or declared
  inside the loop. A container of your own whose `clear()` only resets a
  length calls `std::elements_gone_(self.data)` there.
- **Slicing a pointer without an end is an error** (`p[1..]`, `p[..]`; also in
  scc), and so is slicing an array of unknown size (an `int a[]` parameter)
  that way. The length isn't known: `p[..]` was empty and `p[1..]` had the
  length -1. Write the end: `p[1..n]`.

### Fixed

- A `StaticVec`, `StaticMap` or `BTree` of slices or references can be reused
  after `clear()`: the compiler kept reporting what it had held before (since
  1.0.0-beta-8). For such elements `clear()` now also zeroes the storage. A
  `StaticVec` or `StaticMap` over part of an array (`st[0..2]`) is still
  reported, as another one may use the rest.
- `safec --emit-bin` no longer prints clang's "overriding the module target
  triple" warning when clang spells the host's name differently from `safec`
  (Ubuntu's does).
- **Using an array parameter with no size (`int a[]`) as a value no longer
  crashes the compiler**: slicing it (`a[0..2]`), converting it to a pointer
  (`int* p = a;`, `(int*)a`, `a + 1`) or passing it on. The same goes for a
  `typeof(a)` variable, a variable-length array and an `extern int a[]`. As
  for a pointer, slicing one needs `unsafe`, since there is no length to
  check the range against.
  Assigning to one (`a = p;`) repoints it; it wrote over its elements.
- **The elements of a variable-length array are in its own storage.** Indexing
  one wrote past an 8-byte variable on the stack instead.
- **A compound literal takes its array size from its list**: `(int[]){1, 2}`
  is an `int[2]`. It crashed the compiler. With an empty list, or an unsized
  inner dimension (`(int[2][]){...}`), it is an error, also in scc.
- **An array variable with no size is an error at its declaration**: `int a[];`
  as a local, a `static` local or a global, and with an initializer that gives
  no size (`int a[] = {};`, `int a[] = other;`). It was a null pointer, so
  indexing it crashed the program and slicing it (`a[0..2]`) crashed the
  compiler. C's tentative definition (`int a[];` at file scope, one element)
  is an error too: give it a size, or declare it `extern`. scc reports the
  same. Found by the fuzzer.
- scc rejects a negative array size (`int a[-3];`), as safec does.

## [1.0.0-beta-8] - 2026-12-24

### Breaking

- **A `spawn_scoped` thread is joined at the end of its block**, and wherever
  a `break`, `continue`, `goto`, `return` or failing `try` leaves that block;
  it was joined when the function returned. The block is the nearest `{ }`
  (an `unsafe { }` too), loop body, `switch` case or `match` arm, so a thread
  that must run on past an inner block is started outside it. What was lent
  to the thread is usable again after the block.
- `join(h)` on a scoped thread whose block already ended is an error, where
  the compiler can see which thread `h` is (a variable, or an array filled
  only with such handles): it would join the thread twice.
- `spawn_scoped` in a loop's condition or increment is an error (also in
  scc): no block ends there to join each thread.
- **A `defer` runs at the end of its block**, as documented, and wherever a
  `break`, `continue`, `goto`, `return` or failing `try` leaves that block.
  It ran when the function returned: also when its branch wasn't taken (so
  it could free what was never allocated), and only once for a loop. An
  `errdefer` covers a failing `try` in its own block. `malloc_defer(n)`
  frees at the end of the block too. A `defer` inside an `if` that was meant
  to run at the end of the function goes outside it, with the condition
  inside: `defer { if (opened) close(fd); }`.
- `if (c) defer f();` (also after `else`, a loop's head and in a match arm)
  is an error, since `f()` would run right away. So are `return`, `goto`,
  `try`, and a `break` or `continue` that leaves the `defer`'s body (`return`
  there crashed the compiler), and a `goto` that jumps over a `defer` in
  effect at its label.
- **`static_assert` inside a function is evaluated.** It was ignored there,
  also in generic instances: `Chan<T>` with a `T` over 8 bytes compiled and
  overran its slots. A condition that isn't constant is an error.
- **`const` is enforced through references, slices and methods.** `&x` of a
  const object is a `const &T`, a slice of one is a `[]const T`, a
  `const &T` no longer converts to `&T`, elements and fields of const
  objects can't be assigned, and a method that isn't declared `const` can't
  be called on one. Before, `set(&x)` changed a `const int x`, and crashed
  on a `static const` one. To fix the new errors, declare the parameter
  `const &T` (or the method `const`) where it only reads. A function that
  takes `const &T` still fits a callback type that passes `&T`.
- **Slices are checked for how long their memory lives.** Returning a slice
  of a local array (directly, in a struct, or through a call), leaving one
  in a global or in the caller's memory, and using one after its block ended
  are errors, as they were for references. So is using a container's slice
  or reference after the container may have grown or was dropped
  (`Vec::as_slice()` then `push()`, `String::as_bytes()` then `drop()`).
- A struct holding a `&stack` reference to a local can't be returned.
- Casting a `&stack` reference to `&static`, `&heap` or `&arena<R>`, or a
  `const &T` to `&T`, requires `unsafe`.
- `std/ml`: functions that record their inputs in the autograd graph
  (`tensor_conv2d`, the losses, `forward()`, ...) take `&FloatTensor`, not
  `const &FloatTensor`, since `backward()` writes the inputs' gradients.
- A function that returns a value must return one on every path (`main`
  excepted). A constant division by zero, a constant shift by the type's
  width or more, a constant array index out of range (`a[1 + 2]`), a
  negative array size, an integer literal too large for any type, duplicate
  struct fields and braces initializing a union are errors too.
- A cast between a struct, tuple or optional and anything else, comparing
  such values (or arrays and slices) directly, and comparing an integer
  with a floating-point number (`d > 0`; write `d > 0.0`) are errors. They
  failed LLVM's verifier before.
- `safeguard` rejects a `Package.toml` with a key or table it doesn't know,
  naming the likely one (`unknown key 'libz' in [build]; did you mean
  'libs'?`); they were ignored.
- `int* a, b;` declares `b` as an `int`, as in C (it was an `int*`).

### Added

- More of C compiles as written: `unsigned x`, `long int`, `int const x`,
  `register`; lists of fields, globals and typedefs (`int x, *y, z[2];`);
  constant expressions as enumerators and case labels (`A = 1 << 3`);
  anonymous enums; `typedef struct { ... } T, *PT;`; `struct T;`; types and
  typedefs declared inside functions; nested initializers
  (`{{1, 2}, {3, 4}}`), `char s[] = "text"`, `T a[] = {...}` at file scope,
  addresses, strings, functions and enumerators in global initializers;
  arrays of function pointers (`int (*ops[2])(int)`); `T* p = 0`, and
  `p = &x` without a cast inside `unsafe`; `.5`, hex floats and octal
  escapes (`"\033[0m"` was a NUL followed by `33[0m`).
- `safec --lint` and `safeguard lint`: unused variables (SA003) and
  statements that are never reached (SA008).
- A floating-point condition (`if (d)`), as in C.
- The install scripts check the download against the release's SHA256SUMS,
  and install the newest stable release once there is one.
- Release builds for Linux arm64 and Intel Macs.
- A warning for an integer with a leading 0 whose value differs from C's
  (`017` is 17 in SafeC; octal is `0o17`).

### Fixed

- **`spawn_scoped` checks that its first argument is a function.** Anything
  else compiled, and the new thread jumped into it.
- Indexing or stepping a pointer to an undefined type, a `vec` of a
  non-numeric type, and `T... args` where `T` isn't a pack are reported as
  errors on their line instead of "LLVM module verification failed".
- On Linux arm64, the epoll reactor used x86's `struct epoll_event` layout, so
  `std/sched` and `std/async` programs never saw their sockets become ready.
- `#include <math.h>` failed to parse on Linux arm64. C declarations that use
  SIMD vector types are now left out; some were imported as a plain `float`.
- A constant cast of a floating-point number from 2^63 up to `unsigned long`
  (`(unsigned long)1e19`) gave the wrong value.
- **`spawn_scoped` joins each thread it started exactly once.** One in a
  branch that wasn't taken joined an uninitialized handle; in a loop only
  the last thread was joined; and `join(h)` was followed by a second join of
  the same thread at the function's return. Nor is a thread that failed to
  start joined at the end of its block.
- A value dropped by a `defer` written before the `spawn_scoped` that borrows
  it is accepted: the thread is joined before that `defer` runs.
- A static local inside a `defer` is one variable; each `return` had its own.
- `malloc_defer` works directly in a `case` of a `switch`.
- Comparing a `vec<T, N>` with a number or another vector type is an error; it
  failed LLVM's verifier.
- **std/tls: a digits-and-dots host that isn't a full IPv4 address
  (`https://127.1/`) skipped the certificate's name check** with the OpenSSL
  backend: any certificate from a trusted CA was accepted. It is an error
  now, as it was with SafeC's own backend.
- **Operands of compound assignments are checked** as those of `a + b` are:
  `p &= q`, `d %= d`, `opt += 1` and an overloaded struct's `s += t` failed in
  LLVM. `d += n` with a floating-point `d` and an integer `n` works, and so
  does `n + p` for a pointer `p`. `p * n`, `p + q` and `d % d` are errors.
- A call of a generic function or method with too few or too many arguments,
  or a generic method's argument of the wrong type, is an error; it failed in
  LLVM.
- **A function whose definition disagrees with its prototype** (`int f(int);`
  then `long f(int a) {...}`) is an error. Its callers read the wrong type.
- A generic struct that contains itself by value, or a call of a function
  whose result type is unknown or incomplete, is a located error, not a
  crash.
- `if (c) int x = 1;` (also after `else`, a loop's head and `defer`) is an
  error, as in C: `x` stayed visible after it, set or not.
- `if const` works inside `match` arms, `defer` and labelled statements, and
  a `consteval` call at run time is found there, in `unsafe` blocks and under
  casts too.
- Casts between floating-point numbers and pointers are errors.
- `v[i] op= x` on a vector's lane added for every operator but `-=`, `*=` and
  `/=`.
- A union's payload counted an array, slice or optional as 8 bytes and
  ignored padding, so storing a larger variant wrote past the union.
  Payloads are now as large and as aligned as the largest variant.
- `sizeof(x)` of a variable was 0; it is the size of the variable.
- Braces on a struct with bit-fields wrote the wrong fields.
- A struct that contains itself by value, `void v;`, and a name that is no
  type (`Foo x;`) are reported where they are written; they crashed the
  compiler or failed LLVM's verifier at 1:1. So are redefinitions.
- `p = &x` inside a nested block, where `p` and `x` belong to the same outer
  block, is no longer reported as escaping.
- Statements after a `break` in a `case`, with a label among them, generated
  invalid code.
- `Box<Nope>` with an unknown type is reported where it is written.
- `0of` crashed the compiler; a literal with no digits is an error.
- `safeguard run` exits with 1, not 255, when the build fails, and an
  unknown command suggests the likely one instead of printing all the help.
- `t.1.0` parses as two tuple accesses.
- `GuiTypeface::load_memory()` with an empty buffer kept a pointer to its
  own stack; `LFQueue::drop()` read its slice after freeing it.
- A cast to an array type (`(int[])0`) crashed the compiler; it is an error.
- **Windows.** std's own tests run there now, which found: programs using
  `std/ml` didn't link (two weak definitions of one function), nor did ones
  using `fenv_raise`, `signal_kill` or `signal_pause`; `FE_*` had Linux's
  values; `signal_raise` of a signal Windows doesn't have ended the program
  (it returns -1); a refused async connect could be reported as connected;
  a pipe's end of file was an error, and a pipe held 4 KB instead of 64;
  `time_gmtime` and `time_localtime` returned zeros; `mutex_trylock`
  succeeded in the thread that already held the lock; `rwlock_tryrdlock`
  and `rwlock_trywrlock` could report a lock they didn't get;
  `HttpServer::stop()` waited for idle connections to time out.
- `TestSuite` flushes after each test, so a crash or hang in a later one
  doesn't lose the results so far.

## [1.0.0-beta-7] - 2026-10-27

### Fixed

- **Compile time:** the memory-flow check grew exponentially with a run of
  `insert()` calls on one `BST<K, struct S, C>` (7 calls took 46 s,
  `tests/stdlib/tests/test_collections.sc` 23.6 s; now 0.2 s). Applying a
  callee summary nested a node inside a node's `val` once per call and
  multiplied the caller cells per dereference; cell paths are now bounded
  and aliased cells merged. `compiler/tests` can bound a test's compile
  time (`// MAX-SECONDS:`).
- A second `#include` of a C header imported through clang (`<math.h>`
  twice, or once more from another header) is a no-op instead of pasting
  the raw `/usr/include` header (16 errors).
- Diagnostics from inside an `#include`d file carry that file's name
  (stored diagnostics, e.g. the language server's, pointed at a freed
  string).
- `safeguard` links libm on Linux and the BSDs: a program using the C
  library's `<math.h>` (`sqrt`, `cbrt`, ...) without `std/math.h` failed to
  link.
- A use of a dropped or moved value through a method call (`b.len()`) is
  reported at the variable, not at the `(`; function references print as
  `fn R(Args)` / `?fn R(Args)` in messages (and doc JSON, and scc) instead
  of `&static const R(Args)`.
- `__VA_ARGS__` expands to every variadic argument (`F(1, 2, 3)` with
  `#define F(...) g(__VA_ARGS__)` gave `g(1)`).
- `#line N ["file"]` sets `__LINE__`, `__FILE__` and the locations of the
  code after it (it was ignored; compiler and selfhost).
- `atomic_cas` / `atomic_compare_exchange_strong` with `"release"` or
  `"acq_rel"` generate valid IR: the failure ordering is the strongest one
  allowed (relaxed / acquire), as in C11.
- `must_use` / `warn_unused_result` on one declaration of a function
  applies to it when another declaration (the definition) doesn't repeat
  it.
- `safec --emit-bin` no longer prints clang's "overriding the module target
  triple" warning: host builds name their triple in the IR.
- `safeguard --help` lists every option (`doc --home`, `--source-ref`,
  `--verbose`, `publish --no-verify`, `--dry-run`, `--remote`, ...); the
  smoke test checks it against the parser. `safeguard new`'s template calls
  `printf` without an unneeded `unsafe { }`, and the install scripts' help
  no longer names a stale release tag.
- Compiler build warnings (unused variables, missing field initializers,
  member initialization order).
- **Warnings on incremental-cache hits:** a cache hit skips lexing, parsing,
  sema and codegen, so a rebuild of an unchanged file printed none of their
  warnings (e.g. a non-exhaustive `switch`), and `safeguard build` showed them
  only on the first build. safec now stores the diagnostics a compile printed
  after preprocessing in a `.bc.diag` file beside the cached bitcode and
  prints them again on a hit. A cache entry without one (from an older safec)
  is a miss, and `--clear-cache` removes both files. The smoke test compiles a
  file twice into a fresh cache and compares the warnings.

- A local declaration whose type is a typedef name followed by two or more
  `*` (`Foo_t** x = pp;`, `Foo_t*** w;`) parses as a declaration instead of
  failing with "undeclared identifier"; nested prefix operators in
  expressions (`**pp`, `a * **pp`, `-*p`, `- -x`) parse too (compiler and
  selfhost).
- **Containers of `Drop` elements:** `HashMap<K, String>`, `StrMap<String>`,
  `List<String>`, `Stack<String>`, `Queue<String>`, `BST<K, String, C>`,
  `BTree<String>`, `StaticVec<String>` and `StaticMap<String>` failed the
  ownership check inside std (the value was not dropped on the OOM / full
  path, or was moved out of a node outside `unsafe`). Every container now
  owns its elements the way `Vec` does: overwriting a key drops the old
  value, a value that can't be stored is dropped, `remove()` / `pop()` move
  it out, `List::remove` drops the element it unlinks, and `clear()` /
  `drop()` drop every element still held (before, `StrMap::clear()` /
  `drop()` and the others released the storage but leaked the values).
  `BTree`, `StaticVec` and `StaticMap` live in place / over the caller's
  storage and have no `drop()`: `clear()` them. Don't free a container's
  values yourself before dropping it (`m.foreach(free_value); m.drop()`):
  drop the container alone.
- **`std::Reactor` is a `Drop` type:** it had no `drop()`, and `close_()`
  left the `sigfds` / `watched` tables allocated (and, on Windows, called
  `WSACleanup` even if `init()` had failed). `Reactor::drop()` closes it;
  `close_()` now also frees both tables, is idempotent (`kq = -1`
  afterwards) and leaves a reactor `init()` can reopen. The HTTP server's
  reactor threads drop their reactor (on the `init()` failure path too).
- **`WsConn` never touches a descriptor it doesn't own:** a zero-initialised
  `WsConn` (e.g. after a failed `accept()`) sent a close frame to fd 0 and
  closed it when dropped. New `WsConn::closed()` (fd = -1) is the starting
  value for `accept()` and std's own placeholders; `accept()` leaves the
  connection closed when it fails; `drop()` / `close()` and the send
  functions do nothing on a closed connection (fd < 0).
- `safeguard --help` lists the `arm-81m` target alias (Armv8.1-M,
  Cortex-M55/M85) with the others; the smoke test now checks the help
  against `safec --list-targets`.
- **`#include <math.h>` is the C library's header in a safeguard build:**
  safeguard put std/ itself on SafeC's include path (`-I <std>`), so a bare
  `<math.h>` (or `<time.h>`, `<stdint.h>`, `<ctype.h>`, ...) found std's
  header instead and `sqrt` & co. were undeclared. std is now reached only
  as `<std/...>` (its parent directory is on the path) — in builds, tests,
  `check`, `lint`, `doc` and dependency builds, and for std's own units.
  **Breaking** for code that included std headers without the prefix
  (`#include <io.h>`, `"prelude.h"`): write `<std/io.h>`. The `safeguard
  new` template says `<std/prelude.h>`; the smoke test builds a project
  using both `<math.h>` and `<std/math.h>`.
- **std/time links in the playground:** scc's runtime had no `gmtime_r`, so
  a program using std/time failed with "undefined function". The runtime
  now provides `gmtime_r`, `localtime_r` (UTC: the playground has no time
  zone), `mktime`, `strftime`, `strptime`, `clock_gettime` (the epoch: no
  clock) and `nanosleep`; a difftest corpus case checks them against glibc.
  `tools/genvfs.py` now embeds each bundled file in chunks of at most
  32 KiB: scc decodes a string literal into a 64 KiB buffer, so the grown
  runtime came out truncated in the self-compiled scc (bootstrap stage 2).

### Changed — no `void*` anywhere in std

- **The raw memory layer is bytes:** `alloc_raw_`, `dealloc_raw_`,
  `realloc_buf_raw_`, `safe_memcpy_raw_` and the other `std/mem.h` `_raw_`
  forms take and return `unsigned char*` (symbol names and ABI unchanged:
  `new T` still calls `std_alloc_raw_`); the generic `alloc` / `dealloc` /
  `safe_memcpy` wrappers cast inside `unsafe`.
- **Breaking:** the allocator traits (`Allocate` / `Deallocate`) and every
  std allocator (`BumpAllocator`, `PoolAllocator`, `SlabAllocator`,
  `TlsfAllocator`, `SecureAllocator`, `CountingAllocator`) hand out
  `?&heap unsigned char` instead of `?&heap void`, and `heap_alloc` /
  `heap_free` / `heap_realloc` use `&heap unsigned char`. A custom
  allocator changes its `alloc` / `dealloc` signatures the same way;
  `alloc_t` / `alloc_array_t` / `dealloc_t` are unchanged.
- `T x = malloc_defer(n);` now expands to `std::alloc(n)` plus a deferred
  `std::dealloc(x)`, taking `T` from the declaration (`auto` and `void*`
  keep `alloc_raw_` / `dealloc_raw_`, so `auto` is now `unsigned char*`).
- libc / OS / C-library declarations use typed handles: C's `FILE` is the
  opaque `CFile_`; pthread and Win32 synchronisation objects, `HANDLE`s,
  `DIR`, find handles, `timespec`, `struct tm`, `sigset_t`, `pollfd`,
  `epoll_event`, `kevent`, `fd_set`, `addrinfo` and `WSADATA` are passed as
  their (opaque or mirrored) structs; thread start routines, `signal()`
  handlers and comparators are `fn` types. The TLS backends declare
  OpenSSL's dlopen'd API (`SSL`, `SSL_CTX`, `BIO`, `X509`, ..., `dlsym`
  returning a function), CoreFoundation/Security and SChannel/crypt32 with
  opaque handle structs and one `fn` type per signature. The channel
  runtime (`__safec_chan_*`) takes a `SafecChan_*` and its 8-byte slot, and
  `__safec_thread_create` the task `fn` and its `?&Erased` argument.
- `tests/std_modules/api_lint.py` fails on any `void*` / `&void` (any
  region) in std's headers and sources, FFI externs included, with no
  exemptions (std/ml, std/gui and the CUDA/ROCm FFTs included, below).

### Changed — no `void*` left in std/gui

- **std/gui** has no `void*` at all, internal FFI included (public API
  unchanged): the X11, Wayland, Win32 and Cocoa backends and the EGL/GLES,
  D3D11 and Metal presenters declare their system APIs with opaque handle
  structs (`XDisplay_`, `WlDisplay_` / `WlProxy_`, `HWND_`, `ObjcId_` /
  `ObjcSel_`, `EGLDisplay_`, ...), typed `struct wl_interface` tables,
  Wayland dispatchers taking `?&Erased`, COM objects through a typed method
  table, one typed `objc_msgSend` cast per call shape, typed dlopen()/dlsym()
  lookups and byte pointers for pixel and property data; the portable core
  uses `safe_memset_obj` / `safe_memcpy` and byte-pointer identity compares.

### Changed — no `void*` left in std/ml

- **std/ml** (and std/dsp's `fft_cuda` / `fft_rocm`) has no `void*` at all:
  a tensor's `gradFn` is a `fn void(&DenseTensor<float>)` taking the node
  through its float32 layout (shared by every element type), the coherence
  internals take that `FloatTensor*`, and the GPU bindings (CUDA, NVRTC,
  cuBLAS(Lt), cuDNN, cuFFT, HIP, hiprtc, rocBLAS, MIOpen, hipFFT, Metal
  through the Objective-C runtime, Vulkan, WebGPU) declare each handle kind
  as its own opaque struct (`CuEvent_`, `CudnnTensorDesc_`, `HipModule_`,
  `ObjcSel_`, `VkDevice_`, `WGPUBuffer_`, ...; the shared declarations in the
  internal `cuda_ffi.h` / `rocm_ffi.h` / `mps_ffi.h`), device memory as
  `CuDevPtr_` / `HipDevPtr_`, kernel arguments as `CuKernelArg_` /
  `HipKernelArg_`, pNext / nextInChain chains as `VkNext_` /
  `WGPUChainedStruct`, and host buffers as `unsigned char*`; cuDNN's SDPA
  entry points are looked up as typed functions.

### Changed — no `void*` left in std/audio; fewer in std's internals

- **std/audio** has no `void*` at all, internal headers and FFI included:
  the audio/MIDI backend tables are `?&static AudioBackendVt_` /
  `MidiBackendVt_`, each backend's state is an opaque typed handle
  (`?&heap AudioStreamImpl_` / `MidiPortImpl_`), the stream buffers are
  `[]unsigned char` slices, the stream thread's body and the MIDI callback
  slot are `?fn`, dlopen()/dlsym() return `?&AudioLib_` / a function, and
  libasound, libjack, Core Audio, Core MIDI, WASAPI (COM) and WinMM are
  declared with opaque handle structs, typed callbacks taking `?&Erased`
  and byte pointers for their buffers.
- **Breaking:** `Audio::open_stream<T>` and `MidiIn::set_callback<T>` require
  `T: Send + Sync`: the callback runs on the audio/MIDI thread while the
  context stays reachable from its owner's (plain data and atomics pass; raw
  pointers, stack references and `!Send` handles are compile errors).
- `Reactor::poll_events_raw_`, `parallel_for_raw_`'s job, `sys_qsort` /
  `sys_bsearch` / `sys_atexit`, the HTTP server's handler context and the
  fs drivers use typed `fn` / `?&Erased` instead of `void*`;
  `dealloc_raw_((void*)p)` is the typed `dealloc(p)` throughout std.

### Changed — std's public API has no `void*` and no pointer + length pairs

std's public declarations no longer take or return `void*`, raw `T*`
buffers, `(pointer, length)` pairs or arrays through pointers.

- **Buffers are slices.** SafeC has no `&T[]` type; the equivalent is the
  built-in slice: `[]T` for a buffer the function writes, `[]const T` for one
  it only reads. A slice carries its length, indexing it is bounds-checked,
  and a fixed-size argument (a key, a nonce, a digest, a tag) is checked on
  entry (a short one panics instead of being read or written past).
  `std::str_bytes("text")` (`std/str.h`) gives a string's bytes as a
  `[]const char`, accepted wherever `[]const unsigned char` is expected.
- **Type erasure is typed.** Where std must store callbacks with different
  context types side by side (executors, wakers, timers, widgets, the VFS,
  audio/MIDI callbacks, HTTP handlers, DOM listeners, thread and task entry
  points), the slot is a `?&Erased` (`std/erased.h`) with a typed `fn`, filled
  only by generic methods that take a matching `fn(?&T)` / `?&T`. Opaque
  handles are typed too (`?&MtlObject`, `?&CudaNativeStream`,
  `?&struct GuiWindowState`, ...). The `void*` halves that remain are private
  (`*_raw_`, `*_n_`, std-internal headers) or FFI externs.
- `tests/std_modules/api_lint.py`, run by the smoke test, fails when a raw
  pointer appears in a public std declaration.

### Added — read-only, optional and checked slices; typed erasure

- Compiler: `[]const T` read-only slices (`[]T` converts to it implicitly;
  writing through one is an error), `?[]T` optional slices, slice-returning
  functions and slice-typed top-level declarations, `?fn R(Args)` nullable
  function references, range-checked re-slicing (`a[i..j]` traps when
  `i > j` or `j > len`, outside `unsafe`), `.len` / indexing / re-slicing on
  a slice-valued call, byte slices interconverting across `char`,
  `signed char` and `unsigned char`, `&s[i]` on a slice, slices of
  typedef/newtype elements (`[]Fixed`, `[]S24`), struct fields naming a
  struct defined later.
- `std/erased.h` (`Erased`), `std/audio/s24.h` (`S24`, a packed 24-bit
  sample), `std::str_bytes`, `struct TimeFields` (`std/time.h`),
  `RpcResult::bytes()`, `safe_memset_obj` / `mem_zero_secure_obj`,
  `Vec::from_slice` / `as_slice`, `Slice::from` / `as_slice`,
  `String::from_bytes` / `push_bytes` / `as_bytes`, `StaticVec::over` /
  `StaticMap::over` / `RingBuffer::over` / `LFQueue::over` on slices.

### Breaking changes — slices and typed erasure in std

Every change below is a signature change the compiler reports at each call
site (wrong argument count or type); none changes behaviour silently except
where noted.

- **I/O.** `Reader::read([]unsigned char)` / `Writer::write([]const unsigned char)`
  replace `read(buf, n)` / `write(buf, n)`; `read_exact(&r, buf)`,
  `write_all(&w, buf)`. `File`, `Pipe`, `BufReader`, `BufWriter`, `TcpStream`,
  `TlsStream`, `HttpChunkedWriter` follow. `File::gets([]char)`,
  `File::write_bytes(path, []const unsigned char)`, `file_read` /
  `file_write` on slices.
- **Formatting and strings.** `fmt_*` / `io_fmt_*` / `io_read_line` /
  `io_read_token` / `wasm_itoa` / `dom_get_prop_buf` / `time_format` write
  into a `[]char`. `str_copy([]char, src)`, `str_cat([]char, src)` and
  `str_ncat([]char, src, n)` are bounded by the slice, always NUL-terminate
  and return 1 when everything fit, 0 when truncated (`str_copy` no longer
  has `strncpy`'s missing-NUL case). `mem_chr([]const unsigned char, c)`.
  `String::from_n` / `push_n` / `string_from_n` are gone from the public API
  (use `from_bytes` / `push_bytes`); `String::join(sep, []String)`,
  `split*(…, []String)`.
- **Memory.** `safe_memcpy` / `safe_memmove([]T dst, []const T src)` copy
  `min(dst.len, src.len)` **elements** (not bytes) and return the count;
  `safe_memset([]T, val)`, `safe_memcmp([]const T, []const T)` (a shorter
  equal prefix compares less), `mem_zero_secure([]T)`. Callers that passed a
  byte count must pass a slice of elements now.
- **Time.** `time_gmtime` / `time_localtime` return a `struct TimeFields`
  instead of filling a 9-int array; `time_format([]char, fmt, &tm)`,
  `time_parse(s, fmt, &tm)`, `time_mktime(&tm)`.
- **Sorting.** `sys_qsort([]T, cmp)`; `sys_bsearch(&key, []const T, cmp)`
  returns `?unsigned long` (the index) instead of `?&T`.
- **Collections.** `Vec::from_arr` → `Vec::from_slice`; `Vec::extend([]const T)`;
  `push_all` / `enqueue_all` / `arr_*` on slices; `StaticVec::over([]T)`,
  `StaticMap::over([]StaticMapSlot<V>)`, `RingBuffer::over/write/read/peek`
  on slices; `LFQueue::over([]T)`.
- **Allocators and memory-mapped I/O.** `BumpAllocator` / `PoolAllocator` /
  `TlsfAllocator::over([]unsigned char)`,
  `SlabAllocator::over([]unsigned char, obj_size)`,
  `DmaBuffer::wrap([]unsigned char, phys)`.
- **Async, sync, threads.** `Waker`, `Context`, `TaskHeader`, `Task`,
  `thread_create`, `parallel_for`, channels: typed `?&Erased` contexts
  (`Waker::empty_()`); async net writes take `[]const unsigned char`.
- **Audio / MIDI.** `AudioIo`'s buffers are byte slices with typed slice
  accessors (`output_f32()` → `[]float`, `input_f32()` → `[]const float`,
  `output_i24()` → `[]S24`, …); `audio_convert.h` and the MIDI API
  (`MidiMsg::of`, `midi_build_sysex`, `MidiParser::new`, `encode`,
  `get_message`, `send_message`, `MidiEvent.bytes`) on slices.
- **DSP.** FFT / DFT / DCT / windows / convolution / resampling / imaging /
  STFT / CQT / CWT / minimum-phase / z-transform take slices (lengths come
  from the slices; DFT / DCT / convolution / imaging / STFT / CWT /
  minimum-phase now return `int`, 0 when an output is too short);
  `FirFilter` / `IirFilter` / comb / Karplus-Strong constructors take their
  coefficient and history buffers as slices (a comb's delay is
  `history.len`); `process_block([]const T in, []T out)`, `pluck([]const T)`,
  `filter_impulse_response` / `filter_step_response` / `generate_block` on
  slices; `AudioBuffer` frames, `cuda_` / `rocm_fft*` on slices.
- **Crypto.** `Hasher::update([]const unsigned char)` / `finish([]unsigned char)`,
  `sha1` / `sha256` / `sha384` / `sha512(data, digest)`, `Hmac::new(fresh, key)`,
  `hmac_sha256(key, data, out)`, `hkdf_extract(fresh, salt, ikm, prk)`,
  `hkdf_expand(fresh, prk, info, out)`, `digest`, `mgf1_xor`, AES (ECB / CBC
  / GCM), ChaCha20 / Poly1305 and the AEAD, `ct_eq` / `ct_is_zero` /
  `ct_copy_if`, X25519, EC (keygen, ECDH, ECDSA), RSA, `BnMont`, X.509,
  `RngCtx::fill` and the TLS record layer take slices. A user-defined
  `Hasher` must implement the slice signatures.
- **Networking, HTTP, RPC.** `NetDriver::transmit([]const unsigned char)`,
  `TcpConn::send` / `read`, `ip_checksum`, `tcp_checksum`; `http_request`,
  `http_request_timeout`, `http_post`, `http_fetch`, `http_post_url`,
  `http_build_response`, `HttpResponse::bytes` / `set_body_bytes`, the
  chunked coding, `MultipartBuilder::add_file`, `SseParser::feed`,
  `WsConn::send_binary` take `[]const unsigned char` bodies (empty = none);
  `RpcMethodHandler` is `fn RpcResult([]const unsigned char)` and
  `rpc_call(…, []const unsigned char)`. Handler/router state and connection
  readers are typed (`?&Erased`).
- **Filesystems.** `BlockDriver` / `BlockDevice` read and write slices;
  `VfsOps` is a table of typed `?fn` entries over `&Erased`;
  `VfsNode::read` / `write` and the drivers' `read` / `write` on slices;
  `VfsNode::readdir` is generic over the user data.
- **Encoding and serialization.** `base64_encode`, deflate / gzip / zlib,
  `ascii_is_valid_bytes`, `QueryParams::parse_bytes`, `PbReader::new([]const
  unsigned char)`, `PbReader::read_length_delimited` returns
  `?[]const unsigned char`, `pb_write_bytes_field(&out, field, bytes)`.
- **SIMD and ML.** `vm_exp_f32` / `vm_tanh_f32` / `vm_sigmoid_f32([]const float,
  []float)`; `sgemm` / `sgemm_serial` take slices and return 0 when one is
  too short for its dimensions. The host-array GPU ops (`cuda_` / `rocm_` /
  `mps_` / `spirv_` / `webgpu_` `*_f32`, including `*_matmul_f32`), buffer `upload` / `read` / `write`,
  the float16 bulk conversions, `DenseTensor::from_1d([]const float, grad)`,
  `from_2d([]const float, rows, cols, grad)`, `SparseTensor::new_csr`,
  `HalfTensor` / `BF16Tensor::gemv` / `gemv_batch` take slices; tensor
  `grad_fn`s are typed; the CUDA `*_persistent` raw-handle API is removed
  (use `CudaBuf` / `CudaHalfBuf`); Metal / CUDA / ROCm native handles are
  typed opaque structs.
- **GUI (signatures only).** Widget and window callbacks are typed `?fn`
  with `?&Erased` data; `GuiWindow.platform` is a `?&struct GuiWindowState`;
  `GuiCanvas::set_dash([]const float, offset)`, `fill_text_n([]const char, x, y)`,
  `GuiPath::polygon([]const float)`, `GuiImage::load_png([]const unsigned char)`,
  `GuiTypeface::load_memory(_index)` / `measure_n`, `GuiTextLayout::build`,
  `gui_utf8_next([]const char, &i)`; `gui_window_presenter_name` returns
  `const &char`.
- **Low level.** I2C (`I2cChip`, `I2cBus::write/read/write_read`) and SPI
  (`SpiDevice::write(tx, ?rx)`, `read(rx)`) on slices;
  `Mailbox::send(pid, type, []const unsigned char)`; syscall and ISR tables
  hold `?fn`; `signal_handle` returns `int` (0 / -1) instead of an opaque
  previous handler; `FuzzTarget::run([]const unsigned char)` and fuzz
  targets are `fn void([]const unsigned char)`.
- Compiler: casting a slice to a pointer (`(T*)s`) is now an error (it used
  to reach LLVM and fail verification); use `s.ptr`.
- scc (`selfhost/`) follows: it compiles the slice forms above (`[]T`
  returns and fields, `[]const T`, `?[]T`, `?fn`, byte-slice conversions,
  the slice-to-pointer cast error), and its bundled std (`src/vfs.sc`) is
  regenerated from the slice-based headers.

### Added — self-hosted compiler (selfhost/)

- **scc**, a SafeC compiler written in SafeC, is in the new top-level
  `selfhost/` directory. It compiles SafeC straight to a WebAssembly binary,
  with no LLVM and no linker. It has its own lexer, preprocessor, parser,
  semantic analysis with safec's safety checks and diagnostics, and wasm
  backend, plus a small runtime written in SafeC. `selfhost/SUBSET.md`
  lists the supported language subset.
- scc builds with the C++ `safec`, both natively (`selfhost/build.sh`) and
  as WebAssembly (`selfhost/build-web.sh`). It also compiles itself:
  `selfhost/bootstrap.sh` checks that the self-compiled compiler reproduces
  itself byte for byte.
- There is a playground API for running SafeC in the browser:
  `selfhost/web/scc.js` provides `compile(source)` and
  `run(wasm, { stdout, stdin })`, with time and memory limits in a Web
  Worker. The contract is in `selfhost/web/README.md`.
- A differential test harness, `selfhost/tests/difftest.py`, compiles the
  book and reference programs, a corpus and negative tests with both
  compilers and compares the results. It also runs `compiler/tests`
  compile-only. CI runs all of it on Linux, in the new `selfhost` job.

### Added — `safeguard doc` and `safeguard publish`

- `safeguard doc` generates a package's API reference into `build/doc/`, like
  rustdoc: per-item pages (structs, unions, enums, traits, functions,
  macros, constants, type aliases) with highlighted declarations, Markdown
  doc comments, intra-doc links (`[Vec::push]`), code examples and source
  links; a module tree (one module per header); highlighted source pages;
  client-side search (a SafeC program compiled to wasm32 on `std/wasm/dom`);
  light and dark themes; links into std's published reference; a link check
  of the result. `--serve` serves it over `std/http`, `--std` documents std
  itself.
- `safec --emit-doc-json`: the declarations of the inputs — kinds, names,
  namespaces, generics and bounds, parameters, fields, methods, enumerators,
  macros, signatures and locations — with their doc comments, as JSON, from
  the real front end (parse only). `--doc-root` / `--doc-extern` /
  `--doc-private` select what is listed.
- Doc comment conventions: `///`, `/** */`, trailing `///<`, `//!` module
  docs, and std's plain `//` comments above or beside a declaration;
  `@hidden`. See the SafeC docs' *Doc Comments* page.
- `safeguard/doctool`: **safec-doc**, the generator `safeguard doc` runs, a
  SafeC program on `std/serial/json`, `std/serial/markdown` (render hooks),
  scx templates, `std/dir`, `std/path`, `std/http` and `std/wasm/dom`.
  Releases ship it prebuilt (`bin/safec-doc`, `share/safec/doctool/`);
  from a source checkout it is built on first use and cached.
- `safeguard publish` prepares a library's git repository for publishing:
  `git init`, `.gitignore`, README/LICENSE/metadata checks, `--bump`
  (semver), and CI for GitHub Actions (default), GitLab CI, Gitea or Forgejo
  Actions (`--ci=`) that builds and tests on Linux/macOS/Windows and, on a
  tag, attaches prebuilt static and shared libraries per OS/arch to a
  release and deploys `safeguard doc` to the repository's Pages. A dry run
  unless `--write`; `--tag` commits and tags, `--push` pushes.
- `Package.toml`: `[package]` `repository`, `homepage`, `documentation`,
  `readme`, `keywords`; a `[publish]` table (`ci`, `branch`, `tag_prefix`,
  `pages`, `release`).
- `safeguard build --crate-type staticlib|cdylib|bin` overrides
  `[build] crate_type`.
- `examples/doc_demo`: a documented example library.

### Added — ownership checks (`Drop`) and thread safety (`Send`/`Sync`)

- **`Drop`**: a type with a `void drop()` method, or one holding such a
  value, must be dropped or moved exactly once on every path (`return`,
  `break`, `continue`, `goto`, `match`, `defer`, loops). Leaks, use after
  drop or move, double drops, overwriting a live value, and dropping or
  moving a value out of borrowed memory are compile errors, with a note at
  the declaration. Checked per generic instantiation; panicking paths are
  exempt. No run-time cost: nothing is inserted.
- `consume` methods (`int close() consume;`) destroy their receiver like
  `drop()`; destructors must take apart every owned field. `drop(x)` (drop
  glue for any type), `needs_drop(T)`, conditional `void drop() if (cond);`,
  and `forget(x)` (only in `unsafe`). `std/ownership.h`: `std::replace`,
  `std::swap`.
- A reference a method returns into its receiver borrows from it: using it
  after the receiver is dropped or moved is an error (`MutexGuard::get()`,
  `Vec::at()`).
- **`Send` / `Sync`**, derived from each type's structure, overridable with
  `unsafe impl Send/Sync;` and `impl !Send/!Sync;`, usable as generic
  bounds. `spawn` takes only static data that is Sync (or synchronizes its
  own writes); `spawn_scoped` lends a local until it is joined (no access
  meanwhile for a mutable lend; the local must outlive the join);
  `chan_send` needs a Send value and moves it.
- `std/thread.h`: `thread_spawn` / `SpawnedThread<T, R>` (moves its
  argument into the thread, `join()` returns the result), `Mutex<T>` /
  `MutexGuard<T>` (the value only through the guard, unlocked by its
  `drop()`), `RwLock<T>`. `std/atomic.h`: `AtomicInt`, `AtomicLong`.
- `Result::unwrap()` / `unwrap_err()` (consume).

### Changed — ownership

- The standard library's owning types implement `Drop`: collections,
  `File`, directories, sockets, TLS, HTTP, threads, sync primitives, GUI,
  audio/MIDI, async (futures, tasks, wakers, executors, channels), ML
  containers. `free()`/`close()`/`destroy()` stay as `consume` aliases.
  `Vec::clear()`/`drop()`/`set()` drop the elements they discard.
- `ThreadPool::spawn`/`block_on`, `Chan<T>`, `AsyncChannel<T>` and
  `Oneshot<T>` require Send values; GUI windows are `!Send`.
- Dropping a spawned, unfinished `AsyncTask` panics instead of leaving its
  executor to poll freed memory.

### Fixed — found by the ownership checks

- Leaks, double frees and use-after-frees across std, tests and examples,
  among them: `TlsStream::client()`/`TlsAcceptor::new()` failures kept
  their backend state; a failed client-certificate CertificateVerify, the
  GUI SVG renderer (a use after free of a by-value `String`), widget and
  PNG loaders, static-file and router helpers, URL/header/query removal,
  `Audio::open` (a value used after being moved), LLM and LoRA/JiT ML
  paths (double frees), and safec-doc's link checker.

### Changed

- `safeguard test` in a library package (`staticlib`/`cdylib`) builds the
  library and links it into each test, with `src/` on the include path.
