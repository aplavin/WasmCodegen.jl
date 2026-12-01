# WasmCodegen.jl

[![CI](https://github.com/gbaraldi/WasmCodegen.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/gbaraldi/WasmCodegen.jl/actions/workflows/CI.yml)
[![Examples](https://github.com/gbaraldi/WasmCodegen.jl/actions/workflows/Pages.yml/badge.svg)](https://gbaraldi.github.io/WasmCodegen.jl/)

**[Live examples](https://gbaraldi.github.io/WasmCodegen.jl/)**: pages that run compiled Julia in
the browser (ODE solvers, a ModelingToolkit model, Julia's parser, image filters), built from
`main`.

A compiler from Julia to WebAssembly with garbage collection (WasmGC), working like
`juliac --trim`. From entry points, it collects the closed world of code they can run,
using Julia's own inference. It compiles that code to a Wasm module and serializes the
Julia objects the code refers to into the module. A program can build its data natively at
compile time (an `ODEProblem`, an integrator after `init`, a lookup table), and the module
starts with that data instead of the code that built it.

No Julia runtime is linked. WasmGC provides allocation and garbage collection, and
generated code handles object layout and type tags. What libjulia's C code does
otherwise (IO, 128-bit arithmetic, `memmove`, Unicode tables, `strtod`, hashes, random
seeds, BLAS and LAPACK) is a small runtime written in Julia and compiled into the module on
demand, over a few host imports (from JavaScript, or WASI).

**Status: experimental.** The supported subset is what `juliac --trim=safe` accepts: no
dynamic dispatch. Julia 1.13 is the main target, and 1.12 also works. Programs that run
today include OrdinaryDiffEq's `Tsit5` on an `ODEProblem` built at compile time, its implicit
`Rodas5P` on a stiff PDE with LinearSolve's solvers for its linear systems, a
ModelingToolkit model, JuliaSyntax (Julia's parser), Random (bit-identical streams),
dictionaries, exceptions (`try`/`catch`/`finally`, with Wasm's exception handling),
LinearAlgebra (BLAS and LAPACK in the runtime), LinearSolve's pure-Julia solvers (its
default algorithm, the blocked `GenericLUFactorization`, `SimpleLUFactorization`, PureKLU on
sparse matrices, Krylov.jl's and its own GMRES), printing to `stdout` (`show` of arrays and
tuples too), and the programs of JuliaC.jl's tests (dispatch over concrete types,
reductions, sorting, concatenation).

## Example

```julia
using WasmCodegen

function f(n::Int)
    v = [sin(i * 0.1) for i in 1:n]
    println(Core.stdout, "sum = ", sum(v))
    return maximum(v)
end

c = WasmCodegen.compile(f, (Int,))           # or compile([(f, (Int,)), (g, (Float64,))])
write("f.wasm", c.bytes)
```

```js
// node --experimental-wasm-exnref run.mjs, with js/julia.mjs copied next to it
import fs from 'node:fs';
import { instantiate } from './julia.mjs';
const { instance } = await instantiate(fs.readFileSync('f.wasm'));   // output to the console
console.log(instance.exports.f(100n));      // Int is an i64: a BigInt
```

The module imports what it needs of the host (output, a random seed, a clock), in one of
two interfaces, `Config(host = ...)`:

- `:js` (the default): a few functions of the import module `julia`, which
  [`js/julia.mjs`](js/julia.mjs) provides (its `instantiate`, or `createHost` for the
  imports alone). `WasmCodegen.JS_HOST` is its path, to copy next to a module. ENV in a JS
  host: a program started with no environment variables (`setenv` and `unsetenv` change
  the module's own; the host's environment is WASI's, below). `Base.Sys` in a JS host:
  Julia's convention for JavaScript VMs (`Sys.KERNEL === :Emscripten`, `Sys.isjsvm()`,
  `Sys.ARCH === :wasm64`), `Sys.CPU_THREADS` the host's `navigator.hardwareConcurrency`.
- `:wasi`: [WASI preview 1](https://github.com/WebAssembly/WASI/blob/main/legacy/preview1/docs.md)
  (`fd_write`, `random_get`, `clock_time_get`), for WASI runtimes, as other languages
  compiling to Wasm do (Go's `wasip1`, Kotlin's `wasmWasi`). The module exports its
  `memory` (a page, for the data of WASI calls) and runs its initialization from
  `_initialize`, as a WASI reactor; `js/julia.mjs` runs these too, where JavaScript has
  no WASI (browsers, Cloudflare Workers), without a filesystem. Its `Base.Sys` is the build
  machine's (as are, for both hosts, choices Base and packages made when they were loaded,
  `@static if Sys.isapple()`). In Node, with `node:wasi`:

```js
import { WASI } from 'node:wasi';
const wasi = new WASI({ version: 'preview1' });
const { instance } = await WebAssembly.instantiate(await WebAssembly.compile(bytes), wasi.getImportObject());
wasi.initialize(instance);
instance.exports.f(100n);
```

A program can call functions of a host of its own: `Config(import_libraries = ["lib"])` makes a
`ccall((:name, "lib"), ...)` a call of the Wasm import `lib.name`, by the C ABI of wasm64, as a
call into a C library (below): integers and floats as they are, structs by value, varargs, and
pointers (`Ptr{T}`, `Ref{T}`, `Cstring`) as 64-bit addresses (BigInts) in the module's `memory`.
A pointer into a Julia object (an array, a string, a `Ref`) is the address of a copy of the
object made for the call and written back into it after the call:

```julia
using WasmCodegen
send(n::Int) = (v = fill(0x2a, n); ccall((:message, "page"), Cvoid, (Ptr{UInt8}, Csize_t), v, n); n)
doubled(n::Int) = (v = Float32.(1:n); ccall((:double, "page"), Cvoid, (Ptr{Float32}, Csize_t), v, n); sum(v))
c = WasmCodegen.compile([(send, (Int,)), (doubled, (Int,))];
                        config = WasmCodegen.Config(import_libraries = ["page"]))
write("send.wasm", c.bytes)   # imports page.message(position, length), exports memory
```

```js
const { instance } = await instantiate(fs.readFileSync('send.wasm'), {
  imports: (host) => ({ page: {
    message: (p, n) => deliver(host.bytes(p, n).slice()),
    double: (p, n) => {
      const b = host.bytes(p, 4n * n), v = new Float32Array(b.buffer, b.byteOffset, Number(n));
      for (let i = 0; i < v.length; i++) v[i] *= 2;   // written back into the Julia vector
    },
  } }),
});
instance.exports.send(1024n);
instance.exports.doubled(3n);   // 12
```

`host.bytes(position, length)` is a `Uint8Array` view of the memory (`host.string` decodes it
from UTF-8). The copy is the function's until it returns: a call from the function back into the
module may grow the memory, which detaches existing views, so copy the bytes (`.slice()`) to keep
them. A module without a C module has a memory of its own for this, whose stack holds a call's
copies; for `host = :wasi`, whose memory is WASI's, the imports take scalars only.
`examples/jsbytes` gives a message to a page this way, and compares it with reading it by calls
of an export.

A program can also call a C library compiled to Wasm, linked with the module at instantiation:
`Config(c_linkage = CLinkage(libraries = [libfoo]))` makes a `ccall((:name, libfoo), ...)` a
call of the export `name` of a C module for wasm64 (emscripten's `-m64`), whose memory the
module imports as its own (and exports as `memory`), as unmodified bindings (CImGui.jl's) call
it natively. `libfoo` is
the library's identity, its value when the module is compiled (a JLL's path). Arguments and
results follow the C ABI (structs by value, results by sret, varargs); a pointer without owner
is an address in the C module's memory (`Libc.malloc`, C's results, `unsafe_load` and
`unsafe_store!` of C's structs), and a pointer into a Julia object (an array, a string, a `Ref`)
is passed as the address of a copy of the object, written back after the call: O(n) per call,
so data passed at every call is better kept in C memory. The C module provides, besides the
functions the program calls and its `memory`, every export the module may import: its stack's and
its allocator's (`-sEXPORTED_FUNCTIONS=_malloc,_free,_calloc,_realloc,_emscripten_stack_get_current,__emscripten_stack_alloc,__emscripten_stack_restore`;
`calloc` and `realloc` only for `Libc.calloc` and `Libc.realloc`; the names are `CLinkage`'s options),
and its instance's raw exports are the import module `c` (emscripten's `Module.wasmExports`
wraps some of a memory64 module's, so take them where it instantiates the module, e.g. in its
`instantiateWasm`):

```js
import createC from './libfoo.mjs';                  // emcc -m64 -sMODULARIZE -sEXPORT_ES6 ...
let c;
await createC({ instantiateWasm(imports, done) {
  WebAssembly.instantiate(fs.readFileSync('libfoo.wasm'), imports)
    .then(({ instance }) => { c = instance.exports; done(instance); });
  return {};
} });
const { instance } = await instantiate(fs.readFileSync('f.wasm'), { imports: { c } });
```

[DESIGN.md](DESIGN.md) §11 describes the model and its limits (one C module, 64-bit, `host =
:js`; no C callbacks into Julia yet).

WASI file paths use absolute preopen names and a virtual working directory (`PWD`, or the
first preopen). Preopens must occupy contiguous descriptors starting at 3; the first EBADF
ends discovery. Resolution uses the longest component-prefix match. `.` and `..` after a
symbolic link apply to its target, as the kernel resolves them; `cd(f, dir)` restores the
old directory by path, so renaming that directory can prevent restoration. Permission bits, uid/gid and block counts are synthesized unless
a mode provider is installed. Default modes do not enforce access or guarantee 0600/0700
privacy for temporary files/directories. Access checks approximate owner bits, not ACLs or
effective credentials. Preview 1 metadata timestamps cannot represent times before 1970.

File IOStreams buffer as Julia's `ios.c` does (32 KiB; writes held until a flush, a seek, a
read or a close; reads larger than most of the buffer read directly); `flush` does not promise
durability. Writes out retry EINTR, EAGAIN and no progress from the unwritten suffix, as
`ios.c`; an error after a partial write leaves that prefix written and is the flush's or the
close's error. Raw `jl_fs_read`
and `jl_fs_write` return counts or negative errors as libuv's do: a read is one read (all of
a file's bytes asked, but at its end), a write writes all but at an error after some; both
retry EINTR and report EAGAIN. `jl_fs_sendfile` copies at most 1 MiB per call. Positional IO
uses `fd_pread`/`fd_pwrite` and never moves the source/current file offset.

Creation followed by mode adjustment is not atomic. If a mode query or adjustment fails,
the created object is removed and a newly opened descriptor is closed.
Path-based mode adjustment has replacement races. Atomic create-with-mode and
identity-checked chmod require a stronger host interface and are outside this contract.
Directory records up to 1 MiB and symbolic-link targets shorter than 1 MiB are supported;
ambiguous full buffers grow to that bound and then report ENAMETOOLONG.

`compile` throws `UnsupportedConstructs` with the statements it cannot compile and the
method instances they are in, as juliac's verifier reports what it cannot trim. The module
it returns is optimized by `wasm-opt -O3` (Binaryen_jll); `Config(optimize=nothing)` gives
the raw module, for debugging the code generator only.

Each example builds a page: `examples/lorenz` solves the Lorenz system with adjustable
parameters, `examples/mtk` simulates a ModelingToolkit model with sliders,
`examples/brusselator` solves a stiff reaction-diffusion system with a choice of LinearSolve's
solvers, `examples/juliasyntax` parses Julia source in the browser, and `examples/images`
filters images with ImageFiltering's `imfilter` and a kernel of your choosing. The pages, built
from `main` by the Pages workflow (`examples/site`), are at
https://gbaraldi.github.io/WasmCodegen.jl/.

## Host runtimes

The supported hosts are Node.js, wasmtime and Cloudflare workerd. The sections
below say what each needs and what doesn't work yet.

Modules use WasmGC and typed function references. A program that catches exceptions also
uses exception handling with `exnref`; one that catches none traps on a throw instead.

### Node.js

Node 24 is the reference host: the tests run there. Node 24.21 enables `exnref` and JSPI
(JavaScript Promise Integration) by default, so the tests pass no Wasm flags. JSPI is
needed by the host's events (`host_extensions = [:julia_io]`, `js/julia_io.mjs`) and by
Tasks on JSPI (`tasks = :jspi`, `js/julia_task.mjs`). On a Node without JSPI by default,
these need `--experimental-wasm-jspi`.

For speed, keep the defaults: `wasm-opt -O3` and Node's own tiering. Node's
`--liftoff-only`, `--no-liftoff` and `--no-wasm-dynamic-tiering` were each slower in
[#43](https://github.com/gbaraldi/WasmCodegen.jl/issues/43).

### Browsers

Only V8 has been checked, through Node and workerd. No minimum browser version has been
verified. The example pages' error message gives the versions that added WebAssembly GC
(Chrome 119, Firefox 120, Safari 18.2), which is not all a module may use. Browser support
for `exnref` and JSPI hasn't been tested here.

### wasmtime

Tested with wasmtime 50.0.1.

- **Support.** GC, typed function references and exceptions (`exnref`) are Tier 1 and
  enabled by default with Cranelift
  ([status](https://github.com/bytecodealliance/wasmtime/blob/v50.0.1/docs/stability-wasm-proposals.md)).
  A module that imports nothing, such as a Tsit5 solve, runs with the default flags and
  gives Node's results. A `host = :js` module that imports `julia` functions doesn't run as
  is: `js/julia.mjs` implements them in JavaScript, and an embedder would have to provide
  its own.
- **WASI imports.** wasmtime rejects `host = :wasi` modules built with the current
  WasmBuilder at instantiation, with `types incompatible`: WasmBuilder puts every type in
  one recursion group. Modules built with
  [gbaraldi/WasmBuilder.jl#2](https://github.com/gbaraldi/WasmBuilder.jl/pull/2) (import
  types in recursion groups of their own, not merged) run, and give `node:wasi`'s output.
- **GC heap size.** The default collector is the copying collector. On a Dict/String loop
  that keeps a Dict alive, its heap stayed small and it collected constantly; a 64 MiB
  initial heap made the loop about 5.6× faster (4.76 s to 0.85 s), for about 64 MiB more
  memory. For allocation-heavy code, try a bigger initial heap:

  ```
  wasmtime run -O gc-heap-initial-size=67108864 --invoke f module.wasm 100
  ```

  An embedder sets
  [`Config::gc_heap_initial_size`](https://github.com/bytecodealliance/wasmtime/blob/v50.0.1/crates/wasmtime/src/config.rs#L1521).
  Keep the copying collector: with `-C collector=drc` the same loop took about 4× as long
  as with the default, and DRC doesn't collect cycles.
- **Tasks.** Tasks on JSPI (#37) import JSPI functions from JavaScript, so they don't run
  on wasmtime. Wasm stack switching could replace them, but wasmtime has it at Tier 3,
  off by default, and only on x86_64 Linux.
- **Threads.** Shared memory and atomics (Tier 2) share linear memory only, not WasmGC
  objects, which every Julia object is here. Sharing those needs shared-everything
  threads, which wasmtime hasn't implemented
  ([#9466](https://github.com/bytecodealliance/wasmtime/issues/9466)). wasi-threads, a
  thread-spawning ABI, is [legacy](https://github.com/WebAssembly/wasi-threads) and Tier 3
  in wasmtime. Independent instances on separate threads need none of these.

### Cloudflare workerd and Workers

Supported on `js/julia.mjs`, for `host = :js` and `host = :wasi` modules, with
`js/julia_task.mjs` for Tasks on JSPI and `js/julia_io.mjs` for timers. Tested locally with
workerd 1.20261031.1 (V8 15.7) and not deployed. [`examples/workerd`](examples/workerd)
serves a Worker that runs a Lorenz solve, the tests' Tasks program (#37: tasks, timers,
channels) and a WASI program that reads its environment and the clock, and compares their
output with Node's and native Julia's.

- **WASI from `js/julia.mjs`.** workerd's `node:wasi` throws `ERR_METHOD_NOT_IMPLEMENTED`
  from its constructor. `createHost({ env, args })` provides WASI preview 1 instead: the
  environment, the clocks, randomness and the standard streams, and arguments, which
  WasmCodegen doesn't read yet (a module's `ARGS` are still those of the process that
  compiled it, where `juliac` empties them and fills them from the command line). It exposes
  no filesystem: no directory is preopened (workerd's own `/tmp` and `/bundle` included),
  so file operations fail as for a path out of the preopens.
- **Modules compiled ahead of time.** Compiling at request time is disallowed ("Wasm code
  generation disallowed by embedder"). Configure each module as a Wasm module of the
  Worker (`(name = "m.wasm", wasm = embed "m.wasm")` in workerd's configuration;
  `import m from './m.wasm'` with Wrangler) and pass the `WebAssembly.Module` it imports to
  `instantiate` or `WebAssembly.instantiate`.
- **Compatibility flags.** `nodejs_compat`, for `julia_io.mjs` and `julia_task.mjs`, is on by
  default from the compatibility date 2026-08-04. JSPI needs no flag. JS string builtins
  (`wasm:js-string`) and string constants need `wasm_esm_integration_builtins`
  (`compatibilityFlags = ["wasm_esm_integration_builtins"]`, or `compatibility_flags` in
  `wrangler.toml`); WasmCodegen's modules use neither.
- **Production limits** ([limits](https://developers.cloudflare.com/workers/platform/limits/)),
  which local workerd doesn't enforce: 128 MB of memory per isolate, including Wasm; CPU
  time per HTTP request, 10 ms on the Free plan and 30 s by default (up to 5 minutes) on
  the Paid plan; 64 MiB of uncompressed bundle; 1 s of startup. A Worker's clocks advance
  only between I/O operations.

### Not supported or untested

- **WasmEdge** 0.18.1 is not a supported host, and WasmCodegen's output hasn't been tried
  there. Its [0.18.0 release](https://github.com/WasmEdge/WasmEdge/releases/tag/0.18.0)
  turned on the Wasm 3.0 proposals, including exception handling, function references and
  tail calls, by default. Its [proposal tracker](https://github.com/WasmEdge/WasmEdge/issues/4825)
  still lists GC as unfinished (a real runtime collector,
  [#4156](https://github.com/WasmEdge/WasmEdge/pull/4156)), as well as stack switching and the
  component model.
- Other engines and runtimes haven't been tried: Wasmer, wazero, Deno and Bun.

## How it works

- **The program's world.** The program is inferred in a world with juliac's trim patches
  (method redefinitions from JuliaC.jl) and the pseudo-runtime's own (`src/trim`), such
  as IO through a host import instead of libuv. The patches are deleted afterwards. The
  compiler itself runs in the world it was loaded in. A long-lived process (a compile server,
  a system image) can install the patches once with `install_trim_patches!()` instead, so that
  compilations do not invalidate the native code of the packages it keeps loaded
  ([DESIGN.md](DESIGN.md) §1).
- **Collecting.** `Core.Compiler.compile!` with a Wasm interpreter, as juliac's
  `typeinf_ext_toplevel` does, so the code compiled is the code juliac compiles.
- **Structuring.** Each function's IR is turned into structured control flow by
  [IRStructurizer.jl](https://github.com/maleadt/IRStructurizer.jl), with structured exception
  handling (`exceptions = :structured`). Until a release has it, `Project.toml` installs it
  from a commit of its main branch.
- **Emitting.** Values follow JuliaCodegen.jl's representations. Isbits values are inline
  (Wasm locals, multi-value returns), everything else is a WasmGC object with a type tag.
  `Memory` is a Wasm array, and Base's `Array` code compiles from its Julia source.
  Pointers are an address plus the object they point into, so Base's pointer code works.
  Modules are built and validated with
  [WasmBuilder.jl](https://github.com/gbaraldi/WasmBuilder.jl).
- **Optimizing.** The code generator emits simple code (a local per value, a helper per
  type for memory access and boxing) and leaves locals, the operand stack and inlining to
  `wasm-opt`.
- **The image.** Constants and global variables, and everything reachable from them,
  become immutable globals in the module, with identity preserved and cycles completed by
  the start function.

[DESIGN.md](DESIGN.md) describes each part.

## Tests

`Pkg.test()` compiles each test program, runs it in Node.js 24 (`NodeJS_24_jll`), and
compares the result with native Julia. Modules are validated by WasmBuilder, and also by
`wasm-tools` when it is installed.
