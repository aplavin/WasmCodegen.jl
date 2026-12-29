# WasmCodegen.jl design

WasmCodegen compiles Julia programs to WebAssembly with the GC proposal (WasmGC), the
way `juliac --trim` compiles them to native code: from entry points, it collects the
closed world of code they can run, compiles it, and serializes the Julia objects that code
refers to into the binary, so the module starts with the heap the program needs. No Julia
runtime is linked. What libjulia does natively (allocation, GC, object layout, type tags)
is done by WasmGC and by generated code. What the C runtime and libraries do (IO, 128-bit
arithmetic, ...) is a small runtime written in Julia, compiled into the module on demand,
over a few host imports.

The supported subset is what `juliac --trim=safe` accepts (no dynamic dispatch), on
Julia 1.13 (1.12 works too).

It follows JuliaCodegen.jl (Julia's code generator written in Julia) in how values are
represented, SynchJulia.jl and cuTile.jl in how it gets and structures IR, and JuliaC.jl
in how programs are prepared for trimming. WasmBuilder.jl (the LLVM.jl of Wasm) builds and
validates the module. WasmTarget.jl was a reference for edge cases (`docs/EDGE_CASES.md`).

```
entry points (f, argtypes)
  │  in a world with juliac's trim patches (+ the pseudo-runtime's): method definitions
  │  compiler pinned to its own world (the world WasmCodegen was loaded in)
  ▼
collect: CC.compile! under WasmInterpreter    ── juliac's typeinf_ext_toplevel
  │  (native inference; target fact: have_fma = false)
  │  check: juliac's trim verifier, on the native interpreter (trim_check)
  ▼
per function: CodeInfo → IRCode → prepare → StructuredIRCode (IRStructurizer.jl)
  │  prepare: exceptions as the program uses them, drop unused type computations,
  │  the checks left out, compute once what is computed more than once
  ▼
emit: walk the structured IR → WasmBuilder (validating builder)
  │  simple code: a local per value; per-type helpers for memory access and boxing
  │  runtime functions (Julia) and host imports added on demand
  ▼
image: serialize the referenced objects; start function completes them (WASI: _initialize)
  ▼
raw module (WasmBuilder's validation, and wasm-tools' when installed)
  ▼
wasm-opt -O3 (Binaryen_jll): locals, stack code, inlining, the rest
  ▼
module bytes
```

## 1. The program's world: no overlays, patches

Inference is Julia's own: the same `InferenceParams`/`OptimizationParams` as juliac
(`force_enable_inference`), concrete and semi-concrete evaluation included, over Julia's
own method table, with its own cache owner. The only target-specific fact is
`have_fma = false` (Wasm has no fused multiply-add), folded in `abstract_call_known`.
Inlining is Julia's own too. One optimizer parameter differs: `compilesig_invokes = false`,
so a call targets the method instance of its argument types rather than the signature
native code would be compiled for, which widens arguments of type `Function`, `Type` and
`Vararg` that a method only passes on. A closed world has no dynamic dispatch to fall back
on: JuliaSyntax's parser passes its subparsers as `down::Function`, which juliac's own
verifier rejects, and compiles once they are specialized.

There is no overlay method table, not even an empty one. Stacking one makes the
interpreter overlayed, and inference then taints every call it cannot resolve statically
(`nonoverlayed`), which disables concrete evaluation of everything that may reach one (a
`typejoin` building a vector; `Base.packedsize`, whose `padding` reflects on field types,
so `reinterpret(NTuple{4,UInt8}, x)` compiled its reflection instead of folding it). And
code built on fake native bodies confuses effects (an overlay's native fallback made an
intrinsic look effect-free, and it was deleted). What overlays would do is done instead:

- **juliac's trim patches** (`src/trim/juliac-*.jl`, from JuliaC.jl): the method
  redefinitions juliac applies in its build process (`invokelatest` as a direct call, no
  logger lookups, trim-friendly `show(::Type)`, raised `max_args`, ...);
- **the host layer** (`src/trim/host-*.jl`, `HOST_LAYERS`): what a module's host changes of
  Base, applied by each compilation for its host over the session's patches (transient or
  resident) and removed when it ends, so that a session's key is its patches alone and
  compilations for different hosts share it; the process keeps its own values (a resident
  installation defines no method except the host layer, which each compile sets for its
  host). A JavaScript host reports Julia's convention for JavaScript VMs, as Julia's
  Emscripten build does: `Sys.KERNEL` is `:Emscripten` (`Sys.isjsvm()` and `Sys.isunix()`
  true, the other predicates false, defined of the kernel as `sysinfo.jl` defines them),
  `Sys.ARCH` `:wasm64` and `Sys.MACHINE` `"wasm64-unknown-emscripten"` (`emcc -m64
  -dumpmachine`), `Sys.WORD_SIZE` 64; `Sys.CPU_THREADS` is the host's
  `navigator.hardwareConcurrency`, read when the module starts (`julia.cpu_threads`,
  `HOST_GLOBAL_INITS`), as Julia sets it when it starts to the system's logical processors.
  WASI reports the build machine's values. Choices made when Base was built or a package
  loaded (`@static if Sys.isapple()`) are the build machine's for both;
- **the pseudo-runtime's patches** (`src/trim/wasm-*.jl`): Base and Core methods
  redefined for what Wasm has no C runtime for, written over runtime primitives. IO:
  Core's standard streams write through `Runtime.IO.write_byte` instead of libuv.
  `Base._reinterpret` of isbits values folds the padding reflection at compile time and
  calls `Runtime.reinterpret_bits` (which the code generator compiles to a rearrangement of
  leaves) instead of copying bytes between `Ref`s. Random's bulk generator's vector
  operations (`llvmcall`s on `NTuple{N,VecElement{UInt64}}`) are the same operations on
  each element, so its streams are the native ones. Paths are split by their bytes
  (`splitdir`, `basename`, `splitext`, `isdirpath`: Base matches them with PCRE regular
  expressions, a C library), checked against Base on every path of up to 7 characters
  over `a`, `.`, `/`, `é`;
- **lowering in the code generator** of what Base does with pointers and C calls
  (`memmove`, `memset`, `jl_genericmemory_copyto`, `jl_alloc_genericmemory`, string
  conversions), from the IR (section 5);
- **runtime functions** in Julia for what Wasm lacks (128-bit arithmetic, exact `fma`).

Patches are real method definitions: native inference treats them like any method. They
are defined in a new world for a compilation (or a session of compilations,
`with_trim_patches`), the program is inferred in that world, and they are deleted
afterwards (deleting a method that replaced another restores it; the one constant juliac
rebinds, `Base.invokelatest`, is rebound).

**Resident patches** (`install_trim_patches!`). Deleting the patches invalidates the native
code of whatever depends on the methods they replace, in every package loaded, not only the
compiler's. A process that compiles one program after another while its packages stay warm (a
compile server, a system image) can instead define them once, for its life: compilations then
share that session and define no method. In one process, a ModelingToolkit `mtkcompile` that
took 1.6 s took 141 s after a single session of patches. Installed, the patches invalidate
once (the first `mtkcompile` after the installation pays it; a system image built with them
does not), and the next models' `mtkcompile` took about 2 s. The module is the one a session compiles: its code,
types, imports and exports are byte-identical; data and globals hold addresses and unused
capacity of the build process's objects, which differ from process to process anyway.

The process's own Base is then patched for its life, so the patches that would break it are
methods of `WASM_METHODS` instead (applied while the files are included, before macro
expansion, so the files are the session's). On Julia 1.13 the installation defines 229 methods
(keyword, closure and generated methods included): 206 real methods and 23 overlays. The
overlays are the startup, initialization, project, artifact and lazy-library stubs
(`reinit_stdio`, `init_active_project`, `set_active_project`, the `__init__`s, `_artifact_str`,
`string(::LazyLibraryPath)`, ...), the logger lookup, `invokelatest_gr` (`Base.invokelatest`
keeps Core's binding), and the simplified printers of types, type names, functions and enums:
the package loader sends `repr`s of `PkgId`s to a precompiling process as code, which then had
`PkgId` for `Base.PkgId`. A function an overlay replaces that the native module does not have
(`wait_forever` on 1.12, some initializers) is declared without methods, for the overlay to
have a function, and an initializer is a native no-op, since loading a module calls it. These overlays are looked up as the patch's method is in a
session: in the native lookup (`findall`, `findsup`), in place of the native method of their
own signature, which the patch's method replaces, so in its place in Julia's specificity order
and with its ambiguities (native methods more specific than one, Base's
`show(::IO, ::Core.TypeofBottom)` or a package's `show` of its enum, varargs included, are still
the ones called, and a call ambiguous with the replaced method still is); one that replaces no
native method (a method of another signature, a function the process lacks natively) is
looked up by Julia's own lookup, of a method table of stand-ins of its function's methods and
of it (each of the real one's signature, so with its static parameters; one table per set of
native methods, by the world looked up): the matches, ambiguities and `invoke`'s method of the methods defined. (An overlay of `WasmMethodTable` otherwise hides
every method it covers.) The real methods do natively what Base does (IO and the file
system through the runtime, whose functions call the methods before the installation:
`Runtime.original`; paths split by bytes; Random's vector operations element by element), or
change only messages (assertions, deprecations) and specialization (`max_args`). The one
constant juliac rebinds is not rebound: the process's `Base.invokelatest` stays the builtin
`Core.invokelatest`, so where a program reads that binding (any binding that resolves to it,
by its identity, renamed imports included; as a `GlobalRef`, or as Julia 1.13
lowers `Base.invokelatest`, `getproperty(Base, :invokelatest)`; to call it, directly or applied
to splatted arguments, or as a value, one of the callees of a call), the module's interpreter
infers the read as juliac's `invokelatest_trimmed` and replaces it with that before optimizing,
as the rebinding does in a session; `Core.invokelatest`, and other bindings or values of the
builtin, are the builtin, as in a session. Another session in the process must have
the same patches and bindings, by identity (`same_session`).

**The compiler runs in its own world**: the world WasmCodegen was loaded in. All of
`compile` runs through `invoke_in_world(COMPILER_WORLD, ...)`, so the compiler's native
code stays valid whatever is defined or deleted later (patches, the program, packages
loaded afterwards), as GPUCompiler isolates the compiler. Without this, each patch cycle
invalidated the compiler's own code and every compilation re-JITted it (≈50 s); with it, a
patched compilation of a small function takes about a second.

## 2. Collecting the closed world, checking it

`collect_world` drains a `CompilationQueue` with `CC.compile!` (as juliac's
`typeinf_ext_toplevel`), then completes `:invoke` targets inference kept without source,
to a fixpoint. `CodegenSources` serves `compile!` the sources of CodeInstances cached by
earlier interpreters (uncompressed on demand), so inference results are reused across
compilations. `extend_world!` adds functions later (the runtime's).

`trim_check` is juliac's check, exactly: native inference collects the entry points'
code (`typeinf_ext_toplevel` with `TRIM_UNSAFE`) and juliac's verifier reports dynamic
dispatch. With `Config(verify=:warn)` (the default) it reports; `:error` fails as juliac
`--trim=safe` does. (The verifier on our own collection gives false positives: its fallback
cache only knows CodeInstances of the native cache.)

The code generator then reports every construct it cannot compile, all of them
(`UnsupportedConstructs`), with `trim = :safe` (the default). `trim = :unsafe` compiles
them to traps where they are, as `juliac --trim=unsafe`.

## 3. Structured IR

IRStructurizer recovers `IfOp`/`WhileOp`/`LoopOp` regions with block arguments; Wasm
control flow is structured, so the lift is direct:

| Structured op | Wasm |
|---|---|
| `IfOp` with `YieldOp`s | `if` with result locals assigned in each arm |
| `LoopOp` (`ContinueOp`/`BreakOp`) | `block $exit (loop $cont ...)` |
| `WhileOp` (before/`ConditionOp`/after) | `block (loop before (if !cond results br exit) after br loop)` |
| `ReturnNode` | `return` |

Loops are not promoted to counting `ForOp`s (`promote = false`): a `ForOp` has neither the
signedness of the comparison it came from (`ult_int`) nor room for an inclusive bound at
`typemax`, and gains nothing on Wasm. Carried values are assigned in parallel (all values
pushed, then all locals set). Results of control-flow ops are lists of values read by
`getfield(op, i)`.

The structured form threads values through every `if` on the path between a definition
and a merge (a phi of Julia's IR becomes results of each enclosing `if`): JuliaSyntax's
`parse_call_chain` has 1,511 `if`s with 57,977 results. Three rules keep that from turning
into copies, all exact:

- **Aliasing.** A result that each arm yields as the same value, or as undefined, is that
  value: no locals, no copies (Wasm locals live in the whole function, and an undefined
  result is not read). An undefined value is never stored.
- **Destination passing.** A result of a control-flow op that only goes to the yield ending
  its block, to the enclosing `if`'s result, is assigned there directly: a chain of nested
  merges shares one set of locals. (Never to a loop's carries, which the loop reads.)
- **Dead carries.** A loop carry nothing reads has no locals. IRStructurizer's
terminator type check is stricter than Julia's IR (a phi's edge value may be wider than
the phi when a branch narrowed it), so that one validation is skipped.

**Before structurizing** (`prepare.jl`), an `Expr(:boundscheck)` is replaced by the constant it
is (section 7) and the branches on it are decided. A check left out is otherwise an exit of the
loop it is in, and a loop of several exits leaves them through flags, tested in each iteration.

**Values computed once** (`redundancy.jl`). Base's array code computes the same things at each
access: the array's size and memory, the strides, the index. Natively LLVM computes them once;
`wasm-opt` does not, as it must assume that a load of a field traps or is of a field written
since. Julia's IR says neither happens, so a call that a dominating statement has computed, of
the same (`===`) arguments, is that one's value, and one that is the same in every iteration of
a loop is computed before it. One walk of the dominator tree does both, over the calls inference
proved without effects and consistent, of any function, and loads of the fields of mutable
objects, with the values of the blocks that dominate the one it is at. It is exact because:

- *loads* have the version of the fields as an argument, as in an SSA form of memory: every
  call that inference has not proved without effects makes a new one, but `memoryrefset!`
  (the elements of a memory are not fields), and so do a handler and a merge where versions
  may differ, where SSA form places a phi: the iterated dominance frontier of the writes and
  the handlers (the header of a loop that writes). No alias analysis: a write of any field
  is one of all;
- a *replaced* statement ran after the one it takes its value from, which gave the same value
  and did not throw (a check repeated is the first one). Nothing else moves or goes;
- a statement *computed before a loop* may run where it did not, so it is one that neither throws
  nor traps whatever the branches around it: its effects are computed again from its arguments'
  types, as inference's may hold only there (`isdefined(x, :v) && x.v`); its arguments are
  defined (not a variable assigned on some paths only); it is a builtin or intrinsic whose code
  has no trap (not a division, nor a field at an index not known at compile time);
- the *index* of an unchecked reference, a sum of terms of several loops (`i + (j-1)*n`), is
  regrouped as a chain of references, one per loop, the outermost's first: the arithmetic is
  modular, and a reference is not an access.

**Exceptions** (`exceptions.jl`) are Wasm's: one tag, whose payload is the exception
object, `throw`, and `try_table`. What a program needs is decided for its closed world:

- *nothing catches* (no `try` with a handler): a throw traps, `prepare` removes the
  handlers of `try`/`finally` (`EnterNode` edges, `:leave`, `:pop_exception`, upsilons),
  replaces the thrown value by `nothing` and removes the computations that only built it
  (exception objects, error messages) when they are effect-free or build an exception or
  a string. Functions that always throw are still compiled (their effects before the
  throw happen);
- *something catches but nothing reads the exception* (no `:the_exception`; Julia infers
  exception types, so `catch e; e isa BoundsError` is often folded): throws unwind to the
  handlers with a null payload, and exception objects are still not built;
- *a handler reads the exception*: throws carry the objects, and the code generator's own
  checks throw what Julia's C runtime throws (`BoundsError(memory, i)`, `DivideError`,
  `UndefRefError`, `TypeError` of `typeassert`, `UndefVarError`, `MethodError`), built by
  runtime functions (`runtime/errors.jl`). Errors Wasm checks itself (a failed cast, an
  array index out of range) remain traps, which no handler catches.

A `TryOp` (IRStructurizer with `exceptions = :structured`) is

    block $exit
      block $handler (result exception)
        try_table (catch $tag $handler)  body (its yield: results, br $exit)  end
        unreachable
      end
      current exception := the caught one;  handler (its yield: results)
    end

A `LeaveOp` (an exit of a try body from a nested region) assigns the results and branches
to `$exit`. Handler arguments (Julia's `PhiC`s) have locals, assigned by their upsilons,
which may come before the `try`; Wasm locals keep the values a throw left. The current
exception (`catch e`, `rethrow()`) is a global, set by a handler; `pop_exception` restores
the value it had at the `try`.

## 4. Values

As in JuliaCodegen (and Julia's code generator), a value's representation follows its type:

- **ghost**: singletons and zero-size types (`nothing`, functions without captures,
  unique `Type{T}`): no Wasm value;
- **inline**: concrete immutable types (primitives, tuples, structs, closures) with at
  most 64 leaves: a flat list of Wasm values, its *leaves* (`SVector{3,Float64}` is three
  `f64`s). Never allocated: `getfield` selects leaves, `new` gathers them, calls take and
  return them as multiple values. Tuples whose fields are unique `Type{X}`s (packed varargs)
  are inline too, and so are tuples with elements of small unions of concrete types
  (`Tuple{Bool, Union{Nothing, Int}}`, the union element boxed): boxed, such a tuple is of
  one of its few concrete types, which boxing and unboxing test;
- **boxed**: everything else, one reference.

One exception, for an element at a run-time index of an inline tuple of mixed concrete
types (`t[k]`, as `string` and `print` read their arguments), which is of a union: where it
is only tested with `isa` and narrowed, it is *split*, a tag (which member it is) and a value
of each member, assigned by the field the index selects, and never boxed. A loop's carry or
an `if`'s result that such an element flows into (`for x in t`) is held the same way, where
it too is only tested, narrowed or passed on to another, and every other value that flows
into it is of a member type.

Primitives: 8/16/32-bit integers, `Bool`, `Char` (its bits) are `i32`, kept zero-extended
(masked after arithmetic, sign-extended where signedness matters); 64-bit `i64`; floats
`f32`/`f64`; 128-bit integers two `i64` leaves (low, high), their arithmetic in the
runtime; pointers two leaves, an `i64` virtual address and the object they point into
(section 5).

**Objects** are `$JlValue` subtypes: `(struct (field $typeid i32) (field $hash (mut i32)) ...)`.
The type id indexes the closed world's types (for `isa`, `typeof`); the hash is the
identity hash, assigned on first use.

- mutable structs: the header, then their fields' leaves, flattened (mutable, nullable
  references; null is `#undef`);
- inline values stored where the type is abstract: a box (`$Box{T}`, immutable leaves);
  ghosts: one singleton object per type;
- `Memory{T}`: an object holding a Wasm array of the elements; `String` and `Symbol`:
  objects holding a byte array (the same array type as `Memory{UInt8}`, so conversions
  share bytes); `String` `===` compares contents;
- large homogeneous tuples (more than 64 leaves) and tuples of unknown length
  (`Tuple{Vararg{T}}`, e.g. from splatting a vector): an immutable object holding an
  array, which can be indexed at run time; a run-time index into an inline tuple branches on
  it (a `br_table`) to the copy of that field's leaves, and into a constant one of one element
  type reads an array of the image. A tuple held as an object (an `Any`) is one of its
  concrete type, so a tuple of unknown length becomes one of the concrete type its elements
  make it, and one is rebuilt as an array from such an object, by helpers per type of
  unknown length generated over the module's concrete tuple types (section 8);
- type objects (`DataType`s used as values): one interned object per type, holding the type
  id it is; what code asks of them at run time is answered by tables (section 8). A
  `TypeName` has only its name; a `SimpleVector` (a type's parameters) is an array object;
- immutable types Julia does not store inline (those containing themselves, as
  `Base.ImmutableDict`, behind `IOContext`): immutable objects, a field per leaf.

All types are in one recursion group, so they are nominal.

**Memory layout.** A `Memory{T}`'s array stores, per element: a primitive as its numeric
type (packed `i8`/`i16` for small ones); an inline value whose leaves are stored alike as
its leaves (stride `k`: `SVector{3,Float64}` is 3 `f64`s, as Julia lays it out); other
isbits values as their leaves widened to `i64` (never `#undef`); other inline values
(with references, mixed) as references to boxes; references as references. Where Julia
stores a type inline without references (isbits types, isbits unions, structs with union
fields), a value never stored (an element of a new memory, a field `new` is not given) is
its zero bits, a union's of its first type (`Vector{Union{Missing,Float64}}(undef, n)`
holds `missing`s): a null reference read there is that value, and `new` stores it; of
other types, a null reference is `#undef` (`UndefRefError`).
`MemoryRef{T}` is inline: the Memory object, its array (so accesses don't load it) and the
element index. `Array` is then Base's own mutable struct, and Base's array code (growth
with `_growend!`, `copyto!`, broadcasting, `sort!`, `cat`) compiles from its Julia source.

## 5. Pointers: address and owner

Wasm has no addresses. Base takes pointers into memory (`ptr_or_offset`, `pointer(s)`,
`jl_value_ptr` of a `Ref`) to call C (`memmove`, `memset`, ...), for alias checks
(`dataids`), and to read memory as other types (SHA reads its byte buffer as `UInt32`s,
Random writes `UInt64`s into a `Vector{UInt8}`). A `Ptr` is two leaves (`pointers.jl`):

- a **virtual address** (`i64`): each object gets a range from its identity hash shifted by
  32 bits, plus the byte offset, so comparisons and differences behave as natively; integer
  operations on pointers are operations on their addresses;
- its **owner**, the object it points into (a Memory, a String, a `Ref`), or null for a
  pointer made from an integer, which cannot be dereferenced (but as an address in the
  memory of C calls, section 11, in a module that has one).

Pointer arithmetic moves the address and keeps the owner, and both cross calls with the
pointer, as any value's leaves do. Memory is addressed by bytes as Julia lays it out, so a
pointer may reinterpret it.

`unsafe_pointer_to_objref(p)` is `p`'s owner when `p` is at the owner's base address, and
traps otherwise. Since the owner follows the pointer and not its address, a pointer without
owner (made from an integer, or through an integer round trip) and one moved by arithmetic from
one object to another (`p + (q - p)` keeps `p`'s owner) trap where natively they give the
object at that address.

Within a function, a pointer also carries its **origin** when it is known statically: the
array of its owner, the byte offset into it, and the type of its elements. A load, store,
`memmove` or `memset` through pointers with origins compiles to array accesses
(`array.get`/`set`, `array.copy`, `array.fill`): of whole elements when aligned to them
(checked at run time, as Julia allows any alignment), else of the bytes of the elements
holding them. Without an origin (a pointer that crossed a call), the access goes byte by
byte through two run-time helpers, `jl_ptr_load_byte(address, owner)` and
`jl_ptr_store_byte(address, owner, byte)`, generated once the module's types are known:
they find the byte from the owner's type id: of a memory whose elements are stored as
laid out, of a memory of widened or padded isbits elements (by the leaves of an element),
of a string, or of the isbits fields of a mutable object. A load or store of 4 or 8 bytes
goes through `jl_ptr_load_bits4/8(address, owner)` and `jl_ptr_store_bits4/8(address,
owner, bits)` instead, one call: one array access when the bytes are a whole element of a
memory whose elements are stored in 4 or 8 bytes (aligned to it), or a whole 4- or 8-byte leaf
of a memory of inline structs; the bytes of the byte array of an owner of bytes; otherwise the
byte helpers (misaligned, across elements or leaves, the fields of objects). `memmove`,
`memset` and `memcmp` without origins are loops in the runtime (`Runtime.ptr_memmove`,
`ptr_memset`, `ptr_memcmp`), by 8-byte words when both addresses are aligned to 8, else by
bytes; but copies between memories of bytes or from a string: the runtime reads the pointer's
owner once (`Runtime.ptr_owner`, a primitive of the code generator) and copies with
`array.copy` or a loop over the string's bytes, as IOStream reads and writes through such
pointers do. Between bytes and a memory of other isbits elements, either way, one loop over the
elements (`Runtime.copy_element_bytes`, `jl_ptr_copy_bytes`) writes or reads each leaf's bits
as bytes (padding as zeros). An owner whose bytes are not addressable (a memory of references) traps.

The bytes of memory hold addresses, not owners, so a pointer stored in a memory of bytes and
loaded back cannot be dereferenced. A pointer field of a mutable object (a `Ref{Ptr{T}}`, the
out-parameter of a C function) holds both leaves: a store of a pointer through a pointer to
such a field stores its owner too, and a load gives it back (`jl_ptr_store_owner`,
`jl_ptr_load_owner`, by the owner's type id as the byte helpers). A store of other bytes into
the field's address (an integer, single bytes, a `memmove`) clears its owner: the field then
holds an address alone, where natively it is a pointer to whatever is at that address.

## 6. The image: serializing objects

Constants in the IR (literals, `QuoteNode`s, constant globals) and the values of global
variables, and every object reachable from them, are serialized into the module, as juliac
puts them in its image: a program can build data at compile time (an `ODEProblem`, an
integrator after `init`, a table) and the module contains that data, not the code that
built it.

- An inline constant is instructions (its leaves; references inside are `global.get`s).
- An object is one immutable global, initialized by a constant expression (`struct.new`,
  `array.new_fixed` for small arrays), emitted in depth-first postorder so referenced
  objects come first. Identity is preserved (an `IdDict`): an object referenced from
  several places is one object.
- A reference to an object being serialized (a cycle) is null in the initializer and set by
  the module's start function once every global exists. Cycles through immutable objects
  are rejected for now (an allocate-then-patch order over strongly connected components
  would handle them).
- Large numeric arrays are `array.new_default` in the initializer and filled by the start
  function from passive data segments (`array.init_data`); large reference arrays are filled
  by the start function.
- `MemoryRef` constants are (Memory object, array, index); type objects are interned, and
  carry their native `objectid` (as mutable objects do), so that `IdDict`s with type keys
  built at compile time find them.
- Global variables are mutable globals (one per leaf of the declared type), initialized
  with their value at compile time.
- A `Ptr` of the build process is an address that means nothing in the module. As native
  image serialization (`jl_write_values`) does, the image holds as null, but for -1
  (`MAP_FAILED`, `INVALID_HANDLE_VALUE`), the `Ptr` fields of mutable objects (not `const`,
  from Julia 1.13.3), the `Ptr`s boxed in their fields that are not `const` (and in the
  reference slots of values stored inline in them), and the `Ptr` elements of memories (and
  the boxed ones, and those in the reference slots of inline elements), and the `Ptr` value of a
  global variable: a `Regex`'s compiled pattern is compiled again on first use. The slots are
  native ones: a value stored inline natively but an object here is reset as where it is stored,
  and a large tuple's elements (an array here) are not a memory's. Natively, other pointers (of
  immutable objects, or constants) are kept as they are; here a non-null one, but -1, is
  rejected unless its field is allowlisted by
  `Config(image_pointer_fields)` (then it is kept as an address without owner).
- A symbol carries its hash, as Julia's runtime computed it, so that dictionaries with
  symbol keys built at compile time are found at run time.
- Not serializable (an error naming the object): tasks, modules, methods.
- Not preserved: memory shared between distinct `Memory` objects (an `unsafe_wrap` of
  another array's data is a copy), and the distinctness of equal `String`s (one object).

## 7. Functions, calls, intrinsics

One Wasm function per CodeInstance; parameters and results are the leaves of the
arguments (the function object too, for closures; varargs packed in a tuple) and of the
return type. `:invoke` calls it, converting representations (boxing for abstract
parameters). Builtins (`getfield`, `setfield!`, `===` (bitwise on floats, by content for
immutables), `isa` (type ids, a generated predicate per abstract type), `tuple`,
`ifelse`, `memoryref*`, `_apply_iterate` into tuples, ...) and intrinsics are emitted
inline, with Julia's semantics where Wasm's differ: over-shifts, saturating float→int,
checked arithmetic, `fpiseq`, IEEE `min`/`max`, division traps. A `PiNode` narrows without
a check, as natively: Julia's optimizer sometimes places one where it does not hold (a
value forwarded with a flag saying whether it is `nothing`, read only where it is not), so
a boxed value is converted only if it is of the narrower type. A value of a type
where one of a type it shares no value with is expected (in code inference put after a
test that cannot pass) is a trap, not an error; so is a field a type does not have
(`FieldError`, as natively). `typeof` of a value of a union of concrete types, and `isa`
or `typeassert` against such a type (`x::typeof(y)`), are chains of tests of its members;
`isdefined(x, i)` and `getfield(x, i)` of an index known only at run time, chains over
the fields.

Atomic operations on fields (`swapfield!`, `modifyfield!`, `replacefield!`,
`setfieldonce!`) and `Threads.Atomic`'s (intrinsics, or on Julia 1.12 the `llvmcall`s of
LLVM's atomic instructions it is written with) are the loads and stores they are: a
program runs as one task on one thread. So locks are taken without contention; waiting
(`wait()`, a contended lock) can only wait forever and scheduling another task has none to
schedule, so making a task, and waits that need another task, throw a
`ConcurrencyViolationError` in place of the scheduler (code that makes tasks only for more
threads than one compiles). The C runtime's finalizer and CPU hints are no-ops, and its
thread queries say the main thread (thread 1, in the pool of id 0, as natively). LLVM intrinsics that code calls with `ccall("llvm.<name>.<type>", llvmcall,
...)` (`fmuladd`, `fma`, `sqrt`, `fabs`, `copysign`, rounding), on floats or on vectors of
them (`NTuple{N,VecElement{T}}`, element by element), are the matching Julia intrinsics
(`llvm.prefetch`, a cache hint, is nothing):
LinearSolve's blocked LU kernel is written with `llvm.fmuladd.v4f64` on vectors loaded
through pointers. Other `llvmcall` IR (VectorizationBase's, LoopVectorization's) is not
supported.

Operations whose code grows with the value they move are **outlined**: a helper function
per operation and type, called where they are used (`outline.jl`): `memoryrefget`,
`memoryrefset!`, `memoryrefnew`, `memoryref_isassigned`, `memorynew`, boxing and unboxing,
and `objectid` of immutable objects (which may refer to others of their type: the helper
calls itself at run time instead of the emission recursing).
A helper's body is the operation's inline emission, run in the helper's own context, so
there is one implementation; Binaryen inlines the helpers where it pays, and keeps others
shared (10% smaller modules for the parser).

**C function pointers** (`cfunctions.jl`). A closed world knows every `cfunction` it can make,
so the module has a table of them, as a C program compiled to Wasm has (an array of function
references: WasmBuilder has no tables, and the task runners are kept the same way). A
`cfunction`'s pointer has no owner and its address is a slot of the table, so it survives a
round trip through an integer; `ccall` through a pointer reads the slot, checks the function's
Wasm type and calls it. Every C pointer (`Ptr`, `Ref`, `Any`, a type stored by reference) has
one Wasm form in a signature, argument or result, an address and an object, because the two
sides declare them differently; a result declared `Ref{S}` is the object of its `S`. Unsupported: a `cfunction` of a closure value (`$f`), of a function not known at
compile time, or of abstract types; `Ref{T}` of an abstract `T`; a function whose result is not
the declared one; variadic calls; a call through a constant pointer, or of a signature no
`cfunction` of the module has; the C types native Julia copies (a mutable struct by value)
or cannot compile (an argument of no size, a result by value that holds references). They are
reported when the module is compiled. A call through a null pointer throws as natively; through
a pointer that is not a `cfunction` of its call's signature, an error of the program. Each
compiled `cfunction` has a slot of its own, as natively a function of its own. The pointers
are the module's own (no interoperation with a host's or another module's functions), and the
image holds none: a `cfunction`'s pointer in a value built at compile time is null or reported,
as other pointers of the build process are.

**Bounds checks.** An `Expr(:boundscheck)` is a constant of the module, decided when it is
compiled as native code's is (`prepare.jl`): by the `--check-bounds` of the Julia process that
compiles the module. With `yes` every check is kept, `@inbounds` or not; with `no` none is;
otherwise a check is kept but where `@inbounds` reaches it (an index into an inline tuple too).
So the same program can give two modules: one built by a process started with
`--check-bounds=yes` (as `Pkg.test` starts its own, and CI through it) throws the `BoundsError`
that one built by a plain `julia` leaves out under `@inbounds`. It is not an option of `Config`:
the compiled code follows the process as its native code does.

## 8. The runtime

- **Runtime functions** (`src/runtime/`, module `WasmCodegen.Runtime`): Julia code the
  code generator calls for what Wasm lacks, compiled into the module on demand
  (`runtime_function!` extends the closed world): 128-bit integer arithmetic on `UInt64`
  pairs (multiplication by 32-bit halves, shift-subtract division); `fma` is Base's
  `fma_emulated`; Float16 conversions (compiler-rt's: exact widening, narrowing rounded
  once, quiet NaNs), with Float16 arithmetic done in Float32 and rounded back, as LLVM
  does without half-precision hardware; the exceptions of the code generator's checks.
- **C library calls implemented in Julia** (`RUNTIME_CCALLS`), checked against the native
  libraries: Unicode properties (`utf8proc_category`, `utf8proc_isupper`/`islower`, case
  mappings, `utf8proc_charwidth`, `jl_id_char`, `jl_id_start_char`: tables of runs
  computed from the native libraries when WasmCodegen is compiled, exact on every code
  point; `utf8proc_grapheme_break_stateful`: utf8proc's rules over its classes);
  `strtod`/`strtof`/`jl_try_substrtod` (the extent of the number as C finds it, the value
  from Parsers.jl, which is correctly rounded without C or big floats) and `errno`;
  `memmove`/`memset`/`memcmp`/`memchr`/`strlen` through pointers without origins (a C
  string ends at its owner's end: Julia's strings and symbols are NUL-terminated);
  `jl_symbol_name` (a pointer into the symbol's bytes; `Cstring`s are pointers too);
  identity hash tables (`IdDict`: `jl_eqtable_*`, `iddict.c`'s open addressing by
  `objectid` and `===`, so that a table built natively and serialized is found the same
  way); `deepcopy`'s `jl_new_structv` (a new immutable from an array of its fields).
- **BLAS and LAPACK** (`runtime/blas.jl`, `lapack.jl`): what LinearAlgebra calls in
  libblastrampoline. On Float64, Float32, ComplexF64 and ComplexF32: levels 1 to 3 (`dot`,
  norms, `gemv`, `gemm`, triangular, symmetric and Hermitian products and solves, rank
  updates: `herk`, `gerc`, ...), LU (`getrf`, `getrs`, `getri`), Cholesky (`potrf`,
  `potrs`), triangular solves, symmetric and Hermitian eigenvalues (`syevr`, `heevr`, by
  Householder reflectors and QL rotations). On Float64 and Float32 only: QR (`geqrt`/`gemqrt`,
  pivoted `geqp3`/`ormqr`) and the rank-deficient least squares behind `\` (`laic1`, `tzrzf`,
  `ormrz`), symmetric indefinite factorizations (Bunch-Kaufman's `sytrf`/`sytrs` and their
  rook variants: LAPACK's `dsytf2` ported) and singular values (`gesdd`, `gesvd`, by
  Jacobi's method). Products of matrices are made by copied blocks and tiles, as GotoBLAS's;
  the rest are reference algorithms, unblocked. An array argument is a `MemoryRef` where the
  pointer's memory is known, else the pointer; outputs are written through. Results agree
  with an optimized BLAS's within rounding (the order of sums differs). Vectors of eigen- and
  singular values agree up to their signs (phases, of complex ones). Not yet: nonsymmetric
  eigenvalues.
- **Hashes as the C runtime computes them**, so that dictionaries built at compile time are
  found at run time: `objectid` of symbols (their hash: MurmurHash3 of the name, mixed;
  symbols in the image carry it, computed natively), of isbits values of 1, 2, 4 or 8
  bytes (`immut_id_`: the bits' hash and the type's; other sizes, `memhash` of the
  bytes), of immutable values with references (their fields' ids mixed, `bitmix`; a field
  stored inline of a union of types, by the member it holds), and
  strings (`memhash_seed`, which `hash(::String)` calls before Julia 1.13). Strings and
  symbols are `===` by their bytes, so symbols made at run time need no interning. A
  mutable object's `objectid` is natively a hash of its address: an object of the image
  keeps the one it had natively (its header's hash refers to a table of them), so that
  dictionaries keyed by such objects find them; others hash their identity hash. Modules
  are objects of the image carrying their name (`nameof`), compared by identity.
- **Types at run time** (`reflection.jl`). Types are not made at run time: those a
  program can hold are the ones with objects in its image, all known when the module is
  finished. So what code asks of a type at run time is computed natively for each of them
  then, and looked up: `<:` in a table of bits over all pairs; `isa(x, t)` of a type `t`
  known only at run time as `jl_isa`, `typeof(x) <: t` of a value that is not a type and, of
  a type object (an instance of more than its kind: `Int isa Type{Int}`), a second table of
  bits, of `a isa b`; `fieldtype(T, i)` of a type known only at run time (or of no definite
  fields) from a table of each type's field types by index (`Runtime.FieldTypes`: the native
  result or exception of each index up to the most fields its types have, one answer for the
  indices after them, a `Vararg`'s type or the exception, and one for those before); functions of types
  (`Runtime.map_type(f, T)`, as `nonnothing_nonmissing_typeinfo` of `show`) in tables of
  their values, whose objects are added to the image; `x isa Type{<:Real}` (a pattern that
  holds of some types and not others of their kind) in a table of which types are, as a
  type object's header only says which kind of type it is. `===` of values whose types
  are known only at run time is `jl_egal`, generated over the module's types: identity for
  mutable ones, contents for the others (strings, boxes, immutable objects, tuples,
  SimpleVectors). Their `objectid` is `jl_object_id`, by type too: of each type whose
  values may be objects, the code of `objectid` for that type, compiled once the program's
  code is (until it adds no types; a type whose `objectid` cannot be compiled traps there,
  not an error of the program). Both call a function per type through a table by type id
  (arrays of function references, as the `cfunction`s are kept): constant time, and each
  type's case stays a function the engine compiles when it runs it, not one function over
  every type of the module. So is `getfield` of a value whose type is not concrete (an
  abstract type, a `Union`, a `UnionAll`), which natively the builtin finds by the value's
  type: of each concrete type of the module whose objects may be of that type, `getfield` of
  that type (with the native `FieldError`, `BoundsError` and `UndefRefError`), chosen by the
  value's type id. A case that cannot be compiled is an error of the program there, but for a
  value of type `Any`, those of the runtime's own objects (types, modules, methods), which
  trap (natively the field, or a module's global). The conversions of tuples of unknown length to and from
  objects (section 4) are helpers of the same kind: per concrete tuple type of the
  module, a test of the elements and the conversion, compiled with the code. A tuple whose
  concrete type the module does not have (no code names it) is an object of `Tuple`, its
  elements as objects: one such object of its elements whatever type it came from,
  compared (`===`) by its elements, its `objectid` the native one (of its concrete type's
  hash and layout, computed from its elements' types: `Runtime.tuple_objectid`), and `isa`
  of it `<:` of the type its elements make, tested by them (against a tuple type with type
  variables, `Tuple{T,Vararg{T}} where T`, by its elements against the variables' bounds and,
  of a variable at more than one element, of one type, the diagonal rule; of another shape, a
  variable in a parameter, the closed world's error where they are within the bounds);
  `typeof` of it is the closed world's error. These cases are compiled until
  they, and the values of the type maps, add no types, and the tables are built after
  them and the image. `Core.apply_type` and `new` of types known only at run time
  (a closure capturing a variable of a small union is `new(apply_type(#f, typeof(v)), v)`)
  are the builtins at run time, as natively (`jl_f_apply_type`, `jl_new_structv`), over the
  module's types. `apply_type(W, ps...)` calls `jl_apply_type_<W>`, the instantiations of
  `W` the module has (the closed world's cache of them), found by their parameters: other
  values than types with `jl_egal`, types by reference to each of the module's type objects
  that natively gives the same type in their place (the cache takes a type equal to the
  parameter, `typekey_eq`, after normalizing it: `Val{Tuple{S,S} where S}` is
  `Val{Tuple{T,T} where T}`), decided by applying `W` to them when the module is finished.
  Where none matches, parameters that may not be ones, or outside their variable's bounds,
  are native's `TypeError` (`Runtime.apply_type_check`, its `expected` the `TypeVar`), as are
  a `Union{}` element of a tuple type and too many parameters; else the closed-world limit:
  an error that says the type is valid but was not compiled into the module (types are not
  made at run time: the module has the types its code names), written to `Core.stderr` too,
  as inference may treat the call as not throwing (it does where the types of the parameters
  make the application valid) and remove the handlers around it. Some native errors are the
  closed-world limit instead: a bound that depends on an earlier parameter (`S<:T`) and the
  checks made while making the type (a `NamedTuple`'s names); and of an alias, whose bounds
  and its type's are checked each list in turn, where natively they interleave, the
  `TypeError` may name another parameter than native's first. Supported shapes, where one
  recovered parameter list per type is a complete inverse (no parameter erased, so a type
  the module has is never reported missing): `Tuple`, and a `UnionAll` each of whose type
  variables is a parameter of the type it makes and nowhere else in it (`Val`, `Vector`,
  `Dict`, a closure's type), with at most 16 parameters. Refused when compiling: an alias
  that may erase or normalize parameters away (`NTuple{0,T}` is `Tuple{}` for every `T`),
  `Type`, a partial application (a `UnionAll` made at run time), a wrapper not known at
  compile time, and a parameter of a tuple type inference says is a `Vararg` (it changes the
  number of parameters; a last one it cannot rule out is an error at run time that says it
  is not supported). `new(T, xs...)` calls `jl_new_<n>`, which goes by the type id of `T` to
  `Runtime.new_as` compiled for each concrete type of the module some `new` site's `T` may be
  by inference, `Type{<:X}` (`T` of type `DataType` or `Type`, which would be every type, is
  not supported; nor are more than 16 fields): it checks the fields (`TypeError(:new, ...)`,
  without converting) and builds the object, as `jl_new_structv`; a case that always throws
  (a field of type `Union{}`) returns nothing. A wrong number of fields is the native
  "invalid struct allocation", a type that is not concrete the native `TypeError`; a concrete
  type with no case (one the module had not when its cases were compiled, or `String`,
  `Memory`, ... `new` is not supported for) is the closed-world limit. The cases of a program
  function's site are the program's code, with its errors. The rows and cases are compiled
  in the fixed point of the runtime cases above, which ends: each (helper, type) pair is
  considered once, and what a row or a case adds is a parameter or field type of a type the
  module has (a part of it), or a type of the closed world's code, of which there are
  finitely many. Their size is linear in the rows (each row tests each parameter): with
  `progress` the sizes are reported per wrapper and number of parameters and per number of
  fields, and above 512 rows a warning says so. (They keep dictionaries of their own, as
  `by_type` does, sharing `getfield_any`'s promotion of cases: the source of the type id, the
  result and the arity differ.) A field constructors may leave out is undefined natively
  where its pointer, or an inline value's first pointer, is null: `isdefined` and reading it
  test that reference leaf. Printing a type (juliac's `show`,
  which reflects on it) is a foldable function returning its name as a Symbol, so that
  inference computes it for a type known at compile time (a `Union` or `UnionAll` is not
  a constant for inference: printing one at run time needs reflection, not supported).
- **The environment** (`runtime/env.jl`): `ENV` is a snapshot of the host's, read on first
  use, that `setenv` and `unsetenv` change (the module's own copy). Of a WASI host, its
  `environ_get`; a JavaScript host (`host = :js`) has no environment, so ENV in a JS host is
  a program started with no environment variables: `Env.host_entries` is empty there, a
  method of the host's own table (`EXTENSION_METHODS[:js]`; a module's overlay tables are
  those of its host and of its extensions), and the module needs no linear memory.
- **Primitives**: runtime functions whose calls the code generator compiles to the host's
  (`host.jl`): `write_byte(fd, byte)` and `flush_output(fd)` (the end of a write),
  `entropy()` (the seed of the task's random number generator), `hrtime()` (`time_ns()`: a
  monotonic clock in nanoseconds), `clock_now()` (`time()`: seconds since the Unix epoch, to
  the microsecond as natively).
  The C runtime's globals code reads through `cglobal`: none so far but
  `jl_gc_have_pending_finalizers` (an image object holding 0). The thread counts behind
  `Threads.nthreads()` (`jl_n_threads_per_pool`, a pointer to an array) are not yet
  supported.
- **The pseudo-runtime's patches** (section 1): Base/Core methods over the primitives
  (IO for `Core.stdout`/`Core.stderr`).
- **The host** (`Config(host = ...)`), as other languages compiling to Wasm have both a
  JavaScript and a WASI target (Go's `js` and `wasip1`, Kotlin's `wasmJs` and `wasmWasi`):
  - `:js`: imports of the module `julia` (`write_byte`, `entropy`, `hrtime`, `clock_now`,
    `cpu_threads`), which
    `js/julia.mjs` provides (`WasmCodegen.JS_HOST`): it buffers output bytes per
    descriptor and decodes them as UTF-8. `flush_output` compiles to nothing.
  - `:wasi`: WASI preview 1 (`fd_write`, `random_get`, `clock_time_get` of the monotonic
    and real-time clocks). WASI passes data through linear memory, which a WasmGC module otherwise has no
    use for: as Kotlin's WASI target does, the module has a page of it for these calls
    only, exported as `memory` (as WASI requires): the 8 bytes of a call's result, an
    iovec, and an output buffer that `write_byte` appends to and `fd_write` writes out at
    `flush_output`, when full, or for another descriptor. A failed `random_get` or
    `clock_time_get` traps. Initialization (the image's, which seeds the RNG through the
    host) runs from the exported `_initialize`, as a WASI reactor's, instead of a start
    function: a WASI host can serve calls only once the instance (its memory) exists.
    `js/julia.mjs` implements these three functions too, for JavaScript without WASI.

    The filesystem (`runtime/fs.jl`) is the C functions Base calls, over the host's
    preopened directories: libuv's and ios.c's (an `IOStream` buffers as natively), with
    native errors. What WASI preview 1 cannot tell or do differs from native, and is
    documented where it is done: `stat`'s uid and gid (0), rdev (0), blksize and blocks
    (from the size); file modes, which come from seams a host with modes replaces (without
    them, files are 0o644 and directories 0o755, `chmod` is ENOTSUP, and new files, even
    `mktemp`'s, get the host's modes); the permissions of an fd's `stat` (0o644, 0o755);
    times before 1970, which cannot be set (EINVAL); and `cd(f, dir)`, which returns to the
    previous directory by its path, not an fd.

  The program's own imports (`Config(import_libraries)`, either host) are calls of Wasm
  imports of the libraries it declares, by the C ABI of wasm64, as calls into a C module are
  (section 11, which describes them): scalars, structs by value, varargs, and pointers as
  64-bit addresses in the memory of C calls, a pointer into a Julia object the address of a
  copy of the object, written back after the call. A Wasm GC array is opaque to JavaScript, so
  the copy is what the host's function reads and writes (`host.bytes(position, length)` of
  `js/julia.mjs`). Without a C module that memory is the module's own, a 64-bit one exported as
  `memory`, of a page at first: its stack (a global pointer from 16, growing up and growing the
  memory as needed, `own_stack!`; an `OutOfMemoryError` when the memory cannot grow, as when
  the C module's heap is full) holds all of a call's space, its copies included, released when
  the call returns or throws (after a trap, lost: section 11); with one, the C module's memory
  and stack (section 11). A module for `:wasi` has WASI's memory, 32-bit, so its imports take scalars only (a pointer, a
  struct by value of more than a scalar or varargs is an unsupported construct). (A module that
  may have the memory of C calls exports it as a WASI module does, so its entry points cannot
  be named `memory` or `_initialize`, which a host takes for WASI's.) WasmCodegen's own imports
  (WASI's, `julia_io`'s, `julia_task`'s) are calls of the same kind, of integers: their
  pointers are offsets of WASI's memory.

  The test runner (`test/runner.mjs`) runs `:js` modules with `js/julia.mjs` and `:wasi`
  ones with Node's `node:wasi`; `WASMCODEGEN_TEST_HOST=wasi` runs the suite for WASI.

Next: `IdSet` (`smallintset.c`); `deepcopy` of mutable structs (`jl_set_nth_field` of an
object whose type is known only at run time); pointers stored in memory (the C runtime's
thread counts).

## 9. Output, performance

Exports are the entry points under their names, with their leaves as parameters and
results (`i64` is a JavaScript BigInt).

The code generator emits simple code and `compile` optimizes it with `wasm-opt -O3`
(`Config(optimize=...)`; the features are listed explicitly: `-all` enables proposals V8
does not ship). Allocating locals, putting values on the operand stack and inlining small
helpers are Binaryen's job, which it does far better than a code generator's own passes
would (JuliaSyntax's parser: 147,000 locals to 3,500). Only what needs Julia's effects and types,
which a Wasm module no longer has, is done before (section 3). A raw module is not meant to run:
its large functions have frames of thousands of locals, which overflow the stack of a
recursive parser. What the code generator does avoid is code `wasm-opt` would have to
remove at a cost: without the rules of section 3, `wasm-opt` takes 13 times longer on the
parser (683 s against 53 s) for a worse module, and destination passing halved it again
(23 s). Most of its time is `simplify-locals` on the largest functions.

For the parser, a compile takes about 23 s in `wasm-opt`, 8 s in IRStructurizer, 3 s in
juliac's verifier and 2 s in the code generator (after Julia's inference, cached across
compilations). OrdinaryDiffEq's Tsit5 on the Lorenz system runs within about 1.5× of native
Julia in Node.js; a ModelingToolkit model and the parser run at about native speed.

Floating-point results are bit-identical to native Julia built for a CPU without FMA
(`-C generic`); natively on FMA hardware, `muladd` fuses, so results differ in the last
bits (and chaotic systems diverge from there). Relaxed SIMD's `relaxed_madd` could give
`muladd` native speed and rounding on most hardware, at the cost of determinism.

## 10. Testing

Differential (`@wtest f(args...)`): native and compiled results compared (values and
types), in a persistent Node.js from `NodeJS_24_jll`, inside one session of patches.
Coverage: numbers and control flow, 128-bit integers, pointers, identity, globals,
structs/vectors/closures/broadcast/sort, dictionaries and sets, Random (the native
streams), the image (tables, symbols, cycles, identity), exceptions (try/catch/finally,
rethrow, the exceptions of Base and of the code generator's checks), strings, Unicode and
printing found missing by sweeping WasmTarget.jl's catalogue of Base operations, and
JuliaC.jl's own test programs (reshape, dispatch, reductions, concatenations, printing;
the untrimmable one must be rejected), what computing values once must keep (writes between
loads, loops of no iteration, what throws and when), and the C linkage of section 11
(`test/clinkage.jl`: the same functions calling a C library natively and, compiled, the library
built for wasm64 with emscripten, with the toolchains of `test/clinkage/shell.nix`; skipped
without them). The tests run the optimized modules. The examples: `examples/lorenz`
(OrdinaryDiffEq), `examples/mtk` (a ModelingToolkit model), `examples/juliasyntax` (Julia's
parser, compared with native JuliaSyntax node for node on Base's sources), each with a page.

## 11. Linking with a C module

`Config(c_linkage = CLinkage(libraries = [...]))` links the module with one C module: a C
library compiled to Wasm separately, for wasm64 (emscripten's `-m64`, clang's `wasm64`: a
64-bit memory, memory64, whose pointers, `size_t` and `long` are 8 bytes and `wchar_t` 4).
The C types a binding declares are the build host's: its `Clong`, `Cwchar_t` and `Cchar`, and
its structs laid out by Julia as the host's C ABI lays them out (each field at a multiple of its
alignment, a primitive aligned to its size: `Int128` to 16). They are wasm64's on an LP64 host
(64-bit Linux, macOS, FreeBSD), which the C linkage requires (`check_c_host`: an
`ArgumentError` on Windows, whose `long` is 4 bytes and `wchar_t` 2, or a 32-bit host). One
difference remains on hosts whose `char` is unsigned (Linux on aarch64, where `Cchar ===
UInt8`): wasm's clang has a signed `char`, so a `Cchar` argument of 0x80 or more is passed
zero-extended (as the `UInt8` it is) where C expects it sign-extended: C reading it as an
`int` sees 128 to 255 instead of -128 to -1 (its `char` value, stored or compared as a `char`,
is the same). Nothing warns of it: `Cchar` is `UInt8` there, so the code generator cannot tell
a `char` from an `unsigned char`. The C module owns the only linear memory:
the module imports it (`import_module.memory`) instead of defining its own, and imports the C
functions its `ccall`s name (`clinkage.jl`). This is how unmodified bindings run: CImGui.jl's
`ccall((:igBegin, libcimgui), ...)`, with `libcimgui` a non-constant global a JLL package's
`__init__` sets to the library's path, its structs by value (`ImVec2`), its `Ref`s, arrays and
strings, its variadic `igText`, and its accessors `unsafe_load(Ptr{ImVec2}(io + 8))` of structs
C owns.

- **Libraries.** For the C linkage, a `ccall`'s library is resolved when the module is
  compiled, to its value in the build process: of a constant, or of a global variable, constant
  or not (the image is a snapshot of that process; a JLL's path is the one it has, and a
  reassignment of the variable when the module runs changes nothing). Its identity is that
  value, a `String` or a `Symbol`, or for a `Libdl.LazyLibrary` (what newer JLL packages'
  library products are, `LazyLibrary(LazyLibraryPath(artifact_dir, "lib", "libfoo.so"))`) the
  path it opens, `string(lib.path)`. The call is the C module's when its identity is one of
  `libraries`' (equal and of one type: a `String` is never a `Symbol`); calls of other libraries
  are as without a C module. A named call whose library cannot be resolved (an undefined
  global, a value of another type: a handle, a function) is an unsupported construct saying so,
  never taken for a bare name (`ccall(:malloc, ...)`, `Libc`'s allocator). Without a C module
  libraries are resolved as before (constant strings only), so nothing changes. Only `host =
  :js`: WASI's calls pass data in a memory of the module's own, at offsets of its own, which
  may not write the C module's memory. For the same reason a C module cannot be combined with
  `tasks = :jspi` or `host_extensions = [:julia_io]`, which need WASI's host (an
  `ArgumentError` says so).
- **Pointers without owner are C addresses** (`pointers.jl`). The null owner of a pointer made
  from an integer (section 5) is the memory of C calls (the C module's, or the module's own for
  host imports, section 8), as natively: a load or store through one is the memory's
  instruction for each primitive leaf (little-endian, as Julia lays out isbits values; a `Ptr`
  stored as its address, loaded without owner). Where the owner is known
  to be null where the pointer is compiled (made from an integer, a C function's result,
  loaded from C memory, or moved from one of these: the owner leaf is the constant null), that
  is all; where it is known only at run time (an argument), a test of the owner chooses between
  this and the owner's access. A pointer into a Julia object stored in C memory, as a value or
  in a struct, cannot mean anything there (C cannot address the object): an error, written to
  `Core.stderr` too, as natively nothing is thrown and nothing may catch it. `memmove` between
  two C addresses is `memory.copy`, `memset` of one `memory.fill`, and a copy between C memory
  and an array whose elements are laid out as natively one loop over the elements. `Libc.malloc`,
  `calloc`, `realloc` and `free` are the C module's (`free` of a pointer into a Julia object does
  nothing, as before: the object is the collector's). Without the memory of C calls nothing
  changes: such a pointer cannot be dereferenced. `unsafe_wrap` of a pointer is unsupported: an
  array cannot share bytes of the linear memory.
- **Calls** are calls of the import of the C function (`import_module.name`, or `lib.name` for
  a library of host imports), one per name (calls declaring signatures of other Wasm types are
  an error), whose Wasm type the C ABI of wasm64 gives the
  declared signature (clang's `WebAssemblyABIInfo`, measured in `cimgui-wasm64`): integers of up
  to 32 bits and `Bool` are `i32`s, extended by their signedness (an enum's integer's), 64-bit
  ones `i64`s, floats `f32` and `f64`, pointers (`Ptr`, `Ref`, `Cstring`, `Cwstring`) `i64`
  addresses; an isbits struct or tuple by value is nothing when empty, its scalar when it holds
  one (through structs and tuples of one field, fields of no size aside: clang's
  `isSingleElementStruct`), else the address of a copy the caller makes; such a result is
  written by the callee at an address the caller passes first (sret). A `Bool` result is the
  low bit of what C returns (natively the low byte is kept, and branches, `Int` and `!` read its
  low bit: a C `int` other than 0 or 1 declared `Bool` reads so here too). A variadic call passes
  its variadic arguments in a buffer, as one more parameter, each in a slot of its Wasm type at
  that type's alignment, as LLVM lowers a variadic call of wasm64 with the declared types: an
  integer of less than 32 bits or a `Bool` is an `i32` extended by its signedness (which C reads
  as the `int` it promotes it to), a `Float32` an `f32` (no default promotion: as Julia's
  `ccall`, that is the caller's; C's `va_arg(ap, double)` cannot read it). Types
  that are none of these (not isbits, `Any`, `Float16`, 128-bit integers, a struct by value as
  a variadic argument) are unsupported constructs naming the call.
- **Pointers into Julia objects passed to C** (`runtime/clink.jl`). A pointer into a Julia
  object (with an owner) is passed as the address of a copy of its owner made for the call, and
  the copy is written back after the call into a mutable owner (a memory, a `Ref`, a mutable
  struct; never a string or symbol, whose copy ends with a NUL). This holds wherever C is given
  the pointer: an argument, a variadic argument, a field of a struct by value (ImPlot's
  `ImPlotSpec` pointing at Julia vectors), an element of a memory or a field of a mutable object
  that is itself copied. The owner gives the size of the copy and the call its lifetime. The
  whole owner is copied, whichever element the pointer points to, so that every pointer of a
  call into one object shares one copy (C may compare them, or read before the pointer, as
  natively in one object). The values of a memory of isbits values holding pointers
  (`Vector{String}` as `Ptr{Cstring}`, which Base converts to a vector of pointers; an array of
  structs with pointer fields) and the fields of a mutable object holding pointers (a
  `Ref{Ptr{T}}` out-parameter, a `Ref` of such a struct, a mutable struct by
  `pointer_from_objref`) are copied as C lays them out, each pointer in them passed as above,
  recursively; so are the values of a memory of isbits values the module stores as references
  (of more than `MAX_INLINE_LEAVES` leaves, or holding such a value), field by field where a
  value's leaves are not its primitive ones (as are structs by value and results by sret). A mutable object with fields that are not isbits (references, inline unions)
  cannot be given to C as a copy: an unsupported construct where the pointer's object is known
  when compiling, else an error when the call is made.
  After the call, every copy of a mutable object is written back, whichever pointer, if any,
  still points into it; a pointer in a copied value that C left as it was is the pointer it
  was, owner included. An address C gives back (a result, the pointer fields of a result by
  sret, a pointer it wrote: an out-parameter, a field, an element of an array of pointers it
  permuted) that is in a copy of the call is mapped, before the copies are dropped, to the
  pointer into that copy's object at the same offset (or one past its end); any other address
  is a C address.
- **What the copies cannot preserve.** (1) A copy is made per call, so the address C sees for a
  Julia object differs from call to call and from the pointer's own (a virtual address): C
  using a `void*` into a Julia object as an identity (a key, a handle compared across calls)
  does not work; identities given to C are integers, or C memory. (2) C may not keep a pointer
  into a copy after the call: the copy is released (natively C may keep a pointer into the
  object while it lives). (3) A pointer into a Julia object that lost its owner (an integer
  round trip, `Ptr{T}(UInt(p))`) is a C address under the C linkage: it is passed as that
  number, and a load through it reads C memory there. (4) The whole owner is copied, both ways,
  at every call: all of the `Memory` behind an array (its capacity, not only its length), the
  parent array of a view, a whole string: O(n) time and C stack or heap space per call in the
  owner's size, whatever part C reads. Data a program passes to C at every call is better kept
  in C memory (`Libc.malloc`), passed as its address without a copy.
- **The space of a call.** What a call needs that is known when compiling (its result by
  sret, its structs by value, its variadic buffer) is one block of the C stack, allocated by the
  C module's exports (`CLinkage(stack_save, stack_alloc, stack_restore)`, emscripten's
  `emscripten_stack_get_current`, `_emscripten_stack_alloc`, `_emscripten_stack_restore`) and
  freed by restoring the stack pointer after the call. The copies of Julia objects belong to the
  call's *frame* (`Runtime.CLink.open_frame`), opened by the first pointer into a Julia object
  the call passes, at run time: a call that passes none (a pointer argument that turns out to be
  a C address) opens none and costs a test of each such pointer's owner. The copies are on the C
  stack up to `stack_limit` bytes per call (16 KiB of emscripten's 64 KiB) and on the C heap
  beyond (`malloc`, `free`); a call whose known space alone exceeds `stack_limit` has it in its
  frame too. Each piece is aligned as its type is (any power of two: the stack's allocations are
  aligned to 16, emscripten's `malloc` only to 8, so a block for a 16-aligned `Int128` struct is
  taken larger and its address rounded up). All is released when the call returns, and when a
  Julia exception leaves it (a `try_table` catching every exception releases it and throws the
  exception on): an error of a copy, or of an export the function called. (Without a C module,
  for host imports, all of it is on the module's own stack, which has no limit: section 8.)
- **Frames nest.** The function a call calls may call the module back (a host's function
  calling an export), whose calls open frames of their own: each call's copies are its frame's,
  so a nested call copies an object an outer call passes again (the outer call's write-back,
  after the nested one's, is the last), and ends its frame before the outer call returns.
- **After a trap** (in a module where nothing catches, a Julia exception is one; or any trap)
  the module unwinds to the host without running any handler: the call's frame (its copies, its
  blocks of the C heap, its count of the stack's bytes) is left open, under the frames of later
  calls. None of its copies is reused or written back (a call uses its frame's only), so what
  later calls pass to C and get back is right; its space is not reclaimed. Objects a trapped
  call had already written back (a trap during the write-back) stay partly written back. The C
  stack pointer is not restored: the module cannot know where the host's own C frames end (it
  may have called the module from a C function's import), so it stays where the aborted call
  moved it, the space of that call lost (at most its known space and `stack_limit` bytes) until
  the host restores it (reading it, `emscripten_stack_get_current`, before calling the module
  and restoring it after a trap). A call that returns to find frames it did not open still open
  (a call it made back into the module trapped, and the host went on) throws an error.
- **Measured** (`test/clinkage/benchmark.jl`, Node.js 24, aarch64 macOS; wasm time / native
  time): a scalar C call in a loop 1.1-1.3×; a call passing two small structs by value (ImVec2)
  2.1×; a call whose pointer argument may point into a Julia object but is a C address at run
  time 0.8×; a call passing a 12-byte `String` (copied) 8×; a call passing a `Vector{Float64}`
  of 10^5 elements, copied to C memory and back, 2.9×; stores and loads through a pointer into
  C memory 1.8×.
- **Not yet.** C calling back into Julia: a `@cfunction` pointer passed to C would have to be an
  index of the C module's indirect function table (`__indirect_function_table`, which emscripten
  grows only with `-sALLOW_TABLE_GROWTH`), where the module would put its `cfunction`s (WasmGC
  references to functions of the C ABI's Wasm types), instead of a table of its own (section 7),
  and a `ccall` through a C function pointer would call through that table. Also: `cglobal` of
  the C module's data, a C module with a 32-bit memory, a pointer loop carry whose owner is
  known to be null (it is tested at each access).
