# The state of a compilation: one `CGModule` per Wasm module, one `FnCtx` per function.

"""
    CLinkage(; libraries, import_module="c", memory="memory", ...)

The linkage of a module with one C module compiled to Wasm (`Config(c_linkage)`, see
`clinkage.jl`), which owns the only linear memory: a 64-bit one (memory64, as emscripten's
`-m64` builds and clang's `wasm64` target make), whose exports the module imports.

- `libraries`: the identities of the libraries whose functions are the C module's: a
  `ccall((name, lib), ...)` whose `lib` is one of them is a call of the import
  `import_module.name`. An identity is a `String` (a path or a name), a `Symbol`, or a
  `Libdl.LazyLibrary` (a newer JLL package's library product), which stands for its path in the
  build process; two are the same library when they are equal and of one type (a `String` is
  never a `Symbol`). `lib` is resolved when the module is compiled: a constant, or a global
  variable, constant or not, by its value in the build process then (as a JLL package's
  `__init__` sets `libfoo` to the path of its library: the path the build process has is what
  counts, the image being a snapshot of that process; a reassignment when the module runs
  changes nothing). Calls of other libraries are as without a C module; a call whose library is
  not known when compiling (an expression, an undefined global, a value of another type) is an
  unsupported construct saying so;
- `import_module`: the module name of the imports (`"c"`);
- `memory`: the name of the C module's memory export, imported as the module's memory;
- `stack_save`, `stack_alloc`, `stack_restore`: the C module's exports that read the C stack
  pointer, allocate on the C stack (`(size) -> address`, aligned to 16) and restore it, for the
  space a call needs (copies of arguments, results, variadic arguments): emscripten's
  `emscripten_stack_get_current`, `_emscripten_stack_alloc`, `_emscripten_stack_restore`
  (exported with `-sEXPORTED_FUNCTIONS=...,_emscripten_stack_get_current,__emscripten_stack_alloc,__emscripten_stack_restore`);
- `malloc`, `free`: the C module's allocator, for that space beyond `stack_limit` bytes per call
  (so that copies of large arrays cannot overflow the C stack), and for `Libc.malloc`,
  `Libc.free`; `calloc`, `realloc`: its exports for `Libc.calloc`, `Libc.realloc` (imported only
  by a program that calls them);
- `stack_limit`: the bytes of the C stack one call may use for its copies (16 KiB; emscripten's
  stack is 64 KiB by default).

The C module is a 64-bit one (memory64): a 32-bit C module is not supported. The import module
`import_module` must not be empty, one of WasmCodegen's own (`julia`, ...), or a library of
`import_libraries`; a module linked with a C module is for `host = :js`, without `tasks` or
`host_extensions` (which need WASI's host and a memory of the module's own).
"""
Base.@kwdef struct CLinkage
    libraries::Vector{Union{String,Symbol,Base.Libc.Libdl.LazyLibrary}}
    import_module::String = "c"
    memory::String = "memory"
    stack_save::String = "emscripten_stack_get_current"
    stack_alloc::String = "_emscripten_stack_alloc"
    stack_restore::String = "_emscripten_stack_restore"
    malloc::String = "malloc"
    free::String = "free"
    calloc::String = "calloc"
    realloc::String = "realloc"
    stack_limit::Int = 16384
end

"""
    Config(; on_unsupported=:error)

The configuration of the code generator:

- `on_unsupported`: what happens when a function uses an unsupported construct: `:error`
  (throw), or `:trap` (the construct compiles to a trap, and is reported in the
  compilation's diagnostics);
- `verify`: checking the entry points as `juliac --trim=safe` does (`:error`, `:warn`
  (report), `:off`);
- `trim_patches`: compile with the methods juliac redefines for trimmed programs
  (`patches.jl`);
- `trim`: as juliac's `--trim`: `:safe`, a statement the code generator cannot compile
  (dynamic dispatch, ...) is an error; `:unsafe`, it compiles to a trap where it is (an
  error if it runs), recorded in the diagnostics;
- `host`: the interface to the host the module imports (`host.jl`): `:js`, the functions
  of the import module `julia`, which `js/julia.mjs` provides; `:wasi`, WASI preview 1
  (`wasi_snapshot_preview1`), for WASI runtimes (wasmtime, Node's `node:wasi`) and for
  JavaScript through `js/julia.mjs`;
- `host_extensions`: interfaces beyond WASI the host provides, for `host = :wasi`:
  `:julia_io`, the host's events (`sleep` on its timers: `Runtime.Host`) and its file modes
  and symbolic links of any target for the filesystem (`js/julia_io.mjs`; waiting needs
  JavaScript Promise Integration);
- `import_libraries`: libraries whose functions the host provides, declared by the program:
  a `ccall((:name, "lib"), RT, (ArgT...), args...)` of one is a call of the Wasm import
  `lib.name`, by the C ABI of wasm64, as a call into a C module (`clinkage.jl`): scalars,
  structs by value, varargs, and pointers as 64-bit addresses in the memory of C calls, which
  is exported as `memory` (the C module's, or without one the module's own, a 64-bit one): a
  pointer into a Julia object (an array, a string, a `Ref`) is the address of a copy of it made
  for the call, written back into the object after the call (`host.bytes(position, length)` of
  `js/julia.mjs` gives the bytes there). For `host = :wasi` (whose memory is WASI's, 32-bit),
  scalars only. The code generator neither specifies nor provides these functions: they are the
  program's interface with a host of its own. The names WasmCodegen uses for its own imports
  (`wasi_snapshot_preview1`, `julia` and `julia_*`) cannot be declared, and with them, as for
  WASI, entry points cannot be named `memory` or `_initialize`;
- `foreign_functions`: C functions the program implements in Julia, as `(name, library) => f`:
  a `ccall((name, library), ...)` naming that library (a constant string) is a call of `f` (the
  value given, in the image; also for a library of `import_libraries`) with the call's
  arguments as they are (pointers stay pointers; a mutable struct by value, natively a copy,
  is unsupported), and `f` must return a value of the call's return type. For the C libraries
  a Wasm module does not have, e.g. PCRE2's functions (library `"libpcre2-8"`) for Base's
  `Regex`: the image holds a `Regex`'s compiled pattern as null (see `image_pointer_fields`),
  so a `Regex` constant is compiled again by these functions;
- `image_pointer_fields`: the `(type, field name)`s whose pointers of the build process
  (addresses without an owner) the image may hold as they are. Otherwise, as native images,
  the image holds as null (but for -1) the `Ptr` fields of mutable objects (not `const`, from
  Julia 1.13.3), `Ptr`s boxed in their fields that are not `const`, the `Ptr` elements of
  memories and the `Ptr` values of global variables; any other non-null one (of an immutable
  object, or a constant), but -1, is an unsupported construct;
- `extra_patches`: files of patches applied after the default ones (`trim_patches`), in
  the same session (see [`with_trim_patches`](@ref)): method definitions only;
- `patch_bindings`: `name => value` bindings the patch files see (the modules they patch,
  loaded before the session opens);
- `abi_version`: `name => version`: an export `name` returning the `Int32` `version`, by
  which hosts check the interface they implement (`nothing`: none);
- `pre_image_hooks`: functions called (without arguments, in the latest world) after the
  program is inferred and before its code and image are emitted, which is when the image
  reads the values of globals: to reset state of the build process the module must not
  hold. A hook may return a function, called (in reverse order) when the compilation ends,
  to restore what it changed;
- `c_linkage`: a [`CLinkage`](@ref), to link the module with a C module compiled to Wasm (one
  that owns a 64-bit linear memory, as emscripten's `-m64` builds): the module imports that
  memory (exported as `memory`, as is the module's own memory of C calls, so that entry points
  cannot be named `memory` or `_initialize`) and the C functions its `ccall`s of the configured
  libraries name; a pointer without owner is an address in that memory (`clinkage.jl`).
  `nothing` (the default): no C module.
"""
Base.@kwdef struct Config
    on_unsupported::Symbol = :error
    verify::Symbol = :warn
    trim_patches::Bool = true
    trim::Symbol = :safe
    host::Symbol = :js
    "Binaryen's `wasm-opt` options the module is optimized with (`nothing`: not optimized).
    The code generator emits simple code (a local per value) and leaves allocating locals,
    putting values on the operand stack and the rest to it. The functions of methods declared
    `@noinline` are not inlined by it either."
    optimize::Union{Nothing,Cmd} = `-O3`
    "Whether `muladd` of SIMD vectors (`SIMD128.muladd`) is relaxed SIMD's `relaxed_madd`, fused where
    the engine's hardware has FMA (as `Base.muladd` may be natively, so results vary by machine);
    by default a multiply and an add, as scalar `muladd` is, deterministic and for hosts without
    relaxed SIMD."
    relaxed_simd::Bool = false
    "The structured IR of each function is kept for the session (the process) and reused by every
    later compilation that has the same function: keyed by its CodeInstance and the module's
    exception mode. Pays off when compilations share code, e.g. a solver compiled for many models
    behind a model-independent interface. Emission only reads the structured IR, so it is reused
    as it is. See `ir_cache_stats`, `empty_ir_cache!`."
    ir_cache::Bool = false
    "A line on stderr at the end of each phase of the compilation (collecting the world, emitting
    the functions, finishing the module, writing, validating and optimizing it), with what it
    did and its elapsed time."
    progress::Bool = false
    image_pointer_fields::Vector{Tuple{Any,Symbol}} = Tuple{Any,Symbol}[]
    extra_patches::Vector{String} = String[]
    patch_bindings::Vector{Pair{Symbol,Any}} = Pair{Symbol,Any}[]
    abi_version::Union{Nothing,Pair{String,Int32}} = nothing
    pre_image_hooks::Vector{Any} = Any[]
    host_extensions::Vector{Symbol} = Symbol[]
    foreign_functions::Vector{Pair{Tuple{Symbol,String},Any}} = Pair{Tuple{Symbol,String},Any}[]
    "`:none`: a program of one task (making a task, and waits that need another task,
    throw); `:jspi`: Julia Tasks, each on its own stack (JavaScript Promise Integration), for
    `host = :wasi` with the `:julia_io` extension: the host provides the `julia_task` imports
    (`js/julia_task.mjs`)."
    tasks::Symbol = :none
    import_libraries::Vector{String} = String[]
    "Mutable objects of the image are created as shells (header and default fields) whose fields
    the start function sets, so that a cycle back to a mutable object through closures or
    immutable objects (an ODE integrator holding callbacks whose closures capture it) can be
    serialized."
    shell_first_mutables::Bool = false
    c_linkage::Union{Nothing,CLinkage} = nothing
end

"""
    FuncInfo

A Wasm function compiled for a method instance: its Julia argument types (with the
function object first, varargs packed in a tuple, as the IR has them) and return type.
"""
struct FuncInfo
    mi::Core.MethodInstance
    func::Func
    argtypes::Vector{Any}
    rettype::Any
end

"""
    CGModule

The state of generating a module: the closed world, the Wasm module and its types, the
functions emitted for method instances, the image of serialized objects, and helper
functions generated on demand.
"""
mutable struct CGModule
    world::ClosedWorld
    mod::WModule
    types::Types
    config::Config
    funcs::IdDict{Core.MethodInstance,FuncInfo}
    worklist::Vector{FuncInfo}
    image::Any
    helpers::Dict{Any,Any}
    "Diagnostics: the unsupported constructs compiled as traps, by function."
    diagnostics::Vector{Pair{Core.MethodInstance,Unsupported}}
    "Instructions of the start function (initializing objects of the image)."
    start::Vector{Inst}
    "How the program uses exceptions (`:none`, `:control`, `:values`: see `exceptions.jl`)."
    exceptions::Symbol
    "Time spent structurizing the IR of the functions emitted (ns), with `config.progress`."
    structurize_ns::UInt64
end

function CGModule(world::ClosedWorld, config::Config, exceptions::Symbol=exception_mode(world))
    m = WModule()
    types = Types(m)
    cgm = CGModule(world, m, types, config, IdDict{Core.MethodInstance,FuncInfo}(),
                   FuncInfo[], nothing, Dict{Any,Any}(), Pair{Core.MethodInstance,Unsupported}[],
                   Inst[], exceptions, UInt64(0))
    cgm.image = Image(cgm)
    return cgm
end

layout(cgm::CGModule, @nospecialize(T)) = layout(cgm.types, T)
valtypes(cgm::CGModule, @nospecialize(T)) = valtypes(cgm.types, T)

"""
    LoopTarget

An enclosing loop: the depths of its labels (`exit`: the block around the loop; `cont`:
the loop itself), and the locals of its carried values and results.
"""
struct LoopTarget
    exit::Int
    cont::Int
    carries::Vector{FlowVal}
    results::Vector{FlowVal}
end

"""
    TryTarget

An enclosing `try` body: the depth of the label after the `try`, and the locals of its
results (which a `LeaveOp` assigns before branching there).
"""
struct TryTarget
    exit::Int
    results::Vector{FlowVal}
end

"""
    FnCtx

The state of emitting one function: its structured IR, the builder, the value of each
argument, statement and block argument, the enclosing loops and the label depth.
"""
mutable struct FnCtx
    cgm::CGModule
    info::FuncInfo
    sci::Any
    b::Builder
    args::Vector{CGVal}
    ssavals::Dict{Int,Any}
    blockargs::Dict{Int,FlowVal}
    loops::Vector{LoopTarget}
    "The number of labels (blocks, loops, ifs) enclosing the current position."
    depth::Int
    "The results of the enclosing ifs, which `YieldOp`s assign (bottom: not assigned)."
    yields::Vector{Vector{FlowVal}}
    "The types of the SSA values of the structured IR."
    ssatypes::Dict{Int,Any}
    "The block arguments (loop carries) that are read somewhere."
    usedargs::Set{Int}
    "The uses of the SSA values (see `analyze_uses!`)."
    uses::Any
    "Whether the destinations of each entry of `yields` are the results of an `if`."
    yields_if::Vector{Bool}
    "The SSA index of the control flow operation being emitted."
    opidx::Int
    "The enclosing `try` bodies."
    tries::Vector{TryTarget}
    "The handler arguments upsilon statements assign, by statement."
    upsilons::Dict{Int,CGVal}
    "The local holding the current exception at each `try` (for `pop_exception`)."
    excsaved::Dict{Int,Int}
    "The byte views of pointer owners, by owner local (see `byte_view!`)."
    byteviews::Dict{Int,NTuple{4,Int}}
    "The typed views of pointer owners, by (owner local, storage): (the owner they were made for,
    or -1 when made at function entry, array, base, length in elements) (see `typed_view!`)."
    typedviews::Dict{Tuple{Int,StorageType},NTuple{4,Int}}
    "The v128 locals of SIMD vectors, by their leaf locals (see simd128.jl)."
    v128s::Dict{Vector{Int},Int}
end

FnCtx(cgm::CGModule, info::FuncInfo, sci, b::Builder, args::Vector{CGVal}=CGVal[]) =
    FnCtx(cgm, info, sci, b, args, Dict{Int,Any}(), Dict{Int,FlowVal}(), LoopTarget[], 0,
          Vector{FlowVal}[], Dict{Int,Any}(), Set{Int}(), Uses(), Bool[], 0, TryTarget[],
          Dict{Int,CGVal}(), Dict{Int,Int}(), Dict{Int,NTuple{4,Int}}(),
          Dict{Tuple{Int,StorageType},NTuple{4,Int}}(), Dict{Vector{Int},Int}())

layout(fc::FnCtx, @nospecialize(T)) = layout(fc.cgm.types, T)
valtypes(fc::FnCtx, @nospecialize(T)) = valtypes(fc.cgm.types, T)

"The depth of a branch to the label opened when the depth was `d`."
br_depth(fc::FnCtx, d::Int) = fc.depth - d

function open_label!(fc::FnCtx)
    fc.depth += 1
    return fc.depth
end
close_label!(fc::FnCtx) = (fc.depth -= 1)

## locals and values

"A new local of type `t`."
new_local!(fc::FnCtx, t::ValType) = add_local!(fc.b.func, t)

"Push the leaf `l` on the operand stack."
function push_leaf!(fc::FnCtx, l::LeafVal)
    if l isa Int
        emit!(fc.b, :local_get, l)
    else
        emit!(fc.b, l.op, l.imm...)
    end
end

"Push the leaves of `v` on the operand stack."
function push_val!(fc::FnCtx, v::CGVal)
    foreach(l -> push_leaf!(fc, l), v.leaves)
end

"""
    new_val!(fc, T) -> CGVal

A value of type `T` in new locals (unassigned).
"""
function new_val!(fc::FnCtx, @nospecialize(T))
    l = layout(fc, T)
    l.kind === Ghost && return ghost(T, something(ghost_value(T)))
    l.kind === Bottom && return bottom()
    return CGVal(T, l.kind, LeafVal[new_local!(fc, leaf.type) for leaf in l.leaves])
end

"Assign the leaves on the operand stack to the locals of `dst`."
function pop_to!(fc::FnCtx, dst::CGVal)
    for l in Iterators.reverse(dst.leaves)
        emit!(fc.b, :local_set, l::Int)
    end
end

"""
    pop_val!(fc, T) -> CGVal

Pop a value of type `T` (its leaves) from the operand stack into new locals.
"""
function pop_val!(fc::FnCtx, @nospecialize(T))
    l = layout(fc, T)
    if l.kind === Bottom
        is_unreachable(fc.b) || unreachable!(fc.b)
        return bottom()
    end
    v = new_val!(fc, T)
    pop_to!(fc, v)
    return v
end

"Assign the value `v` to the locals of `dst` (converted to its type)."
function assign!(fc::FnCtx, dst::CGVal, v::CGVal)
    v = convert_repr(fc, v, dst.typ)
    v.kind === Bottom && return
    push_val!(fc, v)
    pop_to!(fc, dst)
end

"Push the default value of each Wasm type in `ts` (zero or null)."
function push_default!(fc::FnCtx, t::ValType)
    if t === I32
        emit!(fc.b, :i32_const, 0)
    elseif t === I64
        emit!(fc.b, :i64_const, 0)
    elseif t === F32
        emit!(fc.b, :f32_const, 0.0f0)
    elseif t === F64
        emit!(fc.b, :f64_const, 0.0)
    else
        emit!(fc.b, :ref_null, (t::RefType).heap)
    end
end

default_inst(t::ValType) =
    t === I32 ? Inst(:i32_const, 0) : t === I64 ? Inst(:i64_const, 0) :
    t === F32 ? Inst(:f32_const, 0.0f0) : t === F64 ? Inst(:f64_const, 0.0) :
    Inst(:ref_null, (t::RefType).heap)

"An undefined value of type `T` (never observed): defaults."
function undef_val(fc::FnCtx, @nospecialize(T))
    l = layout(fc, T)
    l.kind === Ghost && return ghost(T, something(ghost_value(T)))
    l.kind === Bottom && return bottom()
    return CGVal(T, l.kind, LeafVal[default_inst(leaf.type) for leaf in l.leaves])
end
