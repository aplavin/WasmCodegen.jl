# The driver: from entry points to a module.

"""
    Entry(f, argtypes; name)

An entry point of a module: the function `f` called with arguments of types `argtypes`,
exported as `name`.
"""
struct Entry
    f::Any
    argtypes::Tuple
    name::String
end
Entry(f, argtypes::Tuple; name::AbstractString=string(nameof(f))) = Entry(f, argtypes, String(name))

"""
    Compilation

The result of a compilation: the module's bytes, the closed world, the code generator's
state (for inspection) and its diagnostics.
"""
struct Compilation
    bytes::Vector{UInt8}
    world::ClosedWorld
    cgm::CGModule
end

"""
    compile(entries; config=Config(), validate=true, world=nothing) -> Compilation

Compile the entry points (`Entry`s, or `(f, argtypes)` tuples) and everything they call
to a WebAssembly module, as juliac compiles a program: the closed world of the entry
points is collected, compiled, and the objects it refers to are serialized into the
module.

The program is compiled as of the latest world, with juliac's patches (`config.trim_patches`)
and its host's layer (`HOST_LAYERS`: of a JavaScript host, Julia's convention for JavaScript
VMs in `Base.Sys`). With `world`, as of that world, as it is: the patches would be methods of
a later world, so none is applied (but those of an open session, [`with_trim_patches`](@ref),
in the worlds it gives).
"""
function compile(entries::Vector; config::Config=Config(), validate::Bool=true,
                 world::Union{Nothing,UInt}=nothing)
    entries = Entry[e isa Entry ? e : Entry(e[1], e[2]) for e in entries]
    config.tasks in (:none, :jspi) || throw(ArgumentError("Config(tasks = $(repr(config.tasks))): :none or :jspi"))
    if config.tasks === :jspi
        config.host === :wasi && :julia_io in config.host_extensions ||
            throw(ArgumentError("Config(tasks = :jspi) needs the host's events: host = :wasi, host_extensions = [:julia_io]"))
        # (the new stacks' entry point, and the scheduler's primitives)
        push!(entries, Entry(Runtime.Tasks.task_entry, (Int32,); name="jl_task_entry"))
        config = Config(; (k => (k === :extra_patches ? [config.extra_patches; TASK_PATCHES] : getfield(config, k))
                           for k in fieldnames(Config))...)
    end
    run(program_world) = Base.invoke_in_world(COMPILER_WORLD[], compile_in_world, entries,
                                              config, validate, program_world)
    if config.trim_patches && world === nothing
        # the program in the latest world, with juliac's patches
        return with_trim_patches(; patches=[TRIM_PATCHES; config.extra_patches],
                                 bindings=config.patch_bindings) do _, _
            # (and the host's layer, for this compilation)
            with_host_layer(() -> run(Base.get_world_counter()), config.host)
        end
    end
    return run(something(world, Base.get_world_counter()))
end

function compile_in_world(entries::Vector{Entry}, config::Config, validate::Bool, world::UInt)
    config.host in (:js, :wasi) || throw(ArgumentError("Config: host must be :js or :wasi, got $(repr(config.host))"))
    check_import_libraries(config)
    check_foreign_functions(config)
    check_c_linkage(config)
    # (and a JavaScript module that may have the memory of C calls exports it as WASI's: a host
    # takes an `_initialize` with it for WASI's, `js/julia.mjs`)
    reserved = config.host === :wasi || !isempty(config.import_libraries) || config.c_linkage !== nothing
    for e in entries
        reserved && e.name in WASI_EXPORTS &&
            throw(ArgumentError("the entry point $(e.f) is exported as \"$(e.name)\", a name WASI reserves: give it another (`Entry(f, argtypes; name)`)"))
    end
    if config.abi_version !== nothing
        name = first(config.abi_version)
        config.host === :wasi && name in WASI_EXPORTS &&
            throw(ArgumentError("Config(abi_version): \"$name\" is a name WASI reserves"))
        any(e -> e.name == name, entries) &&
            throw(ArgumentError("Config(abi_version): \"$name\" is the export of an entry point"))
    end
    # (the module's gensyms continue the build process's: none repeats one the image holds)
    Runtime.sync_gensym_counter!()
    # (the bindings that name functions and enums, as of this compilation)
    empty!(Runtime.FUNCTION_SHOWS); empty!(Runtime.ENUM_SHOWS)
    # (the method tables of the host, `EXTENSION_METHODS[:js]`, and of its extensions)
    extensions = Symbol[config.host; config.host_extensions]
    t = time_ns()
    mis = Core.MethodInstance[entry_instance(e.f, e.argtypes; world, extensions) for e in entries]
    w = collect_world(mis; world, verify=config.verify, extensions)
    progress(config, "collect", t, length(w.order), " functions inferred")
    restores = Any[]
    local result
    try
        for hook in config.pre_image_hooks
            r = Base.invokelatest(hook)
            r isa Function && push!(restores, r)
        end
        result = emit_module(w, mis, entries, config, validate)
    catch
        # (the compilation's error is the one thrown; a failing restore is reported)
        run_restores(restores)
        rethrow()
    end
    failure = run_restores(restores)
    failure === nothing || throw(something(failure))
    return result
end

# call every restore of the pre-image hooks, in reverse order, also when one fails: the first
# failure (`Some` of what it threw; each is reported), or nothing
function run_restores(restores::Vector{Any})
    failure = nothing
    for r in Iterators.reverse(restores)
        try
            Base.invokelatest(r)
        catch e
            failure === nothing && (failure = Some{Any}(e))
            @error "a restore of Config(pre_image_hooks) failed" exception=(e, catch_backtrace())
        end
    end
    return failure
end

"""
    entry_function!(cgm, info, e) -> Func

The function the entry point `e` exports: the function of `info` where it takes the entry's
argument types as they are; else (varargs, packed in a tuple; arguments of the method's
signature wider than the entry's, `@nospecialize`) one taking the entry's arguments (a type
object, a ghost, takes none) that calls it as a call does. Where exceptions are caught, the
call runs with no current exception, as outside any handler (an earlier call a trap left
from within a handler did not restore it), and its caller's is restored after, when it
returns and when it throws (an import called in a handler may call an export).
"""
function entry_function!(cgm::CGModule, info::FuncInfo, e::Entry)
    m = info.mi.def
    spec = Any[Base.unwrap_unionall(info.mi.specTypes).parameters...]
    sig = Any[spec[1], e.argtypes...]
    # (a task's entry clears the current exception itself, and ends in another task)
    reset = cgm.exceptions !== :none && e.f !== Runtime.Tasks.task_entry
    (m isa Method && m.isva) || sig != spec || reset || return info.func
    params = ValType[]
    foreach(T -> append!(params, valtypes(cgm, T)), sig)
    f = add_func!(cgm.mod, helper_name(cgm, "entry"), params, info.func.results)
    fc = FnCtx(cgm, info, nothing, Builder(cgm.mod, f))
    args = CGVal[]
    k = 0
    for T in sig
        l = layout(cgm, T)
        if l.kind === Ghost
            push!(args, ghost(T, something(ghost_value(T))))
        else
            push!(args, CGVal(T, l.kind, LeafVal[k + j for j in 0:length(l.leaves)-1]))
            k += length(l.leaves)
        end
    end
    if reset
        exc = current_exception_global!(cgm)
        saved = new_local!(fc, jlvalue_ref(cgm.types))
        emit!(fc.b, :global_get, exc); emit!(fc.b, :local_set, saved)
        emit!(fc.b, :ref_null, cgm.types.jlvalue); emit!(fc.b, :global_set, exc)
    end
    if reset
        # (whatever leaves the call, an exception of the module's or of the host's, is thrown
        # on once the caller's is restored)
        block!(fc.b, RefType(:exn, false))
        try_table!(fc.b, :empty, [(3, nothing, 0)])
    end
    r = emit_call_info!(fc, info, args)
    if !is_unreachable(fc.b)
        reset && (emit!(fc.b, :local_get, saved); emit!(fc.b, :global_set, exc))
        r.kind === Bottom || push_val!(fc, r)
        reset && emit!(fc.b, :return)
    end
    if reset
        end!(fc.b)
        unreachable!(fc.b)
        end!(fc.b)
        emit!(fc.b, :local_get, saved); emit!(fc.b, :global_set, exc)
        throw_ref!(fc.b)
    end
    finish!(fc.b)
    return f
end

function emit_module(w::ClosedWorld, mis::Vector{Core.MethodInstance}, entries::Vector{Entry},
                     config::Config, validate::Bool)
    mode = exception_mode(w)
    local cgm
    while true
        t = time_ns()
        cgm = CGModule(w, config, mode)
        for (e, mi) in zip(entries, mis)
            info = get_function!(cgm, mi)
            add_export!(cgm.mod, e.name, entry_function!(cgm, info, e))
        end
        process_worklist!(cgm)
        compile_runtime_cases!(cgm)
        # serializing deferred image values can need functions and types of their own: to a fixed
        # point of preparing them, emitting the functions and compiling the runtime cases
        while prepare_image_patches!(cgm) || !isempty(cgm.worklist)
            process_worklist!(cgm)
            compile_runtime_cases!(cgm)
        end
        config.progress &&
            progress(config, "emit", t, length(cgm.funcs), " functions (exceptions: ", mode, "), ",
                     length(cgm.diagnostics), " unsupported constructs";
                     note=string(" (structurizing ", seconds(cgm.structurize_ns), " s)"))
        # the runtime functions the code needed (added to the world as it was emitted) may
        # use exceptions more than the program did: then again, as they need
        m = exception_mode(w)
        EXCEPTION_MODES[m] > EXCEPTION_MODES[mode] || break
        mode = m
    end
    check_cfunction_calls!(cgm)
    if cgm.config.trim === :safe && !isempty(cgm.diagnostics)
        throw(UnsupportedConstructs(cgm.diagnostics))
    end
    t = time_ns()
    finish_module!(cgm)
    progress(config, "finish", t, "the image and the tables over types")
    t = time_ns()
    bytes = to_bytes(cgm.mod)
    progress(config, "write", t, length(bytes), " bytes")
    if validate
        t = time_ns()
        WasmBuilder.validate(bytes)
        progress(config, "validate", t)
    end
    if config.optimize !== nothing
        t = time_ns()
        # (memory64 for the memory of C calls, `c_memory!`)
        memory64 = cgm.mod.memory !== nothing && cgm.mod.memory.index64
        options = `$(no_inline_options(cgm)) $(config.optimize)`
        bytes = wasm_opt(bytes, memory64 ? `$options --enable-memory64` : options)
        config.progress && progress(config, "optimize", t, length(bytes), " bytes after wasm-opt ",
                                    join(config.optimize.exec, ' '))
    end
    return Compilation(bytes, w, cgm)
end

"""
Binaryen's options keeping the functions of methods declared `@noinline` out of their callers,
as natively (Binaryen otherwise inlines, among others, every function with one caller): a
`--no-inline` of the pattern of their names, which end in `NOINLINE_SUFFIX` (`function_name`),
before the optimization passes. (One pattern: Binaryen marks the functions a pattern matches
in a pass over all functions, per pattern.)
"""
no_inline_options(cgm::CGModule) =
    any(info -> endswith(info.func.name, NOINLINE_SUFFIX), values(cgm.funcs)) ?
        ["--no-inline=*" * NOINLINE_SUFFIX] : String[]

# with `config.progress`, a line on stderr: the phase, what it did, the time since `t` (`time_ns()`)
function progress(config::Config, phase::String, t::UInt64, what...; note::String="")
    config.progress || return
    println(stderr, "WasmCodegen: ", phase, ": ", what..., isempty(what) ? "" : ", ",
            seconds(time_ns() - t), " s", note)
    flush(stderr)
end

seconds(ns) = round(ns / 1e9; digits=1)

compile(f, argtypes::Tuple; kw...) = compile([Entry(f, argtypes)]; kw...)

# the WebAssembly features the code generator uses, for Binaryen
const WASM_FEATURES = `--enable-gc --enable-reference-types --enable-multivalue --enable-bulk-memory
                       --enable-nontrapping-float-to-int --enable-sign-ext
                       --enable-exception-handling --enable-tail-call --enable-mutable-globals
                       --enable-simd --enable-relaxed-simd`

"""
    wasm_opt(bytes, options) -> Vector{UInt8}

The module optimized by Binaryen's `wasm-opt` (from Binaryen_jll), as a whole program
(`--closed-world`: no type escapes it but through its exports).
"""
function wasm_opt(bytes::Vector{UInt8}, options::Cmd)
    mktempdir() do dir
        src, dst = joinpath(dir, "in.wasm"), joinpath(dir, "out.wasm")
        write(src, bytes)
        run(`$(Binaryen_jll.wasmopt()) $options $WASM_FEATURES --closed-world --type-ssa --gufa $src -o $dst`)
        return read(dst)
    end
end

# (the image first, then the type maps, which add types: the tables over types after them)
function finish_module!(cgm::CGModule)
    finish_task_runners!(cgm)
    finish_exports!(cgm)
    finish_gensym_counter!(cgm)
    finish_modules!(cgm)
    finish_cfunctions!(cgm)
    finish_image!(cgm)
    finish_type_maps!(cgm)
    # (the tables by type id are of the types the module has from here on)
    ntypes = length(cgm.types.typelist)
    finish_typeof!(cgm)
    t = time_ns()
    finish_apply_type!(cgm)
    finish_new!(cgm)
    report_rt_types_growth(cgm, t)
    finish_type_isa!(cgm)
    finish_egal!(cgm)
    finish_objectid_any!(cgm)
    finish_tuple_elems!(cgm)
    finish_by_type!(cgm)
    finish_getfield_any!(cgm)
    finish_tuples!(cgm)
    finish_objectid!(cgm)
    finish_pointers!(cgm)
    finish_clinkage!(cgm)
    finish_types!(cgm)
    finish_type_relations!(cgm)
    finish_host!(cgm)
    length(cgm.types.typelist) == ntypes ||
        error("WasmCodegen: ", length(cgm.types.typelist) - ntypes, " types added after the tables over types (",
              join(cgm.types.typelist[ntypes+1:end], ", "), ")")
end

"""
    finish_exports!(cgm)

The exports of the module beyond its entry points: the interface version
(`Config(abi_version = name => version)`).
"""
function finish_exports!(cgm::CGModule)
    if cgm.config.abi_version !== nothing
        name, version = cgm.config.abi_version
        f = add_func!(cgm.mod, name, ValType[], ValType[I32])
        b = Builder(cgm.mod, f)
        emit!(b, :i32_const, version)
        finish!(b)
        add_export!(cgm.mod, name, f)
    end
end
