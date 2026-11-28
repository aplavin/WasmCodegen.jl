# Calls by the C ABI of wasm64: a `ccall` of a library of the C module the module is linked
# with (`Config(c_linkage)`, `CLinkage`: a C library compiled to Wasm separately, for wasm64,
# emscripten's `-m64`) or of a library of the host's (`Config(import_libraries)`: functions of
# JavaScript; and WasmCodegen's own, `IMPORT_LIBRARIES`) is a call of a Wasm import
# (`import_module.name`, `lib.name`) passing its arguments as the C ABI of wasm64 does (clang's
# `WebAssemblyABIInfo`):
#
# - integers of up to 32 bits and `Bool` are `i32`s (small ones extended as their type's
#   signedness says: an enum's by its integer type), 64-bit integers `i64`s, `Float32` and
#   `Float64` `f32` and `f64`, pointers (`Ptr`, `Ref`, `Cstring`, `Cwstring`) `i64` addresses;
# - an isbits struct or tuple by value: none if empty, its scalar if it holds one (through
#   structs of one field), else the address of a copy the caller makes; a result of such a
#   struct is written by the callee at an address the caller gives as a first parameter (sret);
# - a variadic call (`nreq > 0`) passes the variadic arguments in a buffer, each at its
#   alignment (as the declared types say: no default promotion, as Julia's `ccall`), as one more
#   `i64` parameter.
#
# The addresses are of the memory of C calls (`c_memory!`, a 64-bit one exported as `memory`):
# the C module's, which the module imports, or, for host imports without a C module, the
# module's own. A pointer without owner is an address in it (`pointers.jl`: loads and stores
# through it are the memory's). A pointer into a Julia object (with an owner) is passed as the
# address of a copy of its owner, made for the call (`Runtime.CLink`), and copied back after it
# into a mutable owner. The space a call needs (copies, structs by value, results, variadic
# arguments) is the memory's stack's (`c_stack!`): the C stack (`CLinkage(stack_save,
# stack_alloc, stack_restore)`), or the C heap's past `stack_limit` bytes; or the module's own
# stack, all of it. It is released when the call returns or throws.

"The library of the primitives `Runtime.CLink` calls (`emit_clink_primitive!`)."
const CLINK_LIBRARY = Runtime.CLink.LIBRARY

"The C library's functions `Libc` calls (by name, without a library): the C module's allocator's."
const C_ALLOCATOR_FUNCTIONS = (:malloc, :calloc, :realloc, :free)

"""
    check_c_host(; long, wchar, word)

Check that the C types of the build host, which bindings declare their signatures and structs
with (`Clong`, `Cwchar_t`, and struct layouts, which are Julia's: the host's C ABI's), are those
of wasm64: an LP64 host (`long` 8 bytes, `wchar_t` 4, a 64-bit word: 64-bit Linux, macOS,
FreeBSD; not Windows, whose `long` is 4 bytes and `wchar_t` 2, nor a 32-bit host).
"""
function check_c_host(; long::Int=sizeof(Clong), wchar::Int=sizeof(Cwchar_t), word::Int=Sys.WORD_SIZE)
    (long == 8 && wchar == 4 && word == 64) || throw(ArgumentError(string(
        "Config(c_linkage): the build host's C types are not wasm64's (Clong of ", long, " bytes, Cwchar_t of ",
        wchar, ", a ", word, "-bit word; wasm64 has 8, 4 and 64): bindings declare their types and structs ",
        "with the host's, so the C linkage needs an LP64 host (64-bit Linux, macOS, FreeBSD)")))
    return nothing
end

"Check `Config(c_linkage)`: a 64-bit C module, a host interface without a memory of its own."
function check_c_linkage(config)
    cl = config.c_linkage
    cl === nothing && return
    check_c_host()
    # (tasks on stacks of their own and the host's events need WASI's host and a memory of the
    # module's own, for the host's calls' data: the C module's is the module's only one)
    config.tasks === :none || throw(ArgumentError(string(
        "Config(c_linkage) cannot be combined with tasks = :$(config.tasks): tasks on stacks of their own ",
        "need host = :wasi with the julia_io extension, whose calls pass data through a memory of the ",
        "module's own, and a module linked with a C module has the C module's memory only")))
    isempty(config.host_extensions) || throw(ArgumentError(string(
        "Config(c_linkage) cannot be combined with host_extensions = $(config.host_extensions): the host's ",
        "extensions are WASI's (host = :wasi), whose calls pass data through a memory of the module's own, ",
        "and a module linked with a C module has the C module's memory only")))
    config.host === :js || throw(ArgumentError(string(
        "Config(c_linkage) with host = :$(config.host): WASI's calls pass data through a memory of ",
        "the module's own, and the C module's memory is the module's only one; use host = :js")))
    isempty(cl.libraries) && throw(ArgumentError("Config(c_linkage): no libraries"))
    cl.stack_limit >= 0 || throw(ArgumentError("Config(c_linkage): a negative stack_limit"))
    for lib in cl.libraries
        id = c_library_id(lib)
        s = string(id)
        isempty(s) && throw(ArgumentError("Config(c_linkage): an empty library name"))
        reserved_import_library(s) &&
            throw(ArgumentError("Config(c_linkage): \"$s\" is a name of WasmCodegen's own imports"))
        any(l -> same_library(l, id), config.import_libraries) &&
            throw(ArgumentError("Config(c_linkage): \"$s\" is also a library of host imports (import_libraries)"))
        any(((_, l),) -> same_library(l, id), first.(config.foreign_functions)) &&
            throw(ArgumentError("Config(c_linkage): \"$s\" is also a library of foreign_functions"))
    end
    isempty(cl.import_module) && throw(ArgumentError("Config(c_linkage): an empty import_module"))
    reserved_import_library(cl.import_module) &&
        throw(ArgumentError("Config(c_linkage): \"$(cl.import_module)\" is a module of WasmCodegen's own imports"))
    cl.import_module in config.import_libraries &&
        throw(ArgumentError("Config(c_linkage): the import_module \"$(cl.import_module)\" is also a library of host imports (import_libraries)"))
    return nothing
end

"Whether a module compiled with `cgm` is linked with a C module (`Config(c_linkage)`)."
c_linked(cgm::CGModule) = cgm.config.c_linkage !== nothing
c_linked(fc::FnCtx) = c_linked(fc.cgm)

"""
Whether the module has the memory of C calls (`c_memory!`), where a pointer without owner is an
address: it is linked with a C module, or is for JavaScript (`host = :js`) with libraries of
host imports (`Config(import_libraries)`). (A module for WASI has WASI's memory, a 32-bit one:
its host imports take scalars.)
"""
has_c_memory(cgm::CGModule) = c_linked(cgm) || (cgm.config.host === :js && !isempty(cgm.config.import_libraries))

"The bytes of the stack one call may use (`CLinkage(stack_limit)`): no limit on the module's own."
c_stack_limit(cgm::CGModule) = c_linked(cgm) ? cgm.config.c_linkage.stack_limit : typemax(Int)

## the libraries of the C module

"A library of a foreign call whose value is not known when compiling (`c_library`): its expression."
struct UnresolvedLibrary
    expr::Any
end

"""
    c_library_id(lib, world) -> Union{String,Symbol,UnresolvedLibrary}

The identity of the library value `lib`: a `String` (a path, or a name) or a `Symbol` as it is; a
`Libdl.LazyLibrary` (what newer JLL packages' library products are, and Julia's own) its path
as it is in the build process (`string` of its `path`: a `String`, a `LazyLibraryPath` joining
its pieces, a `BundledLazyLibraryPath` from Julia's own directory), which is the library it
opens. Anything else (a handle, a function) cannot be resolved.
"""
function c_library_id(@nospecialize(lib), world::UInt=Base.get_world_counter())
    lib isa Union{String,Symbol} && return lib
    lib isa Base.Libc.Libdl.LazyLibrary && return Base.invoke_in_world(world, string, lib.path)::String
    return UnresolvedLibrary(lib)
end

"""
    c_library(x, world) -> Union{Nothing,String,Symbol,UnresolvedLibrary}

The library of a foreign call `ccall((name, library), ...)` (`x` its first argument in the IR)
for the C linkage: `nothing` for a bare name (`ccall(:name, ...)`); else the identity
(`c_library_id`) of the library's value when the module is compiled: of a constant, or of a
global variable, constant or not, by its value in the build process then (a JLL package's
`libfoo`, which its `__init__` sets: the image is a snapshot of the build process, and a
reassignment of the variable when the module runs changes nothing), or `UnresolvedLibrary`.
"""
function c_library(@nospecialize(x), world::UInt)
    x isa QuoteNode && (x = x.value)
    x isa Union{Symbol,String} && return nothing
    x isa Tuple && return length(x) == 1 ? nothing : length(x) == 2 ? c_library_id(x[2], world) : UnresolvedLibrary(x)
    # (a bare name in a tuple: `(:name,)`, Julia 1.13's `Libc.calloc`)
    x isa Expr && ((x.head === :tuple && length(x.args) == 1) ||
                   (x.head === :call && length(x.args) == 2 && (x.args[1] === Core.tuple || x.args[1] == GlobalRef(Core, :tuple)))) &&
        return nothing
    if x isa GlobalRef
        v = global_value(world, x)
        return v === nothing ? UnresolvedLibrary(x) : c_library(something(v), world)
    end
    lib = foreigncall_library_expr(x)
    lib === nothing && return UnresolvedLibrary(x)
    lib isa QuoteNode && (lib = lib.value)
    if lib isa GlobalRef
        v = global_value(world, lib)
        v === nothing && return UnresolvedLibrary(lib)
        lib = something(v)
    end
    return lib isa Union{Expr,Core.SSAValue,Core.Argument,Core.SlotNumber} ? UnresolvedLibrary(lib) : c_library_id(lib, world)
end

# the value of the global `ref` in `world`, constant or not, or nothing where it is undefined
function global_value(world::UInt, ref::GlobalRef)
    Base.invoke_in_world(world, isdefinedglobal, ref.mod, ref.name) || return nothing
    return Some{Any}(Base.invoke_in_world(world, getglobal, ref.mod, ref.name))
end

"Whether two library identities (`c_library_id`) are the same library: of one type, and equal."
same_library(@nospecialize(a), @nospecialize(b)) = typeof(a) === typeof(b) && a == b

"Whether the library identity `lib` (`c_library`) is one of the C module's (`CLinkage(libraries)`)."
function is_c_library(cgm::CGModule, @nospecialize(lib))
    cl = cgm.config.c_linkage
    (cl === nothing || lib isa UnresolvedLibrary) && return false
    return any(l -> same_library(c_library_id(l, cgm.world.world), lib), cl.libraries)
end

## the C ABI of wasm64

"""
    CAbi(kind, type)

How a value of a type of a C signature is passed: `:none` (nothing: `Cvoid`, an empty
struct), `:scalar` (one Wasm value, of the primitive or pointer type `type` the value is or
holds), `:pointer` (a declared pointer, to values of type `type`: an address, a copy of its
owner for a pointer into a Julia object), `:indirect` (the address of a copy; for a result, of
the space the callee writes it to).
"""
struct CAbi
    kind::Symbol
    type::Any
end

# the type of the values of a declared pointer type
c_pointee(@nospecialize(T)) = is_ref_type(T) ? T.parameters[1] : T === Cstring ? UInt8 :
                              T === Cwstring ? Cwchar_t : eltype(T)

# the primitive or pointer type of the one scalar an isbits struct holds (through structs and
# tuples of one field besides fields of no size, of its size: clang's `isSingleElementStruct`),
# or nothing
function single_scalar(@nospecialize(T))
    while !(isprimitivetype(T) || is_ptr_type(T))
        isstructtype(T) || return nothing
        fs = Any[fieldtype(T, i) for i in 1:fieldcount(T) if sizeof(fieldtype(T, i)) > 0]
        (length(fs) == 1 && sizeof(fs[1]) == sizeof(T)) || return nothing
        T = fs[1]
    end
    return T
end

# whether the primitive type `P` is passed as a scalar, an integer or a float of 1 to 8 bytes
c_scalar_ok(@nospecialize(P)) =
    is_ptr_type(P) || P === Float32 || P === Float64 ||
    (!(P <: AbstractFloat) && sizeof(P) in (1, 2, 4, 8))

"The Wasm type of the scalar `P` in the C ABI."
c_scalar_wtype(@nospecialize(P)) =
    is_ptr_type(P) ? I64 : P === Float32 ? F32 : P === Float64 ? F64 : sizeof(P) == 8 ? I64 : I32

"Whether the integer (or enum) `P` is signed: its small values are sign-extended to an `i32`."
c_signed(@nospecialize(P)) = P <: Signed || (P <: Enum && Base.Enums.basetype(P) <: Signed)

"""
    c_abi(T, result) -> CAbi

How a value of the declared type `T` is passed (an argument, or with `result` the result), or
an error (`Unsupported`) naming what cannot be.
"""
function c_abi(@nospecialize(T), result::Bool)
    result && (T === Cvoid || T === Nothing) && return CAbi(:none, Nothing)
    T isa DataType || unsupported("the type ", T, ", which is not a concrete type")
    result && is_ref_type(T) &&
        unsupported("the result type ", T, " (a pointer the function returns is declared Ptr{", c_pointee(T), "})")
    if is_ptr_type(T) || (!result && is_ref_type(T))
        return CAbi(:pointer, c_pointee(T))
    end
    if isprimitivetype(T)
        c_scalar_ok(T) || unsupported("the type ", T, ", which no scalar of the C ABI of wasm64 is")
        return CAbi(:scalar, T)
    end
    (isbitstype(T) && !ismutabletype(T)) ||
        unsupported("the type ", T, " by value, which is not an isbits struct or tuple")
    sizeof(T) == 0 && return CAbi(:none, T)
    S = single_scalar(T)
    if S !== nothing
        c_scalar_ok(S) || unsupported("the type ", T, ", holding a ", S, ", which no scalar of the C ABI of wasm64 is")
        return CAbi(:scalar, S)
    end
    return CAbi(:indirect, T)
end

## calls

"""
    emit_c_call!(fc, mod, name, lib, ex, args, typ) -> CGVal

`ccall((name, lib), RT, (AT...), args...)` of a library of the C module (`lib` its identity,
`c_library`; `mod` its `import_module`) or of host imports (`lib`, `mod` its name): a call of
the import `mod.name` with the Wasm type the C ABI gives the declared signature (one import per
name: calls declaring other signatures are an error). See the beginning of this file.
"""
function emit_c_call!(fc::FnCtx, mod::String, name::Symbol, @nospecialize(lib), ex::Expr, args::Vector{Any},
                      @nospecialize(typ))
    cgm = fc.cgm
    RT = ex.args[2]
    ATs = collect(Any, ex.args[3]::Core.SimpleVector)
    nreq = ex.args[4]::Int
    vals = CGVal[a::CGVal for a in args]
    what = ("the function ", name, " (", lib, ")")
    # (the signature, all of it first: a type that cannot be passed is reported before any code)
    local rabi, aabis
    try
        rabi = c_abi(RT, true)
        aabis = CAbi[c_abi(T, false) for T in ATs]
        for k in (nreq > 0 ? (nreq+1:length(ATs)) : (1:0))
            (aabis[k].kind === :pointer || (aabis[k].kind === :scalar && isprimitivetype(ATs[k]))) ||
                unsupported("the variadic argument of type ", ATs[k], " (variadic arguments are scalars or pointers)")
        end
        # (the memory of C calls is a 64-bit one, which a module for WASI, whose memory is WASI's,
        # does not have)
        scalars = nreq == 0 && all(a -> a.kind === :none || (a.kind === :scalar && !is_ptr_type(a.type)), [rabi; aabis])
        has_c_memory(cgm) || scalars ||
            unsupported("a pointer, a struct by value of more than one scalar, or variadic arguments, in a module ",
                        "for WASI (host = :wasi), whose memory is WASI's (32-bit; the C ABI's addresses are 64-bit)")
    catch err
        err isa Unsupported || rethrow()
        push!(err.parts, " of a ccall of "); append!(err.parts, what)
        rethrow()
    end
    for (k, (v, T, a)) in enumerate(zip(vals, ATs, aabis))
        a.kind === :pointer && !is_ptr_type(v.typ) &&
            unsupported("a ", v.typ, " as the argument ", k, " (declared ", T, ") of a ccall of ", what...)
        # (a pointer to a mutable object known here, which C cannot be given a copy of: its
        # fields hold references, or inline unions)
        o = a.kind === :pointer ? v.origin : nothing
        if o !== nothing && is_object_origin(o) && !all(isbitstype, fieldtypes(o.eltype))
            unsupported("a pointer to a ", o.eltype, ", whose fields are not all isbits (references, unions), ",
                        "as the argument ", k, " of a ccall of ", what..., ": the function cannot be given a copy of it")
        end
    end
    variadic = nreq > 0
    fixed = variadic ? (1:nreq) : eachindex(ATs)
    # pointers that may point into Julia objects: copied for the call, and back after it (the
    # arguments, and the pointers in structs by value)
    owned = [k for k in eachindex(ATs) if aabis[k].kind === :pointer && !ownerless(vals[k])]
    copies = !isempty(owned) || any(k -> aabis[k].kind !== :pointer && maybe_owned(vals[k], ATs[k]), fixed)
    # the space the call needs, known here: the result's (sret), the structs by value and the
    # variadic buffer, (offset, bytes, alignment) in one block
    pieces = Dict{Any,Tuple{Int,Int,Int}}()
    size, align = 0, 1
    for (key, n, al) in Any[(rabi.kind === :indirect ? [(:sret, sizeof(RT), Base.datatype_alignment(RT))] : [])...,
                            [(k, sizeof(ATs[k]), Base.datatype_alignment(ATs[k])) for k in fixed if aabis[k].kind === :indirect]...,
                            (variadic ? [(:varargs, c_varargs_layout(ATs, aabis, nreq)[2], 16)] : [])...]
        size = cld(size, al) * al
        pieces[key] = (size, n, al)
        size += n
        align = max(align, al)
    end
    # on the stack, from its pointer (restored after the call) when it fits the stack's share,
    # else in the call's frame (`Runtime.CLink.scratch`: on the C heap); the frame, which the
    # copies need, opened by the first pointer into a Julia object the call passes (`fr`: 0
    # until then), so that a call passing none costs nothing more
    onstack = size > 0 && size + max(align - 16, 0) + 16 <= c_stack_limit(cgm)
    fr = copies || (size > 0 && !onstack) ? new_local!(fc, I64) : nothing
    frame = CallFrame(fr)
    if fr !== nothing
        if size > 0 && !onstack
            push_val!(fc, call_runtime!(fc, Runtime.CLink.open_frame, CGVal[]))
        else
            emit!(fc.b, :i64_const, 0)
        end
        emit!(fc.b, :local_set, fr)
    end
    if onstack
        sp, base = new_local!(fc, I64), new_local!(fc, I64)
        call!(fc.b, c_stack!(fc, :save)); emit!(fc.b, :local_set, sp)
        emit!(fc.b, :i64_const, size + max(align - 16, 0))
        call!(fc.b, c_stack!(fc, :alloc))
        if align > 16
            emit!(fc.b, :i64_const, align - 1); emit!(fc.b, :i64_add); emit!(fc.b, :i64_const, -align); emit!(fc.b, :i64_and)
        end
        emit!(fc.b, :local_set, base)
    end
    function piece!(key)
        off, n, al = pieces[key]
        onstack || return c_scratch!(fc, n, al)
        l = new_local!(fc, I64)
        emit!(fc.b, :local_get, base); emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add); emit!(fc.b, :local_set, l)
        return l
    end
    guarded = (onstack || fr !== nothing) && cgm.exceptions !== :none
    if guarded
        # (the space is released when the call throws too: the exception thrown on after)
        block!(fc.b); open_label!(fc)
        block!(fc.b, RefType(:exn, false)); open_label!(fc)
        try_table!(fc.b, :empty, [(3, nothing, 0)]); open_label!(fc)
    end
    params, pushes = ValType[], LeafVal[]
    if rabi.kind === :indirect
        push!(params, I64); push!(pushes, piece!(:sret))
    end
    addrs = Dict{Int,LeafVal}()
    for k in owned
        addrs[k] = c_pointer_address!(fc, vals[k], frame)
    end
    for k in fixed
        a, v, T = aabis[k], vals[k], ATs[k]
        if a.kind === :scalar
            t = c_scalar_wtype(a.type)
            push_c_scalar!(fc, v, T, a.type, frame)
            l = new_local!(fc, t); emit!(fc.b, :local_set, l)
            push!(params, t); push!(pushes, l)
        elseif a.kind === :pointer
            push!(params, I64); push!(pushes, get(addrs, k, v.leaves[1]))
        elseif a.kind === :indirect
            c = piece!(k)
            c_store_value!(fc, c, 0, convert_repr(fc, v, T); owned=frame)
            push!(params, I64); push!(pushes, c)
        end
    end
    if variadic
        push!(params, I64); push!(pushes, c_varargs!(fc, piece!(:varargs), vals, ATs, aabis, nreq, addrs))
    end
    results = rabi.kind === :scalar ? ValType[c_scalar_wtype(rabi.type)] :
              rabi.kind === :pointer ? ValType[I64] : ValType[]
    foreach(l -> push_leaf!(fc, l), pushes)
    call!(fc.b, c_import!(cgm, mod, name, params, results))
    # (a pointer C returns into a copy is into its object: mapped while the copies are alive,
    # until `close_frame` writes them back and drops them)
    res = if rabi.kind === :scalar
        pop_c_scalar!(fc, RT, rabi.type)
    elseif rabi.kind === :pointer
        a = new_local!(fc, I64); emit!(fc.b, :local_set, a)
        CGVal(RT, Inline, LeafVal[a, Inst(:ref_null, cgm.types.jlvalue)])
    elseif rabi.kind === :indirect
        c_load_value!(fc, pushes[1]::Int, 0, RT; frame=copies ? frame : nothing)
    else
        RT === Cvoid || RT === Nothing ? ghost(Nothing, nothing) : ghost(RT, something(ghost_value(RT)))
    end
    if copies && (rabi.kind === :pointer || (rabi.kind === :scalar && is_ptr_type(rabi.type)))
        res = CGVal(RT, Inline, c_back_pointer!(fc, res.leaves[1], frame, nothing).leaves)
    end
    c_end_call!(fc, fr, onstack ? sp : nothing, Runtime.CLink.close_frame)
    if guarded
        br!(fc.b, 2)
        end!(fc.b); close_label!(fc)
        unreachable!(fc.b)
        end!(fc.b); close_label!(fc)
        exn = new_local!(fc, RefType(:exn, false))
        emit!(fc.b, :local_set, exn)
        c_end_call!(fc, fr, onstack ? sp : nothing, Runtime.CLink.release_frame)
        emit!(fc.b, :local_get, exn)
        throw_ref!(fc.b)
        end!(fc.b); close_label!(fc)
    end
    return convert_repr(fc, res, typ)
end

# the end of a call: its frame, if it was opened (the local `fr`), ended by `close` (the call
# returned: `Runtime.CLink.close_frame`) or released (it threw), and the stack pointer
# restored to the local `sp` (of a call whose space is on the stack)
function c_end_call!(fc::FnCtx, fr::Union{Nothing,Int}, sp::Union{Nothing,Int}, @nospecialize(close))
    if fr !== nothing
        emit!(fc.b, :local_get, fr); emit!(fc.b, :i64_eqz); emit!(fc.b, :i32_eqz)
        if!(fc.b)
        call_runtime!(fc, close, CGVal[CGVal(Int, Inline, LeafVal[fr])])
        end!(fc.b)
    end
    if sp !== nothing
        emit!(fc.b, :local_get, sp)
        call!(fc.b, c_stack!(fc, :restore))
    end
end

"""
The function of the stack of the memory of C calls `:save` (`() -> sp`), `:alloc` (`(n) ->
address`, aligned to 16) or `:restore` (`(sp) -> ()`): the C module's exports (`CLinkage(stack_save,
stack_alloc, stack_restore)`), imported, or the module's own stack's (`own_stack!`).
"""
function c_stack!(fc::FnCtx, which::Symbol)
    cgm = fc.cgm
    cl = cgm.config.c_linkage
    cl === nothing && return own_stack!(fc)[which]
    which === :save && return c_import!(cgm, cl.import_module, Symbol(cl.stack_save), ValType[], ValType[I64])
    which === :alloc && return c_import!(cgm, cl.import_module, Symbol(cl.stack_alloc), ValType[I64], ValType[I64])
    return c_import!(cgm, cl.import_module, Symbol(cl.stack_restore), ValType[I64], ValType[])
end

# the pointer `p` as a `Ptr{Cvoid}` (its leaves)
void_ptr(p::CGVal) = CGVal(Ptr{Cvoid}, Inline, p.leaves)

"The owner-less pointer of type `Ptr{T}` at the C address in the local `a`."
c_pointer(fc::FnCtx, a::Int, @nospecialize(T)) =
    CGVal(Ptr{T}, Inline, LeafVal[a, Inst(:ref_null, fc.cgm.types.jlvalue)])

"`n` bytes of space for the call, aligned to `align`: a local holding their address."
function c_scratch!(fc::FnCtx, n::Integer, align::Integer)
    r = call_runtime!(fc, Runtime.CLink.scratch, CGVal[const_value(fc, Int(n)), const_value(fc, Int(align))])
    return materialize!(fc, r)
end

"""
    CallFrame(loc)

Where the copies a call into the C module makes of the objects its pointers point into belong:
the call's frame, in the local `loc` (0 until the call's first pointer into a Julia object opens
it, `Runtime.CLink.open_frame`), or open (`loc === nothing`: in `Runtime.CLink`'s code, which a
call's frame runs).
"""
struct CallFrame
    loc::Union{Nothing,Int}
end

"""
The address standing for the pointer argument `p` in the memory of C calls: its own without an
owner, else that of the copy of its owner made for the call (`Runtime.CLink.to_c`), in the
frame `frame`. A leaf.
"""
function c_pointer_address!(fc::FnCtx, p::CGVal, frame::CallFrame=CallFrame(nothing))
    ownerless(p) && return p.leaves[1]
    a = new_local!(fc, I64)
    push_leaf!(fc, ptr_owner(p)); emit!(fc.b, :ref_is_null)
    if!(fc.b, I64)
    push_leaf!(fc, p.leaves[1])
    else!(fc.b)
    if frame.loc !== nothing
        # (the call's first pointer into a Julia object opens its frame)
        emit!(fc.b, :local_get, frame.loc); emit!(fc.b, :i64_eqz)
        if!(fc.b)
        push_val!(fc, call_runtime!(fc, Runtime.CLink.open_frame, CGVal[])); emit!(fc.b, :local_set, frame.loc)
        end!(fc.b)
    end
    push_val!(fc, call_runtime!(fc, Runtime.CLink.to_c, CGVal[void_ptr(p)]))
    end!(fc.b)
    emit!(fc.b, :local_set, a)
    return a
end

"""
The pointer that the address C left in the leaf `a` (a result, a value in a copy) stands for
after the call, in the frame `frame`: `Runtime.CLink.back_pointer` of the pointer `old` (its two
leaves) passed there before the call, or `Runtime.CLink.from_c`.
"""
function c_back_pointer!(fc::FnCtx, a::LeafVal, frame::CallFrame, old)
    av = CGVal(UInt64, Inline, LeafVal[a])
    old === nothing || return convert_repr(fc, call_runtime!(fc, Runtime.CLink.back_pointer,
                                                             CGVal[av, CGVal(Ptr{Cvoid}, Inline, LeafVal[old...])]), Ptr{Cvoid})
    frame.loc === nothing && return convert_repr(fc, call_runtime!(fc, Runtime.CLink.from_c, CGVal[av]), Ptr{Cvoid})
    # (a call whose frame was not opened made no copies: a C address)
    r = new_val!(fc, Ptr{Cvoid})
    emit!(fc.b, :local_get, frame.loc); emit!(fc.b, :i64_eqz)
    if!(fc.b)
    assign!(fc, r, CGVal(Ptr{Cvoid}, Inline, LeafVal[a, Inst(:ref_null, fc.cgm.types.jlvalue)]))
    else!(fc.b)
    assign!(fc, r, call_runtime!(fc, Runtime.CLink.from_c, CGVal[av]))
    end!(fc.b)
    return r
end

"""
Whether the value `v` of the declared isbits type `T` (an argument by value) may hold a pointer
into a Julia object: a pointer in it whose owner is not known to be null here.
"""
function maybe_owned(v::CGVal, @nospecialize(T))
    has_pointers(T) || return false
    (v.typ === T && v.kind === Inline) || return true
    bl = bit_leaves(T)
    length(bl) == length(v.leaves) || return true
    return any((((P, _), l),) -> P === :owner && !(l isa Inst && l.op === :ref_null), zip(bl, v.leaves))
end

"Whether values of the isbits type `T` hold pointers."
has_pointers(@nospecialize(T)) = is_ptr_type(T) || (isstructtype(T) && any(has_pointers, fieldtypes(T)))

"""
Whether the objects of type `T` are memories of isbits values that hold pointers, or that are
stored as references (of more than `MAX_INLINE_LEAVES` leaves, or holding such a value:
`memory_layout`), copied for C value by value (`Runtime.CLink.elements_to_c`: a case of
`by_type`).
"""
c_elements_owner(ts::Types, @nospecialize(T)) =
    T isa DataType && T <: Memory && isconcretetype(T) && isbitstype(eltype(T)) &&
    (has_pointers(eltype(T)) || memory_layout(ts, eltype(T)).storage isa RefType)

"Whether the leaves of values of the isbits type `T` are its primitive leaves (`bit_leaves`), inline."
bits_inline(fc::FnCtx, @nospecialize(T)) =
    (l = layout(fc, T); l.kind === Inline && length(l.leaves) == length(bit_leaves(T)))

"""
    c_store_value!(fc, a, off, v; owned)

The isbits value `v` at the address in the local `a` plus `off` in the memory of C calls, as
Julia lays it out (`c_store!`, `owned` its): field by field where its leaves are not its
primitive leaves (a value of more than `MAX_INLINE_LEAVES` leaves, an object, or one holding
such a value).
"""
function c_store_value!(fc::FnCtx, a::Int, off::Int, v::CGVal; owned)
    T = v.typ
    layout(fc, T).kind === Ghost && return
    if bits_inline(fc, T)
        c_store!(fc, c_pointer(fc, c_offset_address!(fc, a, off), T), v, const_value(fc, 1); owned)
        return
    end
    for i in 1:fieldcount(T)
        sizeof(fieldtype(T, i)) == 0 && continue
        c_store_value!(fc, a, off + Int(fieldoffset(T, i)), get_field(fc, v, i); owned)
    end
end

"""
    c_load_value!(fc, a, off, T; frame, old) -> CGVal

The isbits value of type `T` at the address in the local `a` plus `off` in the memory of C
calls (`c_load!`, `frame` and `old` its; `c_store_value!`).
"""
function c_load_value!(fc::FnCtx, a::Int, off::Int, @nospecialize(T); frame=nothing, old=nothing)
    layout(fc, T).kind === Ghost && return ghost(T, something(ghost_value(T)))
    bits_inline(fc, T) &&
        return c_load!(fc, c_pointer(fc, c_offset_address!(fc, a, off), T), const_value(fc, 1), T; frame, old)
    vals = CGVal[]
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        push!(vals, sizeof(FT) == 0 ? ghost(FT, something(ghost_value(FT))) :
                    c_load_value!(fc, a, off + Int(fieldoffset(T, i)), FT; frame,
                                  old=old === nothing ? nothing : get_field(fc, old, i)))
    end
    return emit_new!(fc, T, vals)
end

# the local `a`, or a local of its address plus `off`
function c_offset_address!(fc::FnCtx, a::Int, off::Int)
    off == 0 && return a
    l = new_local!(fc, I64)
    emit!(fc.b, :local_get, a); emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add); emit!(fc.b, :local_set, l)
    return l
end

"""
Whether the objects of type `T` are mutable objects (a `Ref` among them) whose fields are isbits
values, some holding pointers, copied for C field by field (`Runtime.CLink.fields_to_c`: a case
of `by_type`).
"""
c_fields_owner(@nospecialize(T)) =
    T isa DataType && isconcretetype(T) && ismutabletype(T) && !(T <: Memory) && fieldcount(T) > 0 &&
    all(isbitstype, fieldtypes(T)) && any(has_pointers, fieldtypes(T))

# push the scalar `P` the argument `v` of the declared type `T` is or holds, as the C ABI
# passes it: a small integer extended by its signedness; a pointer (a struct holding one, by
# value) by the address standing for it (`c_pointer_address!`) in the call's frame `frame`
function push_c_scalar!(fc::FnCtx, v::CGVal, @nospecialize(T), @nospecialize(P), frame::CallFrame)
    x = convert_repr(fc, v, T)
    if is_ptr_type(P)
        push_leaf!(fc, c_pointer_address!(fc, CGVal(Ptr{Cvoid}, Inline, x.leaves[1:2]), frame))
        return
    end
    push_leaf!(fc, only(x.leaves))
    if sizeof(P) < 4 && c_signed(P)
        emit!(fc.b, sizeof(P) == 1 ? :i32_extend8_s : :i32_extend16_s)
    end
end

# the result of type `RT`, the scalar `P` on the stack: a small integer as Julia keeps it
# (zero-extended), a `Bool` its low bit, a pointer without owner. (Natively a `Bool` result is
# the low byte of what C returns, of which branches, `Int` and `!` read the low bit: so for a C
# `int` other than 0 or 1 declared `Bool`; here the value is that bit.)
function pop_c_scalar!(fc::FnCtx, @nospecialize(RT), @nospecialize(P))
    t = c_scalar_wtype(P)
    if is_ptr_type(P)
        a = new_local!(fc, I64); emit!(fc.b, :local_set, a)
        leaves = LeafVal[a, Inst(:ref_null, fc.cgm.types.jlvalue)]
    else
        P === Bool && (emit!(fc.b, :i32_const, 1); emit!(fc.b, :i32_and))
        P !== Bool && sizeof(P) < 4 && (emit!(fc.b, :i32_const, (1 << 8sizeof(P)) - 1); emit!(fc.b, :i32_and))
        r = new_local!(fc, t); emit!(fc.b, :local_set, r)
        leaves = LeafVal[r]
    end
    l = layout(fc, RT)
    (l.kind === Inline && length(l.leaves) == length(leaves)) || unsupported("a result of type ", RT, " by the C ABI")
    return CGVal(RT, Inline, leaves)
end

# the error `err` (a runtime function, which writes its message to stderr too: see
# `Runtime.CLink.c_error`) unless the owner leaf `owner` is null; called whatever the module's
# exceptions, so that its message is written where nothing catches it
function check_ownerless!(fc::FnCtx, owner::LeafVal, @nospecialize(err))
    owner isa Inst && owner.op === :ref_null && return
    push_leaf!(fc, owner); emit!(fc.b, :ref_is_null); emit!(fc.b, :i32_eqz)
    if!(fc.b)
    call_runtime!(fc, err, CGVal[])
    is_unreachable(fc.b) || unreachable!(fc.b)
    end!(fc.b)
    return
end

"""
    c_varargs_layout(ATs, abis, nreq) -> (offsets, bytes)

The layout of the buffer of the variadic arguments (from `nreq + 1`) of a call: each in a slot of
its Wasm type (`c_scalar_wtype`: an integer of less than 32 bits, a `Bool`, in an `i32`, extended
by its signedness), at the slot's alignment, as LLVM lowers a variadic call of wasm64 whose
arguments have the declared types (no default promotion, as Julia's `ccall`: a `Float32` is an
`f32`, which C cannot read as the `double` its `va_arg` would promote it to).
"""
function c_varargs_layout(ATs::Vector{Any}, abis::Vector{CAbi}, nreq::Int)
    offs = Int[]
    off = 0
    for k in nreq+1:length(ATs)
        s = abis[k].kind === :pointer ? 8 : max(sizeof(abis[k].type), 4)
        off = cld(off, s) * s
        push!(offs, off)
        off += s
    end
    return offs, off
end

"""
The variadic arguments (from `nreq + 1`) of a call stored in their buffer, at the address in the
local `buf` (`c_varargs_layout`): a pointer as its address (`addrs`), else its own. `buf`.
"""
function c_varargs!(fc::FnCtx, buf::Int, vals::Vector{CGVal}, ATs::Vector{Any}, abis::Vector{CAbi}, nreq::Int,
                    addrs::Dict{Int,LeafVal})
    offs, _ = c_varargs_layout(ATs, abis, nreq)
    c_memory!(fc.cgm)
    for (j, k) in enumerate(nreq+1:length(ATs))
        a = abis[k]
        emit!(fc.b, :local_get, buf)
        if a.kind === :pointer
            push_leaf!(fc, get(addrs, k, vals[k].leaves[1]))
            emit!(fc.b, :i64_store, 3, offs[j])
        else
            P = a.type
            push_c_scalar!(fc, vals[k], ATs[k], P, CallFrame(nothing))
            n = is_ptr_type(P) ? 8 : max(sizeof(P), 4)
            emit!(fc.b, c_access_op(c_scalar_wtype(P), n, true), trailing_zeros(n), offs[j])
        end
    end
    return buf
end

"""
    c_import!(cgm, mod, name, params, results) -> Func

The import `mod.name` of a C function, of the Wasm type `params -> results`: one per name, so
all calls of it must declare signatures of one Wasm type (as natively one function has one
type).
"""
function c_import!(cgm::CGModule, mod::String, name::Symbol, params::Vector{ValType}, results::Vector{ValType})
    sigs = get!(() -> Dict{Tuple{String,Symbol},Any}(), cgm.helpers, :c_imports)
    sig = get!(sigs, (mod, name), (params, results))
    sig == (params, results) ||
        unsupported("calls of the function ", name, " with two Wasm types: (", join(sig[1], ", "), ") -> (",
                    join(sig[2], ", "), ") and (", join(params, ", "), ") -> (", join(results, ", "), ")")
    return add_import!(cgm.mod, mod, String(name), params, results)
end

## Libc's allocator, and the primitives of `Runtime.CLink`

"""
`Libc.malloc`, `calloc`, `realloc` and `free` (a `ccall` of the C library's without a
library): the C module's allocator. `free` of a pointer into a Julia object does nothing (its
object is the garbage collector's, as without a C module); `realloc` of one is an error.
"""
function emit_c_allocator!(fc::FnCtx, name::Symbol, args::Vector{Any}, @nospecialize(typ))
    f = name === :malloc ? Runtime.CLink.c_malloc : name === :calloc ? Runtime.CLink.c_calloc :
        name === :realloc ? Runtime.CLink.c_realloc : Runtime.CLink.c_free
    ts = name === :malloc ? (UInt,) : name === :calloc ? (UInt, UInt) :
         name === :realloc ? (Ptr{Cvoid}, UInt) : (Ptr{Cvoid},)
    length(args) == length(ts) || unsupported("a ccall of ", name, " with ", length(args), " arguments")
    vals = CGVal[convert_repr(fc, a::CGVal, T) for (a, T) in zip(args, ts)]
    res = call_runtime!(fc, f, vals)
    return res.kind === Ghost ? ghost(Nothing, nothing) : convert_repr(fc, res, typ)
end

"""
    emit_clink_primitive!(fc, name, args, typ) -> CGVal

A primitive of `Runtime.CLink` (a `ccall` of its library): `has_memory` and `stack_limit`
(constants of the module), the memory's `stack_save`, `stack_alloc`, `stack_restore`
(`c_stack!`), the C module's `malloc`, `free`, `calloc`, `realloc` (imports, named by
`Config(c_linkage)`), `memmove` and `memset` of the memory (`memory.copy`, `memory.fill`), and
the helpers `owner_nbytes` and `copy_elements`, generated with the module's types
(`finish_clinkage!`). In a module without the memory of C calls, which never calls them
(`has_memory()` is false), a trap; and the C module's allocator's in a module without one,
which never calls them either (its stack has no limit, `stack_limit()`).
"""
function emit_clink_primitive!(fc::FnCtx, @nospecialize(name), args::Vector{Any}, @nospecialize(typ))
    cgm = fc.cgm
    cl = cgm.config.c_linkage
    name === :has_memory && return const_value(fc, has_c_memory(cgm))
    name === :stack_limit && return const_value(fc, c_stack_limit(cgm))
    if !has_c_memory(cgm) || (cl === nothing && name in (:malloc, :free, :calloc, :realloc))
        unreachable!(fc.b)
        return bottom()
    end
    vals = CGVal[a::CGVal for a in args]
    if name in (:stack_save, :stack_alloc, :stack_restore)
        foreach(v -> push_val!(fc, v), vals)
        call!(fc.b, c_stack!(fc, name === :stack_save ? :save : name === :stack_alloc ? :alloc : :restore))
        return name === :stack_restore ? ghost(Nothing, nothing) : pop_val!(fc, typ)
    end
    if name in (:malloc, :free, :calloc, :realloc)
        n, params, results = name === :malloc ? (cl.malloc, ValType[I64], ValType[I64]) :
                             name === :free ? (cl.free, ValType[I64], ValType[]) :
                             name === :calloc ? (cl.calloc, ValType[I64, I64], ValType[I64]) :
                             (cl.realloc, ValType[I64, I64], ValType[I64])
        foreach(v -> push_val!(fc, v), vals)
        call!(fc.b, c_import!(cgm, cl.import_module, Symbol(n), params, results))
        return isempty(results) ? ghost(Nothing, nothing) : pop_val!(fc, typ)
    elseif name === :memmove || name === :memset
        c_memory!(cgm)
        foreach(v -> push_val!(fc, v), vals)
        emit!(fc.b, name === :memmove ? :memory_copy : :memory_fill, (name === :memmove ? (0, 0) : (0,))...)
        return ghost(Nothing, nothing)
    elseif name === :store_value || name === :load_value
        # (in a copy of the call's frame: `Runtime.CLink.elements_to_c`, `elements_from_c`)
        v = vals[2]
        E = v.typ
        isbitstype(E) || unsupported("a value of type ", E, " in the memory of C calls")
        c = new_local!(fc, I64)
        push_val!(fc, vals[1]); emit!(fc.b, :local_set, c)
        name === :load_value && return c_load_value!(fc, c, 0, E; frame=CallFrame(nothing), old=v)
        c_store_value!(fc, c, 0, v; owned=CallFrame(nothing))
        return ghost(Nothing, nothing)
    elseif name === :store_fields || name === :load_fields
        # (in a copy of the call's frame: `Runtime.CLink.fields_to_c`, `fields_from_c`)
        o = vals[2]
        T = o.typ
        (T isa DataType && ismutabletype(T) && all(isbitstype, fieldtypes(T))) ||
            unsupported("the fields of a ", T, " in the memory of C calls")
        c = new_local!(fc, I64)
        push_val!(fc, vals[1]); emit!(fc.b, :local_set, c)
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            sizeof(FT) == 0 && continue
            off = Int(fieldoffset(T, i))
            if name === :store_fields
                c_store_value!(fc, c, off, get_field(fc, o, i); owned=CallFrame(nothing))
            else
                old = get_field(fc, o, i)
                set_field!(fc, o, i, c_load_value!(fc, c, off, FT; frame=CallFrame(nothing), old))
            end
        end
        return ghost(Nothing, nothing)
    elseif name === :owner_nbytes || name === :copy_elements
        foreach(v -> push_val!(fc, v), vals)
        call!(fc.b, c_helper!(cgm, name))
        return pop_val!(fc, typ)
    end
    unsupported("the primitive ", name, " of Runtime.CLink")
end

"The function of the helper `name` (`:owner_nbytes`, `:copy_elements`), whose body `finish_clinkage!` makes."
function c_helper!(cgm::CGModule, name::Symbol)
    get!(cgm.helpers, (:clink, name)) do
        jl = jlvalue_ref(cgm.types)
        name === :owner_nbytes ? add_func!(cgm.mod, "jl_c_owner_nbytes", ValType[jl], ValType[I64]) :
            add_func!(cgm.mod, "jl_c_copy_elements", ValType[jl, I64, I64, I64, I32], ValType[I32])
    end
end

"""
    finish_clinkage!(cgm)

The bodies of the helpers of `Runtime.CLink` over the module's types, by the type id of the
object: `jl_c_owner_nbytes(o)`, the number of bytes of `o` as natively laid out
(`Runtime.CLink.owner_nbytes`: of a string or symbol, of a memory whose bytes the pointer
helpers address, of a mutable object whose fields are all isbits), else -1; `jl_c_copy_elements(o, off, c, n, back)`, for a memory whose elements are
stored as natively laid out (and a string or symbol), the `n` bytes of its array from its byte
`off` copied to the memory of C calls at `c` (or back), one element at a time (of whole elements
only: else 0).
"""
function finish_clinkage!(cgm::CGModule)
    f = get(cgm.helpers, (:clink, :owner_nbytes), nothing)
    f === nothing || finish_owner_nbytes!(cgm, f::Func)
    f = get(cgm.helpers, (:clink, :copy_elements), nothing)
    f === nothing || finish_copy_elements!(cgm, f::Func)
end

function finish_owner_nbytes!(cgm::CGModule, f::Func)
    ts = cgm.types
    b = Builder(cgm.mod, f)
    tid = add_local!(f, I32)
    emit!(b, :local_get, 0); emit!(b, :struct_get, ts.jlvalue, 0); emit!(b, :local_set, tid)
    for ((st, at, stg), ids) in byte_owners(cgm)
        push_tid_in!(b, tid, ids)
        if!(b)
        emit!(b, :local_get, 0); emit!(b, :ref_cast, st); emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
        s = storage_bytes(stg)
        s != 1 && (emit!(b, :i64_const, s); emit!(b, :i64_mul))
        return!(b)
        end!(b)
    end
    for (id, st, at, stg, esz, stride, _) in leaf_memory_owners(cgm)
        push_tid_in!(b, tid, (id,))
        if!(b)
        emit!(b, :local_get, 0); emit!(b, :ref_cast, st); emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
        emit!(b, :i64_const, stride); emit!(b, :i64_div_u)
        emit!(b, :i64_const, esz); emit!(b, :i64_mul)
        return!(b)
        end!(b)
    end
    for (id, _, _) in object_owners(cgm)
        # (of isbits fields only: a reference, an inline union, cannot be copied for C)
        all(isbitstype, fieldtypes(ts.typelist[id])) || continue
        push_tid_in!(b, tid, (id,))
        if!(b)
        emit!(b, :i64_const, sizeof(cgm.types.typelist[id])); return!(b)
        end!(b)
    end
    emit!(b, :i64_const, -1)
    finish!(b)
end

function finish_copy_elements!(cgm::CGModule, f::Func)
    ts = cgm.types
    c_memory!(cgm)
    b = Builder(cgm.mod, f)
    tid, i, n, addr = add_local!(f, I32), add_local!(f, I32), add_local!(f, I32), add_local!(f, I64)
    arrays = Dict{TypeRef,Int}()
    emit!(b, :local_get, 0); emit!(b, :struct_get, ts.jlvalue, 0); emit!(b, :local_set, tid)
    for ((st, at, stg), ids) in byte_owners(cgm)
        s = storage_bytes(stg)
        t = stg isa PackedType ? I32 : stg
        a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
        push_tid_in!(b, tid, ids)
        if!(b)
        emit!(b, :local_get, 0); emit!(b, :ref_cast, st); emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :local_set, a)
        if s > 1
            # (whole elements of the array only: else the caller copies by bytes)
            emit!(b, :local_get, 1); emit!(b, :local_get, 3); emit!(b, :i64_or)
            emit!(b, :i64_const, s - 1); emit!(b, :i64_and); emit!(b, :i64_const, 0); emit!(b, :i64_ne)
            if!(b); emit!(b, :i32_const, 0); return!(b); end!(b)
        end
        # (within the array: else, as past a string's end, the caller copies by bytes)
        emit!(b, :local_get, 1); emit!(b, :local_get, 3); emit!(b, :i64_add)
        emit!(b, :local_get, a); emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
        s != 1 && (emit!(b, :i64_const, s); emit!(b, :i64_mul))
        emit!(b, :i64_gt_u)
        if!(b); emit!(b, :i32_const, 0); return!(b); end!(b)
        # (the elements from the one at byte `off`, `n` bytes of them)
        emit!(b, :local_get, 1); emit!(b, :i64_const, s); emit!(b, :i64_div_u); emit!(b, :i32_wrap_i64)
        emit!(b, :local_set, i)
        emit!(b, :local_get, 1); emit!(b, :local_get, 3); emit!(b, :i64_add)
        emit!(b, :i64_const, s); emit!(b, :i64_div_u); emit!(b, :i32_wrap_i64)
        emit!(b, :local_set, n)
        emit!(b, :local_get, 2); emit!(b, :local_set, addr)
        block!(b); loop!(b)
        emit!(b, :local_get, i); emit!(b, :local_get, n); emit!(b, :i32_ge_u); br_if!(b, 1)
        emit!(b, :local_get, 4)
        if!(b)
        # back: the array's element from the memory
        emit!(b, :local_get, a); emit!(b, :local_get, i)
        emit!(b, :local_get, addr); emit!(b, c_access_op(t, s, false), trailing_zeros(s), 0)
        emit!(b, :array_set, at)
        else!(b)
        emit!(b, :local_get, addr)
        emit!(b, :local_get, a); emit!(b, :local_get, i)
        emit!(b, stg isa PackedType ? :array_get_u : :array_get, at)
        emit!(b, c_access_op(t, s, true), trailing_zeros(s), 0)
        end!(b)
        emit!(b, :local_get, i); emit!(b, :i32_const, 1); emit!(b, :i32_add); emit!(b, :local_set, i)
        emit!(b, :local_get, addr); emit!(b, :i64_const, s); emit!(b, :i64_add); emit!(b, :local_set, addr)
        br!(b, 0)
        end!(b); end!(b)
        emit!(b, :i32_const, 1); return!(b)
        end!(b)
    end
    emit!(b, :i32_const, 0)
    finish!(b)
end
