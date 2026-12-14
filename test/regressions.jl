# Programs that were compiled wrong: identity, layouts, pointers, undefined values, tuples of
# unknown length, varargs with type objects, constants of array types, and LAPACK's extreme
# magnitudes

using LinearAlgebra

@noinline rg_id(x) = x
const RI = Core.Intrinsics

# type objects keep their native objectid: keys of an IdDict built at compile time
const RG_TYPEKEYS = IdDict{Any,Int}(Int => 1, Union{Int,Nothing} => 2, Vector => 3, Union{} => 4)
const RG_TYPES = Any[Int, Union{Int,Nothing}, Vector, Union{}, Float64]
rg_typekeys(i::Int) = (get(RG_TYPEKEYS, RG_TYPES[i], -1), objectid(RG_TYPES[i]) == objectid(RG_TYPES[min(i + 1, 5)]))

# a Bool is one bit for the intrinsics (true is -1 signed)
rg_bool(x::Bool, y::Bool) = (RI.sext_int(Int64, x), RI.slt_int(x, y), RI.sitofp(Float64, x), RI.ctlz_int(x),
                             RI.checked_sadd_int(x, y), RI.shl_int(x, 1), RI.ashr_int(x, 5))
rg_bool_sdiv(x::Bool, y::Bool) = try RI.checked_sdiv_int(x, y) catch e; e isa DivideError ? false : true end

# pointers: === by address, clearing references through them
struct RGPtr; p::Ptr{UInt8}; n::Int; end
function rg_ptr_egal(i::Int)
    a = UInt8[1, 2, 3]
    GC.@preserve a begin
        p, q = pointer(a, i), Ptr{UInt8}(UInt(pointer(a, 2)))
        v = Any[p, q, RGPtr(p, 1), RGPtr(q, 1)]
        (v[1] === v[2], v[3] === v[4])
    end
end
function rg_null_store(i::Int)
    a = Any[1, 2, 3]
    m = Union{String,Vector{Int}}["a", [1], "c"]
    GC.@preserve a m begin
        unsafe_store!(Ptr{Ptr{Cvoid}}(pointer(a)), C_NULL, i)
        unsafe_store!(Ptr{Ptr{Cvoid}}(pointer(m)) + 8 * (i - 1), C_NULL)
    end
    (isassigned(a, 1), isassigned(a, 2), isassigned(a, 3), isassigned(m, 2), Int(pointer(m, 3) - pointer(m, 1)))
end

# memset and memmove of parts of elements stored with padding
function rg_memset(n::Int)
    a = [(UInt8(17), UInt64(123))]
    b = [ntuple(_ -> (Int8(1), Int16(2)), 3), ntuple(_ -> (Int8(1), Int16(2)), 3)]
    GC.@preserve a b begin
        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), pointer(a), 0, n)
        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), pointer(b), 0, n)
    end
    (a[1], b[1][1], b[1][3], b[2][1])
end
function rg_memmove(n::Int)
    a = [(UInt8(17), UInt64(123))]
    b = [(UInt8(5), UInt64(6))]
    GC.@preserve a b unsafe_copyto!(Ptr{UInt8}(pointer(b)), Ptr{UInt8}(pointer(a)), n)
    b[1]
end

# a typed global of a tuple with a union element (stored boxed)
global rg_utuple::Tuple{Union{Int,Nothing},Tuple{Union{Float64,Nothing},Int}} = (nothing, (2.5, 3))
rg_union_tuple_global(i::Int) = (rg_utuple[1] === nothing, rg_utuple[2][1]::Float64 + i, rg_utuple[2][2])

# values never stored: zero bits where Julia stores them inline without references, else
# undefined (UndefRefError); (memories of isbits elements are not zeroed natively, but those
# of unions are)
struct RGS; x::Int; s::String; end
mutable struct RGM; x::Union{Nothing,Int}; y::String; z::Some{Union{Nothing,Int}}; RGM() = new(); end
struct RGI; a::Int; u::Union{Nothing,Float64}; RGI(a) = new(a); end
rg_undef_ref(n::Int) = (try Vector{RGS}(undef, n)[1].x catch e; e isa UndefRefError ? -1 : -2 end,
                        try Vector{Tuple{String,String}}(undef, n)[1]; 0 catch e; e isa UndefRefError ? -1 : -2 end)
rg_undef_zero(n::Int) = (isassigned(Vector{Ptr{Cvoid}}(undef, n), 1), (Vector{Ptr{Cvoid}}(undef, n)[1]; true),
                         ismissing(Vector{Union{Missing,Float64}}(undef, n)[n]),
                         count(isnothing, Vector{Union{Nothing,Int}}(undef, n)),
                         Vector{Some{Union{Nothing,Int}}}(undef, n)[1].value === nothing,
                         typeof(Vector{Union{Int8,Int32}}(undef, n)[1]) === Int8)
rg_undef_fields(i::Int) = (m = RGM(); (isdefined(m, :x), isdefined(m, :z), isdefined(m, :y),
                                         try m.y; 0 catch e; e isa UndefRefError ? i : -1 end))
# (fields of unions `new` is not given: zero bits from Julia 1.13 on, uninitialized before)
rg_unset_union_fields(i::Int) = (m = RGM(); s = rg_id(RGI(i)); (m.x === nothing, m.z.value === nothing, s.u === nothing))

# errors of memory sizes, and shifts by 128-bit counts
rg_memsize(n::Int) = try length(Vector{Int}(undef, n)) catch e; e isa ArgumentError ? -1 : -2 end
rg_shift128(x::Int64, n::UInt128) = (x << n, x >> n, x >>> n, Int8(x) << n)

# tuples of unknown length (from splatting) as objects: of their concrete types
rg_vt_isa(n::Int) = (x = rg_id(Any[(collect(1:n)...,)])[1];
                     (x isa Tuple{Int,Int}, x isa NTuple{3,Int}, x isa Tuple{Vararg{Int}}, x === (1, 2), x === (1, 2, 3)))
rg_vt_egal(n::Int) = (v = collect(1:n); w = collect(1:3); (tuple(v...) === (1, 2, 3), tuple(v...) === tuple(w...)))
rg_vt_abstract(i::Int) = (x = rg_id(Any[(i, "x"), (1.5,), ("y", 2)])[i];
                          (x isa Tuple ? length(x) : -1, x isa Tuple{Int,Vararg} ? x[1] : -1,
                           x isa Tuple ? objectid(x) == objectid((i, "x")) : false))
rg_vt_vararg(i::Int) = (u = rg_id(Any[(i, 2.5, 3.5), (i, 2.5, "x"), (i,), ("s", 1.0)])[i]::Tuple;
                        (u isa Tuple{Int,Vararg{Float64}}, u isa Tuple{Int,Vararg{String}}, u isa Tuple{Any,Any,Vararg{Any}}))
rg_vt_iddict(n::Int) = (d = IdDict{Any,Int}(); d[(collect(1:n)...,)] = 4;
                        (get(d, (collect(1:n)...,), -1), get(d, (collect(1:n+1)...,), -1)))
rg_vt_large(n::Int) = (x = rg_id(Any[(collect(1:n)...,)])[1]; (x isa NTuple{70,Int}, x === ntuple(identity, 70)))
# (of concrete types the module does not have: objects of `Tuple`, whatever their elements'
# storage, tested and converted by their elements)
rg_vt_absent(n::Int) = (x = rg_id(Any[tuple(collect(1:n)...)])[1];
                        (x isa Tuple{Int,Vararg{Int}}, x isa Tuple{Vararg{Real}}, x isa Tuple{Vararg{String}},
                         length(x::Tuple), (y = x::Tuple{Vararg{Int}}; s = 0; for i in 1:length(y); s += y[i]; end; s)))
rg_vt_absent_egal(n::Int) = (v = Vector{Any}(undef, 2); v[1] = tuple(collect(1:n)...); v[2] = tuple(Vector{Any}(collect(1:n))...);
                             v = rg_id(v); (v[1] === v[2], objectid(v[1]) == objectid(v[2])))
# (large tuples as tuples of unknown length of other storage, and back; in the image)
const RG_BIG = ntuple(identity, 70)
global rg_big::Tuple = ntuple(identity, 70)
rg_vt_storage(n::Int) = (x = tuple(Vector{Any}(collect(1:n))...)::NTuple{70,Int};
                         (length(rg_id(Any[RG_BIG])[1]::Tuple), x[1] + x[70], length(rg_big), rg_big[70]::Int))
# (a field of a tuple type of unknown length, from the image and made at run time)
struct RGVt; t::Tuple{Vararg{Union{Int,String}}}; end
const RG_VT = RGVt((3, "a"))
rg_vt_field(n::Int) = (a = rg_id(Any[RGVt((n, "a"))])[1]; b = rg_id(Any[RG_VT])[1]; (a === b, objectid(a) == objectid(b)))
# (`isa` against tuple types of a `where` over the vararg's type, with a free variable in the data type)
const RG_TV_A = Tuple{T,Vararg{T}} where T
const RG_TV_B = Tuple{Vararg{T}} where T<:Real
const RG_TV_VALUES = Any[(1.0, 2.0), (1, 2.5), (1, 2), ("a", "b"), ()]
rg_vt_typevar(i::Int) = (x = RG_TV_VALUES[i]; (x isa RG_TV_A, x isa RG_TV_B))
# (of tuples whose concrete types the module does not have, objects of `Tuple`: by the types of
# their elements, natively `<:`: the variables of the common shape at more than one element of
# one type; other shapes, a variable in a parameter, the closed world's error)
rg_vt_typevar_unknown(n::Int) = (x = rg_id(Any[tuple(collect(1:n)...)])[1]; (x isa RG_TV_A) + 2 * (x isa RG_TV_B))
rg_vt_typevar_mixed(n::Int) = (x = rg_id(Any[tuple(Any[1, 2.5, "s"][1:n]...)])[1]; (x isa RG_TV_A) + 2 * (x isa RG_TV_B))
const RG_TV_NESTED = Tuple{Vector{T}, Vararg{Any}} where T
struct RGTvItem; n::Int; end
rg_vt_typevar_nested(n::Int) = (x = rg_id(Any[tuple(Any[[n], RGTvItem(n)][1:n]...)])[1]; x isa RG_TV_NESTED)

# singular values and symmetric eigenvalues of extreme magnitudes (scaled, as LAPACK does)
rg_svd(x::Float64) = (s = svdvals([x 2x; 3x 4x]); (s[1] / x, s[2] / x, svdvals(fill(x, 1, 1))[1] / x))
rg_eig(x::Float64) = (e = eigvals(Symmetric([2x x 0; x 3x x; 0 x 4x])); (e[1] / x, e[2] / x, e[3] / x))

# varargs with a `Type{X}` element, packed in a tuple of the type native codegen gives them
# (`Tuple{DataType, Float64}`; `Tuple{Type{UInt64}, Float64}`, the signature's, is no value's
# type), then boxed (an `InexactError`'s arguments, with a union element too)
@noinline rg_pick(c::Bool) = c ? 1.5 : 1
rg_bits(a) = (a isa Tuple{DataType,Float64}, a isa Tuple{DataType,Int}, a isa Tuple{Any,Float64},
              typeof(a) === Tuple{DataType,Float64})
rg_type_tuple(c::Bool) = rg_bits(InexactError(:ceil, UInt64, rg_pick(c)).args)
# varargs with a type object, packed as native codegen packs them: of 65 elements (no longer
# inline, as a tuple of the signature's types would be)
struct RgHold
    a
end
@noinline rg_hold(args...) = RgHold(args)
@eval rg_type_many(x::Float64) = (h = rg_hold(UInt64, $(fill(:x, 64)...)); (h.a[2]::Float64) + (h.a[65]::Float64) + (h.a[1] === UInt64))
# an entry point with varargs and a type object: its export takes the arguments as a function
# without varargs would (no parameter for the type object)
rg_ventry(xs...) = xs[2]::Float64 + (xs[1] === Int)
# and one whose method's signature is wider than the entry's (`@nospecialize`): the entry's
Base.@nospecializeinfer rg_nsentry(@nospecialize(x), ys::Int...) = (x::Int) + 10 * length(ys) + 100 * ys[1]
Base.@nospecializeinfer rg_nsentry1(@nospecialize(x)) = (x::Int) + 1
const RG_XS = (Inf, 1)
function rg_type_tuple_loop(i::Int)
    r = (false, false, false, false)
    k = 0
    for x in RG_XS
        (k += 1) == i || continue
        r = try ceil(UInt64, x * 1000); r catch e; rg_bits((e::InexactError).args) end
    end
    return r
end

# closures capturing a variable inferred as a small Union: `apply_type` and `new` of a type
# known only at run time (as Pkg's registry and download functions have), the builtins at run
# time over the module's types
@noinline rg_callit(g) = g()
@noinline rg_pick(flag::Bool) = flag ? [1, 2, 3] : ["a", "b"]
@noinline rg_maybe_str(n::Int) = n > 0 ? string("s", n) : nothing
@noinline rg_maybe_tup(n::Int) = n > 0 ? (SubString("abcd", 1, n), Dict(1 => n)) : nothing
function rg_closure_vec(flag::Bool)
    v = rg_pick(flag)
    return rg_callit(() -> length(v) * 10 + (v isa Vector{Int} ? 1 : 2))
end
function rg_closure_nothing(n::Int)
    s = string("ab", "c"^max(n, 0))
    m = rg_maybe_str(n)
    k = n + 1
    return rg_callit(() -> (m === nothing ? 0 : length(m)) + length(s) * k)
end
function rg_closure_tuple(n::Int)
    t = rg_maybe_tup(n)
    return rg_callit(() -> t === nothing ? -1 : length(t[1]) + t[2][1])
end
# a `new` of one of a few types whose field is not correlated with the choice: a TypeError
# where the field does not fit, as natively
struct RGUnionBox{T}; x::T; end
mutable struct RGMutableBox{T}; x::T; end
@noinline rg_unionpick(flag::Bool) = flag ? 42 : 2.5
@generated function rg_unionfield(flag::Bool, pick::Bool)
    newex = Expr(:new, :(flag ? RGUnionBox{Int} : RGUnionBox{Float64}), :x)
    quote
        x = rg_unionpick(pick)
        b = $newex
        b isa RGUnionBox{Int} ? (1, Float64(b.x)) : (2, b.x)
    end
end
@generated rg_mutable(flag::Bool, x::Float64) =
    Expr(:new, :(flag ? RGMutableBox{Int} : RGMutableBox{Float64}), :x)
function rg_mutablefield(flag::Bool, x::Float64)
    b = rg_mutable(flag, x)
    return b isa RGMutableBox{Int} ? Float64(b.x) : b.x
end
# (caught, with a `finally`)
function rg_catch_new(flag::Bool, pick::Bool)
    cleaned = Ref(0)
    r = try
        try
            rg_unionfield(flag, pick)[1]
        finally
            cleaned[] += 1
        end
    catch e
        e isa TypeError ? (e.func === :new ? 10 : 20) + (e.expected === Int ? 1 : e.expected === Float64 ? 2 : 3) : 30
    end
    return (r, cleaned[])
end
function rg_catch_mutable(flag::Bool, x::Float64)
    try
        rg_mutablefield(flag, x)
    catch e
        e isa TypeError && e.func === :new && e.got === x ? -1.0 : -2.0
    end
end
# `new` of a type of a bound other than a union (`Type{<:RGUnionBox}`), and of an abstract type
@noinline rg_boxtype(i::Int) = i == 1 ? RGUnionBox{Int} : i == 2 ? RGUnionBox{Float64} : RGUnionBox{Integer}
@generated rg_newbound(i::Int, x::Int) = Expr(:new, :(rg_boxtype(i)), :x)
rg_newbound_val(i::Int, x::Int) = (b = rg_newbound(i, x); b isa RGUnionBox{Int} ? 1 : b isa RGUnionBox{Float64} ? 2 : 3)
function rg_newbound_caught(i::Int, x::Int)
    try
        rg_newbound_val(i, x)
    catch e
        e isa TypeError && e.func === :new ? (e.expected === Float64 ? -1 : -2) : -3
    end
end
@noinline rg_numtype(i::Int) = i == 1 ? RGUnionBox{Int} : Integer
@generated rg_newabstract(i::Int) = Expr(:new, :(rg_numtype(i)), 1)
function rg_newabstract_caught(i::Int)
    try
        rg_newabstract(i) isa RGUnionBox{Int} ? 1 : 2
    catch e
        e isa TypeError && e.func === :new && e.expected === DataType && e.got === Integer ? -1 : -2
    end
end
# `apply_type` of other wrappers: `Tuple`, a parameter that is not a type (`Val{n}`: compared
# with `jl_egal`), a `NamedTuple`; and of a type the module does not have (an error: types are
# not made at run time; natively `Val{3}`)
rg_tupletype(flag::Bool) = (x = flag ? 1 : "a"; T = Tuple{typeof(x), Int}; T === Tuple{Int,Int} ? 1 : T === Tuple{String,Int} ? 2 : 3)
rg_valtype(n::Int) = (T = Val{n}; T === Val{1} ? 1 : T === Val{2} ? 2 : 0)
function rg_valtype_caught(n::Int)
    try
        rg_valtype(n)
    catch e
        e isa ErrorException ? -1 : -2
    end
end
rg_nttype(flag::Bool) = (x = flag ? 1 : 2.5; T = NamedTuple{(:a,), Tuple{typeof(x)}}; T === NamedTuple{(:a,), Tuple{Int}} ? 1 : 2)
# `apply_type` of parameters that may not be ones, or outside their variable's bounds: the
# native TypeError (`jl_f_apply_type`, `jl_apply_type`, `check_datatype_parameters`), before the
# closed world's error (`Runtime.apply_type_check`)
struct RGBounded{T<:Integer} end
const RG_ALIAS{T} = RGBounded{T}
const RG_VTUPLE = Tuple{Vararg{T,N}} where T<:Integer where N
const RG_PARAMS = Any[Int, Float64, 3, "s", Int8]
function rg_bad_param(i::Int, which::Int)
    p = RG_PARAMS[i]
    try
        T = which == 1 ? RGBounded{p} : which == 2 ? RG_ALIAS{p} : which == 3 ? Val{p} : Tuple{p, Int}
        return (0, T === RGBounded{Int}, T === Val{3}, T === Tuple{Int8,Int}, false, false)
    catch e
        # (`expected` is the bound's `TypeVar`, in a field of type `Type`: read where `e` is not
        # known to be a TypeError, else natively `===` is folded by the field's type)
        x = getfield(Base.inferencebarrier(e), :expected)
        e isa TypeError || return (-1, false, false, false, false, false)
        return (1, e.func === :RGBounded, e.func === :Type || e.func === :Tuple, (c = e.context; c isa String && c == "T"),
                x === RGBounded.var || x === Type, e.got === p)
    end
end
# a parameter substitution drops (natively `RG_VTUPLE{0,T}` is `Tuple{}`, whose bound of `T` is
# not checked): refused when compiling (`apply_type_shape`, DESIGN.md)
function rg_erased_bound(n::Int)
    p = RG_PARAMS[2]
    try
        return RG_VTUPLE{n,p} === Tuple{} ? 1 : 2
    catch e
        return e isa TypeError ? -1 : e isa ErrorException ? -2 : -3
    end
end
# a case of `new` that always throws (of a field of type `Union{}`): not the others
struct RGNever{T}; x::T; end
@generated rg_never(flag::Bool, x::Int) = Expr(:new, :(flag ? RGNever{Int} : RGNever{Union{}}), :x)
function rg_never_caught(flag::Bool)
    try
        rg_never(flag, 5) isa RGNever{Int} ? 1 : 2
    catch e
        e isa TypeError && e.func === :new && e.expected === Union{} && e.got === 5 ? -1 : -2
    end
end
function rg_user(flag::Bool)
    v = flag ? [1] : ["a"]
    return rg_callit(() -> length(v))
end
# a constant of an array type the code generator's world does not have (one defined after it,
# as a package's `SVector`), in a call and returned: a value, not a vector of the IR to look into
struct RGTriple <: AbstractVector{Float64}
    a::Float64
    b::Float64
    c::Float64
end
Base.size(::RGTriple) = (3,)
Base.getindex(t::RGTriple, i::Int) = getfield(t, i)
const RG_SINK = Ref(0.0)
@noinline rg_triple_dot(t::RGTriple, x::Float64) = t.a + t.b * x + t.c * x^2
@noinline rg_triple_get(x::Float64) = (RG_SINK[] = x; RGTriple(1.0, 2.0, 3.0))
rg_triple(x::Float64) = rg_triple_dot(RGTriple(1.0, 2.0, 3.0), x) + rg_triple_get(x)[2]
# and a constant vector (here of elements not assigned) returned, and in a constant tuple
const RG_HOLES = Vector{Any}(undef, 2)
@eval @noinline rg_holes_get(x::Float64) = (RG_SINK[] = x; $RG_HOLES)
@noinline rg_holes_len(t::Tuple{Vector{Any}}) = length(t[1])
@eval rg_holes(x::Float64) = (v = rg_holes_get(x); (length(v), isassigned(v, 1), rg_holes_len($((RG_HOLES,)))))
# a tuple of singletons as a tuple with elements of unions of them: a field, an element of an
# array, an element of another tuple
struct RGDims
    inner::Tuple{Union{Nothing,Float32},Union{Nothing,Float32}}
    n::Int
end
const RG_DIMS = Ref(RGDims((1.0f0, 2.0f0), 0))
function rg_singleton_tuple(n::Int)
    RG_DIMS[] = RGDims((nothing, nothing), n)
    d = RG_DIMS[]
    a = Tuple{Union{Nothing,Float32},Union{Missing,Int}}[(1.0f0, n)]
    push!(a, (nothing, missing))
    t = Tuple{Tuple{Union{Nothing,Int},Union{Nothing,Int}},Int}[((n, nothing), 1)]
    t[1] = ((nothing, nothing), n)
    return (d.inner[1] === nothing, d.inner[2] === nothing, d.n, d.inner === (nothing, nothing),
            a[n][1] === nothing, a[n][2] === missing, a[n] === (nothing, missing), a[1][2] === n,
            t[1][1][1] === nothing, t[1][2])
end
# (and compared with a tuple of unknown length, in both orders)
const RG_SINGLETONS = Ref{Tuple{Vararg{Union{Nothing,Float32}}}}((nothing, nothing))
function rg_singleton_vararg(n::Int)
    if n == 1
        RG_SINGLETONS[] = (nothing, nothing)
    elseif n == 2
        RG_SINGLETONS[] = (nothing, 1.0f0)
    elseif n == 3
        RG_SINGLETONS[] = (nothing,)
    else
        RG_SINGLETONS[] = ()
    end
    t = RG_SINGLETONS[]
    return (t === (nothing, nothing), (nothing, nothing) === t, t === (nothing,), (nothing,) === t, t === ())
end
# (and with nested tuples of more types than a tuple of unions is an object of: element by element)
const RG_NESTED = Ref{NTuple{5,Tuple{Union{Nothing,Int}}}}(ntuple(_ -> (nothing,), 5))
function rg_singleton_nested(n::Int)
    s = ((nothing,), (nothing,), (nothing,), (nothing,), (nothing,))
    if n == 1
        RG_NESTED[] = s
    else
        RG_NESTED[] = ((nothing,), (nothing,), (n,), (nothing,), (nothing,))
    end
    t = RG_NESTED[]
    return (t === s, s === t, t[3] === (nothing,), (nothing,) === t[1])
end

@testset "regressions" begin
    @wtest rg_unionfield(true, true)
    @wtest rg_unionfield(false, false)
    @wtest rg_mutablefield(false, 2.5)
    for flag in (true, false), pick in (true, false)
        @wtest rg_catch_new(flag, pick)
    end
    @wtest rg_catch_mutable(true, 2.5)
    @wtest rg_catch_mutable(false, 2.5)
    for flag in (true, false)
        @wtest rg_closure_vec(flag)
        @wtest rg_user(flag)
        @wtest rg_tupletype(flag)
        @wtest rg_nttype(flag)
    end
    for n in (-1, 0, 3)
        @wtest rg_closure_nothing(n)
        @wtest rg_closure_tuple(n)
    end
    for i in 1:3
        @wtest rg_newbound_caught(i, 7)
    end
    for i in 1:2
        @wtest rg_newabstract_caught(i)
    end
    for n in 1:2
        @wtest rg_valtype_caught(n)
    end
    # (natively 0: `Val{3}` is a type no code of the module names, the closed-world limit
    # here, an error written to stderr too, as inference may have removed the handler)
    let r = wasm_run(wcompile(rg_valtype_caught, (Int,)), "rg_valtype_caught", 3; rettype=Int)
        @test r == -1 || (r isa Tuple && r[1] === :trap)
        @test occursin("closed-world limit", LAST_OUTPUT[])
    end
    # (of valid parameters, applications whose types code names: others are the closed world's
    # error, as `Val{3}` above)
    for (i, which) in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (4, 3), (4, 4), (5, 4))
        @wtest rg_bad_param(i, which)
    end
    # (an alias that may erase parameters is refused when compiling: natively `RG_VTUPLE{0,T}`
    # is `Tuple{}`, a type the module may have, which a lookup by parameters would miss)
    @test rg_erased_bound(0) == 1
    let err = try wcompile(rg_erased_bound, (Int,)); nothing catch e; e end
        @test err isa WasmCodegen.UnsupportedConstructs && occursin("tuple type alias", sprint(showerror, err))
    end
    for flag in (true, false)
        @wtest rg_never_caught(flag)
    end
    for i in 1:5
        @wtest rg_typekeys(i)
    end
    for (x, y) in ((true, false), (true, true), (false, true))
        @wtest rg_bool(x, y)
        @wtest rg_bool_sdiv(x, y)
    end
    @wtest rg_ptr_egal(1); @wtest rg_ptr_egal(2)
    @wtest rg_null_store(2); @wtest rg_null_store(3)
    for n in (1, 9, 12, 13, 16)
        @wtest rg_memset(n)
    end
    @wtest rg_memmove(1); @wtest rg_memmove(16)
    @wtest rg_union_tuple_global(1)
    @wtest rg_undef_ref(2)
    @wtest rg_undef_zero(3)
    @wtest rg_undef_fields(3)
    VERSION >= v"1.13-" && @wtest rg_unset_union_fields(3)
    @wtest rg_memsize(-1); @wtest rg_memsize(3)
    @wtest rg_shift128(-5, UInt128(2)); @wtest rg_shift128(-5, UInt128(1) << 70)
    for n in 2:3
        @wtest rg_vt_isa(n)
        @wtest rg_vt_egal(n)
        @wtest rg_vt_iddict(n)
    end
    for i in 1:3
        @wtest rg_vt_abstract(i)
    end
    for i in 1:4
        @wtest rg_vt_vararg(i)
    end
    @wtest rg_vt_large(70); @wtest rg_vt_large(3)
    @wtest rg_vt_absent(2); @wtest rg_vt_absent(17)
    @wtest rg_vt_absent_egal(17)
    @wtest rg_vt_storage(70)
    @wtest rg_vt_field(3); @wtest rg_vt_field(4)
    for i in 1:5
        @wtest rg_vt_typevar(i)
    end
    for n in (0, 1, 2, 17)
        @wtest rg_vt_typevar_unknown(n)
    end
    for n in 0:3
        @wtest rg_vt_typevar_mixed(n)
    end
    @test rg_vt_typevar_nested(2)
    let r = wasm_run(wcompile(rg_vt_typevar_nested, (Int,)), "rg_vt_typevar_nested", 2; rettype=Bool)
        @test r isa Tuple && r[1] === :trap
        @test occursin("isa of a tuple whose concrete type the module does not have", LAST_OUTPUT[])
    end
    @wtest rg_type_tuple(true); @wtest rg_type_tuple(false)
    @wtest rg_type_tuple_loop(1); @wtest rg_type_tuple_loop(2)
    @wtest rg_type_many(1.5)
    @test wasm_run(wcompile(rg_ventry, (Type{Int}, Float64)), "rg_ventry", 1.5; rettype = Float64) === rg_ventry(Int, 1.5)
    @test wasm_run(wcompile(rg_nsentry, (Int, Int)), "rg_nsentry", 3, 4; rettype = Int) === rg_nsentry(3, 4)
    @test wasm_run(wcompile(rg_nsentry1, (Int,)), "rg_nsentry1", 3; rettype = Int) === rg_nsentry1(3)
    for x in (1.0, 1e100, 1e-100, 1e200, 1e-200, 1e300, 1e-300)
        @wtest_approx rg_svd(x)
        @wtest_approx rg_eig(x)
    end
    @wtest rg_triple(1.5)
    @wtest rg_holes(1.5)
    @wtest rg_singleton_tuple(1); @wtest rg_singleton_tuple(2)
    for n in 1:4
        @wtest rg_singleton_vararg(n)
    end
    @wtest rg_singleton_nested(1); @wtest rg_singleton_nested(2)
end

## builtins called as the runtime rejects them (as natively: the same exceptions)

@noinline rb_op(x) = Base.inferencebarrier(x)
mutable struct RBConst; const a::Int; b::Int; end
struct RBImm; a::Int; end
rb_sym(s::Symbol) = s === :getfield ? 1 : s === :setfield! ? 2 : s === :isdefined ? 3 : s === :fieldtype ? 4 : s === :<: ? 5 : s === :getglobal ? 6 : 9
rb_exp(@nospecialize(T)) = T === Symbol ? 1 : T === Union{Int,Symbol} ? 2 : T === Type ? 3 : 9
rb_got(@nospecialize(x)) = x isa Int32 ? 1 + Int(x) : x isa Bool ? 20 + Int(x) : x isa Int ? 40 + x :
                           x isa Core.TypeofVararg ? 60 : x isa Type ? 61 : x isa String ? 62 : 99
rb_ctx(@nospecialize(c)) = c isa String ? ncodeunits(c) : 7
rb_msg(m::String) = (s = 0; for c in codeunits(m); s += Int(c); end; s)
function rb_err(@nospecialize(e))::Int
    e isa TypeError && return -(1000rb_sym(e.func) + 100rb_exp(e.expected) + rb_got(e.got) + 100000rb_ctx(e.context))
    if e isa ErrorException
        m = e.msg
        return m isa String ? -10000 - rb_msg(m) : -4
    end
    return e isa UndefRefError ? -1 : e isa BoundsError ? -2 : -3
end
# splat of a vector with unset elements
rb_splat_len(n::Int) = try v = Vector{Any}(undef, n); n > 2 && (v[1] = 1; v[2] = 2; v[3] = 3); t = (v...,); length(t) catch e; rb_err(e) end
rb_splat_str(n::Int) = try v = Vector{String}(undef, n); n > 1 && fill!(v, "ab"); t = (v...,); length(t) + ncodeunits(t[1]) catch e; rb_err(e) end
function rb_splat_union(n::Int)
    v = Vector{Union{Nothing,Int}}(undef, n); n > 2 && (v[2] = 7)
    t = (v...,); i = rb_op(1)::Int
    Int(t[i] === nothing) + 2Int(t[i] isa Nothing) + 10(n > 2 ? t[2]::Int : 0) + 100length(t)
end
function rb_splat_missing(n::Int)
    v = Vector{Union{Missing,Float64}}(undef, n); v[n] = 2.5
    t = (v...,); i = rb_op(1)::Int
    (t[i] === missing, t[n]::Float64, length(t))
end
rb_sizeof(n::Int) = (sizeof(Memory{Union{Nothing,Int}}(undef, n)), sizeof(Memory{Union{Missing,Bool}}(undef, n)),
                     sizeof(Memory{Union{Nothing,Int8,Int}}(undef, n)), sizeof(Memory{Int}(undef, n)), sizeof(Memory{Int8}(undef, n)),
                     sizeof(AtomicMemory{Union{Nothing,Int}}(undef, n)), sizeof(AtomicMemory{Int8}(undef, n)),
                     sizeof(AtomicMemory{Union{Nothing,Int8}}(undef, n)))
rb_getfield(i::Int) = try getfield(rb_op((i, 2.0))::Tuple{Int,Float64}, i % Int32) isa Int ? 1 : 2 catch e; rb_err(e) end
rb_getfield_c(i::Int) = try getfield(rb_op((i, 2.0))::Tuple{Int,Float64}, Int32(1)) isa Int ? 1 : 2 catch e; rb_err(e) end
rb_getfield_b(i::Int) = try getfield(rb_op(Ref(i))::Base.RefValue{Int}, i > 0)::Int catch e; rb_err(e) end
rb_getfield_any(i::Int) = try getfield(rb_op((i, 2.0)), i % Int32) isa Int ? 1 : 2 catch e; rb_err(e) end
rb_getfield_mod(i::Int) = try getfield(Base, i % Int32) isa Int ? 1 : 2 catch e; rb_err(e) end
rb_getfield_anymod(i::Int) = try getfield(rb_op(Base), i % Int32) isa Int ? 1 : 2 catch e; rb_err(e) end
rb_isdefined(i::Int) = try isdefined(rb_op(Ref(i))::Base.RefValue{Int}, i % Int32) ? 1 : 2 catch e; rb_err(e) end
rb_isdefined_ok(i::Int) = try isdefined(rb_op(Ref(i))::Base.RefValue{Int}, i) ? 1 : 2 catch e; rb_err(e) end
rb_fieldtype(i::Int) = try fieldtype(Base.RefValue{Int}, i % Int32) === Int ? 1 : 2 catch e; rb_err(e) end
rb_fieldtype_ok(i::Int) = try fieldtype(Base.RefValue{Int}, i) === Int ? 1 : 2 catch e; rb_err(e) end
rb_setfield_idx(i::Int) = try setfield!(rb_op(Ref(i))::Base.RefValue{Int}, i % Int32, 2)::Int catch e; rb_err(e) end
function rb_setconst(i::Int)
    c = rb_op(RBConst(i, 2))::RBConst
    r = try setfield!(c, :a, 5)::Int catch e; rb_err(e) end
    r2 = try setfield!(c, 1, 5)::Int catch e; rb_err(e) end
    setfield!(c, :b, 9)
    (r, r2, c.a, c.b)
end
rb_setimm(i::Int) = try setfield!(rb_op(RBImm(i))::RBImm, :a, 5)::Int catch e; rb_err(e) end
rb_setmod(i::Int) = try setfield!(Base, i % Int32, 5)::Int catch e; rb_err(e) end
rb_setmod_c(i::Int) = try setfield!(Base, Int32(1), i)::Int catch e; rb_err(e) end
rb_setmod_s(i::Int) = try setfield!(Base, :rb_nothing, i)::Int catch e; rb_err(e) end
rb_settuple(i::Int) = try setfield!(rb_op((i, 2))::Tuple{Int,Int}, 1, 5)::Int catch e; rb_err(e) end
rb_sub(i::Int) = (x = rb_op(i == 1 ? 1 : i == 2 ? Vararg{Int} : i == 3 ? Int : String); try (x <: Integer) ? 1 : 0 catch e; rb_err(e) end)
rb_sub_r(i::Int) = (x = rb_op(i == 1 ? 1 : i == 3 ? Int : Real); try (Int <: x) ? 1 : 0 catch e; rb_err(e) end)
rb_sub_c(i::Int) = try Core.:(<:)(1, Int) ? 1 : 0 catch e; rb_err(e) end
rb_sub_c2(i::Int) = try Core.:(<:)(Int, 1) ? 1 : 0 catch e; rb_err(e) end

# a float of a primitive type that is not Wasm's
rb_bfloat(a::UInt16, b::UInt16) = reinterpret(UInt16, Base.add_float(reinterpret(Core.BFloat16, a), reinterpret(Core.BFloat16, b)))

# `muladd` of Float16s rounds the product, as natively (where it is not fused)
rb_muladd16(a::Float16, b::Float16, c::Float16) = muladd(a, b, c)

@testset "builtins on arguments they reject, unset elements, sizes" begin
    @wtest rb_muladd16(Float16(3.3), Float16(0.7), Float16(-1.1))
    @wtest rb_muladd16(Float16(1.1), Float16(1.3), Float16(0.4))
    # `<:` of a value that is not a type: a TypeError
    for i in 1:4; @wtest rb_sub(i); end
    for i in (1, 3, 4); @wtest rb_sub_r(i); end
    @wtest rb_sub_c(1); @wtest rb_sub_c2(1)
    # a splat of a vector with unset elements: an UndefRefError (zero bits where the elements are bits)
    for n in (0, 2, 3); @wtest rb_splat_len(n); end
    for n in (0, 1, 3); @wtest rb_splat_str(n); end
    for n in (1, 3); @wtest rb_splat_union(n); @wtest rb_splat_missing(n); end
    # the size of a memory of a union of bits types counts its selector bytes
    for n in (0, 3); @wtest rb_sizeof(n); end
    # a field index that is neither an Int nor a Symbol, a const field, an immutable value
    for f in (rb_getfield, rb_getfield_mod, rb_getfield_anymod, rb_getfield_c, rb_getfield_b, rb_getfield_any, rb_isdefined, rb_isdefined_ok, rb_fieldtype,
              rb_fieldtype_ok, rb_setfield_idx, rb_setconst, rb_setimm, rb_settuple, rb_setmod, rb_setmod_c, rb_setmod_s)
        @eval @wtest $f(1)
    end
    @wtest rb_isdefined_ok(2); @wtest rb_fieldtype_ok(2)
    report = try
        WasmCodegen.compile(rb_bfloat, (UInt16, UInt16); config = test_config(optimize = nothing))
        ""
    catch e
        e isa WasmCodegen.UnsupportedConstructs || rethrow()
        sprint(showerror, e)
    end
    @test occursin("a float intrinsic on values of type", report) && occursin("BFloat16", report)
end

# `memoryrefoffset` of a reference whose type is known only at run time (here `resize!` of each
# vector of a tuple of six vector types, inlined where the vector is a `Vector` of unknown element
# type, as StructArrays resizes its columns): an unsupported construct, as for the other builtins of
# memory references, and not an error of the code generator (it read the leaves of a box)
function rb_resize_each(n::Int)
    nt = (a=[1], b=[1.0], c=[:x], d=[1f0], e=[UInt8(1)], f=["s"])
    foreach(v -> resize!(v, n), nt)
    length(nt.a) + length(nt.f)
end
function rb_offset(n::Int)
    v = collect(1:n)
    (Base.memoryrefoffset(v.ref), Base.memoryrefoffset(Base.memoryref(v.ref, n)))
end

@testset "memoryrefoffset of a reference of a type not known at compile time" begin
    @wtest rb_offset(3)
    report = try
        WasmCodegen.compile(rb_resize_each, (Int,); config = test_config(optimize = nothing))
        ""
    catch e
        e isa WasmCodegen.UnsupportedConstructs || rethrow()
        sprint(showerror, e)
    end
    @test occursin("a memory reference of a type not known at compile time", report)
end

# `memorynew` of a memory type known only at run time (here `sizehint!` of each vector of a tuple
# of six vector types, inlined where the vector is a `Vector` of unknown element type): an
# unsupported construct, and not an error of the code generator (it took the type for a constant)
function rb_sizehint_each(n::Int)
    nt = (a=[1], b=[1.0], c=[:x], d=[1f0], e=[UInt8(1)], f=["s"])
    foreach(v -> sizehint!(v, n; shrink = false), nt)
    length(nt.a) + length(nt.f)
end

@testset "memorynew of a memory type not known at compile time" begin
    report = try
        WasmCodegen.compile(rb_sizehint_each, (Int,); config = test_config(optimize = nothing))
        ""
    catch e
        e isa WasmCodegen.UnsupportedConstructs || rethrow()
        sprint(showerror, e)
    end
    @test occursin("memorynew of a memory type not known at compile time", report)
end

# a comprehension of three levels over a tuple of two types, with a call that may throw: values
# defined on some paths only, undefined statements of the structured code, which are of their
# statements' types (not read; a conversion of the structurizer's `Any` read them)
rg_maythrow(k) = k > 100 ? error("big") : k
rg_nested(n::Int) = sum([rg_maythrow(k) + g for l in (1, nothing) for k in 1:n for g in (1, 2)])

@testset "undefined statements of a type other than the structurizer's" begin
    @wtest rg_nested(3)
    @wtest rg_nested(0)
end
