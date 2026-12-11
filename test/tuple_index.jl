# A field of an inline tuple at an index known only at run time: of more than four fields a
# `br_table` over the index; of a constant tuple of one element type, an element of the
# image's array of its elements. Neither builds an array per access; an index out of bounds
# is the BoundsError of the builtin.

module TupleIndexTests

using Test
using ..Main: wcompile, wasm_run, @wtest

const SYMS = (:a, :b, :c, :d, :e, :f, :g, :h, :i, :j, :k)
const PROBES = (:k, :z, :a, :f, :e)
const SQUARES = ntuple(k -> k * k, 9)
const PAIRS = ntuple(k -> (k, Symbol("p", k)), 6)
const FLOATS = ntuple(k -> k / 4, 5)

@noinline ti_in(s::Symbol, t::NTuple{11,Symbol}) = s in t
ti_member(i::Int) = ti_in(PROBES[i], SYMS)
@noinline ti_at(t::Tuple, i::Int) = t[i]
ti_sym(i::Int) = (s = ti_at(SYMS, i); (s === :a, s === :f, s === :k))
ti_square(i::Int) = ti_at(SQUARES, i)
ti_pair(i::Int) = (p = ti_at(PAIRS, i); (p[1], p[2] === Symbol("p", i)))
ti_float(i::Int) = ti_at(FLOATS, i)
ti_mixed(i::Int) = (x = ti_at((1, "two", 3, "four", 5, :six), i); x isa Int ? x : x isa String ? -sizeof(x) : 0)
ti_const_sym(i::Int) = SYMS[i] === :f
ti_const_square(i::Int) = SQUARES[i]
ti_const_pair(i::Int) = PAIRS[i][1]
ti_const_float(i::Int) = FLOATS[i]
function ti_bounds(i::Int)
    try
        return ti_at(SQUARES, i)
    catch e
        return e isa BoundsError ? (e.a === SQUARES && e.i === i ? -1 : -2) : -3
    end
end
function ti_const_bounds(i::Int)
    try
        return SQUARES[i]
    catch e
        return e isa BoundsError ? (e.a === SQUARES && e.i === i ? -1 : -2) : -3
    end
end

# under `@inbounds` no check of the index, but in a process of `--check-bounds=yes`
ti_inbounds(t::Tuple, i::Int) = @inbounds t[i]
ti_square_inbounds(i::Int) = @inbounds SQUARES[i]
ti_empty_inbounds(i::Int) = (t = (); @inbounds t[i])

# elements of every representation, of tuples on both sides of the limits of the chain (4
# fields) and of inline values (64 leaves)
struct TiPoint
    x::Float32
    y::Int8
end
key(x::Union{Int8,UInt16,Int32,Int64,Int128,Bool}) = x % UInt64
key(x::Char) = UInt64(UInt32(x))
key(x::Float32) = UInt64(reinterpret(UInt32, x))
key(x::Float64) = reinterpret(UInt64, x)
key(::Nothing) = UInt64(7)
key(x::String) = UInt64(sizeof(x)) << 8 + codeunit(x, 1)
key(x::TiPoint) = 3key(x.x) + key(x.y)
key(x::Tuple) = foldl((h, y) -> 31h + key(y), x; init=UInt64(1))
const STRINGS = Tuple(string(Char(47 + k), 'x'^k) for k in 1:70)
ti_elements(t::Tuple) = (h = UInt64(0); for i in 1:length(t); h = 33h + key(ti_at(t, i)); end; h)
ti_elements_inbounds(t::Tuple) = (h = UInt64(0); for i in 1:length(t); h = 33h + key(@inbounds t[i]); end; h)
function ti_kinds(::Val{N}, c::Int) where {N}
    all_of(f) = (t = ntuple(f, Val(N)); (ti_elements(t), ti_elements_inbounds(t)))
    return (all_of(k -> (k - c) % Int8), all_of(k -> (k - c) % UInt16), all_of(k -> (k - c) % Int32),
            all_of(k -> k - c), all_of(k -> Int128(k - c) << 60), all_of(k -> isodd(k ÷ c)),
            all_of(k -> Char(96 + k + c)), all_of(k -> Float32(k) / c), all_of(k -> k / c),
            all_of(Returns(nothing)), all_of(k -> STRINGS[k]), all_of(k -> TiPoint(k / c, k % Int8)),
            all_of(k -> (k, (k % Int8, k / c))), all_of(k -> (k * c, STRINGS[k])))
end

# a tuple remade in the loop that indexes it
function ti_remade(n::Int)
    t = (n, 2, 3, 4, 5, 6)
    for i in 1:n
        t = Base.setindex(t, t[mod1(i + 2, 6)] + 10t[mod1(i, 6)], mod1(i, 6))
    end
    return t
end

# constant tuples: of references, the same objects as elsewhere; of elements stored with
# their leaves widened to `i64`s or boxed
const REFS = ntuple(k -> Ref(k), 6)
function ti_refs(i::Int)
    foreach(k -> REFS[k][] = k, 1:6)
    REFS[i][] = -1
    return (REFS[1][], REFS[2][], REFS[3][], REFS[4][], REFS[5][], REFS[6][])
end
const NESTED = ntuple(k -> (k % Int8, k / 8, 'a' + k), 7)
const POINTS = ntuple(k -> TiPoint(k / 8, -k % Int8), 64)
ti_const_kinds(i::Int) = (key(NESTED[i][1]), NESTED[i][2], NESTED[i][3], POINTS[9i], STRINGS[i] === STRINGS[3], sizeof(STRINGS[10i]))

ops_of(f, at) = [i.op for (_, info) in wcompile(f, at).cgm.funcs for i in info.func.body]

@testset "tuple index known at run time" begin
    for i in 1:5
        @wtest ti_member(i)
    end
    for i in 1:11
        @wtest ti_sym(i)
        @wtest ti_const_sym(i)
    end
    for i in 1:9
        @wtest ti_square(i)
        @wtest ti_const_square(i)
        @wtest ti_bounds(i)
        @wtest ti_const_bounds(i)
    end
    for i in 1:6
        @wtest ti_pair(i)
        @wtest ti_const_pair(i)
        @wtest ti_mixed(i)
    end
    for i in 1:5
        @wtest ti_float(i)
        @wtest ti_const_float(i)
    end
    for i in (0, 10, -1, typemax(Int))
        @wtest ti_bounds(i)
        @wtest ti_const_bounds(i)
        @wtest ti_square(i)
        @wtest ti_const_square(i)
    end
    @wtest ti_mixed(0)
    for i in 1:9
        @wtest ti_inbounds(SQUARES, i)
        @wtest ti_inbounds(map(Float32, SQUARES), i)
        @wtest ti_square_inbounds(i)
    end
    for f in (ti_inbounds, ti_square_inbounds)
        ops = ops_of(f, f === ti_inbounds ? (NTuple{9,Int}, Int) : (Int,))
        @test (:i64_ge_u in ops) == (Base.JLOptions().check_bounds == 1)
    end
    @test wasm_run(wcompile(ti_empty_inbounds, (Int,)), "ti_empty_inbounds", 1; rettype=Union{})[1] === :trap
    for N in (1, 4, 5, 33, 64, 70), c in (1, 3)
        @wtest ti_kinds(Val(N), c)
    end
    for n in (0, 1, 6, 25)
        @wtest ti_remade(n)
    end
    for i in 1:6
        @wtest ti_refs(i)
        @wtest ti_const_kinds(i)
    end
    let ops = ops_of(ti_member, (Int,))
        @test :br_table in ops
        @test !(:array_new_fixed in ops)
    end
    let ops = ops_of(ti_const_square, (Int,))
        @test :array_get in ops
        @test !(:array_new_fixed in ops) && !(:br_table in ops)
    end
end

end
