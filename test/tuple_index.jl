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
