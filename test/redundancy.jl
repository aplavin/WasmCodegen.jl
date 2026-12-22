# What `redundancy.jl` must keep while it computes values once and before loops: writes between
# two loads of a field, loops that run zero times, what throws and when, against native.

mutable struct RdCell
    n::Int
    v::Vector{Int}
    RdCell(n) = new(n)
    RdCell(n, v) = new(n, v)
end
struct RdMaybe
    n::Int
    v::Vector{Int}
    RdMaybe(n) = new(n)
    RdMaybe(n, v) = new(n, v)
end
@noinline rd_bump!(c::RdCell) = (c.n += 1; nothing)
rd_hash(x) = foldl((a, b) -> mod(31a + b, 1000003), x; init = 7)

## writes of fields in loops

# the array's size and memory change under its other name
function rd_alias(n::Int)
    a = [1, 2, 3]; b = n > 2 ? a : copy(a); s = 0
    for i in 1:n
        s = 10s + length(a) + a[end]
        push!(b, i)
    end
    return (s, length(a))
end
function rd_grow(n::Int)
    a = Int[]
    for i in 1:n
        push!(a, i); i % 3 == 0 && popfirst!(a)
        for k in 1:min(length(a), 3); a[k] += i; end
    end
    return rd_hash(a)
end
# a field written in the loop, directly, by a call, through another name, or in one branch
function rd_fields(n::Int)
    c = RdCell(0); d = n > 3 ? c : RdCell(0); s = 0
    for i in 1:n
        s += c.n; rd_bump!(c)
        s += c.n; d.n += 2
        s += c.n; isodd(i) && (c.n = i)
        s += c.n
    end
    return s
end
# written by the outer loop only, read by the inner; and after a loop that writes it
function rd_nested(n::Int)
    c = RdCell(1); s = 0
    for i in 1:n
        for j in 1:i; s += c.n * j; end
        c.n += i
    end
    while c.n > 3; c.n -= 2; s += c.n; end
    return s + c.n
end
# elements written in a loop that loads the array's fields
function rd_elements(n::Int)
    a = collect(1:n); b = n > 4 ? a : copy(a)
    for i in 2:n
        b[i] += a[i-1] * length(a)
    end
    return (rd_hash(a), rd_hash(b))
end

# a loop of two entries, a write in one of them
function rd_irreducible(n::Int, k::Int)
    c = RdCell(0); s = 0
    k > 0 && @goto b
    @label a
    s = 10s + c.n
    n -= 1; n < 0 && return s
    @label b
    rd_bump!(c)
    s = 10s + c.n
    n -= 1; n < 0 && return s
    @goto a
end
# a loop the function starts with
rd_entry(n::Int) = rd_entry_loop(RdCell(0), n)
@noinline function rd_entry_loop(c::RdCell, n::Int)
    while c.n < n
        rd_bump!(c)
        isodd(c.n) && rd_bump!(c)
    end
    return c.n
end

## what did not run

# invariant computations that throw, in loops of zero iterations and behind branches
function rd_division(n::Int, a::Int, b::Int)
    s = 0
    for i in 1:n; s += i * div(a, b); end
    return s
end
function rd_guarded(n::Int, a::Int, b::Int)
    s = 0
    for i in 1:n; b != 0 && (s += rem(a, b)); end
    return s
end
rd_undefined(n::Int, set::Bool) = rd_sumfield(n, set ? RdMaybe(n, [n, 2]) : RdMaybe(n))
@noinline function rd_sumfield(n::Int, x::RdMaybe)
    s = 0
    for i in 1:n; isdefined(x, :v) && (s += x.v[1] + i); end
    return s
end
function rd_undefined_mutable(n::Int)
    c = RdCell(n); s = 0
    for i in 1:n
        i == 3 && (c.v = [i])
        i >= 3 && (s += c.v[1])
    end
    return s
end
# a field of a variable assigned on some paths only, read where it is
function rd_maybe_assigned(c::Bool, n::Int)
    if c; b = RdCell(n); end
    s = 0
    for i in 1:n; c && (s += b.n + i); end
    return s
end
# a division by a divisor tested in the loop, by the intrinsic (which Julia's effects take as not
# throwing)
function rd_intrinsic_division(n::Int, a::UInt, b::UInt)
    s = UInt(0)
    for i in 1:n; b != 0 && (s += Core.Intrinsics.udiv_int(a, b)); end
    return s
end
# a tuple indexed by a constant tested in the loop
function rd_tuple(n::Int, k::Int)
    t = ntuple(i -> i * n, 6); s = 0
    for i in 1:n; 1 <= k <= 6 && (s += @inbounds t[k]); end
    return s
end

## exceptions and their order

# the writes before a throw in the middle of a loop are done, those after are not
function rd_throw_midloop(n::Int, at::Int)
    a = zeros(Int, n)
    r = try
        for i in 1:n
            a[i] = i
            i == at && throw(ArgumentError("at"))
            a[i] += div(100, at - i)
        end
        0
    catch e
        e isa ArgumentError ? 1 : 2
    end
    return (r, rd_hash(a))
end
# the index that is checked is the one that throws, after the elements before it are written
function rd_checked(n::Int, to::Int)
    a = zeros(Int, n)
    i = 0
    try
        for k in 1:to; i = k; a[k] = length(a) + k; end
    catch e
        return (e isa BoundsError, i, rd_hash(a))
    end
    return (false, i, rd_hash(a))
end
function rd_order(n::Int, a::Int, b::Int)
    c = RdCell(0)
    k = try
        for i in 1:n; c.n += 1; c.n += div(a, b); end
        0
    catch
        c.n += 100
    end
    return (k, c.n)
end
# a field written in a `try`: its handler reads it written
function rd_handler(n::Int)
    c = RdCell(n); s = c.n
    for i in 1:3
        try
            c.n += i
            c.n > n + 2 && error("over")
            c.n += 10
        catch
            s = 100s + c.n
        end
        s += c.n
    end
    return s
end
function rd_finally(n::Int)
    c = RdCell(0); a = [5, 6, 7]; s = 0
    for i in 1:n
        try
            s += a[i] * length(a)
        catch
            push!(a, i)
        finally
            c.n += length(a)
        end
    end
    return (s, c.n, length(a))
end

# a loop right after a `try`
function rd_after_try(n::Int, a::Vector{Int}=[1, 2, 3])
    s = 0
    try; s = a[n]; catch; s = -1; end
    for i in 1:length(a); s = 10s + a[i] * (n + 1); end
    return s
end

## the index of an element, regrouped by the loops of its terms

function rd_matrix(n::Int, m::Int)
    a = reshape(collect(1:n*m), n, m); s = 0
    @inbounds for j in 1:m, i in 1:n; s = mod(31s + a[i, j] * a[n+1-i, j] - a[i, m+1-j], 1000003); end
    return s
end
function rd_convolution(n::Int, m::Int)
    a = collect(1:n); b = collect(1:m); c = zeros(Int, n + m - 1)
    @inbounds for i in 1:n, j in 1:m; c[i+j-1] += a[i] * b[j]; end
    @inbounds for k in 2:n+m-1, j in max(1, k - n):min(m, k - 1); c[k] -= a[k-j] + b[j]; end
    return rd_hash(c)
end
function rd_reversed(n::Int, step::Int)
    a = collect(1:n); s = 0
    @inbounds for k in n:-step:1, j in k:min(k + 3, n); s = mod(31s + a[j] - a[n+1-j], 1000003); end
    for k in reverse(eachindex(a)); s = mod(31s + a[k], 1000003); end
    return s
end
function rd_memory(n::Int, m::Int)
    a = Memory{Int}(undef, n * m)
    @inbounds for j in 0:m-1, i in 1:n; a[j*n+i] = i * j; end
    s = 0
    @inbounds for j in 1:m, i in 1:n; s = mod(31s + a[n*m-(j-1)*n-i+1], 1000003); end
    return s
end
# a sum of 2^40 terms, and one of them in the outer loop
function rd_doubled(n::Int)
    a = collect(1:n); s = 0
    @inbounds for j in 1:n, i in 1:n
        k = i
        Base.Cartesian.@nexprs 40 _ -> (k += k)
        s += a[k-(i<<40)+j]
    end
    return s
end
function rd_views(n::Int, m::Int)
    a = reshape(collect(1:n*m), n, m); s = 0
    v = view(a, 2:n, 2:m); w = view(a, n:-1:1, 2); r = reshape(view(a, :, 1:m-1), :)
    for j in axes(v, 2), i in axes(v, 1); s = mod(31s + v[i, j], 1000003); end
    for x in eachindex(w); s = mod(31s + w[x], 1000003); end
    @inbounds for x in eachindex(r); s = mod(31s + r[x], 1000003); end
    return s
end

## constants, the same value only if `===`

struct RdAny
    x::Any
end
# pairs of constants `==` or `isequal`, but not `===`
const RD_EQUAL = [(1985, 1985.0), (0.0, -0.0), (0.0f0, -0.0f0), (NaN, reinterpret(Float64, 0x7ff8000000000001)),
                  (NaN32, reinterpret(Float32, 0x7fc00001)), (Int32(1), 1), (true, 1), (0x05, Int8(5)),
                  (5.0f0, 5.0), (1//2, 0.5), (UInt(7), 7)]
const RD_XS = Any[x for pair in RD_EQUAL for x in pair]
module RdKeys end
# a value compared with each of the constants, here and in another module
for m in (@__MODULE__, RdKeys)
    Core.eval(m, :(@noinline rd_equal(c::$RdAny) = ($((:(c.x === $x) for x in RD_XS)...),)))
    Core.eval(m, :(rd_equal_to(k::Int) = rd_equal($RdAny($(GlobalRef(@__MODULE__, :RD_XS))[k]))))
end

# the statements of the blocks of a loop of the prepared IR that are calls of `f`
function rd_in_loops(f, g, T)
    c = wcompile(g, T)
    mi = only(mi for mi in keys(c.cgm.world.sources) if mi.def.name === nameof(g))
    ir = WasmCodegen.prepare_ir(c.cgm.world, mi, c.cgm.exceptions)
    loops = WasmCodegen.natural_loops(ir.cfg.blocks, Base.Compiler.construct_domtree(ir))
    calls(b) = count(ir.cfg.blocks[b].stmts) do i
        stmt = ir[Core.SSAValue(i)][:stmt]
        Meta.isexpr(stmt, :call) && WasmCodegen.callee(stmt.args[1], c.cgm.world.world) === f
    end
    return sum(calls, reduce(union, (l.body for l in loops)))
end
function rd_column(a::Matrix{Float64}, b::Matrix{Float64}, j::Int)
    s = 0.0
    @inbounds for i in 1:size(a, 1); s += a[i, j] * b[i, j+1]; end
    return s
end
rd_columns(n::Int) = rd_column_noinline([Float64(i + j) for i in 1:n, j in 1:3], [Float64(i - j) for i in 1:n, j in 1:3], 2)
@noinline rd_column_noinline(a, b, j) = rd_column(a, b, j)

@testset "values computed once" begin
    for n in (0, 1, 3, 4, 7)
        @wtest rd_alias(n)
        @wtest rd_grow(n)
        @wtest rd_fields(n)
        @wtest rd_nested(n)
        @wtest rd_elements(n)
        @wtest rd_undefined(n, true)
        @wtest rd_undefined(n, false)
        @wtest rd_undefined_mutable(n)
        @wtest rd_maybe_assigned(true, n)
        @wtest rd_maybe_assigned(false, n)
        @wtest rd_intrinsic_division(n, UInt(7), UInt(0))
        @wtest rd_intrinsic_division(n, UInt(7), UInt(2))
        @wtest rd_finally(n)
        @wtest rd_handler(n)
        @wtest rd_after_try(n)
        @wtest rd_doubled(n)
        @wtest rd_irreducible(n, 0)
        @wtest rd_irreducible(n, 1)
        @wtest rd_entry(n)
    end
    for (n, a, b) in ((0, 7, 0), (3, 7, 0), (3, 7, 2), (2, typemin(Int), -1), (0, typemin(Int), -1))
        @wtest rd_division(n, a, b)
        @wtest rd_guarded(n, a, b)
        @wtest rd_order(n, a, b)
    end
    for k in (-1, 0, 1, 6, 7, typemin(Int))
        @wtest rd_tuple(3, k)
    end
    for (n, at) in ((5, 3), (5, 1), (5, 9), (0, 1))
        @wtest rd_throw_midloop(n, at)
        @wtest rd_checked(n, at)
    end
    for (n, m) in ((1, 1), (5, 3), (2, 9))
        @wtest rd_matrix(n, m)
        @wtest rd_convolution(n, m)
        @wtest rd_reversed(n, m)
        @wtest rd_memory(n, m)
    end
    for (n, m) in ((2, 2), (5, 3), (2, 9))
        @wtest rd_views(n, m)
    end
    @wtest rd_columns(4)
    for k in eachindex(RD_XS)
        @wtest rd_equal_to(k)
        @wtest RdKeys.rd_equal_to(k)
    end
    # the loop loads no field of an array, and has a reference for each of its elements
    if Base.JLOptions().check_bounds != 1
        @test rd_in_loops(Core.getfield, rd_column_noinline, (Matrix{Float64}, Matrix{Float64}, Int)) == 0
        @test rd_in_loops(Core.memoryrefnew, rd_column_noinline, (Matrix{Float64}, Matrix{Float64}, Int)) == 2
    end
end
