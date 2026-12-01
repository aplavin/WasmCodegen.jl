# Copies of bytes through pointers whose origin the code generator does not know (pointers held
# in a vector): `memmove` between memories of bytes (either direction, overlapping or not), from
# a String, between a memory of wider elements and bytes (whole elements: a loop over them; else
# byte by byte); and IOStream reads and writes through such pointers, through the stream's buffer
# and around it.

function pc_sum(a)
    acc = 0
    for x in a
        acc = (acc * 31 + Int(x)) % 1_000_000_007
    end
    return acc
end

function pc_memmove(n::Int, d::Int, s::Int)
    a = UInt8[(i * 7) % 251 for i in 1:300_000]
    b = UInt8[(i * 13) % 251 for i in 1:300_000]
    ps = Ptr{UInt8}[pointer(a), pointer(b)]
    GC.@preserve a b begin
        unsafe_copyto!(ps[1] + d, ps[2] + s, n)        # between memories
        unsafe_copyto!(ps[1] + d, ps[1] + s, n)        # within one: overlapping when |d - s| < n
        unsafe_copyto!(ps[1] + s, ps[1] + d, n)        # and the other way
    end
    return (pc_sum(a), pc_sum(b))
end

function pc_from_string(k::Int)
    s = string("abcdefghij"^20, k)
    a = zeros(UInt8, 300)
    ps = Ptr{UInt8}[pointer(a), pointer(s)]
    GC.@preserve a s begin
        unsafe_copyto!(ps[1] + 3, ps[2], sizeof(s))
        unsafe_copyto!(ps[1], ps[2] + k, 5)
    end
    return pc_sum(a)
end

# a pointer into a memory of 16-bit elements: within an element, copied byte by byte; whole
# elements, by element
function pc_from_wider(k::Int)
    c = UInt16[i * 257 + k for i in 1:100]
    a = zeros(UInt8, 300)
    ps = Ptr{UInt8}[pointer(a), Ptr{UInt8}(pointer(c))]
    GC.@preserve a c begin
        unsafe_copyto!(ps[1] + 1, ps[2] + 1, 150)
        unsafe_copyto!(ps[2], ps[1] + 7, 20)
    end
    return (pc_sum(a), pc_sum(c))
end

# isbits elements to bytes at any byte offset, and back (`Runtime.copy_element_bytes`): elements
# stored as Julia lays them out (one array element each, or a few: ComplexF64, Int128, a tuple),
# and as widened leaves with padding
struct PcPadded
    a::Int8
    b::Float32
end
struct PcPair
    x::Float64
    y::Int32
end
pc_value(::Type{T}, i) where {T<:Number} = T(i % 100)
pc_value(::Type{Bool}, i) = isodd(i)
pc_value(::Type{Char}, i) = Char(0x3b1 + i % 20)
pc_value(::Type{NTuple{3,UInt16}}, i) = (UInt16(i), UInt16(2i), UInt16(i + 7))
pc_value(::Type{PcPadded}, i) = PcPadded(Int8(i % 100 - 50), Float32(i) / 4)
pc_value(::Type{PcPair}, i) = PcPair(i / 8, Int32(-i))

function pc_elements(::Type{T}, k::Int, off::Int) where {T}
    x = T[pc_value(T, i * k) for i in 1:1000]
    n = sizeof(x)
    b = zeros(UInt8, n + off + 5)
    y = Vector{T}(undef, length(x))
    ps = Ptr{UInt8}[pointer(b), Ptr{UInt8}(pointer(x)), Ptr{UInt8}(pointer(y))]
    GC.@preserve b x y begin
        unsafe_copyto!(ps[1] + off, ps[2], n)
        unsafe_copyto!(ps[3], ps[1] + off, n)
    end
    # (natively the bytes of padding are any)
    return (Base.datatype_haspadding(T) ? 0 : pc_sum(b), y == x)
end
const PC_ELEMENT_TYPES = (Float64, Float32, Int16, Bool, Char, ComplexF64, Int128, NTuple{3,UInt16}, PcPadded, PcPair)
for (i, T) in enumerate(PC_ELEMENT_TYPES)
    @eval $(Symbol(:pc_elements_, i))(k::Int, off::Int) = pc_elements($T, k, off)
end

# the owner a copy finds once (`Runtime.owner_bytes`): in Wasm the memory of bytes or the String
# a pointer is into, natively none (`nothing` by design: the runtime keeps both paths)
function pc_owner(k::Int)
    a = zeros(UInt8, 16); s = string("abc", k)
    ps = Ptr{UInt8}[pointer(a), pointer(s)]
    GC.@preserve a s begin
        (oa, ia) = WasmCodegen.Runtime.owner_bytes(ps[1] + 3, 13)
        (os, is) = WasmCodegen.Runtime.owner_bytes(ps[2] + 1, 3)
        (on, _) = WasmCodegen.Runtime.owner_bytes(ps[1] + 3, 14)   # (past the owner's end: none)
        return (oa === a.ref.mem, ia, os === s, is, on === nothing)
    end
end

@testset "copies through pointers" begin
    @test pc_owner(1) == (false, 0, false, 0, true)
    @test wasm_run(wcompile(pc_owner, (Int,)), "pc_owner", 1; rettype = Tuple{Bool,Int,Bool,Int,Bool}) ==
          (true, 4, true, 2, true)
    @wtest pc_memmove(0, 0, 0)
    @wtest pc_memmove(100, 0, 50)        # overlapping, destination first
    @wtest pc_memmove(100, 50, 0)        # overlapping, source first
    @wtest pc_memmove(64, 0, 1000)       # apart
    @wtest pc_memmove(200_000, 10, 99_000)
    # (between memories of bytes: one `array.copy`, not a byte loop)
    insts(f, at) = (i.op for g in wcompile(f, at).cgm.mod.funcs for i in g.body)
    @test :array_copy in insts(pc_memmove, (Int, Int, Int))
    @wtest pc_from_string(3)
    @wtest pc_from_string(17)
    @wtest pc_from_wider(1)
    for i in eachindex(PC_ELEMENT_TYPES), off in (0, 3, 8)
        f = getglobal(@__MODULE__, Symbol(:pc_elements_, i))
        @test f(2, off)[2]
        @test wasm_run(wcompile(f, (Int, Int)), string(nameof(f)), 2, off; rettype=Tuple{Int,Bool}) == f(2, off)
    end
end

module PtrCopiesIO

using Test
using ..Main: wasm_run, WasmCodegen

const ROOT = realpath(mktempdir(; cleanup=true))
cfg = WasmCodegen.Config(host=:wasi)

checksum(a) = (acc = 0; for x in a; acc = (acc * 31 + Int(x)) % 1_000_000_007; end; acc)

function io_copies(k::Int)
    path = joinpath(ROOT, string("copies", k))
    data = UInt8[(i * 31 + k) % 256 for i in 1:70_000]
    s = String(UInt8[(i % 26) + 0x61 for i in 1:5000])
    ps = Ptr{UInt8}[pointer(data), pointer(s)]
    GC.@preserve data s begin
        open(path, "w") do io
            unsafe_write(io, ps[1], 70_000)       # more than the buffer holds
            unsafe_write(io, ps[2] + 3, 100)      # from a String, into the buffer
            unsafe_write(io, ps[1] + 5, 10)
        end
    end
    buf = zeros(UInt8, 80_000)
    q = Ptr{UInt8}[pointer(buf)]
    GC.@preserve buf begin
        open(path) do io
            unsafe_read(io, q[1], 10)             # through the buffer
            unsafe_read(io, q[1] + 20, 69_000)    # more than the buffer holds
            unsafe_read(io, q[1] + 70_000, 1100)
        end
    end
    rm(path)
    return Int32(checksum(buf) % 1_000_000)
end

@testset "IOStream reads and writes through pointers" begin
    c = WasmCodegen.compile(io_copies, (Int,); config=cfg)
    for k in (1, 2)
        @test wasm_run(c, "io_copies", k; rettype=Int32, preopens=Dict(ROOT => ROOT)) == io_copies(k)
    end
end

end
