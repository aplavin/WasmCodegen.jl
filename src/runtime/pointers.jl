# Copies and fills of bytes through pointers whose origin the code generator does not know
# (see `pointers.jl`): its loads and stores of bytes find the memory from the pointer's
# owner at run time.

"`memmove(dst, src, n)`: the `n` bytes at `src` copied to `dst`, which may overlap."
function ptr_memmove(dst::Ptr{UInt8}, src::Ptr{UInt8}, n::UInt)
    if CLink.has_memory()
        # with the memory of C calls, a pointer without owner is an address in it: between two,
        # `memory.copy`; between one and an array whose elements are laid out as natively, one
        # loop over the elements (`CLink.copy_elements`), else the loops below
        od, os = ptr_owner(dst), ptr_owner(src)
        if od === nothing && os === nothing
            CLink.memmove(UInt64(UInt(dst)), UInt64(UInt(src)), UInt64(n))
            return dst
        elseif n <= UInt(typemax(Int32)) && (od === nothing) != (os === nothing)
            c, p, back = od === nothing ? (dst, src, false) : (src, dst, true)
            CLink.copy_elements(ptr_owner(p), ptr_offset(p), UInt64(UInt(c)), Int(n), back) && return dst
        end
    end
    # between memories of bytes (or from a String): one `array.copy` (which may overlap), or
    # a loop over the String's bytes, without finding the owners at each byte
    if n <= UInt(typemax(Int32))
        m = Int(n)
        od, jd = owner_bytes(dst, m)
        if od isa Memory{UInt8}
            os, js = owner_bytes(src, m)
            if os isa Memory{UInt8}
                m > 0 && unsafe_copyto!(memoryref(od, jd), memoryref(os, js), m)
                return dst
            elseif os isa String
                for k in 0:m-1
                    @inbounds od[jd+k] = codeunit(os, js + k)
                end
                return dst
            end
        end
        # between a memory of other isbits elements and bytes, either way: one loop over the
        # elements (`copy_element_bytes`)
        po, qo = ptr_owner(dst), ptr_owner(src)
        if po !== nothing && qo !== nothing
            copy_element_bytes(qo, ptr_offset(src), po, ptr_offset(dst), m, false) && return dst
            copy_element_bytes(po, ptr_offset(dst), qo, ptr_offset(src), m, true) && return dst
        end
    end
    # by 8-byte words when both are aligned to 8 (one array access each for a memory of
    # 8-byte elements), the rest byte by byte
    words = (UInt(dst) | UInt(src)) % UInt(8) == 0
    if dst > src
        i = n
        if words
            while i % UInt(8) != 0
                unsafe_store!(dst, unsafe_load(src, i), i)
                i -= 1
            end
            while i > 0
                unsafe_store!(Ptr{UInt64}(dst + (i - 8)), unsafe_load(Ptr{UInt64}(src + (i - 8))))
                i -= UInt(8)
            end
        end
        while i > 0
            unsafe_store!(dst, unsafe_load(src, i), i)
            i -= 1
        end
    else
        i = UInt(1)
        if words
            while i + UInt(7) <= n
                unsafe_store!(Ptr{UInt64}(dst + (i - 1)), unsafe_load(Ptr{UInt64}(src + (i - 1))))
                i += UInt(8)
            end
        end
        while i <= n
            unsafe_store!(dst, unsafe_load(src, i), i)
            i += 1
        end
    end
    return dst
end

"`memset(p, b, n)`: the `n` bytes at `p` set to `b`."
function ptr_memset(p::Ptr{UInt8}, b::UInt8, n::UInt)
    # (an address in the memory of C calls: `memory.fill`)
    if CLink.has_memory() && ptr_owner(p) === nothing
        CLink.memset(UInt64(UInt(p)), b, UInt64(n))
        return p
    end
    i = UInt(1)
    if UInt(p) % UInt(8) == 0
        w = UInt64(b) * 0x0101010101010101
        while i + UInt(7) <= n
            unsafe_store!(Ptr{UInt64}(p + (i - 1)), w)
            i += UInt(8)
        end
    end
    while i <= n
        unsafe_store!(p, b, i)
        i += 1
    end
    return p
end

"`memcmp(a, b, n)`: the sign of the first difference of the `n` bytes at `a` and `b`."
function ptr_memcmp(a::Ptr{UInt8}, b::Ptr{UInt8}, n::UInt)
    i = UInt(1)
    # 8 bytes at a time while both are aligned to 8 and equal (one array access each for a
    # memory of 8-byte elements), then byte by byte (which also orders the first difference)
    if (UInt(a) | UInt(b)) % UInt(8) == 0
        while i + UInt(7) <= n
            unsafe_load(Ptr{UInt64}(a + (i - 1))) == unsafe_load(Ptr{UInt64}(b + (i - 1))) || break
            i += UInt(8)
        end
    end
    while i <= n
        x, y = unsafe_load(a, i), unsafe_load(b, i)
        x == y || return x < y ? Int32(-1) : Int32(1)
        i += 1
    end
    return Int32(0)
end

"`memchr(p, c, n)`: the first of the `n` bytes at `p` equal to `c`, or a null pointer."
function ptr_memchr(p::Ptr{UInt8}, c::Int32, n::UInt)
    b = c % UInt8
    i = UInt(1)
    while i <= n
        unsafe_load(p, i) == b && return p + (i - 1)
        i += 1
    end
    return Ptr{UInt8}(0)
end

"`strlen(p)`: the number of bytes at `p` before a NUL."
function ptr_strlen(p::Ptr{UInt8})
    n = UInt(0)
    while unsafe_load(p, n + 1) != 0x00
        n += 1
    end
    return n
end

ptr_strlen(p::Cstring) = ptr_strlen(convert(Ptr{UInt8}, p))

"`jl_cstr_to_string(p)`: a String of the bytes at `p` before a NUL."
cstr_to_string(p::Ptr{UInt8}) = unsafe_string(p, ptr_strlen(p))
cstr_to_string(p::Cstring) = cstr_to_string(convert(Ptr{UInt8}, p))

"""
    unset_element!(r::MemoryRef)

Makes the element `r` refers to undefined, as Base's `_unsetindex!` does to an element
stored inline that holds references (by storing null pointers over it). A primitive of the
code generator: the element's box, or each of its reference leaves, becomes null (Wasm has
no pointers into it); natively, Base's stores. Only for such elements (`trim/wasm-memory.jl`).
"""
@noinline function unset_element!(r::MemoryRef{T}) where {T}
    mem = r.mem
    t = Base.@_gc_preserve_begin mem
    p = Ptr{Ptr{Cvoid}}(pointer(r))
    for j = 1:Core.sizeof(Ptr{Cvoid}):Base.datatype_layoutsize(typeof(mem))
        Core.Intrinsics.atomic_pointerset(p + j - 1, C_NULL, :monotonic)
    end
    Base.@_gc_preserve_end t
    return nothing
end

"""
The value of type `S`, stored inline, that a C pointer declared `Ref{S}` refers to: the object
`o` itself when it is an `S`, or through the pointer `p`, whose owner is `o`, into a `Ref` of it or
a `Memory` of it (the low 32 bits of an address are the byte offset in its owner), or to its bytes
when it has no references.
"""
function c_ref_value(::Type{S}, p::Ptr{Cvoid}, @nospecialize(o)) where {S}
    o isa S && return o
    o isa Base.RefValue{S} && return o.x
    isbitstype(S) && return unsafe_load(Ptr{S}(p))
    o isa Memory{S} && return o[Int(UInt(p) % UInt32) ÷ Base.aligned_sizeof(S) + 1]
    throw_not_c_ref()
end
