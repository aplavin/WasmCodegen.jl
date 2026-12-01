# Pointers. Wasm has no addresses: a `Ptr` is two leaves, a virtual address and the object
# it points into, its *owner* (a Memory, a String, a Ref), or null for a pointer made from
# an integer, which cannot be dereferenced. Each owner has a range of virtual addresses,
# from its identity hash shifted by 32 bits (`push_memory_base!`), so that comparisons and
# differences of pointers behave as natively; arithmetic changes the address and keeps
# the owner.
#
# A load or store through a pointer is compiled from its origin when it is known
# statically (it was made in the same function): the array of the owner, the byte offset
# into it, and the type of its elements. Otherwise it dispatches on the owner's kind at run
# time (`jl_ptr_load_byte`/`jl_ptr_store_byte`, generated once the module's types are
# known; 4 and 8 bytes at once through `jl_ptr_load_bits4/8`/`jl_ptr_store_bits4/8`, one
# array access when they are an aligned element of the owner). The memory is addressed by
# bytes as Julia lays it out, so a pointer may reinterpret it (`Ptr{UInt64}` into bytes,
# bytes of `UInt32`s).

# `Ptr`s, and C strings (pointers by another type)
is_ptr_type(@nospecialize(T)) = T isa DataType && (T.name === Ptr.body.name || T === Cstring || T === Cwstring)

"The address of the pointer `p`, as a UInt64."
ptr_address(p::CGVal) = CGVal(UInt64, Inline, LeafVal[p.leaves[1]], nothing)

"The owner (an object, or null) of the pointer `p`."
ptr_owner(p::CGVal) = p.leaves[2]

"""
    new_ptr!(fc, T, owner, origin) -> CGVal

The pointer of type `T` whose address is on the stack, into `owner` (a leaf).
"""
function new_ptr!(fc::FnCtx, @nospecialize(T), owner::LeafVal, origin::Union{Nothing,PtrOrigin})
    a = new_local!(fc, I64)
    emit!(fc.b, :local_set, a)
    return CGVal(T, Inline, LeafVal[a, owner], nothing, origin)
end

## making pointers

"The pointer to the first element of the Memory `mem` (`mem.ptr`)."
function memory_ptr!(fc::FnCtx, mem::CGVal, @nospecialize(T))
    E = memory_eltype(mem.typ)
    owner = materialize!(fc, mem)
    push_memory_base!(fc, mem)
    push_memory_array!(fc, mem)
    arr = new_local!(fc, RefType(memory_array_type!(fc.cgm.types, E), true))
    emit!(fc.b, :local_set, arr)
    return new_ptr!(fc, T, owner, PtrOrigin(owner, arr, Inst(:i32_const, 0), E))
end

"""
    memoryref_ptr!(fc, r) -> CGVal

The `ptr_or_offset` of the MemoryRef `r`: the index for elements of zero size or unions
(as natively), else a pointer to the element.
"""
function memoryref_ptr!(fc::FnCtx, r::CGVal)
    E = ref_eltype(r.typ)
    sz = elem_unit(E)
    push_leaf!(fc, r.leaves[3])
    emit!(fc.b, :i64_extend_i32_u)
    if !index_ptr(E)
        emit!(fc.b, :i64_const, sz)
        emit!(fc.b, :i64_mul)
        push_memory_base!(fc, CGVal(memory_type(r.typ), Boxed, LeafVal[r.leaves[1]]))
        emit!(fc.b, :i64_add)
    end
    # the byte offset of the element
    off = new_local!(fc, I32)
    push_leaf!(fc, r.leaves[3])
    sz != 1 && (emit!(fc.b, :i32_const, sz); emit!(fc.b, :i32_mul))
    emit!(fc.b, :local_set, off)
    return new_ptr!(fc, Ptr{Cvoid}, r.leaves[1], PtrOrigin(r.leaves[1], r.leaves[2], off, E))
end

# whether the "pointers" to elements of a memory of `E` are their indices (as natively: of
# isbits unions and elements of no size)
index_ptr(@nospecialize(E)) = Base.isbitsunion(E) || Base.aligned_sizeof(E) == 0

# the bytes of an element of a memory of `E` in pointer offsets (1 for `index_ptr` ones)
elem_unit(@nospecialize(E)) = index_ptr(E) ? 1 : Base.aligned_sizeof(E)

"""The pointer to the bytes of the String `s` (`jl_string_ptr`), or of the name of the
Symbol `s` (`jl_symbol_name`, with `S = Symbol`)."""
function string_ptr!(fc::FnCtx, s::CGVal, @nospecialize(T), @nospecialize(S=String))
    s = convert_repr(fc, s, S)
    owner = materialize!(fc, s)
    push_memory_base!(fc, s)
    push_val!(fc, s)
    emit!(fc.b, :struct_get, layout(fc, S).wtype, DATA_FIELD)
    arr = new_local!(fc, RefType(array_type!(fc.cgm.types, I8), true))
    emit!(fc.b, :local_set, arr)
    return new_ptr!(fc, T, owner, PtrOrigin(owner, arr, Inst(:i32_const, 0), UInt8, true))
end

"The pointer to the mutable object `x` (`jl_value_ptr`): to its first field."
function object_ptr!(fc::FnCtx, x::CGVal, @nospecialize(T))
    lx = layout(fc, x.typ)
    (lx.kind === Boxed && ismutabletype(x.typ) && !isempty(lx.fields)) ||
        unsupported("the address of a value of type ", x.typ)
    owner = materialize!(fc, x)
    push_memory_base!(fc, x)
    return new_ptr!(fc, T, owner, PtrOrigin(owner, nothing, nothing, x.typ))
end

"""
The object the pointer `p` points to (`unsafe_pointer_to_objref`): its owner. Traps when `p`
has no owner (it was made from an integer, or lost its owner) or is not at the owner's base
address. As the owner follows the pointer, not its address, a pointer moved by arithmetic from
one object to another (`p + (q - p)` keeps `p`'s owner) traps, where natively it gives the
object at that address. The pointers to the data of a String, a Symbol's name or a Memory have
that base too, so they give the String, Symbol or Memory (natively they do not point to an
object, and the result is undefined).
"""
function pointer_object!(fc::FnCtx, p::CGVal)
    o = new_local!(fc, jlvalue_ref(fc.cgm.types))
    push_leaf!(fc, ptr_owner(p))
    emit!(fc.b, :local_tee, o)
    emit!(fc.b, :ref_is_null)
    if!(fc.b); unreachable!(fc.b); end!(fc.b)
    x = CGVal(Any, Boxed, LeafVal[o])
    push_leaf!(fc, p.leaves[1])
    push_memory_base!(fc, x)
    emit!(fc.b, :i64_ne)
    if!(fc.b); unreachable!(fc.b); end!(fc.b)
    return x
end

"`p + off` (or `p - off`): the same owner, the address moved."
function ptr_offset!(fc::FnCtx, p::CGVal, off::CGVal, add::Bool)
    push_leaf!(fc, p.leaves[1])
    push_val!(fc, off)
    prim_wtype(fc, off.typ) === I32 && emit!(fc.b, :i64_extend_i32_s)
    emit!(fc.b, add ? :i64_add : :i64_sub)
    o = p.origin
    if o !== nothing && !is_object_origin(o)
        b = new_local!(fc, I32)
        push_leaf!(fc, o.index)
        push_val!(fc, off)
        prim_wtype(fc, off.typ) === I64 && emit!(fc.b, :i32_wrap_i64)
        emit!(fc.b, add ? :i32_add : :i32_sub)
        emit!(fc.b, :local_set, b)
        o = PtrOrigin(o.mem, o.array, b, o.eltype, o.terminated)
    else
        o = nothing
    end
    return new_ptr!(fc, p.typ, ptr_owner(p), o)
end

"A pointer from an integer: an address without owner."
function int_ptr!(fc::FnCtx, @nospecialize(T), x::CGVal)
    push_val!(fc, x)
    prim_wtype(fc, x.typ) === I32 && emit!(fc.b, :i64_extend_i32_u)
    return new_ptr!(fc, T, Inst(:ref_null, fc.cgm.types.jlvalue), nothing)
end

## loads and stores

"""
    bit_leaves(T) -> Vector{Tuple{Any,Int}}

The leaves of an isbits value of type `T`, in order, as the primitive type each holds and
its byte offset in the value: 128-bit primitives are two `UInt64` leaves, and a pointer is
its address and its owner (`:owner`, which has no bytes).
"""
function bit_leaves(@nospecialize(T), base::Int=0, out=Tuple{Any,Int}[])
    if is_ptr_type(T)
        push!(out, (UInt64, base), (:owner, base))
    elseif isprimitivetype(T) && sizeof(T) == 16
        push!(out, (UInt64, base), (UInt64, base + 8))
    elseif isprimitivetype(T)
        push!(out, (T, base))
    else
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            sizeof(FT) == 0 && continue
            isbitstype(FT) || unsupported("the bytes of a value of type ", T, " with references")
            bit_leaves(FT, base + Int(fieldoffset(T, i)), out)
        end
    end
    return out
end

nbytes(@nospecialize(P)) = P === :owner ? 0 : sizeof(P)

# the leaves of an inline value of the isbits type `T`
function bits_value_leaves(fc::FnCtx, x::CGVal, @nospecialize(T))
    x = convert_repr(fc, x, T)
    bl = bit_leaves(T)
    (x.kind === Inline && length(x.leaves) == length(bl)) ||
        unsupported("the bytes of a value of type ", T)
    return zip(bl, x.leaves)
end

"""
    emit_reinterpret_bits!(fc, Out, x) -> CGVal

The bytes of the isbits value `x` as a value of the isbits type `Out` of the same size
(`Runtime.reinterpret_bits`): its leaves made of the bits of the leaves of `x` they
overlap.
"""
function emit_reinterpret_bits!(fc::FnCtx, @nospecialize(Out), x::CGVal, @nospecialize(In))
    ins = Tuple{Int,Int,Int}[]
    for ((P, off), leaf) in bits_value_leaves(fc, x, In)
        P === :owner && continue
        push!(ins, (off, nbytes(P), leaf_to_bits!(fc, leaf, P)))
    end
    leaves = LeafVal[]
    for (P, off) in bit_leaves(Out)
        if P === :owner
            push!(leaves, Inst(:ref_null, fc.cgm.types.jlvalue))
            continue
        end
        n = nbytes(P)
        acc = new_local!(fc, I64)
        emit!(fc.b, :i64_const, 0)
        for (ioff, isz, bits) in ins
            lo, hi = max(off, ioff), min(off + n, ioff + isz)
            lo < hi || continue
            emit!(fc.b, :local_get, bits)
            lo > ioff && (emit!(fc.b, :i64_const, 8(lo - ioff)); emit!(fc.b, :i64_shr_u))
            hi - lo < 8 && (emit!(fc.b, :i64_const, (Int64(1) << 8(hi - lo)) - 1); emit!(fc.b, :i64_and))
            lo > off && (emit!(fc.b, :i64_const, 8(lo - off)); emit!(fc.b, :i64_shl))
            emit!(fc.b, :i64_or)
        end
        emit!(fc.b, :local_set, acc)
        push!(leaves, bits_to_leaf!(fc, acc, P))
    end
    l = layout(fc, Out)
    (l.kind === Inline && length(l.leaves) == length(leaves)) ||
        unsupported("reinterpreting as a value of type ", Out)
    return CGVal(Out, Inline, leaves)
end

# whether the elements of a memory of `E` are stored as Julia lays them out, so that its
# array is addressable by bytes: primitives, and inline values of primitives of one size
# without padding (a uniform array)
function byte_addressable(ts::Types, @nospecialize(E))
    isprimitivetype(E) && !is_ptr_type(E) && sizeof(E) <= 8 && return true
    isbitstype(E) || return false
    ml = memory_layout(ts, E)
    return !ml.boxed && !ml.widened && ml.storage isa Union{NumType,PackedType} &&
           sum(nbytes(P) for (P, _) in bit_leaves(E); init=0) == sizeof(E)
end
byte_addressable(fc::FnCtx, @nospecialize(E)) = byte_addressable(fc.cgm.types, E)

# the byte size of the storage of the array elements of the memory of `E`
function storage_size(fc::FnCtx, @nospecialize(E))
    st = memory_layout(fc.cgm.types, E).storage
    return st === I8 ? 1 : st === I16 ? 2 : st === I32 || st === F32 ? 4 : 8
end

"""
    ptr_load!(fc, p, i, T) -> CGVal

`unsafe_load(p, i)`: the value of type `T` at the `i`-th element (1-based) from `p`.
"""
function ptr_load!(fc::FnCtx, p::CGVal, i::CGVal, @nospecialize(T))
    o = p.origin
    if o !== nothing && is_object_origin(o) && isconstant(i) && constant_value(i) == 1 &&
       fieldcount(o.eltype) >= 1 && fieldtype(o.eltype, 1) === T
        # the first field of a `Ref`
        return get_field(fc, CGVal(o.eltype, Boxed, LeafVal[o.mem]), 1)
    end
    if o !== nothing && !is_object_origin(o) && T === o.eltype && !byte_addressable(fc, T)
        # a whole element of a memory whose elements are not stored as bytes
        check_element_aligned!(fc, o)
        return outlined_memoryrefget!(fc, element_ref!(fc, o, i, T), const_value(fc, false), T)
    end
    isbitstype(T) || unsupported("a load of a ", T, " through a pointer")
    if o === nothing && has_c_memory(fc.cgm) && layout(fc, T).kind !== Ghost
        # an address in the memory of C calls when it has no owner (known now, or tested)
        ownerless(p) && return c_load!(fc, p, i, T)
        if ptr_owner(p) isa Int
            r = new_val!(fc, T)
            push_leaf!(fc, ptr_owner(p)); emit!(fc.b, :ref_is_null)
            if!(fc.b); assign!(fc, r, c_load!(fc, p, i, T))
            else!(fc.b); assign!(fc, r, owned_load!(fc, p, i, T))
            end!(fc.b)
            return r
        end
    end
    return owned_load!(fc, p, i, T)
end

# `unsafe_load(p, i)` through a pointer into its owner
function owned_load!(fc::FnCtx, p::CGVal, i::CGVal, @nospecialize(T))
    byte = byte_offset!(fc, p, i, T)
    leaves = LeafVal[]
    for (P, off) in bit_leaves(T)
        if P === :owner
            push!(leaves, load_owner!(fc, p, byte, off))
            continue
        end
        bits = load_bits!(fc, p, byte, off, nbytes(P), P)
        push!(leaves, bits_to_leaf!(fc, bits, P))
    end
    l = layout(fc, T)
    (l.kind === Inline && length(l.leaves) == length(leaves)) ||
        unsupported("a load of a ", T, " through a pointer")
    return CGVal(T, Inline, leaves)
end

"""
    ptr_store!(fc, p, v, i) -> CGVal

`unsafe_store!(p, v, i)`.
"""
function ptr_store!(fc::FnCtx, p::CGVal, v::CGVal, i::CGVal)
    T = v.typ
    o = p.origin
    if o !== nothing && !is_object_origin(o) && memory_layout(fc.cgm.types, o.eltype).storage isa RefType &&
       !(T === o.eltype && isbitstype(T))
        # a memory of references: only clearing (storing a null pointer) is meaningful
        (isconstant(v) && constant_value(v) == C_NULL && !Base.allocatedinline(o.eltype)) ||
            unsupported("storing a ", v.typ, " through a pointer into a memory of ", o.eltype)
        ml = memory_layout(fc.cgm.types, o.eltype)
        # (natively one pointer per element, the `i`-th pointer the `i`-th element; here an
        # element is `stride` reference leaves, all null: undefined, as `unset_element!`)
        el = new_local!(fc, I32)
        check_element_aligned!(fc, o)
        push_leaf!(fc, o.index)
        emit!(fc.b, :i32_const, elem_unit(o.eltype)); emit!(fc.b, :i32_div_u)
        if !(isconstant(i) && constant_value(i) == 1)
            push_val!(fc, convert_repr(fc, i, Int)); emit!(fc.b, :i32_wrap_i64)
            emit!(fc.b, :i32_const, 1); emit!(fc.b, :i32_sub); emit!(fc.b, :i32_add)
        end
        ml.stride != 1 && (emit!(fc.b, :i32_const, ml.stride); emit!(fc.b, :i32_mul))
        emit!(fc.b, :local_set, el)
        for k in 0:ml.stride-1
            push_leaf!(fc, o.array)
            emit!(fc.b, :local_get, el)
            k != 0 && (emit!(fc.b, :i32_const, k); emit!(fc.b, :i32_add))
            emit!(fc.b, :ref_null, (ml.storage::RefType).heap)
            emit!(fc.b, :array_set, ml.array)
        end
        return p
    end
    if o !== nothing && !is_object_origin(o) && T === o.eltype && !byte_addressable(fc, T)
        check_element_aligned!(fc, o)
        outlined_memoryrefset!(fc, element_ref!(fc, o, i, T), v, const_value(fc, false))
        return p
    end
    isbitstype(T) || unsupported("a store of a ", T, " through a pointer")
    if o === nothing && has_c_memory(fc.cgm) && layout(fc, T).kind !== Ghost
        ownerless(p) && (c_store!(fc, p, v, i); return p)
        if ptr_owner(p) isa Int
            push_leaf!(fc, ptr_owner(p)); emit!(fc.b, :ref_is_null)
            if!(fc.b); c_store!(fc, p, v, i)
            else!(fc.b); owned_store!(fc, p, v, i)
            end!(fc.b)
            return p
        end
    end
    owned_store!(fc, p, v, i)
    return p
end

# `unsafe_store!(p, v, i)` through a pointer into its owner
function owned_store!(fc::FnCtx, p::CGVal, v::CGVal, i::CGVal)
    T = v.typ
    byte = byte_offset!(fc, p, i, T)
    for ((P, off), leaf) in bits_value_leaves(fc, v, T)
        if P === :owner
            store_owner!(fc, p, byte, off, leaf)
            continue
        end
        bits = leaf_to_bits!(fc, leaf, P)
        store_bits!(fc, p, byte, off, nbytes(P), bits, P)
    end
    return p
end

# The owner of the pointer whose address is at `byte + off`. Only the pointer fields of
# mutable objects (a `Ref{Ptr{T}}`, a field of a mutable struct) have one: the bytes of a
# memory hold an address alone, and a pointer loaded from them cannot be dereferenced.
function load_owner!(fc::FnCtx, p::CGVal, byte, off::Int)
    kind, b = byte
    kind === :static && return Inst(:ref_null, fc.cgm.types.jlvalue)
    owner = new_local!(fc, jlvalue_ref(fc.cgm.types))
    emit!(fc.b, :local_get, b); off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
    push_leaf!(fc, ptr_owner(p))
    call!(fc.b, ptr_byte_helper!(fc.cgm, :loadowner))
    emit!(fc.b, :local_set, owner)
    return owner
end

# store the owner `leaf` of the pointer whose address was stored at `byte + off` (after the
# address: a store of the bytes of an address clears the owner, `object_byte_access!`)
function store_owner!(fc::FnCtx, p::CGVal, byte, off::Int, leaf::LeafVal)
    kind, b = byte
    kind === :static && return
    emit!(fc.b, :local_get, b); off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
    push_leaf!(fc, ptr_owner(p))
    push_leaf!(fc, leaf)
    call!(fc.b, ptr_byte_helper!(fc.cgm, :storeowner))
    return
end

# trap when the origin `o` is between two elements of its memory, whose elements are not
# stored as bytes: an access of a whole element there has no bytes to address
function check_element_aligned!(fc::FnCtx, o::PtrOrigin)
    sz = elem_unit(o.eltype)
    sz > 1 || return
    push_leaf!(fc, o.index); emit!(fc.b, :i32_const, sz); emit!(fc.b, :i32_rem_u)
    if!(fc.b); unreachable!(fc.b); end!(fc.b)
    return
end

# the MemoryRef of the element at the byte offset of the origin, plus `i - 1` elements
function element_ref!(fc::FnCtx, o::PtrOrigin, i::CGVal, @nospecialize(T))
    R = MemoryRef{o.eltype}
    sz = elem_unit(o.eltype)
    idx = new_local!(fc, I32)
    push_leaf!(fc, o.index); emit!(fc.b, :i32_const, sz); emit!(fc.b, :i32_div_u)
    push_val!(fc, convert_repr(fc, i, Int)); emit!(fc.b, :i32_wrap_i64)
    emit!(fc.b, :i32_add); emit!(fc.b, :i32_const, 1); emit!(fc.b, :i32_sub)
    emit!(fc.b, :local_set, idx)
    mem = something(o.mem, Inst(:ref_null, layout(fc, memory_type(R)).wtype))
    return CGVal(R, Inline, LeafVal[mem, o.array, idx])
end

# the byte offset of the `i`-th T from `p`: into its origin's array (an i32), or for a
# pointer without origin, the address (an i64)
function byte_offset!(fc::FnCtx, p::CGVal, i::CGVal, @nospecialize(T))
    o = p.origin
    # an origin whose elements are not stored as bytes is read through its owner
    static = o !== nothing && !is_object_origin(o) && byte_addressable(fc, o.eltype)
    sz = sizeof(T)
    if static
        r = new_local!(fc, I32)
        push_leaf!(fc, o.index)
        if !(isconstant(i) && constant_value(i) == 1)
            push_val!(fc, convert_repr(fc, i, Int)); emit!(fc.b, :i32_wrap_i64)
            emit!(fc.b, :i32_const, 1); emit!(fc.b, :i32_sub)
            emit!(fc.b, :i32_const, sz); emit!(fc.b, :i32_mul)
            emit!(fc.b, :i32_add)
        end
        emit!(fc.b, :local_set, r)
        return (:static, r)
    end
    r = new_local!(fc, I64)
    push_leaf!(fc, p.leaves[1])
    if !(isconstant(i) && constant_value(i) == 1)
        push_val!(fc, convert_repr(fc, i, Int))
        emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_sub)
        emit!(fc.b, :i64_const, sz); emit!(fc.b, :i64_mul)
        emit!(fc.b, :i64_add)
    end
    emit!(fc.b, :local_set, r)
    return (:dynamic, r)
end

# the `n` bytes at `byte + off` (little-endian), as an i64 local
function load_bits!(fc::FnCtx, p::CGVal, byte, off::Int, n::Int, @nospecialize(P)=nothing)
    kind, b = byte
    acc = new_local!(fc, I64)
    if kind === :static
        o = p.origin
        s = storage_size(fc, o.eltype)
        if s == n
            # a whole array element, if aligned to it
            if s > 1
                push_misaligned!(fc, b, off, s)
                if!(fc.b)
                load_static_bytes!(fc, o, b, off, n, s, acc)
                else!(fc.b)
            end
            push_array_elem_bits!(fc, o, b, off, s)
            emit!(fc.b, :local_set, acc)
            s > 1 && end!(fc.b)
        else
            load_static_bytes!(fc, o, b, off, n, s, acc)
        end
        return acc
    end
    stg = P === nothing ? nothing : view_storage(P)
    typed = stg !== nothing && storage_bytes(stg) == n && ptr_owner(p) isa Int
    if typed
        # an aligned whole element of the owner's typed view: one array.get, no call; else
        # as without a typed view (the byte view of an owner of bytes, then the helpers)
        arr, boff = typed_view_offset!(fc, p, b, off, stg)
        if!(fc.b)
        emit!(fc.b, :local_get, arr)
        emit!(fc.b, :local_get, boff); emit!(fc.b, :i64_const, trailing_zeros(n)); emit!(fc.b, :i64_shr_u)
        emit!(fc.b, :i32_wrap_i64)
        emit!(fc.b, :array_get, array_type!(fc.cgm.types, stg))
        storage_to_bits!(fc.b, stg)
        emit!(fc.b, :local_set, acc)
        else!(fc.b)
    end
    view = byte_view!(fc, ptr_owner(p))
    if view !== nothing
        # within the bytes of the owner's view: read from its array
        arr, base, len = view
        boff = new_local!(fc, I64)
        emit!(fc.b, :local_get, b)
        off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
        emit!(fc.b, :local_get, base); emit!(fc.b, :i64_sub)
        emit!(fc.b, :local_tee, boff)
        emit!(fc.b, :local_get, len); emit!(fc.b, :i64_lt_u)
        if n > 1
            emit!(fc.b, :local_get, len); emit!(fc.b, :local_get, boff); emit!(fc.b, :i64_sub)
            emit!(fc.b, :i64_const, n); emit!(fc.b, :i64_ge_u)
            emit!(fc.b, :i32_and)
        end
        if!(fc.b)
        at = array_type!(fc.cgm.types, I8)
        for j in 0:n-1
            emit!(fc.b, :local_get, arr)
            emit!(fc.b, :local_get, boff); emit!(fc.b, :i32_wrap_i64)
            j > 0 && (emit!(fc.b, :i32_const, j); emit!(fc.b, :i32_add))
            emit!(fc.b, :array_get_u, at)
            emit!(fc.b, :i64_extend_i32_u)
            j > 0 && (emit!(fc.b, :i64_const, 8j); emit!(fc.b, :i64_shl); emit!(fc.b, :i64_or))
        end
        emit!(fc.b, :local_set, acc)
        else!(fc.b)
    end
    # through the owner, at run time: 4 or 8 bytes in one call (`jl_ptr_load_bits4/8`: one
    # array access when they are an aligned element of the owner), else byte by byte
    if n == 4 || n == 8
        emit!(fc.b, :local_get, b); off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
        push_leaf!(fc, ptr_owner(p))
        call!(fc.b, ptr_byte_helper!(fc.cgm, n == 8 ? :load8 : :load4))
        emit!(fc.b, :local_set, acc)
        view === nothing || end!(fc.b)
        typed && end!(fc.b)
        return acc
    end
    emit!(fc.b, :i64_const, 0); emit!(fc.b, :local_set, acc)
    loadb = ptr_byte_helper!(fc.cgm, :load)
    for j in 0:n-1
        emit!(fc.b, :local_get, b); emit!(fc.b, :i64_const, off + j); emit!(fc.b, :i64_add)
        push_leaf!(fc, ptr_owner(p))
        call!(fc.b, loadb)
        emit!(fc.b, :i64_extend_i32_u)
        if j > 0
            emit!(fc.b, :i64_const, 8j); emit!(fc.b, :i64_shl)
        end
        emit!(fc.b, :local_get, acc); emit!(fc.b, :i64_or); emit!(fc.b, :local_set, acc)
    end
    view === nothing || end!(fc.b)
    typed && end!(fc.b)
    return acc
end

"""
    byte_view!(fc, owner) -> Union{Nothing,NTuple{3,Int}}

The locals `(array, base, len)` of the byte view of the owner leaf `owner` of a pointer
without a static origin: the byte array holding the owner's bytes, the base address of the
owner and the number of bytes in the array, for owners whose bytes are the shared byte array
(Strings, Symbols, and memories whose elements are stored as bytes in it); else a null array
and length 0. They are kept
per owner local and refreshed (`jl_ptr_byte_view`) only when the owner differs from the one
they were made for. `nothing` for a constant owner.
"""
function byte_view!(fc::FnCtx, owner::LeafVal)
    owner isa Int || return nothing
    ts = fc.cgm.types
    cown, arr, base, len = get!(fc.byteviews, owner) do
        (new_local!(fc, jlvalue_ref(ts)), new_local!(fc, RefType(array_type!(ts, I8), true)),
         new_local!(fc, I64), new_local!(fc, I64))
    end
    emit!(fc.b, :local_get, owner); emit!(fc.b, :local_get, cown); emit!(fc.b, :ref_eq)
    emit!(fc.b, :i32_eqz)
    if!(fc.b)
    emit!(fc.b, :local_get, owner)
    call!(fc.b, ptr_byte_helper!(fc.cgm, :view))
    emit!(fc.b, :local_set, len); emit!(fc.b, :local_set, base); emit!(fc.b, :local_set, arr)
    emit!(fc.b, :local_get, owner); emit!(fc.b, :local_set, cown)
    end!(fc.b)
    return (arr, base, len)
end

# push whether the byte offset `b + off` is not a multiple of `s` (an i32)
function push_misaligned!(fc::FnCtx, b::Int, off::Int, s::Int)
    emit!(fc.b, :local_get, b)
    off != 0 && (emit!(fc.b, :i32_const, off); emit!(fc.b, :i32_add))
    emit!(fc.b, :i32_const, s - 1); emit!(fc.b, :i32_and)
end

# load the `n` bytes at `b + off` from the array elements of `s` bytes holding them, into
# the i64 local `acc`
function load_static_bytes!(fc::FnCtx, o::PtrOrigin, b::Int, off::Int, n::Int, s::Int, acc::Int)
    emit!(fc.b, :i64_const, 0); emit!(fc.b, :local_set, acc)
    for j in 0:n-1
        # the byte at b + off + j: of the element (b+off+j) ÷ s, shifted
        push_array_elem_bits!(fc, o, b, off + j, s)
        emit!(fc.b, :local_get, b); emit!(fc.b, :i32_const, off + j); emit!(fc.b, :i32_add)
        emit!(fc.b, :i32_const, s); emit!(fc.b, :i32_rem_u)
        emit!(fc.b, :i32_const, 8); emit!(fc.b, :i32_mul)
        emit!(fc.b, :i64_extend_i32_u)
        emit!(fc.b, :i64_shr_u)
        emit!(fc.b, :i64_const, 0xff); emit!(fc.b, :i64_and)
        if j > 0
            emit!(fc.b, :i64_const, 8j); emit!(fc.b, :i64_shl)
        end
        emit!(fc.b, :local_get, acc); emit!(fc.b, :i64_or); emit!(fc.b, :local_set, acc)
    end
end

# store the `n` low bytes of the i64 local `bits` at `byte + off`
function store_bits!(fc::FnCtx, p::CGVal, byte, off::Int, n::Int, bits::Int, @nospecialize(P)=nothing)
    kind, b = byte
    if kind === :static
        o = p.origin
        s = storage_size(fc, o.eltype)
        if s == n
            # a whole array element, if aligned to it
            if s > 1
                push_misaligned!(fc, b, off, s)
                if!(fc.b)
                store_static_bytes!(fc, o, b, off, n, s, bits)
                else!(fc.b)
            end
            set_array_elem_bits!(fc, o, b, off, s, bits)
            s > 1 && end!(fc.b)
        else
            store_static_bytes!(fc, o, b, off, n, s, bits)
        end
        return
    end
    stg = P === nothing ? nothing : view_storage(P)
    if stg !== nothing && storage_bytes(stg) == n && ptr_owner(p) isa Int
        # an aligned whole element of the owner's typed view: one array.set, no call
        arr, boff = typed_view_offset!(fc, p, b, off, stg)
        if!(fc.b)
        emit!(fc.b, :local_get, arr)
        emit!(fc.b, :local_get, boff); emit!(fc.b, :i64_const, trailing_zeros(n)); emit!(fc.b, :i64_shr_u)
        emit!(fc.b, :i32_wrap_i64)
        emit!(fc.b, :local_get, bits); bits_to_storage!(fc.b, stg)
        emit!(fc.b, :array_set, array_type!(fc.cgm.types, stg))
        else!(fc.b)
        emit!(fc.b, :local_get, b); off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
        push_leaf!(fc, ptr_owner(p))
        emit!(fc.b, :local_get, bits)
        call!(fc.b, ptr_byte_helper!(fc.cgm, n == 8 ? :store8 : :store4))
        end!(fc.b)
        return
    end
    if n == 4 || n == 8
        # 4 or 8 bytes in one call (`jl_ptr_store_bits4/8`)
        emit!(fc.b, :local_get, b); off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
        push_leaf!(fc, ptr_owner(p))
        emit!(fc.b, :local_get, bits)
        call!(fc.b, ptr_byte_helper!(fc.cgm, n == 8 ? :store8 : :store4))
        return
    end
    storeb = ptr_byte_helper!(fc.cgm, :store)
    for j in 0:n-1
        emit!(fc.b, :local_get, b); emit!(fc.b, :i64_const, off + j); emit!(fc.b, :i64_add)
        push_leaf!(fc, ptr_owner(p))
        emit!(fc.b, :local_get, bits)
        j > 0 && (emit!(fc.b, :i64_const, 8j); emit!(fc.b, :i64_shr_u))
        emit!(fc.b, :i32_wrap_i64)
        call!(fc.b, storeb)
    end
end

# store the `n` low bytes of the i64 local `bits` at `b + off` into the array elements of
# `s` bytes holding them
function store_static_bytes!(fc::FnCtx, o::PtrOrigin, b::Int, off::Int, n::Int, s::Int, bits::Int)
    if s == 1
        for j in 0:n-1
            part = new_local!(fc, I64)
            emit!(fc.b, :local_get, bits)
            j > 0 && (emit!(fc.b, :i64_const, 8j); emit!(fc.b, :i64_shr_u))
            emit!(fc.b, :local_set, part)
            set_array_elem_bits!(fc, o, b, off + j, 1, part)
        end
        return
    end
    for j in 0:n-1
        # read-modify-write the element holding the byte
        cur = new_local!(fc, I64)
        push_array_elem_bits!(fc, o, b, off + j, s)
        emit!(fc.b, :local_set, cur)
        sh = new_local!(fc, I64)
        emit!(fc.b, :local_get, b); emit!(fc.b, :i32_const, off + j); emit!(fc.b, :i32_add)
        emit!(fc.b, :i32_const, s); emit!(fc.b, :i32_rem_u)
        emit!(fc.b, :i32_const, 8); emit!(fc.b, :i32_mul)
        emit!(fc.b, :i64_extend_i32_u); emit!(fc.b, :local_set, sh)
        emit!(fc.b, :local_get, cur)
        emit!(fc.b, :i64_const, 0xff); emit!(fc.b, :local_get, sh); emit!(fc.b, :i64_shl)
        emit!(fc.b, :i64_const, -1); emit!(fc.b, :i64_xor); emit!(fc.b, :i64_and)
        emit!(fc.b, :local_get, bits)
        j > 0 && (emit!(fc.b, :i64_const, 8j); emit!(fc.b, :i64_shr_u))
        emit!(fc.b, :i64_const, 0xff); emit!(fc.b, :i64_and)
        emit!(fc.b, :local_get, sh); emit!(fc.b, :i64_shl)
        emit!(fc.b, :i64_or)
        emit!(fc.b, :local_set, cur)
        set_array_elem_bits!(fc, o, b, off + j, s, cur)
    end
end

# push the array and index of the array element of `s` bytes holding the byte `b + off`
function push_elem_address!(fc::FnCtx, o::PtrOrigin, b::Int, off::Int, s::Int)
    push_leaf!(fc, o.array)
    emit!(fc.b, :local_get, b)
    off != 0 && (emit!(fc.b, :i32_const, off); emit!(fc.b, :i32_add))
    emit!(fc.b, :i32_const, s); emit!(fc.b, :i32_div_u)
end

# push the bits of an array element, zero-extended to i64
function push_array_elem_bits!(fc::FnCtx, o::PtrOrigin, b::Int, off::Int, s::Int)
    ml = memory_layout(fc.cgm.types, o.eltype)
    if o.terminated
        # the byte past a string's end: its NUL
        emit!(fc.b, :local_get, b)
        off != 0 && (emit!(fc.b, :i32_const, off); emit!(fc.b, :i32_add))
        emit!(fc.b, :i32_const, s); emit!(fc.b, :i32_div_u)
        push_leaf!(fc, o.array); emit!(fc.b, :array_len)
        emit!(fc.b, :i32_eq)
        if!(fc.b, I64)
        emit!(fc.b, :i64_const, 0)
        else!(fc.b)
    end
    push_elem_address!(fc, o, b, off, s)
    st = ml.storage
    emit!(fc.b, st isa PackedType ? :array_get_u : :array_get, ml.array)
    st === F64 && emit!(fc.b, :i64_reinterpret_f64)
    st === F32 && emit!(fc.b, :i32_reinterpret_f32)
    (st === I32 || st === F32 || st isa PackedType) && emit!(fc.b, :i64_extend_i32_u)
    o.terminated && end!(fc.b)
end

# set an array element from the bits of the i64 local `bits`
function set_array_elem_bits!(fc::FnCtx, o::PtrOrigin, b::Int, off::Int, s::Int, bits::Int)
    ml = memory_layout(fc.cgm.types, o.eltype)
    push_elem_address!(fc, o, b, off, s)
    emit!(fc.b, :local_get, bits)
    st = ml.storage
    (st === I32 || st === F32 || st isa PackedType) && emit!(fc.b, :i32_wrap_i64)
    st === F64 && emit!(fc.b, :f64_reinterpret_i64)
    st === F32 && emit!(fc.b, :f32_reinterpret_i32)
    emit!(fc.b, :array_set, ml.array)
end

# a primitive leaf of type P from the bits in the i64 local `bits`
function bits_to_leaf!(fc::FnCtx, bits::Int, @nospecialize(P))
    t = prim_wtype(fc, P)
    emit!(fc.b, :local_get, bits)
    if t === I32 || t === F32
        emit!(fc.b, :i32_wrap_i64)
        t === F32 && emit!(fc.b, :f32_reinterpret_i32)
    elseif t === F64
        emit!(fc.b, :f64_reinterpret_i64)
    end
    r = new_local!(fc, t)
    emit!(fc.b, :local_set, r)
    return r
end

# the bits of a primitive leaf of type P, in an i64 local
function leaf_to_bits!(fc::FnCtx, leaf::LeafVal, @nospecialize(P))
    t = prim_wtype(fc, P)
    push_leaf!(fc, leaf)
    t === F64 && emit!(fc.b, :i64_reinterpret_f64)
    t === F32 && emit!(fc.b, :i32_reinterpret_f32)
    (t === I32 || t === F32) && emit!(fc.b, :i64_extend_i32_u)
    r = new_local!(fc, I64)
    emit!(fc.b, :local_set, r)
    return r
end

## the memory of C calls (`Config(c_linkage)`, `Config(import_libraries)`: `clinkage.jl`)

"""
Whether the pointer `p` is known to have no owner where it is compiled (made from an integer,
the result of a C function, loaded from the memory of C calls, or moved from one of these):
with the memory of C calls, an address in it.
"""
ownerless(p::CGVal) = (o = ptr_owner(p); o isa Inst && o.op === :ref_null)

"The load (or `store`) of the memory of C calls of a primitive leaf of Wasm type `t` and `n` bytes."
function c_access_op(t::ValType, n::Int, store::Bool)
    t === F32 && return store ? :f32_store : :f32_load
    t === F64 && return store ? :f64_store : :f64_load
    t === I64 && n == 8 && return store ? :i64_store : :i64_load
    t === I32 && n == 4 && return store ? :i32_store : :i32_load
    t === I32 && n == 2 && return store ? :i32_store16 : :i32_load16_u
    t === I32 && n == 1 && return store ? :i32_store8 : :i32_load8_u
    error("WasmCodegen: no access of the C memory for $n bytes of $t")
end

"""
    c_load!(fc, p, i, T; frame, old) -> CGVal

`unsafe_load(p, i)` of a pointer without owner: the value of the isbits type `T` at its address
in the memory of C calls, each primitive leaf one load, little-endian as Julia lays it out; a
pointer in it has no owner. In a call's frame (`frame`, a `CallFrame`: the value C left in a
copy), a pointer in it is the one its address stands for (`Runtime.CLink.from_c`), or, where it
is the value `old` was before the call and C left it as it was, `old`'s
(`Runtime.CLink.back_pointer`).
"""
function c_load!(fc::FnCtx, p::CGVal, i::CGVal, @nospecialize(T); frame=nothing, old=nothing)
    c_memory!(fc.cgm)
    _, a = byte_offset!(fc, p, i, T)
    oldl = old === nothing ? nothing : convert_repr(fc, old, T).leaves
    leaves = LeafVal[]
    for (j, (P, off)) in enumerate(bit_leaves(T))
        if P === :owner
            if frame === nothing
                push!(leaves, Inst(:ref_null, fc.cgm.types.jlvalue))
            else
                addr = pop!(leaves)
                q = c_back_pointer!(fc, addr, frame::CallFrame, oldl === nothing ? nothing : oldl[j-1:j])
                append!(leaves, q.leaves)
            end
            continue
        end
        t, n = prim_wtype(fc, P), nbytes(P)
        emit!(fc.b, :local_get, a)
        emit!(fc.b, c_access_op(t, n, false), trailing_zeros(n), off)
        r = new_local!(fc, t)
        emit!(fc.b, :local_set, r)
        push!(leaves, r)
    end
    l = layout(fc, T)
    (l.kind === Inline && length(l.leaves) == length(leaves)) ||
        unsupported("a load of a ", T, " through a pointer")
    return CGVal(T, Inline, leaves)
end

"""
    c_store!(fc, p, v, i; owned) -> CGVal

`unsafe_store!(p, v, i)` of a pointer without owner: the bytes of `v` at its address in the
memory of C calls. A pointer into a Julia object in `v` cannot be meaningful there (C cannot
address the object): `owned` (a runtime function) is thrown, before any byte is stored;
or, where `owned` is a call's frame (`CallFrame`: `v` is passed to C), the pointer is stored as
the address of the copy of its object made for the call (`c_pointer_address!`).
"""
function c_store!(fc::FnCtx, p::CGVal, v::CGVal, i::CGVal; owned=Runtime.CLink.throw_owned_store)
    T = v.typ
    c_memory!(fc.cgm)
    ls = collect(bits_value_leaves(fc, v, T))
    for (j, ((P, _), leaf)) in enumerate(ls)
        P === :owner || continue
        if owned isa CallFrame
            (Pa, addr) = ls[j-1]
            ls[j-1] = (Pa, c_pointer_address!(fc, CGVal(Ptr{Cvoid}, Inline, LeafVal[addr, leaf]), owned))
        else
            check_ownerless!(fc, leaf, owned)
        end
    end
    _, a = byte_offset!(fc, p, i, T)
    for ((P, off), leaf) in ls
        P === :owner && continue
        t, n = prim_wtype(fc, P), nbytes(P)
        emit!(fc.b, :local_get, a)
        push_leaf!(fc, leaf)
        emit!(fc.b, c_access_op(t, n, true), trailing_zeros(n), off)
    end
    return p
end

## the run-time helpers

"""
    ptr_byte_helper!(cgm, kind) -> Func

`jl_ptr_load_byte(address, owner) -> i32` or `jl_ptr_store_byte(address, owner, byte)`
(`kind` `:load`, `:store`): a byte of the memory a pointer without a static origin points
into, found from its owner's kind at run time; `jl_ptr_load_bits4/8(address, owner) -> i64` or
`jl_ptr_store_bits4/8(address, owner, bits)` (`:load4`, `:load8`, `:store4`, `:store8`): 4 or 8
bytes at once (see `finish_typed_ptr_helper!`); `jl_ptr_load_owner(address, owner) -> owner` or
`jl_ptr_store_owner(address, owner, stored)` (`:loadowner`, `:storeowner`): the owner of the
pointer whose address is at `address` (see `finish_owner_helper!`); or `jl_ptr_byte_view(owner)
-> (array, base, len)` (`:view`), the byte view of an owner (`byte_view!`); or `jl_ptr_copy_bytes(owner, off,
bytes, j, n, back) -> i32` (`:copybytes`, `Runtime.copy_element_bytes`). Their bodies are generated with the
module's types (`finish_pointers!`).
"""
function ptr_byte_helper!(cgm::CGModule, kind)
    get!(cgm.helpers, (:ptr, kind)) do
        jl = jlvalue_ref(cgm.types)
        kind === :load ? add_func!(cgm.mod, "jl_ptr_load_byte", ValType[I64, jl], ValType[I32]) :
        kind === :store ? add_func!(cgm.mod, "jl_ptr_store_byte", ValType[I64, jl, I32], ValType[]) :
        kind === :loadowner ? add_func!(cgm.mod, "jl_ptr_load_owner", ValType[I64, jl], ValType[jl]) :
        kind === :storeowner ? add_func!(cgm.mod, "jl_ptr_store_owner", ValType[I64, jl, jl], ValType[]) :
        # 4 or 8 bytes at a time, falling back to the byte helpers
        kind in (:load8, :load4) ? (ptr_byte_helper!(cgm, :load);
                                   add_func!(cgm.mod, "jl_ptr_load_bits" * string(kind)[end], ValType[I64, jl], ValType[I64])) :
        kind isa Tuple && kind[1] === :view ? add_func!(cgm.mod, "jl_ptr_view_" * lowercase(string(kind[2])), ValType[jl],
                  ValType[RefType(array_type!(cgm.types, kind[2]), true), I64, I64]) :
        kind === :copybytes ? (ptr_byte_helper!(cgm, :view);
                               add_func!(cgm.mod, "jl_ptr_copy_bytes", ValType[jl, I64, jl, I64, I64, I32], ValType[I32])) :
        kind in (:store8, :store4) ? (ptr_byte_helper!(cgm, :store);
                                     add_func!(cgm.mod, "jl_ptr_store_bits" * string(kind)[end], ValType[I64, jl, I64], ValType[])) :
        add_func!(cgm.mod, "jl_ptr_byte_view", ValType[jl],
                  ValType[RefType(array_type!(cgm.types, I8), true), I64, I64])
    end
end

# push whether the type id in the local `tid` is one of `ids`
function push_tid_in!(b::Builder, tid::Int, ids)
    for (k, id) in enumerate(ids)
        emit!(b, :local_get, tid); emit!(b, :i32_const, id); emit!(b, :i32_eq)
        k > 1 && emit!(b, :i32_or)
    end
end

# the owners whose bytes are addressable, by the Wasm types of their objects (object struct
# type, array type, element storage) => their type ids: memories whose elements are stored
# as Julia lays them out, strings and symbols
function byte_owners(cgm::CGModule)
    ts = cgm.types
    owners = Dict{Tuple{TypeRef,TypeRef,StorageType},Vector{Int32}}()
    for (id, T) in enumerate(copy(ts.typelist))
        if T === String || T === Symbol
            key = (bytes_object_type!(ts, T), array_type!(ts, I8), I8)
        elseif is_memory_type(T) && byte_addressable(ts, memory_eltype(T))
            ml = memory_layout(ts, memory_eltype(T))
            key = (memory_struct_type!(ts, memory_eltype(T)), ml.array, ml.storage)
        else
            continue
        end
        push!(get!(Vector{Int32}, owners, key), Int32(id))
    end
    return owners
end

"""
    ObjectLeaf

A leaf of the isbits fields of a mutable object, `n` bytes at byte offset `off` of the
object: its value is reached from the object by `steps`, (struct type, 0-based field)
pairs, each but the first applied to the reference the previous one read (cast to its
struct type), and has storage `storage`. A field of more than `MAX_INLINE_LEAVES` leaves is
one reference: to a boxed immutable value (more steps) or to a large tuple's array
(`elem` = (array type, element size): the byte's element is found at run time). With
`steps === nothing` its bytes are not addressable (a pointer access traps).
"""
struct ObjectLeaf
    steps::Union{Nothing,Vector{Tuple{TypeRef,Int}}}
    storage::StorageType
    off::Int
    n::Int
    elem::Union{Nothing,Tuple{TypeRef,Int}}
    # for the address of a `Ptr`, the field (0-based, of the last step's struct) of its owner
    owner::Union{Nothing,Int}
end
ObjectLeaf(steps, storage, off, n, elem) = ObjectLeaf(steps, storage, off, n, elem, nothing)

# the leaves of a value of the isbits type `FT` at byte offset `off`, stored in the Wasm
# fields `ws` (1-based) of the struct type `st` reached by `steps`
function object_leaves!(out::Vector{ObjectLeaf}, ts::Types, @nospecialize(FT), off::Int,
                        st::TypeRef, ws, steps::Vector{Tuple{TypeRef,Int}})
    fields = (typedef(ts.mod, st).comp::StructType).fields
    l = layout(ts, FT)
    if l.kind === Ghost || l.kind === Bottom
        return out
    elseif l.kind === Inline && (isprimitivetype(FT) || is_ptr_type(FT))
        bl = bit_leaves(FT, off)
        length(bl) == length(ws) || return push!(out, ObjectLeaf(nothing, I8, off, sizeof(FT), nothing))
        owner = is_ptr_type(FT) ? ws[2] - 1 : nothing
        for ((P, poff), w) in zip(bl, ws)
            P === :owner && continue
            push!(out, ObjectLeaf([steps; (st, w - 1)], fields[w].storage, poff, nbytes(P), nothing, owner))
        end
    elseif l.kind === Inline
        for j in 1:fieldcount(FT)
            FTj = fieldtype(FT, j)
            sizeof(FTj) == 0 && continue
            object_leaves!(out, ts, FTj, off + Int(fieldoffset(FT, j)), st, ws[l.fields[j]], steps)
        end
    elseif l.kind === Boxed && length(ws) == 1
        # a large immutable value: a reference to its box, or to its tuple's array
        inner = [steps; (st, only(ws) - 1)]
        if l.elements !== nothing
            ml = l.elements
            E = fieldtype(FT, 1)
            if isprimitivetype(E) && !ml.boxed && ml.storage isa Union{NumType,PackedType} &&
               storage_bytes(ml.storage) >= sizeof(E) && !(E <: Ptr)
                push!(out, ObjectLeaf([inner; (l.wtype, HEADER_FIELDS)], ml.storage, off,
                                      sizeof(FT), (ml.array, sizeof(E))))
            else
                push!(out, ObjectLeaf(nothing, I8, off, sizeof(FT), nothing))
            end
        else
            for j in 1:fieldcount(FT)
                FTj = fieldtype(FT, j)
                sizeof(FTj) == 0 && continue
                object_leaves!(out, ts, FTj, off + Int(fieldoffset(FT, j)), l.wtype, l.fields[j], inner)
            end
        end
    else
        push!(out, ObjectLeaf(nothing, I8, off, sizeof(FT), nothing))
    end
    return out
end

# the mutable objects whose bytes are addressable (a `Ref` a pointer was taken to), by
# type id: their Wasm struct type and the leaves of their isbits fields
function object_owners(cgm::CGModule)
    ts = cgm.types
    owners = Tuple{Int32,TypeRef,Vector{ObjectLeaf}}[]
    for (id, T) in enumerate(copy(ts.typelist))
        (T isa DataType && isconcretetype(T) && ismutabletype(T) && !is_memory_type(T) &&
         !(T <: Task) && !any(R -> T === R, RUNTIME_TYPES)) || continue
        l = layout(ts, T)
        l.kind === Boxed || continue
        leaves = ObjectLeaf[]
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            off = Int(fieldoffset(T, i))
            if isbitstype(FT) && sizeof(FT) > 0
                object_leaves!(leaves, ts, FT, off, l.wtype, l.fields[i], Tuple{TypeRef,Int}[])
            elseif Base.allocatedinline(FT)
                # stored inline but not as isbits leaves (a union of isbits types and its
                # selector byte, a struct holding references): its bytes are not addressable
                n = (i < fieldcount(T) ? Int(fieldoffset(T, i + 1)) : sizeof(T)) - off
                n > 0 && push!(leaves, ObjectLeaf(nothing, I8, off, n, nothing))
            end
        end
        isempty(leaves) || push!(owners, (Int32(id), l.wtype, leaves))
    end
    return owners
end

# the memories of isbits elements not stored as bytes (widened, padded), by type id: their
# Wasm struct and array types, element storage, element size and stride, and the leaves of
# an element as (index among its array elements, byte offset, byte size)
function leaf_memory_owners(cgm::CGModule)
    ts = cgm.types
    owners = Tuple{Int32,TypeRef,TypeRef,StorageType,Int,Int,Vector{Tuple{Int,Int,Int}}}[]
    for (id, T) in enumerate(copy(ts.typelist))
        is_memory_type(T) || continue
        E = memory_eltype(T)
        (isbitstype(E) && sizeof(E) > 0 && !byte_addressable(ts, E)) || continue
        ml = memory_layout(ts, E)
        (ml.boxed || !(ml.storage isa Union{NumType,PackedType})) && continue
        leaves = Tuple{Int,Int,Int}[]
        for (j, (P, off)) in enumerate(bit_leaves(E))
            P === :owner || push!(leaves, (j - 1, off, nbytes(P)))
        end
        push!(owners, (Int32(id), memory_struct_type!(ts, E), ml.array, ml.storage,
                       Base.aligned_sizeof(E), ml.stride, leaves))
    end
    return owners
end

storage_bytes(st::StorageType) = st === I8 ? 1 : st === I16 ? 2 : st === I32 || st === F32 ? 4 : 8

# convert the value of storage `st` on the stack (as read) to its bits as an i64, or back
function storage_to_bits!(b::Builder, st::StorageType)
    st === F64 && emit!(b, :i64_reinterpret_f64)
    st === F32 && emit!(b, :i32_reinterpret_f32)
    (st === I32 || st === F32 || st isa PackedType) && emit!(b, :i64_extend_i32_u)
end
function bits_to_storage!(b::Builder, st::StorageType)
    (st === I32 || st === F32 || st isa PackedType) && emit!(b, :i32_wrap_i64)
    st === F64 && emit!(b, :f64_reinterpret_i64)
    st === F32 && emit!(b, :f32_reinterpret_i32)
end

# with the bits of a value of `n` bytes on the stack (an i64) and the byte offset `boff`
# into it (an i64 local): the bits with that byte replaced by the byte in local 2
function replace_byte!(b::Builder, boff::Int)
    emit!(b, :i64_const, 0xff); emit!(b, :local_get, boff); emit!(b, :i64_const, 8); emit!(b, :i64_mul)
    emit!(b, :i64_shl)
    emit!(b, :i64_const, -1); emit!(b, :i64_xor); emit!(b, :i64_and)
    emit!(b, :local_get, 2); emit!(b, :i64_extend_i32_u)
    emit!(b, :i64_const, 0xff); emit!(b, :i64_and)
    emit!(b, :local_get, boff); emit!(b, :i64_const, 8); emit!(b, :i64_mul)
    emit!(b, :i64_shl)
    emit!(b, :i64_or)
end

# push the value a leaf's steps reach from the object in the local `obj` (the last read
# as storage `stg` when it is the leaf's value)
function push_leaf_steps!(b::Builder, obj::Int, steps, stg::Union{Nothing,StorageType})
    emit!(b, :local_get, obj)
    for (k, (sst, w)) in enumerate(steps)
        k > 1 && emit!(b, :ref_cast, sst)
        emit!(b, k == length(steps) && stg isa PackedType ? :struct_get_u : :struct_get, sst, w)
    end
end

# store the byte in local 2 at byte offset `boff` (a local) of the leaf `lf` of a large
# immutable field of the object in the local `obj`: the field's boxes and its tuple's array
# are values other values may share, so the object gets copies of them with the byte replaced
function store_shared_leaf!(b::Builder, f::Func, obj::Int, boff::Int, lf::ObjectLeaf, locals::Dict{Any,Int})
    steps, stg = lf.steps::Vector{Tuple{TypeRef,Int}}, lf.storage
    loc(key, t) = get!(() -> add_local!(f, t), locals, key)
    # the boxes on the way to the leaf (the one each step but the last reads)
    olds = Int[]
    emit!(b, :local_get, obj)
    for k in 1:length(steps)-1
        sst, w = steps[k]
        inner = steps[k+1][1]
        emit!(b, :struct_get, sst, w); emit!(b, :ref_cast, inner)
        push!(olds, loc((:old, k, inner), RefType(inner, true)))
        emit!(b, :local_tee, olds[end])
    end
    sst, w = steps[end]
    if lf.elem !== nothing
        # a copy of the array, the byte's element replaced in it
        at, s = lf.elem
        a, new = loc((:old, at), RefType(at, true)), loc((:new, at), RefType(at, true))
        eoff = loc(:eoff, I64)
        emit!(b, :struct_get, sst, w); emit!(b, :ref_cast, at); emit!(b, :local_tee, a)
        emit!(b, :array_len); emit!(b, :array_new_default, at); emit!(b, :local_set, new)
        emit!(b, :local_get, new); emit!(b, :i32_const, 0); emit!(b, :local_get, a); emit!(b, :i32_const, 0)
        emit!(b, :local_get, a); emit!(b, :array_len)
        emit!(b, :array_copy, at, at)
        push_byte_elem!(b, new, boff, s)
        push_byte_elem!(b, new, boff, s)
        get_elem_bits!(b, at, stg)
        emit!(b, :local_get, boff); emit!(b, :i64_const, s); emit!(b, :i64_rem_u)
        emit!(b, :local_set, eoff)
        replace_byte!(b, eoff)
        bits_to_storage!(b, stg)
        emit!(b, :array_set, at)
        val = new
    else
        emit!(b, stg isa PackedType ? :struct_get_u : :struct_get, sst, w)
        storage_to_bits!(b, stg)
        replace_byte!(b, boff)
        bits_to_storage!(b, stg)
        vt = stg isa PackedType ? I32 : stg
        val = loc((:val, vt), vt)
        emit!(b, :local_set, val)
    end
    # copies of the boxes from the innermost, each holding the copy made before it
    for k in length(steps):-1:2
        sst, w = steps[k]
        old = olds[k-1]
        fields = (typedef(b.mod, sst).comp::StructType).fields
        for i in 0:length(fields)-1
            if i == w
                emit!(b, :local_get, val)
            else
                emit!(b, :local_get, old)
                emit!(b, fields[i+1].storage isa PackedType ? :struct_get_u : :struct_get, sst, i)
            end
        end
        emit!(b, :struct_new, sst)
        val = loc((:new, k, sst), RefType(sst, true))
        emit!(b, :local_set, val)
    end
    sst, w = steps[1]
    emit!(b, :local_get, obj); emit!(b, :local_get, val); emit!(b, :struct_set, sst, w)
end

# the byte at offset `off` of a mutable object of struct type `st` (local 1), among its
# isbits leaves; a padding byte reads as zero. A byte of a large immutable field (in a box
# or a tuple's array, which other values may share) is read there, and stored into a copy
# (`store_shared_leaf!`); accessing a byte whose field isn't addressable traps
function object_byte_access!(b::Builder, f::Func, kind::Symbol, off::Int, boff::Int,
                             st::TypeRef, leaves::Vector{ObjectLeaf}, objs::Dict{Any,Int}, jl::TypeRef)
    obj = get!(() -> add_local!(f, RefType(st, true)), objs, st)
    emit!(b, :local_get, 1); emit!(b, :ref_cast, st); emit!(b, :local_set, obj)
    for lf in leaves
        stg = lf.storage
        # the byte offset into the leaf, if within it
        emit!(b, :local_get, off); emit!(b, :i64_const, lf.off); emit!(b, :i64_sub)
        emit!(b, :local_set, boff)
        emit!(b, :local_get, boff); emit!(b, :i64_const, lf.n); emit!(b, :i64_lt_u)
        if!(b)
        if lf.steps === nothing || (kind === :store && lf.owner !== nothing && length(lf.steps) > 1)
            # (a pointer in a box: a copy would keep the owner of the address replaced)
            unreachable!(b)
        elseif kind === :store && (length(lf.steps) > 1 || lf.elem !== nothing)
            store_shared_leaf!(b, f, obj, boff, lf, objs)
        elseif kind === :load && lf.elem !== nothing
            at, s = lf.elem
            push_leaf_steps!(b, obj, lf.steps, nothing)
            emit!(b, :ref_cast, at)
            emit!(b, :local_get, boff)
            s != 1 && (emit!(b, :i64_const, s); emit!(b, :i64_div_u))
            emit!(b, :i32_wrap_i64)
            get_elem_bits!(b, at, stg)
            push_byte_shift!(b, boff, s)
            emit!(b, :i64_shr_u)
            emit!(b, :i32_wrap_i64); emit!(b, :i32_const, 0xff); emit!(b, :i32_and)
        elseif kind === :load
            push_leaf_steps!(b, obj, lf.steps, stg)
            storage_to_bits!(b, stg)
            emit!(b, :local_get, boff); emit!(b, :i64_const, 8); emit!(b, :i64_mul)
            emit!(b, :i64_shr_u)
            emit!(b, :i32_wrap_i64); emit!(b, :i32_const, 0xff); emit!(b, :i32_and)
        else
            sst, w = only(lf.steps)
            emit!(b, :local_get, obj)
            emit!(b, :local_get, obj)
            emit!(b, stg isa PackedType ? :struct_get_u : :struct_get, sst, w)
            storage_to_bits!(b, stg)
            replace_byte!(b, boff)
            bits_to_storage!(b, stg)
            emit!(b, :struct_set, sst, w)
            if lf.owner !== nothing
                # the bytes of an address: it is no longer the address of a pointer into its
                # owner (a store of a pointer sets its owner after its address, `ptr_store!`)
                emit!(b, :local_get, obj)
                emit!(b, :ref_null, jl)
                emit!(b, :struct_set, sst, lf.owner)
            end
        end
        return!(b)
        end!(b)
    end
    kind === :load && emit!(b, :i32_const, 0)
    return!(b)
end

# push the index of the array element (in the local `a`) holding the byte at offset `off`
function push_byte_elem!(b::Builder, a::Int, off::Int, s::Int)
    emit!(b, :local_get, a)
    emit!(b, :local_get, off)
    s != 1 && (emit!(b, :i64_const, s); emit!(b, :i64_div_u))
    emit!(b, :i32_wrap_i64)
end

# push the shift of the byte at offset `off` in its element (an i64)
function push_byte_shift!(b::Builder, off::Int, s::Int)
    emit!(b, :local_get, off)
    emit!(b, :i64_const, s); emit!(b, :i64_rem_u)
    emit!(b, :i64_const, 8); emit!(b, :i64_mul)
end

# push the bits of the array element on the stack (array, index), as an i64
function get_elem_bits!(b::Builder, at::TypeRef, st::StorageType)
    emit!(b, st isa PackedType ? :array_get_u : :array_get, at)
    storage_to_bits!(b, st)
end

# the body of `jl_ptr_byte_view`: of the owners whose bytes are an array of bytes, the array,
# the base address and the array's length; of others, a null array and length 0
function finish_byte_view!(cgm::CGModule, f::Func, owners)
    ts = cgm.types
    at = array_type!(ts, I8)
    b = Builder(cgm.mod, f)
    tid = add_local!(f, I32)
    arr = add_local!(f, RefType(at, true))
    emit!(b, :local_get, 0); emit!(b, :ref_is_null)
    if!(b); emit!(b, :ref_null, at); emit!(b, :i64_const, 0); emit!(b, :i64_const, 0); return!(b); end!(b)
    emit!(b, :local_get, 0); emit!(b, :struct_get, ts.jlvalue, 0); emit!(b, :local_set, tid)
    for ((st, a, stg), ids) in owners
        (a == at && stg === I8) || continue
        push_tid_in!(b, tid, ids)
        if!(b)
        emit!(b, :local_get, 0); emit!(b, :ref_cast, st)
        emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :local_tee, arr)
        emit!(b, :local_get, 0); call!(b, object_hash_func!(cgm))
        emit!(b, :i64_extend_i32_u); emit!(b, :i64_const, 32); emit!(b, :i64_shl)
        emit!(b, :local_get, arr); emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
        return!(b)
        end!(b)
    end
    emit!(b, :ref_null, at); emit!(b, :i64_const, 0); emit!(b, :i64_const, 0)
    finish!(b)
end

function finish_pointers!(cgm::CGModule)
    owners = objects = leafmems = nothing
    view = get(cgm.helpers, (:ptr, :view), nothing)
    view === nothing || finish_byte_view!(cgm, view, byte_owners(cgm))
    for kind in (:load, :store)
        f = get(cgm.helpers, (:ptr, kind), nothing)
        f === nothing && continue
        if owners === nothing
            owners, objects, leafmems = byte_owners(cgm), object_owners(cgm), leaf_memory_owners(cgm)
        end
        b = Builder(cgm.mod, f)
        off = add_local!(f, I64)
        tid = add_local!(f, I32)
        boff = add_local!(f, I64)
        arrays = Dict{TypeRef,Int}()
        # a pointer without owner cannot be dereferenced
        emit!(b, :local_get, 1); emit!(b, :ref_is_null)
        if!(b); unreachable!(b); end!(b)
        # the offset into the owner: the address minus its base
        emit!(b, :local_get, 0)
        emit!(b, :local_get, 1)
        call!(b, object_hash_func!(cgm))
        emit!(b, :i64_extend_i32_u); emit!(b, :i64_const, 32); emit!(b, :i64_shl)
        emit!(b, :i64_sub)
        emit!(b, :local_set, off)
        emit!(b, :local_get, 1); emit!(b, :struct_get, cgm.types.jlvalue, 0)
        emit!(b, :local_set, tid)
        for ((st, at, stg), ids) in owners
            s = storage_bytes(stg)
            a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
            push_tid_in!(b, tid, ids)
            if!(b)
            emit!(b, :local_get, 1); emit!(b, :ref_cast, st)
            emit!(b, :struct_get, st, DATA_FIELD)
            emit!(b, :local_set, a)
            if kind === :load
                if any(id -> cgm.types.typelist[id] === String || cgm.types.typelist[id] === Symbol, ids)
                    # the byte past the end of a string or symbol: its NUL terminator
                    emit!(b, :local_get, off)
                    emit!(b, :local_get, a); emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
                    emit!(b, :i64_eq)
                    if!(b); emit!(b, :i32_const, 0); return!(b); end!(b)
                end
                push_byte_elem!(b, a, off, s)
                get_elem_bits!(b, at, stg)
                push_byte_shift!(b, off, s); emit!(b, :i64_shr_u)
                emit!(b, :i32_wrap_i64); emit!(b, :i32_const, 0xff); emit!(b, :i32_and)
            else
                push_byte_elem!(b, a, off, s)
                push_byte_elem!(b, a, off, s)
                get_elem_bits!(b, at, stg)
                emit!(b, :local_get, off); emit!(b, :i64_const, s); emit!(b, :i64_rem_u)
                emit!(b, :local_set, boff)
                replace_byte!(b, boff)
                bits_to_storage!(b, stg)
                emit!(b, :array_set, at)
            end
            return!(b)
            end!(b)
        end
        idx = add_local!(f, I64)
        for (id, st, at, stg, esz, stride, leaves) in leafmems
            a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
            emit!(b, :local_get, tid); emit!(b, :i32_const, id); emit!(b, :i32_eq)
            if!(b)
            emit!(b, :local_get, 1); emit!(b, :ref_cast, st)
            emit!(b, :struct_get, st, DATA_FIELD)
            emit!(b, :local_set, a)
            # the first array element of the element at the offset
            emit!(b, :local_get, off); emit!(b, :i64_const, esz); emit!(b, :i64_div_u)
            emit!(b, :i64_const, stride); emit!(b, :i64_mul)
            emit!(b, :local_set, idx)
            for (j, loff, n) in leaves
                emit!(b, :local_get, off); emit!(b, :i64_const, esz); emit!(b, :i64_rem_u)
                emit!(b, :i64_const, loff); emit!(b, :i64_sub)
                emit!(b, :local_set, boff)
                emit!(b, :local_get, boff); emit!(b, :i64_const, n); emit!(b, :i64_lt_u)
                if!(b)
                push_elem() = (emit!(b, :local_get, a); emit!(b, :local_get, idx);
                               emit!(b, :i64_const, j); emit!(b, :i64_add); emit!(b, :i32_wrap_i64))
                if kind === :load
                    push_elem(); get_elem_bits!(b, at, stg)
                    emit!(b, :local_get, boff); emit!(b, :i64_const, 8); emit!(b, :i64_mul)
                    emit!(b, :i64_shr_u)
                    emit!(b, :i32_wrap_i64); emit!(b, :i32_const, 0xff); emit!(b, :i32_and)
                else
                    push_elem(); push_elem(); get_elem_bits!(b, at, stg)
                    replace_byte!(b, boff)
                    bits_to_storage!(b, stg)
                    emit!(b, :array_set, at)
                end
                return!(b)
                end!(b)
            end
            # padding
            kind === :load && emit!(b, :i32_const, 0)
            return!(b)
            end!(b)
        end
        objs = Dict{Any,Int}()
        for (id, st, leaves) in objects
            emit!(b, :local_get, tid); emit!(b, :i32_const, id); emit!(b, :i32_eq)
            if!(b)
            object_byte_access!(b, f, kind, off, boff, st, leaves, objs, cgm.types.jlvalue)
            end!(b)
        end
        # an owner whose bytes are not addressable (a Ref, a memory of references or of
        # elements stored otherwise than as Julia lays them out)
        unreachable!(b)
        finish!(b)
    end
    for kind in (:loadowner, :storeowner)
        f = get(cgm.helpers, (:ptr, kind), nothing)
        f === nothing || finish_owner_helper!(cgm, f, kind, object_owners(cgm))
    end
    for stg in (F64, F32, I64, I32)
        f = get(cgm.helpers, (:ptr, (:view, stg)), nothing)
        f === nothing || finish_typed_view!(cgm, f, stg, byte_owners(cgm))
    end
    f = get(cgm.helpers, (:ptr, :copybytes), nothing)
    f === nothing || finish_copy_bytes!(cgm, f, byte_owners(cgm), leaf_memory_owners(cgm))
    for kind in (:load8, :load4, :store8, :store4)
        f = get(cgm.helpers, (:ptr, kind), nothing)
        f === nothing && continue
        finish_typed_ptr_helper!(cgm, f, kind, byte_owners(cgm), leaf_memory_owners(cgm))
    end
end

# the body of `jl_ptr_load_owner(address, owner) -> owner` or `jl_ptr_store_owner(address,
# owner, stored)`: the owner leaf of the pointer field of a mutable object whose address leaf
# is at `address`. Anywhere else an address is stored without its owner: the load gives null
# (a pointer that cannot be dereferenced) and the store does nothing.
function finish_owner_helper!(cgm::CGModule, f::Func, kind::Symbol, objects)
    b = Builder(cgm.mod, f)
    jl = cgm.types.jlvalue
    off = add_local!(f, I64)
    tid = add_local!(f, I32)
    objs = Dict{TypeRef,Int}()
    emit!(b, :local_get, 1); emit!(b, :ref_is_null)
    if!(b); unreachable!(b); end!(b)
    emit!(b, :local_get, 0)
    emit!(b, :local_get, 1)
    call!(b, object_hash_func!(cgm))
    emit!(b, :i64_extend_i32_u); emit!(b, :i64_const, 32); emit!(b, :i64_shl)
    emit!(b, :i64_sub)
    emit!(b, :local_set, off)
    emit!(b, :local_get, 1); emit!(b, :struct_get, jl, 0)
    emit!(b, :local_set, tid)
    for (id, st, leaves) in objects
        # (a store into a pointer in a box trapped at its address)
        ptrs = filter(lf -> lf.owner !== nothing && (kind === :loadowner || length(lf.steps) == 1), leaves)
        isempty(ptrs) && continue
        obj = get!(() -> add_local!(f, RefType(st, true)), objs, st)
        emit!(b, :local_get, tid); emit!(b, :i32_const, id); emit!(b, :i32_eq)
        if!(b)
        emit!(b, :local_get, 1); emit!(b, :ref_cast, st); emit!(b, :local_set, obj)
        for lf in ptrs
            steps = lf.steps::Vector{Tuple{TypeRef,Int}}
            emit!(b, :local_get, off); emit!(b, :i64_const, lf.off); emit!(b, :i64_eq)
            if!(b)
            if kind === :loadowner
                push_leaf_steps!(b, obj, [steps[1:end-1]; (steps[end][1], lf.owner)], nothing)
            else
                emit!(b, :local_get, obj); emit!(b, :local_get, 2)
                emit!(b, :struct_set, steps[end][1], lf.owner)
            end
            return!(b)
            end!(b)
        end
        end!(b)
    end
    kind === :loadowner && emit!(b, :ref_null, jl)
    finish!(b)
end

# the body of `jl_ptr_copy_bytes(o, off, bytes, j, n, back) -> i32` (`Runtime.copy_element_bytes`),
# by the type id of `o`: of a memory stored in the byte array, one `array.copy`; of a memory of
# elements stored as Julia lays them out (`owners`) or as their leaves (`leafmems`), a loop over
# the elements, each leaf's bits stored as bytes into the array of `bytes` (or read from it)
function finish_copy_bytes!(cgm::CGModule, f::Func, owners, leafmems)
    ts = cgm.types
    bt = array_type!(ts, I8)
    b = Builder(cgm.mod, f)
    barr = add_local!(f, RefType(bt, true))
    blen, base, bits = add_local!(f, I64), add_local!(f, I64), add_local!(f, I64)
    tid, i, e, p = add_local!(f, I32), add_local!(f, I32), add_local!(f, I32), add_local!(f, I32)
    arrays = Dict{TypeRef,Int}()
    fail!() = (if!(b); emit!(b, :i32_const, 0); return!(b); end!(b))
    push32!(k) = (emit!(b, :local_get, k); emit!(b, :i32_wrap_i64))
    # the array of the bytes, holding the bytes j to j + n
    emit!(b, :local_get, 0); emit!(b, :ref_is_null); fail!()
    emit!(b, :local_get, 2); call!(b, ptr_byte_helper!(cgm, :view))
    emit!(b, :local_set, blen); emit!(b, :local_set, base); emit!(b, :local_set, barr)
    emit!(b, :local_get, barr); emit!(b, :ref_is_null); fail!()
    emit!(b, :local_get, 3); emit!(b, :local_get, 4); emit!(b, :i64_add)
    emit!(b, :local_get, blen); emit!(b, :i64_gt_u); fail!()
    emit!(b, :local_get, 0); emit!(b, :struct_get, ts.jlvalue, 0); emit!(b, :local_set, tid)
    # (struct type, array type, storage, element size, array elements per element, leaves as
    # (index among those, byte offset, byte size), type ids)
    kinds = [[(st, at, stg, storage_bytes(stg), 1, [(0, 0, storage_bytes(stg))], ids) for ((st, at, stg), ids) in owners];
             [(st, at, stg, esz, stride, leaves, (id,)) for (id, st, at, stg, esz, stride, leaves) in leafmems]]
    for (st, at, stg, esz, stride, leaves, ids) in kinds
        a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
        push_tid_in!(b, tid, ids)
        if!(b)
        emit!(b, :local_get, 0); emit!(b, :ref_cast, st); emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :local_set, a)
        # whole elements, within the memory
        if esz > 1
            emit!(b, :local_get, 1); emit!(b, :local_get, 4); emit!(b, :i64_or)
            emit!(b, :i64_const, esz); emit!(b, :i64_rem_u); emit!(b, :i64_const, 0); emit!(b, :i64_ne); fail!()
        end
        emit!(b, :local_get, 1); emit!(b, :local_get, 4); emit!(b, :i64_add)
        emit!(b, :local_get, a); emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
        stride != 1 && (emit!(b, :i64_const, stride); emit!(b, :i64_div_u))
        esz != 1 && (emit!(b, :i64_const, esz); emit!(b, :i64_mul))
        emit!(b, :i64_gt_u); fail!()
        if at == bt
            # bytes: one copy, which may overlap (a String and the Memory sharing its bytes)
            emit!(b, :local_get, 5)
            if!(b)
            emit!(b, :local_get, a); push32!(1); emit!(b, :local_get, barr); push32!(3); push32!(4)
            emit!(b, :array_copy, bt, bt)
            else!(b)
            emit!(b, :local_get, barr); push32!(3); emit!(b, :local_get, a); push32!(1); push32!(4)
            emit!(b, :array_copy, bt, bt)
            end!(b)
            emit!(b, :i32_const, 1); return!(b)
            end!(b)
            continue
        end
        # the array elements from i to e, the bytes from p
        emit!(b, :local_get, 1); emit!(b, :i64_const, esz); emit!(b, :i64_div_u); emit!(b, :i32_wrap_i64)
        stride != 1 && (emit!(b, :i32_const, stride); emit!(b, :i32_mul))
        emit!(b, :local_set, i)
        emit!(b, :local_get, 1); emit!(b, :local_get, 4); emit!(b, :i64_add)
        emit!(b, :i64_const, esz); emit!(b, :i64_div_u); emit!(b, :i32_wrap_i64)
        stride != 1 && (emit!(b, :i32_const, stride); emit!(b, :i32_mul))
        emit!(b, :local_set, e)
        push32!(3); emit!(b, :local_set, p)
        padded = sum(last, leaves) < esz
        emit!(b, :local_get, 5)
        if!(b)
        for back in (true, false)
            back || else!(b)
            block!(b); loop!(b)
            emit!(b, :local_get, i); emit!(b, :local_get, e); emit!(b, :i32_ge_u); br_if!(b, 1)
            if !back && padded
                emit!(b, :local_get, barr); emit!(b, :local_get, p); emit!(b, :i32_const, 0)
                emit!(b, :i32_const, esz); emit!(b, :array_fill, bt)
            end
            for (k, loff, nb) in leaves
                push_byte!(t) = (emit!(b, :local_get, barr); emit!(b, :local_get, p);
                                 emit!(b, :i32_const, loff + t); emit!(b, :i32_add))
                push_elem!() = (emit!(b, :local_get, a); emit!(b, :local_get, i);
                                k != 0 && (emit!(b, :i32_const, k); emit!(b, :i32_add)))
                if back
                    # the leaf's bits from its bytes, little-endian
                    push_elem!()
                    for t in 0:nb-1
                        push_byte!(t); emit!(b, :array_get_u, bt); emit!(b, :i64_extend_i32_u)
                        t > 0 && (emit!(b, :i64_const, 8t); emit!(b, :i64_shl); emit!(b, :i64_or))
                    end
                    bits_to_storage!(b, stg)
                    emit!(b, :array_set, at)
                else
                    push_elem!(); get_elem_bits!(b, at, stg); emit!(b, :local_set, bits)
                    for t in 0:nb-1
                        push_byte!(t)
                        emit!(b, :local_get, bits)
                        t > 0 && (emit!(b, :i64_const, 8t); emit!(b, :i64_shr_u))
                        emit!(b, :i32_wrap_i64)
                        emit!(b, :array_set, bt)
                    end
                end
            end
            emit!(b, :local_get, i); emit!(b, :i32_const, stride); emit!(b, :i32_add); emit!(b, :local_set, i)
            emit!(b, :local_get, p); emit!(b, :i32_const, esz); emit!(b, :i32_add); emit!(b, :local_set, p)
            br!(b, 0)
            end!(b); end!(b)
        end
        end!(b)
        emit!(b, :i32_const, 1); return!(b)
        end!(b)
    end
    emit!(b, :i32_const, 0)
    finish!(b)
end

# the body of `jl_ptr_load_bits{n}(address, owner) -> i64` or
# `jl_ptr_store_bits{n}(address, owner, bits)`, by the owner's type id:
# - an owner whose array elements are stored in `n` bytes (a memory of Float64, of Int32, of
#   ComplexF64, ...), at an offset aligned to one: a single `array.get`/`array.set`;
# - an owner of bytes (a string, a symbol, a memory of bytes), the `n` bytes within its array:
#   `n` byte accesses;
# - a memory of inline structs whose leaves are stored with a stride, a leaf of `n` bytes at the
#   offset: a single `array.get`/`array.set`;
# - otherwise byte by byte through the byte helpers (misaligned, across elements or leaves,
#   objects' fields, the NUL past a string's end, the traps of unaddressable owners).
function finish_typed_ptr_helper!(cgm::CGModule, f::Func, kind::Symbol, owners, leafmems)
    n = kind in (:load8, :store8) ? 8 : 4
    load = kind in (:load8, :load4)
    b = Builder(cgm.mod, f)
    off = add_local!(f, I64)
    tid = add_local!(f, I32)
    idx = add_local!(f, I64)
    arrays = Dict{TypeRef,Int}()
    emit!(b, :local_get, 1); emit!(b, :ref_is_null)
    if!(b); unreachable!(b); end!(b)
    emit!(b, :local_get, 0)
    emit!(b, :local_get, 1)
    call!(b, object_hash_func!(cgm))
    emit!(b, :i64_extend_i32_u); emit!(b, :i64_const, 32); emit!(b, :i64_shl)
    emit!(b, :i64_sub)
    emit!(b, :local_set, off)
    emit!(b, :local_get, 1); emit!(b, :struct_get, cgm.types.jlvalue, 0)
    emit!(b, :local_set, tid)
    for ((st, at, stg), ids) in owners
        storage_bytes(stg) == n || continue
        a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
        push_tid_in!(b, tid, ids)
        emit!(b, :local_get, off); emit!(b, :i64_const, n - 1); emit!(b, :i64_and); emit!(b, :i64_eqz)
        emit!(b, :i32_and)
        if!(b)
        emit!(b, :local_get, 1); emit!(b, :ref_cast, st)
        emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :local_set, a)
        push_byte_elem!(b, a, off, n)
        if load
            get_elem_bits!(b, at, stg)
        else
            emit!(b, :local_get, 2); bits_to_storage!(b, stg)
            emit!(b, :array_set, at)
        end
        return!(b)
        end!(b)
    end
    # owners of bytes (strings, symbols, memories of bytes): the n bytes of their byte array,
    # when within it (the NUL past a string's end, and the rest, below), with no calls
    rem = add_local!(f, I64)
    for ((st, at, stg), ids) in owners
        stg === I8 || continue
        a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
        push_tid_in!(b, tid, ids)
        if!(b)
        emit!(b, :local_get, 1); emit!(b, :ref_cast, st)
        emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :local_tee, a)
        emit!(b, :array_len); emit!(b, :i64_extend_i32_u); emit!(b, :local_set, rem)
        # off < len and len - off >= n
        emit!(b, :local_get, off); emit!(b, :local_get, rem); emit!(b, :i64_lt_u)
        emit!(b, :local_get, rem); emit!(b, :local_get, off); emit!(b, :i64_sub)
        emit!(b, :i64_const, n); emit!(b, :i64_ge_u)
        emit!(b, :i32_and)
        if!(b)
        if load
            emit!(b, :i64_const, 0); emit!(b, :local_set, idx)
            for j in 0:n-1
                emit!(b, :local_get, a)
                emit!(b, :local_get, off); emit!(b, :i32_wrap_i64)
                j > 0 && (emit!(b, :i32_const, j); emit!(b, :i32_add))
                emit!(b, :array_get_u, at)
                emit!(b, :i64_extend_i32_u)
                j > 0 && (emit!(b, :i64_const, 8j); emit!(b, :i64_shl))
                emit!(b, :local_get, idx); emit!(b, :i64_or); emit!(b, :local_set, idx)
            end
            emit!(b, :local_get, idx)
        else
            for j in 0:n-1
                emit!(b, :local_get, a)
                emit!(b, :local_get, off); emit!(b, :i32_wrap_i64)
                j > 0 && (emit!(b, :i32_const, j); emit!(b, :i32_add))
                emit!(b, :local_get, 2)
                j > 0 && (emit!(b, :i64_const, 8j); emit!(b, :i64_shr_u))
                emit!(b, :i32_wrap_i64)
                emit!(b, :array_set, at)
            end
        end
        return!(b)
        end!(b)
        end!(b)
    end
    # memories of inline structs whose leaves are stored with a stride: a leaf of n bytes at the
    # offset (the type id tested first, then the offset in the element once)
    for (id, st, at, stg, esz, stride, leaves) in leafmems
        storage_bytes(stg) == n || continue
        cands = [(j, loff) for (j, loff, ln) in leaves if ln == n]
        isempty(cands) && continue
        a = get!(() -> add_local!(f, RefType(at, true)), arrays, at)
        emit!(b, :local_get, tid); emit!(b, :i32_const, id); emit!(b, :i32_eq)
        if!(b)
        emit!(b, :local_get, off); emit!(b, :i64_const, esz); emit!(b, :i64_rem_u); emit!(b, :local_set, rem)
        for (j, loff) in cands
            emit!(b, :local_get, rem); emit!(b, :i64_const, loff); emit!(b, :i64_eq)
            if!(b)
            emit!(b, :local_get, 1); emit!(b, :ref_cast, st)
            emit!(b, :struct_get, st, DATA_FIELD)
            emit!(b, :local_set, a)
            emit!(b, :local_get, a)
            emit!(b, :local_get, off); emit!(b, :i64_const, esz); emit!(b, :i64_div_u)
            emit!(b, :i64_const, stride); emit!(b, :i64_mul)
            emit!(b, :i64_const, j); emit!(b, :i64_add); emit!(b, :i32_wrap_i64)
            if load
                get_elem_bits!(b, at, stg)
            else
                emit!(b, :local_get, 2); bits_to_storage!(b, stg)
                emit!(b, :array_set, at)
            end
            return!(b)
            end!(b)
        end
        end!(b)
    end
    # otherwise, byte by byte
    if load
        loadb = cgm.helpers[(:ptr, :load)]
        emit!(b, :i64_const, 0); emit!(b, :local_set, idx)
        for j in 0:n-1
            emit!(b, :local_get, 0); emit!(b, :i64_const, j); emit!(b, :i64_add)
            emit!(b, :local_get, 1)
            call!(b, loadb)
            emit!(b, :i64_extend_i32_u)
            j > 0 && (emit!(b, :i64_const, 8j); emit!(b, :i64_shl))
            emit!(b, :local_get, idx); emit!(b, :i64_or); emit!(b, :local_set, idx)
        end
        emit!(b, :local_get, idx)
    else
        storeb = cgm.helpers[(:ptr, :store)]
        for j in 0:n-1
            emit!(b, :local_get, 0); emit!(b, :i64_const, j); emit!(b, :i64_add)
            emit!(b, :local_get, 1)
            emit!(b, :local_get, 2)
            j > 0 && (emit!(b, :i64_const, 8j); emit!(b, :i64_shr_u))
            emit!(b, :i32_wrap_i64)
            call!(b, storeb)
        end
    end
    finish!(b)
end

## typed views

# The typed view of an owner: for a pointer without static origin into a memory whose
# elements are stored as `stg` laid out as Julia lays them out (a memory of Float64, of
# ComplexF64, of Int32, ...), the array, the owner's base address and the array's length in
# bytes, kept in locals per owner local and storage. An aligned access of a whole element in
# the view is then one array access, with no call; others go through the helpers.

# the storage of a view for a load or store of a value of the primitive type `P`
view_storage(@nospecialize(P)) = P === Float64 ? F64 : P === Float32 ? F32 :
    (P === Int64 || P === UInt64) ? I64 : (P === Int32 || P === UInt32) ? I32 : nothing

# the locals (array, base, len) of the typed view of storage `stg` of the owner local `owner`:
# made at function entry for a pointer argument (`bind_ptr_views!`), else refreshed
# (`jl_ptr_view_<stg>`) when the owner differs from the one they were made for (as `byte_view!`)
function typed_view!(fc::FnCtx, owner::Int, stg)
    ts = fc.cgm.types
    at = array_type!(ts, stg)
    cown, arr, base, len = get!(fc.typedviews, (owner, stg)) do
        (new_local!(fc, jlvalue_ref(ts)), new_local!(fc, RefType(at, true)),
         new_local!(fc, I64), new_local!(fc, I64))
    end
    if cown < 0
        # a pointer argument's view: made at function entry, once an access uses it
        cown == -1 && (fc.typedviews[(owner, stg)] = (-2, arr, base, len))
        return (arr, base, len)
    end
    emit!(fc.b, :local_get, owner); emit!(fc.b, :local_get, cown); emit!(fc.b, :ref_eq)
    emit!(fc.b, :i32_eqz)
    if!(fc.b)
    emit!(fc.b, :local_get, owner)
    call!(fc.b, ptr_byte_helper!(fc.cgm, (:view, stg)))
    emit!(fc.b, :local_set, len); emit!(fc.b, :local_set, base); emit!(fc.b, :local_set, arr)
    emit!(fc.b, :local_get, owner); emit!(fc.b, :local_set, cown)
    end!(fc.b)
    return (arr, base, len)
end

# with the view refreshed: the locals (array, byte offset) and on the stack whether the
# access of an element at `b + off` is in the view and aligned (an i32)
function typed_view_offset!(fc::FnCtx, p::CGVal, b::Int, off::Int, stg)
    arr, base, len = typed_view!(fc, ptr_owner(p)::Int, stg)
    n = storage_bytes(stg)
    boff = new_local!(fc, I64)
    emit!(fc.b, :local_get, b)
    off != 0 && (emit!(fc.b, :i64_const, off); emit!(fc.b, :i64_add))
    emit!(fc.b, :local_get, base); emit!(fc.b, :i64_sub)
    emit!(fc.b, :local_tee, boff)
    emit!(fc.b, :local_get, len); emit!(fc.b, :i64_lt_u)
    emit!(fc.b, :local_get, boff); emit!(fc.b, :i64_const, n - 1); emit!(fc.b, :i64_and); emit!(fc.b, :i64_eqz)
    emit!(fc.b, :i32_and)
    return (arr, boff)
end

# the body of `jl_ptr_view_<stg>(owner) -> (array, base, len)`: of the owners whose bytes are
# an array of `stg` elements laid out as Julia lays them out (a memory of Float64, of
# ComplexF64, ...), the array, the base address and the array's length in bytes; of others, a
# null array and length 0
function finish_typed_view!(cgm::CGModule, f::Func, stg, owners)
    ts = cgm.types
    at = array_type!(ts, stg)
    n = storage_bytes(stg)
    b = Builder(cgm.mod, f)
    tid = add_local!(f, I32)
    arr = add_local!(f, RefType(at, true))
    emit!(b, :local_get, 0); emit!(b, :ref_is_null)
    if!(b); emit!(b, :ref_null, at); emit!(b, :i64_const, 0); emit!(b, :i64_const, 0); return!(b); end!(b)
    emit!(b, :local_get, 0); emit!(b, :struct_get, ts.jlvalue, 0); emit!(b, :local_set, tid)
    for ((st, a, s), ids) in owners
        (a == at && s === stg) || continue
        push_tid_in!(b, tid, ids)
        if!(b)
        emit!(b, :local_get, 0); emit!(b, :ref_cast, st)
        emit!(b, :struct_get, st, DATA_FIELD)
        emit!(b, :local_tee, arr)
        emit!(b, :local_get, 0); call!(b, object_hash_func!(cgm))
        emit!(b, :i64_extend_i32_u); emit!(b, :i64_const, 32); emit!(b, :i64_shl)
        emit!(b, :local_get, arr); emit!(b, :array_len); emit!(b, :i64_extend_i32_u)
        emit!(b, :i64_const, n); emit!(b, :i64_mul)
        return!(b)
        end!(b)
    end
    emit!(b, :ref_null, at); emit!(b, :i64_const, 0); emit!(b, :i64_const, 0)
    finish!(b)
end

# The typed views of the pointer arguments of the function (of `Ptr{Float64}`, `Ptr{Int32}`,
# ...): their locals now (marked -1: not used yet), their making at function entry once the
# body is emitted, for the views an access used (marked -2; `entry_ptr_views!`). An argument's
# owner local is never assigned, and pointers moved by arithmetic keep it, so a view made at
# entry dominates every access through them and needs no check of the owner.
function bind_ptr_views!(fc::FnCtx)
    ts = fc.cgm.types
    for a in fc.args
        is_ptr_type(a.typ) && a.typ isa DataType && a.typ <: Ptr || continue
        stg = view_storage(eltype(a.typ))
        stg === nothing && continue
        owner = a.leaves[2]
        owner isa Int || continue
        at = array_type!(ts, stg)
        fc.typedviews[(owner, stg)] = (-1, new_local!(fc, RefType(at, true)), new_local!(fc, I64), new_local!(fc, I64))
    end
end

# the making of the used views of pointer arguments, prepended to the function's body
function entry_ptr_views!(fc::FnCtx)
    insts = Inst[]
    for ((owner, stg), (cown, arr, base, len)) in fc.typedviews
        cown == -2 || continue
        append!(insts, (Inst(:local_get, owner), Inst(:call, ptr_byte_helper!(fc.cgm, (:view, stg))),
                        Inst(:local_set, len), Inst(:local_set, base), Inst(:local_set, arr)))
    end
    isempty(insts) || prepend!(fc.b.func.body, insts)
end
