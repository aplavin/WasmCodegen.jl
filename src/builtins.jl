# Builtin functions (`Core.Builtin`s): object construction and access, identity, type
# tests, memory.

## construction

"""
    emit_new!(fc, T, args) -> CGVal

A new object of type `T` with the fields `args` (fewer than the fields of `T` leaves
the rest undefined).
"""
function emit_new!(fc::FnCtx, @nospecialize(T), args::Vector{CGVal})
    l = layout(fc, T)
    l.kind === Ghost && return ghost(T, something(ghost_value(T)))
    if l.kind === Inline
        leaves = LeafVal[]
        for i in 1:fieldcount(T)
            FT = fieldtype(T, i)
            if i <= length(args)
                v = convert_repr(fc, args[i], FT)
                v.kind === Bottom && return v
                append!(leaves, v.leaves)
            else
                append!(leaves, unset_field(fc, FT).leaves)
            end
        end
        return CGVal(T, Inline, leaves)
    end
    is_memory_type(T) && unsupported("`new` of ", T)
    l.elements !== nothing && return new_tuple_array!(fc, T, args)
    # an object: the header, then the fields
    ts = fc.cgm.types
    emit!(fc.b, :i32_const, typeid!(ts, T))
    emit!(fc.b, :i32_const, 0)
    for i in 1:fieldcount(T)
        FT = fieldtype(T, i)
        if i <= length(args)
            v = convert_repr(fc, args[i], FT)
            v.kind === Bottom && return v
            push_val!(fc, v)
        else
            push_val!(fc, unset_field(fc, FT))
        end
    end
    emit!(fc.b, :struct_new, l.wtype)
    return pop_val!(fc, T)
end

# a field of type `FT` `new` is not given: natively its zero bits where that is a value
# (`zero_defined`), else undefined
unset_field(fc::FnCtx, @nospecialize(FT)) =
    zero_defined(FT) ? convert_repr(fc, const_value(fc, zero_bits(FT)), FT) : undef_val(fc, FT)

"""
    make_tuple(fc, T, vals) -> CGVal

The tuple of type `T` (concrete or not) of the values `vals`.
"""
function make_tuple(fc::FnCtx, @nospecialize(T), vals::Vector{CGVal})
    l = layout(fc, T)
    l.kind === Boxed && l.elements !== nothing && return new_tuple_array!(fc, T, vals)
    if !isconcretetype(T) && !is_inline_tuple(T)
        # the concrete tuple type of the values (of a constant, its type: a type object's kind)
        S = Tuple{(isconstant(v) && !isconcretetype(v.typ) ? typeof(constant_value(v)) : v.typ for v in vals)...}
        isconcretetype(S) && return emit_new!(fc, S, vals)
        Base.has_free_typevars(S) && unsupported("a tuple of abstract type ", S)
        # of values whose types are known only at run time: natively `jl_f_tuple` makes the
        # tuple's type of theirs; here the module's concrete tuple type of them, found at run
        # time as for any tuple of unknown length as an object (`tuple_canon_func!`), else an
        # object of `Tuple` (`typeof` of it the closed world's error)
        return convert_repr(fc, new_tuple_array!(fc, Tuple, vals), T)
    end
    return emit_new!(fc, T, vals)
end

"The elements of the tuple value `t` (of a tuple type of element types not concrete: by its type)."
function tuple_elements(fc::FnCtx, t::CGVal)
    T = t.typ
    (T isa DataType && T <: Tuple && !Base.isvatuple(T) && !Base.has_free_typevars(T)) ||
        unsupported("the elements of a tuple of type ", T)
    getfield_by_type(T) && return CGVal[get_field_any!(fc, t, i, fieldtype(T, i)) for i in 1:fieldcount(T)]
    isconcretetype(T) || is_inline_tuple(T) || unsupported("the elements of a tuple of type ", T)
    return CGVal[get_field(fc, t, i) for i in 1:fieldcount(T)]
end

## fields

function field_index(@nospecialize(T), f)
    if f isa Symbol
        i = Base.fieldindex(T, f, false)
        i == 0 && unsupported("the field ", f, " of ", T)
        return i
    end
    f isa Integer || unsupported("a field index ", f)
    return Int(f)
end

"""
The atomic operations on a field (`swapfield!`, `modifyfield!`, `replacefield!`,
`setfieldonce!`): with one thread, the reads and writes they are, in order (orderings do not
matter).
"""
function emit_atomic_field!(fc::FnCtx, @nospecialize(f), args::Vector{Any}, @nospecialize(typ))
    x, idx = args[1]::CGVal, args[2]::CGVal
    isconstant(idx) || unsupported(f, " of a field not known at compile time")
    i = field_index(x.typ, constant_value(idx))
    if f === Core.swapfield!
        old = get_field(fc, x, i)
        set_field!(fc, x, i, args[3])
        return old
    elseif f === Core.modifyfield!
        op, v = args[3]::CGVal, args[4]::CGVal
        isconstant(op) || unsupported("modifyfield! of a function not known at compile time")
        old = get_field(fc, x, i)
        new = call_runtime!(fc, constant_value(op), CGVal[old, v])
        set_field!(fc, x, i, new)
        return emit_new!(fc, typ, CGVal[old, new])
    elseif f === Core.replacefield!
        old = get_field(fc, x, i)
        success = emit_egal!(fc, old, args[3])
        push_val!(fc, success)
        if!(fc.b); set_field!(fc, x, i, args[4]); end!(fc.b)
        return emit_new!(fc, typ, CGVal[old, success])
    else
        # setfieldonce!: set if undefined
        undef = emit_isdefined!(fc, x, i)
        push_val!(fc, undef); emit!(fc.b, :i32_eqz)
        r = new_local!(fc, I32)
        emit!(fc.b, :local_tee, r)
        if!(fc.b); set_field!(fc, x, i, args[3]); end!(fc.b)
        emit!(fc.b, :local_get, r)
        return pop_val!(fc, Bool)
    end
end

"""Whether `f` names no field of the concrete type `T` (in code inference has not proven dead).
(Of a module, `getfield` with a Symbol is natively a global of the module.)"""
is_no_field(@nospecialize(T), @nospecialize(f)) =
    f isa Symbol && T isa DataType && isconcretetype(T) && T !== Module && Base.fieldindex(T, f, false) == 0

"A `FieldError`: the type `T` has no field `name`."
no_field!(fc::FnCtx, @nospecialize(T), name::Symbol) =
    throw_error!(fc, Runtime.throw_field_error, () -> convert_repr(fc, const_value(fc, T), Any), const_value(fc, name))

# whether no value of type `I` is the index of a field (an Int) or its name: natively a
# TypeError of the builtin
bad_field_index(@nospecialize(I)) = typeintersect(I, Union{Int,Symbol}) === Union{}

# The index `i` as an Int. (`convert_repr` gives no value for a type without Ints, having
# emitted `unreachable`: code using its result as an index would be emitted for nothing.)
function index_value(fc::FnCtx, i::CGVal)
    idx = convert_repr(fc, i, Int)
    idx.kind === Bottom && unsupported("an index of type ", i.typ)
    return idx
end

"The `TypeError` of the builtin `name` for the field index `i` (see `bad_field_index`)."
function field_index_error!(fc::FnCtx, name::Symbol, i::CGVal)
    expected = name === :getfield || name === :setfield! ? Union{Int,Symbol} : Symbol
    return throw_error!(fc, Runtime.throw_builtin_type_error, const_value(fc, name),
                        () -> convert_repr(fc, const_value(fc, expected), Any), () -> convert_repr(fc, i, Any))
end

"""
Whether a field of a value of type `T` is found by the value's type at run time: `T` is not
concrete and has no layout of fields of its own (abstract, a `Union`, a `UnionAll`, a tuple of
an element type not concrete, as `Tuple{Type, String}`; inline tuples, tuples of unknown length
and memories have theirs), where natively the `getfield` builtin finds it (see `get_field_any!`).
"""
getfield_by_type(@nospecialize(T)) =
    !isconcretetype(T) && T !== Union{} && !(T <: Tuple && (is_inline_tuple(T) || is_vararg_tuple(T))) &&
    !is_memory_type(T) && !is_memoryref_type(T)

"""
    get_field_any!(fc, x, f, typ) -> CGVal

The field `f` (a constant name or index) of the value `x`, whose type is not concrete
(`getfield_by_type`), of the inferred type `typ`: the module's case for the type of `x` at run
time (`getfield_any_func!`), as natively the `getfield` builtin, with its errors.
"""
function get_field_any!(fc::FnCtx, x::CGVal, @nospecialize(f), @nospecialize(typ))
    # (natively another index is a TypeError: `getfield` takes an `Int` or a `Symbol`)
    (f isa Symbol || f isa Int) || unsupported("a field index of type ", typeof(f))
    h = getfield_any_func!(fc.cgm, x.typ, f)
    push_val!(fc, convert_repr(fc, x, Any))
    call!(fc.b, h)
    v = pop_val!(fc, Any)
    typ === Union{} && (unreachable!(fc.b); return bottom())
    return convert_repr(fc, v, typ)
end

"""
    get_field(fc, x, i) -> CGVal

The field `i` (constant) of the value `x`.
"""
function get_field(fc::FnCtx, x::CGVal, i::Int)
    T = x.typ
    l = layout(fc, T)
    if isconstant(x) && (!ismutable(constant_value(x)) || constant_value(x) isa Type) &&
       1 <= i <= Core.nfields(constant_value(x))
        # (a type's fields are fixed once it is made; an index out of them is the BoundsError below)
        return const_value(fc, getfield(constant_value(x), i))
    end
    # an index out of a type's fields (known at compile time): a BoundsError, as natively
    # (`fieldcount`'s ArgumentError: a type without a definite number of fields)
    nfields = try
        fieldcount(T)
    catch err
        err isa ArgumentError || rethrow()
        nothing
    end
    # (and below 1, of a type of fields not known at compile time: a tuple of unknown length)
    if (nfields !== nothing && !(1 <= i <= nfields)) || i < 1
        return throw_error!(fc, Runtime.throw_bounds_error, () -> convert_repr(fc, x, Any),
                            const_value(fc, i))
    end
    FT = fieldtype(T, i)
    if l.kind === Inline
        if is_memoryref_type(T)
            i == 2 && return CGVal(FT, Boxed, LeafVal[x.leaves[1]])
            return memoryref_ptr!(fc, x)
        end
        fl = layout(fc, FT)
        fl.kind === Ghost && return ghost(FT, something(ghost_value(FT)))
        v = CGVal(FT, fl.kind, x.leaves[l.fields[i]])
        check_field_defined!(fc, T, i, v)
        return v
    elseif l.kind === Boxed && l.elements !== nothing
        return tuple_array_get!(fc, x, const_value(fc, i))
    elseif l.kind === Boxed && !isempty(l.fields)
        fl = layout(fc, FT)
        fl.kind === Ghost && return ghost(FT, something(ghost_value(FT)))
        fields = (typedef(fc.cgm.mod, l.wtype).comp::StructType).fields
        tmp = materialize!(fc, x)
        for w in l.fields[i]
            push_leaf!(fc, tmp)
            emit!(fc.b, fields[w].storage isa PackedType ? :struct_get_u : :struct_get, l.wtype, w - 1)
        end
        v = pop_val!(fc, FT)
        check_field_defined!(fc, T, i, v)
        return v
    elseif T === Core.TypeName && fieldname(T, i) === :name
        push_val!(fc, x)
        emit!(fc.b, :struct_get, l.wtype, HEADER_FIELDS)
        return pop_val!(fc, Symbol)
    elseif is_memory_type(T)
        name = fieldname(T, i)
        name === :ptr && return memory_ptr!(fc, x, FT)
        name === :length || unsupported("the field ", name, " of ", T)
        ml = memory_layout(fc.cgm.types, memory_eltype(T))
        push_memory_array!(fc, x)
        emit!(fc.b, :array_len)
        if ml.stride != 1
            emit!(fc.b, :i32_const, ml.stride)
            emit!(fc.b, :i32_div_u)
        end
        emit!(fc.b, :i64_extend_i32_u)
        return pop_val!(fc, Int)
    else
        unsupported("a field of a value of type ", T)
    end
end

# whether the field `i` of `T` may be undefined: one constructors may leave out
maybe_undef_field(@nospecialize(T), i::Int) =
    T isa DataType && i > fieldcount(T) - T.name.n_uninitialized

"""
    undef_leaf(ts, FT) -> Union{Int,Nothing}

Of a field of declared type `FT`: the leaf whose null reference is the field undefined, as
natively its first pointer is (`jl_field_isdefined`, `undefref_check`: the field's own pointer,
or of an inline type, its first pointer, `first_ptr`); `nothing` where natively the field is
always defined (no pointers: an isbits value or union). By the field's layout here: a value
stored as one reference (an object), or of an inline value, its first leaf that is a reference
when defined (a tuple with union elements, natively a pointer, is inline here, its union
elements boxed).
"""
function undef_leaf(ts::Types, @nospecialize(FT))
    # (stored inline natively without pointers, though some are objects here: large isbits tuples)
    FT isa DataType && isconcretetype(FT) && Base.allocatedinline(FT) && Base.datatype_pointerfree(FT) &&
        return nothing
    l = layout(ts, FT)
    l.kind === Boxed && return 1            # one reference here (null if unset)
    l.kind === Inline || return nothing     # (a singleton: no leaves)
    is_memoryref_type(FT) && return 1       # (its memory: the address is an offset)
    FT isa DataType || return nothing       # (an isbits union)
    for j in 1:length(FT.types)
        P = fieldtype(FT, j)
        # (a union element of a tuple with union elements: boxed here)
        k = P isa Union && is_union_tuple(FT) ? 1 : undef_leaf(ts, P)
        k === nothing || return first(l.fields[j]) - 1 + k
    end
    return nothing
end

# reading the field `i` of `T`, `v`, where constructors may leave it out: an UndefRefError if
# it is undefined (its `undef_leaf` null), as natively
function check_field_defined!(fc::FnCtx, @nospecialize(T), i::Int, v::CGVal)
    maybe_undef_field(T, i) || return
    FT = fieldtype(T, i)
    zero_defined(FT) && return
    k = undef_leaf(fc.cgm.types, FT)
    # (of a field natively a pointer but stored here without a reference, `Tuple{Type{Int}}`,
    # an undefined one cannot be told: read as its value, where natively an UndefRefError;
    # its `isdefined` is refused, `emit_isdefined!`)
    (k === nothing || v.kind === Ghost || v.kind === Bottom) && return
    push_leaf!(fc, v.leaves[k]); emit!(fc.b, :ref_is_null)
    if!(fc.b); throw_error!(fc, Runtime.throw_undefref_error); end!(fc.b)
end

# a leaf holding `x`'s reference (its local, or a new local for a constant)
function materialize!(fc::FnCtx, x::CGVal)
    leaf = only(x.leaves)
    leaf isa Int && return leaf
    push_leaf!(fc, leaf)
    tmp = new_local!(fc, layout(fc, x.typ).leaves[1].type)
    emit!(fc.b, :local_set, tmp)
    return tmp
end

function set_field!(fc::FnCtx, x::CGVal, i::Int, v::CGVal)
    T = x.typ
    l = layout(fc, T)
    (l.kind === Boxed && !isempty(l.fields) && ismutabletype(T)) ||
        unsupported("setfield! of a value of type ", T)
    FT = fieldtype(T, i)
    v = convert_repr(fc, v, FT)
    v.kind === Bottom && return v
    tmp = materialize!(fc, x)
    for (w, leaf) in zip(l.fields[i], v.leaves)
        push_leaf!(fc, tmp)
        push_leaf!(fc, leaf)
        emit!(fc.b, :struct_set, l.wtype, w - 1)
    end
    return v
end

## builtins

"""
    emit_builtin!(fc, f, args, typ) -> Union{Nothing,CGVal,MultiVal}

Emit a call of the builtin function `f`.
"""
function emit_builtin!(fc::FnCtx, f::Core.Builtin, args::Vector{Any}, @nospecialize(typ))
    if f === Core.getfield
        x = args[1]
        idx = args[2]
        if x isa MultiVal
            (idx isa CGVal && isconstant(idx)) || unsupported("a dynamic index into results")
            return x.vals[constant_value(idx)]
        end
        x = x::CGVal
        if bad_field_index(idx.typ)
            # (an ordering is checked first natively; of a module, the error is `getglobal`'s)
            (length(args) == 2 || (length(args) == 3 && args[3] isa CGVal && args[3].typ === Bool)) ||
                unsupported("getfield with an ordering and a field of type ", idx.typ)
            typeintersect(x.typ, Module) === Union{} && return field_index_error!(fc, :getfield, idx)
            x.typ === Module && return field_index_error!(fc, :getglobal, idx)
            return throw_error!(fc, Runtime.throw_getfield_index_error,
                                () -> convert_repr(fc, x, Any), () -> convert_repr(fc, idx, Any))
        end
        if isconstant(x) && isconstant(idx) && constant_value(x) isa Type &&
           constant_value(idx) isa Union{Symbol,Int} && isdefined(constant_value(x), constant_value(idx))
            # a field of a type (fixed once the type is made; a value of type Type{X}); one it
            # has not is the error below, at run time
            return const_value(fc, getfield(constant_value(x), constant_value(idx)))
        end
        if isconstant(x) && isconstant(idx) && constant_value(x) isa Module && constant_value(idx) isa Symbol
            # (of a module: its global, as natively)
            return operand(fc, GlobalRef(constant_value(x), constant_value(idx)))
        end
        if isconstant(idx) && constant_value(idx) isa Symbol && x.typ <: Tuple && x.typ !== Union{} &&
           !isconcretetype(x.typ)
            # (no field of a tuple has a name: natively a FieldError of the value's type, here by
            # its type, as for a value whose type is not concrete)
            return get_field_any!(fc, x, constant_value(idx), typ)
        end
        if getfield_by_type(x.typ)
            # (an ordering argument: natively checked against the field's atomicity)
            (length(args) == 2 || (length(args) == 3 && args[3] isa CGVal && args[3].typ === Bool)) ||
                unsupported("getfield with an ordering of a value of type ", x.typ)
            isconstant(idx) && return get_field_any!(fc, x, constant_value(idx), typ)
        end
        if isconstant(idx)
            is_no_field(x.typ, constant_value(idx)) && return no_field!(fc, x.typ, constant_value(idx))
            return get_field(fc, x, field_index(x.typ, constant_value(idx)))
        end
        # (the last argument, after an ordering or not: the boundscheck)
        bc = args[end]
        checked = !(length(args) > 2 && bc isa CGVal && isconstant(bc) && constant_value(bc) === false)
        return get_field_dynamic(fc, x, idx, typ; checked)
    elseif f === Core.setfield!
        x, idx, v = args[1], args[2], args[3]
        T = x.typ
        # (the errors of the C runtime, in its order: an immutable value, the index, a const field;
        # an ordering is checked before them)
        ordered() = length(args) == 3 || unsupported("setfield! with an ordering, of a value of type ", T)
        T === Module && ordered() &&
            return throw_error!(fc, Runtime.throw_error_message, const_value(fc, "cannot assign variables in other modules"))
        T isa DataType && isconcretetype(T) && !ismutabletype(T) && ordered() &&
            return throw_error!(fc, Runtime.throw_error_message,
                                const_value(fc, string("setfield!: immutable struct of type ", T.name.name, " cannot be changed")))
        # (of a value whose type is not known, natively the errors above may come first)
        if bad_field_index(idx.typ)
            (T isa DataType && isconcretetype(T) && ordered()) ||
                unsupported("setfield! with a field of type ", idx.typ, " of a value of type ", T)
            return field_index_error!(fc, :setfield!, idx)
        end
        isconstant(idx) || unsupported("setfield! with a field not known at compile time")
        is_no_field(T, constant_value(idx)) && return no_field!(fc, T, constant_value(idx))
        i = field_index(T, constant_value(idx))
        T isa DataType && isconcretetype(T) && isconst(T, i) && ordered() &&
            return throw_error!(fc, Runtime.throw_error_message,
                                const_value(fc, string("setfield!: const field .", fieldname(T, i), " of type ", T.name.name, " cannot be changed")))
        return set_field!(fc, x, i, v)
    elseif f === Core.swapfield! || f === Core.modifyfield! || f === Core.replacefield! ||
           (isdefined(Core, :setfieldonce!) && f === Core.setfieldonce!)
        return emit_atomic_field!(fc, f, args, typ)
    elseif f === Core.isdefined
        x, idx = args[1], args[2]
        if bad_field_index(idx.typ)
            length(args) == 2 || unsupported("isdefined with an ordering and a field of type ", idx.typ)
            return field_index_error!(fc, :isdefined, idx)
        end
        isconstant(idx) || return isdefined_dynamic!(fc, x, idx)
        is_no_field(x.typ, constant_value(idx)) && return const_value(fc, false)
        return emit_isdefined!(fc, x, field_index(x.typ, constant_value(idx)))
    elseif f === Core.:(===)
        return emit_egal!(fc, args[1], args[2])
    elseif f === Core.:(<:)
        return emit_subtype!(fc, args[1]::CGVal, args[2]::CGVal)
    elseif f === Core._svec_len
        x = args[1]::CGVal
        isconstant(x) && return const_value(fc, length(constant_value(x)))
        l = layout(fc, Core.SimpleVector)
        push_val!(fc, x)
        emit!(fc.b, :struct_get, l.wtype, DATA_FIELD)
        emit!(fc.b, :array_len)
        emit!(fc.b, :i64_extend_i32_u)
        return pop_val!(fc, Int)
    elseif f === Core._svec_ref
        x, i = args[1]::CGVal, args[2]::CGVal
        isconstant(x) && isconstant(i) && return const_value(fc, constant_value(x)[constant_value(i)])
        return tuple_array_get!(fc, x, i)
    elseif f === Core.svec
        return new_tuple_array!(fc, Core.SimpleVector, CGVal[a for a in args])
    elseif f === Core.isa
        T = args[2]
        isconstant(T) || return isa_types!(fc, args[1], T)
        return emit_isa!(fc, args[1], constant_value(T))
    elseif f === Core.typeassert
        T = args[2]
        t = isconstant(T) ? emit_isa!(fc, args[1], constant_value(T)) : isa_types!(fc, args[1], T; f=:typeassert)
        if !(isconstant(t) && constant_value(t))
            push_val!(fc, t)
            emit!(fc.b, :i32_eqz)
            if!(fc.b)
            throw_error!(fc, Runtime.throw_type_error, () -> convert_repr(fc, T, Any),
                         () -> convert_repr(fc, args[1], Any))
            end!(fc.b)
        end
        return convert_repr(fc, args[1], typ)
    elseif f === Core.typeof
        return emit_typeof!(fc, args[1]::CGVal, typ)
    elseif f === Core.tuple
        return make_tuple(fc, typ, CGVal[a for a in args])
    elseif f === Core.ifelse
        return emit_ifelse!(fc, args[1], args[2], args[3], typ)
    elseif f === Core.throw
        return emit_throw!(fc, args[1])
    elseif f === Core.throw_methoderror
        vals = CGVal[a for a in args[2:end]]
        # (the arguments' tuple; of values of types not known at compile time, a tuple of them
        # as `Any`s, as its type cannot be known either)
        argtuple() = all(v -> isconcretetype(v.typ), vals) ?
            make_tuple(fc, Tuple{Any[v.typ for v in vals]...}, vals) :
            new_tuple_array!(fc, Tuple{Vararg{Any}}, CGVal[convert_repr(fc, v, Any) for v in vals])
        return throw_error!(fc, Runtime.throw_method_error, () -> convert_repr(fc, args[1], Any),
                            () -> convert_repr(fc, argtuple(), Any))
    elseif f === Core.nfields
        x = args[1]::CGVal
        isconcretetype(x.typ) && return const_value(fc, fieldcount(x.typ))
        lx = layout(fc, x.typ)
        if lx.kind === Boxed && lx.elements !== nothing
            push_val!(fc, x)
            emit!(fc.b, :struct_get, lx.wtype, DATA_FIELD)
            emit_memory_length!(fc, lx.elements)
            emit!(fc.b, :i64_extend_i32_u)
            return pop_val!(fc, Int)
        end
        unsupported("nfields of a value of abstract type ", x.typ)
    elseif f === Core.sizeof
        x = args[1]::CGVal
        isconstant(x) && return const_value(fc, Core.sizeof(constant_value(x)))
        if x.typ === String || x.typ === Symbol
            push_val!(fc, x)
            emit!(fc.b, :struct_get, layout(fc, x.typ).wtype, DATA_FIELD)
            emit!(fc.b, :array_len)
            emit!(fc.b, :i64_extend_i32_u)
            return pop_val!(fc, Int)
        elseif is_memory_type(x.typ)
            n = get_field(fc, x, 1)
            push_val!(fc, n)
            # (the size of an element as natively: of an isbits union, with the byte of its
            # selector; of an atomic memory, with its lock or as a reference)
            emit!(fc.b, :i64_const, Core.sizeof(Core.memorynew(x.typ, 1)))
            emit!(fc.b, :i64_mul)
            return pop_val!(fc, Int)
        end
        isconcretetype(x.typ) && !is_memory_type(x.typ) && x.typ !== String &&
            return const_value(fc, Core.sizeof(x.typ))
        unsupported("sizeof of a value of type ", x.typ)
    elseif f === Core.compilerbarrier
        return args[2]
    elseif f === Core.donotdelete
        return ghost(Nothing, nothing)
    elseif f === Core.getglobal
        m, s = args[1], args[2]
        (isconstant(m) && isconstant(s)) || unsupported("getglobal of a binding not known at compile time")
        return operand(fc, GlobalRef(constant_value(m), constant_value(s)))
    elseif isdefined(Core, :isdefinedglobal) && f === getfield(Core, :isdefinedglobal)
        m, s = args[1], args[2]
        (isconstant(m) && isconstant(s)) || unsupported("isdefinedglobal of a binding not known at compile time")
        return isdefined_global!(fc, GlobalRef(constant_value(m), constant_value(s)))
    elseif f === Core.setglobal!
        m, s = args[1], args[2]
        (isconstant(m) && isconstant(s)) || unsupported("setglobal! of a binding not known at compile time")
        return set_global_var!(fc, GlobalRef(constant_value(m), constant_value(s)), args[3])
    elseif f === Core.memoryrefnew
        return outlined_memoryrefnew!(fc, args)
    elseif f === Core.memoryrefget
        return outlined_memoryrefget!(fc, args[1], args[3], typ)
    elseif f === Core.memoryrefset!
        return outlined_memoryrefset!(fc, args[1], args[2], args[4])
    elseif f === Core.memoryref_isassigned
        return outlined_isassigned!(fc, args[1], args[3])
    elseif f === Core.memoryrefoffset
        r = args[1]::CGVal
        # (a reference of a type not known at compile time, a box: unsupported, as for the other
        # builtins of memory references, `ref_eltype`)
        ref_eltype(r.typ)
        r = convert_repr(fc, r, r.typ)
        push_leaf!(fc, r.leaves[3])
        emit!(fc.b, :i32_const, 1)
        emit!(fc.b, :i32_add)
        emit!(fc.b, :i64_extend_i32_u)
        return pop_val!(fc, Int)
    elseif isdefined(Core, :memorynew) && f === getfield(Core, :memorynew)
        (args[1] isa CGVal && isconstant(args[1])) ||
            unsupported("memorynew of a memory type not known at compile time")
        return outlined_memorynew!(fc, constant_value(args[1]), args[2])
    elseif f === Core._apply_iterate
        return emit_apply_iterate!(fc, args, typ)
    elseif f === Core._expr
        return new_expr!(fc, CGVal[a for a in args])
    elseif f === Core.fieldtype && length(args) == 2 && args[1] isa CGVal && isconstant(args[1]) &&
           constant_value(args[1]) isa DataType && isconcretetype(constant_value(args[1])) &&
           args[2] isa CGVal && (args[2].typ === Symbol || args[2].typ === Int || bad_field_index(args[2].typ))
        bad_field_index(args[2].typ) && return field_index_error!(fc, :fieldtype, args[2])
        return fieldtype_dynamic!(fc, constant_value(args[1]), args[2], typ)
    elseif f === Core.fieldtype && length(args) == 2 && args[1] isa CGVal && args[2] isa CGVal && args[2].typ === Int
        # (of a type known only at run time, or of no definite fields: a table of the module's types)
        r = call_runtime!(fc, Runtime.fieldtype_at, CGVal[convert_repr(fc, args[1], Any), args[2]])
        return convert_repr(fc, r, typ)
    elseif f === Core.apply_type
        all(a -> a isa CGVal && isconstant(a), args) &&
            return const_value(fc, Core.apply_type(map(constant_value, args)...))
        return emit_apply_type!(fc, args, typ)
    end
    unsupported("the builtin ", f)
end

function emit_isdefined!(fc::FnCtx, x::CGVal, i::Int)
    T = x.typ
    any(R -> T === R, OPAQUE_RUNTIME_TYPES) &&
        unsupported("isdefined on a field of the runtime object type ", T, " (serialized with its header only)")
    l = layout(fc, T)
    # (natively a field constructors cannot leave out is defined; one they may is defined
    # where its pointer, or an inline value's first pointer, is not null: `undef_leaf`)
    (maybe_undef_field(T, i) && !isempty(l.fields) && l.elements === nothing) ||
        return const_value(fc, true)
    # (a field of type `Union{}` is never assigned)
    FT = fieldtype(T, i)
    FT === Union{} && return const_value(fc, false)
    k = undef_leaf(fc.cgm.types, FT)
    # (natively a pointer, but here of no reference that could be null: `Tuple{Type{Int}}`)
    k === nothing && !Base.allocatedinline(FT) &&
        unsupported("isdefined of a field of type ", FT, ", which constructors may leave out and is stored without a reference here")
    k === nothing && return const_value(fc, true)
    if l.kind === Boxed
        tmp = materialize!(fc, x)
        push_leaf!(fc, tmp)
        emit!(fc.b, :struct_get, l.wtype, l.fields[i][k] - 1)
    elseif l.kind === Inline
        push_leaf!(fc, x.leaves[l.fields[i][k]])
    else
        return const_value(fc, true)
    end
    emit!(fc.b, :ref_is_null)
    emit!(fc.b, :i32_eqz)
    return pop_val!(fc, Bool)
end

"""
`x isa t` of a type `t` not known at compile time: of one of a few (of static type
`Union{Type{A}, Type{B}, ...}`, as `typeof` of a value of a union is), of the one it is;
otherwise from the tables of types (`emit_isa_dynamic!`; `f` the builtin, of its TypeError).
"""
function isa_types!(fc::FnCtx, x::CGVal, t::CGVal; f::Symbol=:isa)
    Ts = t.typ isa Union ? Base.uniontypes(t.typ) : Any[]
    all(S -> S isa DataType && S.name === Type.body.name && !(S.parameters[1] isa TypeVar), Ts) && !isempty(Ts) ||
        return emit_isa_dynamic!(fc, x, t; f)
    r = new_local!(fc, I32)
    emit!(fc.b, :i32_const, 0); emit!(fc.b, :local_set, r)
    for S in Ts
        C = S.parameters[1]
        push_val!(fc, emit_egal!(fc, t, const_value(fc, C)))
        if!(fc.b)
        push_val!(fc, emit_isa!(fc, x, C)); emit!(fc.b, :local_set, r)
        end!(fc.b)
    end
    emit!(fc.b, :local_get, r)
    return pop_val!(fc, Bool)
end

"`typeof(x)`: known at compile time from the type of `x`, or the type of a value of a union or of an abstract type."
function emit_typeof!(fc::FnCtx, x::CGVal, @nospecialize(typ))
    isconcretetype(x.typ) && return const_value(fc, x.typ)
    x.typ isa Union && all(isconcretetype, Base.uniontypes(x.typ)) && return typeof_union!(fc, x, typ)
    return typeof_any!(fc, x, typ)
end

"`typeof(x)` of a value of a union of concrete types: the one it is (a chain of tests)."
function typeof_union!(fc::FnCtx, x::CGVal, @nospecialize(typ))
    Ts = Base.uniontypes(x.typ)
    (x.typ isa Union && all(isconcretetype, Ts)) ||
        unsupported("typeof of a value of abstract type ", x.typ)
    r = new_local!(fc, jlvalue_ref(fc.cgm.types))
    push_val!(fc, convert_repr(fc, const_value(fc, Ts[end]), Any)); emit!(fc.b, :local_set, r)
    for C in Ts[1:end-1]
        push_val!(fc, emit_isa!(fc, x, C))
        if!(fc.b)
        push_val!(fc, convert_repr(fc, const_value(fc, C), Any)); emit!(fc.b, :local_set, r)
        end!(fc.b)
    end
    emit!(fc.b, :local_get, r)
    return convert_repr(fc, pop_val!(fc, Any), typ)
end

"""
`isdefined(x, i)` of a field index `i` not known at compile time: whether the field it is is
defined (a chain of tests of the index); out of range, false.
"""
function isdefined_dynamic!(fc::FnCtx, x::CGVal, i::CGVal)
    T = x.typ
    (T isa DataType && isconcretetype(T) && i.typ === Int) ||
        unsupported("isdefined with a field not known at compile time")
    idx = index_value(fc, i)
    r = new_local!(fc, I32)
    emit!(fc.b, :i32_const, 0); emit!(fc.b, :local_set, r)
    for k in 1:fieldcount(T)
        push_val!(fc, idx); emit!(fc.b, :i64_const, k); emit!(fc.b, :i64_eq)
        if!(fc.b)
        push_val!(fc, emit_isdefined!(fc, x, k)); emit!(fc.b, :local_set, r)
        end!(fc.b)
    end
    emit!(fc.b, :local_get, r)
    return pop_val!(fc, Bool)
end

"""
    get_field_dynamic(fc, x, i, typ; checked=true) -> CGVal

The field of `x` at the run-time index or name `i` (1-based; out of bounds a BoundsError, no
field's name a FieldError): an element of the array of a large tuple; for a constant inline
tuple of one element type, an element of the image's array of its elements
(`tuple_elements_global!`); otherwise a branch on the index (`for_field_at!`; of a tuple of a
known number of fields, found by its type at run time, `getfield_by_type`: each that field so).
Not `checked` (where `@inbounds` reaches), an index into an inline value out of bounds is
undefined, as natively: the last field here, or a trap.
"""
function get_field_dynamic(fc::FnCtx, x::CGVal, i::CGVal, @nospecialize(typ); checked::Bool=true)
    T = x.typ
    l = layout(fc, T)
    l.kind === Boxed && l.elements !== nothing && i.typ !== Symbol &&
        return tuple_array_get!(fc, x, i)
    # (an index of another type, natively a TypeError or by the value's type, is not)
    nby = getfield_by_type(T) && T <: Tuple && i.typ === Int ? definite_fieldcount(T) : nothing
    if nby !== nothing
        idx = checked_field_index!(fc, x, i)
        res = new_val!(fc, typ)
        for_field_at!(k -> assign!(fc, res, get_field_any!(fc, x, k, typ)), fc, idx, nby)
        return res
    end
    (T isa DataType && (isconcretetype(T) || (l.kind === Inline && is_inline_tuple(T))) && l.elements === nothing) ||
        unsupported("a field of ", T, " at an index not known at compile time")
    n = fieldcount(T)
    idx = checked || i.typ === Symbol || n == 0 ? checked_field_index!(fc, x, i) : index_value(fc, i)
    if isconstant(x) && T <: Tuple && l.kind === Inline && is_homogeneous_tuple(T) && n > MAX_FIELD_CHAIN &&
       layout(fc, fieldtype(T, 1)).kind !== Ghost
        ml = memory_layout(fc.cgm.types, fieldtype(T, 1))
        emit!(fc.b, :global_get, tuple_elements_global!(fc.cgm.image, constant_value(x)))
        arr = new_local!(fc, RefType(ml.array, true))
        emit!(fc.b, :local_set, arr)
        return array_element_get!(fc, arr, ml, idx)
    end
    res = new_val!(fc, typ)
    for_field_at!(k -> assign!(fc, res, get_field(fc, x, k)), fc, idx, n)
    return res
end

# the number of fields of every value of the tuple type `T` (of parameters or not), if it is
# known at compile time: not of a tuple of unknown length, nor of a union (its members may
# differ, and `fieldcount` has the first's)
function definite_fieldcount(@nospecialize(T))
    U = Base.unwrap_unionall(T)
    return U isa DataType && !Base.isvatuple(U) ? length(U.parameters) : nothing
end

# the index (an Int) of the field of `x` at the run-time index or name `i`, checked: out of
# bounds a BoundsError, a name that is not a field's a FieldError
function checked_field_index!(fc::FnCtx, x::CGVal, i::CGVal)
    T = x.typ
    if i.typ === Symbol
        name = i
        i = field_index_of!(fc, T, i)
        push_val!(fc, i); emit!(fc.b, :i64_eqz)
        if!(fc.b); throw_error!(fc, Runtime.throw_field_error, () -> convert_repr(fc, const_value(fc, T), Any), name); end!(fc.b)
    end
    idx = index_value(fc, i)
    push_val!(fc, idx); emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_sub)
    emit!(fc.b, :i64_const, fieldcount(T)); emit!(fc.b, :i64_ge_u)
    if!(fc.b); throw_error!(fc, Runtime.throw_bounds_error, () -> convert_repr(fc, x, Any), idx); end!(fc.b)
    return idx
end

# emit `f(k)` for the field `k` (of `n`) that the index `idx` is: a chain of ifs on
# the index of up to `MAX_FIELD_CHAIN` fields, a `br_table` over it of more; the last field
# otherwise
function for_field_at!(f, fc::FnCtx, idx::CGVal, n::Int)
    n > MAX_FIELD_CHAIN && return for_field_table!(f, fc, idx, n)
    for k in 1:n
        if k < n
            push_val!(fc, idx)
            emit!(fc.b, :i64_const, k)
            emit!(fc.b, :i64_eq)
            if!(fc.b); open_label!(fc)
        end
        f(k)
        k < n && else!(fc.b)
    end
    for k in 1:n-1
        end!(fc.b); close_label!(fc)
    end
end

const MAX_FIELD_CHAIN = 4

# `for_field_at!` as a `br_table`: the block of field `k` ends where `f(k)` is emitted, after
# which a branch leaves the outermost block
function for_field_table!(f, fc::FnCtx, idx::CGVal, n::Int)
    block!(fc.b); exit = open_label!(fc)
    for _ in 1:n
        block!(fc.b); open_label!(fc)
    end
    push_val!(fc, idx)
    emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_sub); emit!(fc.b, :i32_wrap_i64)
    emit!(fc.b, :br_table, collect(0:n-2), n - 1)
    for k in 1:n
        end!(fc.b); close_label!(fc)
        f(k)
        k < n && br!(fc.b, br_depth(fc, exit))
    end
    end!(fc.b); close_label!(fc)
end

"""
    emit_split_field!(fc, ex, typ, ms) -> Union{CGVal,SplitUnion}

The statement `getfield(x, i)` of `analyze_split_unions!`, of the union of concrete types
`typ`, a split union of the members `ms`: of the inline tuple `x` of concrete element types
(each field assigns the value of its member and the tag); where the index is known, that
field as a split union.
"""
function emit_split_field!(fc::FnCtx, ex::Expr, @nospecialize(typ), ms::Vector{Any})
    x, i = operand(fc, ex.args[2]), operand(fc, ex.args[3])
    T = x isa CGVal ? x.typ : nothing
    (i isa CGVal && !isconstant(i) && i.typ !== Symbol &&
     T isa DataType && T <: Tuple && !Base.isvatuple(T) && isconcretetype(T) &&
     layout(fc, T).kind === Inline && fieldcount(T) > 0 &&
     all(k -> any(M -> M === fieldtype(T, k), ms), 1:fieldcount(T))) ||
        return as_split!(fc, emit_stmt!(fc, ex, typ), ms)
    idx = checked_field_index!(fc, x, i)
    s = new_split!(fc, typ, ms)
    for_field_at!(fc, idx, fieldcount(T)) do k
        m = findfirst(M -> M === fieldtype(T, k), ms)
        emit!(fc.b, :i32_const, m); emit!(fc.b, :local_set, s.tag::Int)
        assign!(fc, s.vals[m], get_field(fc, x, k))
    end
    return s
end

# the index of the field of `T` named by the symbol `s` (an Int), 0 if there is none
function field_index_of!(fc::FnCtx, @nospecialize(T), s::CGVal)
    res = new_local!(fc, I64)
    emit!(fc.b, :i64_const, 0); emit!(fc.b, :local_set, res)
    for k in 1:fieldcount(T)
        e = emit_egal!(fc, s, const_value(fc, fieldname(T, k)))
        push_val!(fc, e)
        if!(fc.b); emit!(fc.b, :i64_const, k); emit!(fc.b, :local_set, res); end!(fc.b)
    end
    return CGVal(Int, Inline, LeafVal[res])
end

# the element at the (1-based, Int) index `idx` of the array in local `arr`, stored as `ml`
function array_element_get!(fc::FnCtx, arr::Int, ml::MemoryLayout, idx::CGVal)
    E = ml.elem.T
    # (an element without leaves is not stored: the singleton)
    ml.elem.kind === Ghost && return ghost(E, something(ghost_value(E)))
    pos = new_local!(fc, I32)
    push_val!(fc, idx)
    emit!(fc.b, :i32_wrap_i64)
    emit!(fc.b, :i32_const, 1)
    emit!(fc.b, :i32_sub)
    if ml.stride != 1
        emit!(fc.b, :i32_const, ml.stride)
        emit!(fc.b, :i32_mul)
    end
    emit!(fc.b, :local_set, pos)
    for k in 0:ml.stride-1
        emit!(fc.b, :local_get, arr)
        emit!(fc.b, :local_get, pos)
        if k != 0
            emit!(fc.b, :i32_const, k)
            emit!(fc.b, :i32_add)
        end
        emit!(fc.b, array_get_op(ml.storage), ml.array)
        ml.widened && narrow_leaf!(fc, ml.elem.leaves[k+1].type)
    end
    if ml.boxed
        box = pop_val!(fc, Any)
        return unbox!(fc, box, E)
    end
    return pop_val!(fc, E)
end

"The element `i` (a value of type Int) of the large tuple `x`."
function tuple_array_get!(fc::FnCtx, x::CGVal, i::CGVal)
    l = layout(fc, x.typ)
    ml = l.elements::MemoryLayout
    push_val!(fc, x)
    emit!(fc.b, :struct_get, l.wtype, DATA_FIELD)
    arr = new_local!(fc, RefType(ml.array, true))
    emit!(fc.b, :local_set, arr)
    i = index_value(fc, i)
    n = x.typ isa DataType && x.typ <: Tuple && !Base.isvatuple(x.typ) ? fieldcount(x.typ) : nothing
    if !(isconstant(i) && n !== nothing && 1 <= constant_value(i) <= n)
        # out of bounds (checked on the 64-bit index): a BoundsError
        push_val!(fc, i); emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_sub)
        emit!(fc.b, :local_get, arr); emit_memory_length!(fc, ml); emit!(fc.b, :i64_extend_i32_u)
        emit!(fc.b, :i64_ge_u)
        if!(fc.b); throw_error!(fc, Runtime.throw_bounds_error, () -> convert_repr(fc, x, Any), i); end!(fc.b)
    end
    return array_element_get!(fc, arr, ml, i)
end

"A large tuple of type `T` of the elements `args`."
function new_tuple_array!(fc::FnCtx, @nospecialize(T), args::Vector{CGVal})
    l = layout(fc, T)
    ml = l.elements::MemoryLayout
    E = ml.elem.T
    ts = fc.cgm.types
    emit!(fc.b, :i32_const, typeid!(ts, T))
    emit!(fc.b, :i32_const, 0)
    if ml.elem.kind === Ghost || ml.elem.kind === Bottom
        # (elements without leaves, `Tuple{Vararg{Nothing}}`: the array's length is the tuple's,
        # as in `convert_tuple_array!`)
        emit!(fc.b, :i32_const, length(args) * ml.stride)
        emit!(fc.b, :array_new_default, ml.array)
        emit!(fc.b, :struct_new, l.wtype)
        return pop_val!(fc, T)
    end
    for a in args
        v = convert_repr(fc, a, E)
        if ml.boxed
            push_val!(fc, box!(fc, v, Any))
            is_union_tuple(E) || emit!(fc.b, :ref_cast_null, box_type!(ts, E))
        else
            for (k, leaf) in enumerate(v.leaves)
                push_leaf!(fc, leaf)
                ml.widened && widen_leaf!(fc, ml.elem.leaves[k].type)
            end
        end
    end
    emit!(fc.b, :array_new_fixed, ml.array, length(args) * ml.stride)
    emit!(fc.b, :struct_new, l.wtype)
    return pop_val!(fc, T)
end

## identity

"""
    emit_egal!(fc, a, b) -> CGVal

`a === b`: identity for mutable objects, equality of the bits for inline values.
"""
function emit_egal!(fc::FnCtx, a::CGVal, b::CGVal)
    if isconstant(a) && isconstant(b)
        return const_value(fc, constant_value(a) === constant_value(b))
    end
    Ta, Tb = a.typ, b.typ
    typeintersect(Ta, Tb) === Union{} && return const_value(fc, false)
    la, lb = layout(fc, Ta), layout(fc, Tb)
    if la.kind === Ghost && lb.kind === Ghost
        return const_value(fc, constant_value(a) === constant_value(b))
    end
    if la.kind === Ghost || lb.kind === Ghost
        # a singleton against a boxed value: its object
        g, o = la.kind === Ghost ? (a, b) : (b, a)
        lo = layout(fc, o.typ)
        if is_vararg_tuple(o.typ) && lo.kind === Boxed && lo.elements !== nothing && g.typ === Tuple{}
            # a tuple of unknown length (an array object) is `()` iff it is empty
            push_val!(fc, o)
            emit!(fc.b, :struct_get, lo.wtype, DATA_FIELD)
            emit_memory_length!(fc, lo.elements)
            emit!(fc.b, :i32_eqz)
            return pop_val!(fc, Bool)
        end
        # a tuple of singletons against a tuple with elements of unions of them: element by
        # element (of unknown length, an array object: by `jl_egal`)
        lo.kind === Inline && o.typ <: Tuple && return egal_elements!(fc, a, b)
        lo.elements !== nothing && return egal_any!(fc, a, b)
        lo.kind === Boxed && lo.wtype == fc.cgm.types.jlvalue ||
            unsupported("=== of ", Ta, " and ", Tb)
        push_val!(fc, o)
        emit!(fc.b, :global_get, singleton_global!(fc.cgm.image, g.typ))
        emit!(fc.b, :ref_eq)
        return pop_val!(fc, Bool)
    end
    if Ta === Tb && la.kind === Inline
        return egal_inline!(fc, a, b)
    end
    for S in (String, Symbol)
        if Ta === S || Tb === S
            # compared by content
            return egal_bytes!(fc, a, b, S)
        end
    end
    if Ta === Core.SimpleVector || Tb === Core.SimpleVector
        # (a SimpleVector is === another of the same elements)
        return egal_any!(fc, a, b)
    end
    if la.kind === Boxed && lb.kind === Boxed
        if (Ta === Tb && ismutabletype(Ta)) || (is_memory_type(Ta) && Ta === Tb)
            push_val!(fc, a); push_val!(fc, b)
            emit!(fc.b, :ref_eq)
            return pop_val!(fc, Bool)
        end
        if !may_be_immutable(Ta) || !may_be_immutable(Tb)
            # one side is always a mutable object: identity
            push_val!(fc, convert_repr(fc, a, Any)); push_val!(fc, convert_repr(fc, b, Any))
            emit!(fc.b, :ref_eq)
            return pop_val!(fc, Bool)
        end
    end
    # values whose types are known only at run time: compared by the module's own `jl_egal`
    return egal_any!(fc, a, b)
end

# `a === b` of tuples of the same length: each of their elements is
function egal_elements!(fc::FnCtx, a::CGVal, b::CGVal)
    es = CGVal[emit_egal!(fc, get_field(fc, a, i), get_field(fc, b, i)) for i in 1:fieldcount(a.typ)]
    any(e -> isconstant(e) && !constant_value(e), es) && return const_value(fc, false)
    filter!(!isconstant, es)
    isempty(es) && return const_value(fc, true)
    for (k, e) in enumerate(es)
        push_val!(fc, e)
        k > 1 && emit!(fc.b, :i32_and)
    end
    return pop_val!(fc, Bool)
end

function egal_any!(fc::FnCtx, a::CGVal, b::CGVal)
    push_val!(fc, convert_repr(fc, a, Any)); push_val!(fc, convert_repr(fc, b, Any))
    call!(fc.b, egal_any_func!(fc.cgm))
    return pop_val!(fc, Bool)
end

# `a === b` where one of them is a `S` (a String or Symbol): of two of them, the same bytes
function egal_bytes!(fc::FnCtx, a::CGVal, b::CGVal, @nospecialize(S))
    st = layout(fc, S).wtype
    a.typ === S || ((a, b) = (b, a))
    if b.typ === S
        push_val!(fc, a); emit!(fc.b, :struct_get, st, DATA_FIELD)
        push_val!(fc, b); emit!(fc.b, :struct_get, st, DATA_FIELD)
        call!(fc.b, bytes_egal_func!(fc.cgm))
        return pop_val!(fc, Bool)
    end
    # the other one may be a `S`
    o = new_local!(fc, jlvalue_ref(fc.cgm.types))
    push_val!(fc, convert_repr(fc, b, Any)); emit!(fc.b, :local_set, o)
    emit!(fc.b, :local_get, o); emit!(fc.b, :ref_test, st)
    if!(fc.b, I32)
    push_val!(fc, a); emit!(fc.b, :struct_get, st, DATA_FIELD)
    emit!(fc.b, :local_get, o); emit!(fc.b, :ref_cast, st); emit!(fc.b, :struct_get, st, DATA_FIELD)
    call!(fc.b, bytes_egal_func!(fc.cgm))
    else!(fc.b)
    emit!(fc.b, :i32_const, 0)
    end!(fc.b)
    return pop_val!(fc, Bool)
end

# whether a value of type T may be an immutable non-ghost value (compared by content)
function may_be_immutable(@nospecialize(T))
    T === Union{} && return false
    if T isa Union
        return may_be_immutable(T.a) || may_be_immutable(T.b)
    end
    (T === String || T === Symbol) && return true
    T isa DataType && isconcretetype(T) && return !ismutabletype(T) && ghost_value(T) === nothing
    return true
end

function egal_inline!(fc::FnCtx, a::CGVal, b::CGVal)
    T = a.typ
    if isprimitivetype(T) || is_memoryref_type(T)
        leaves = layout(fc, T).leaves
        # pointers are the same if their addresses are
        is_ptr_type(T) && (leaves = leaves[1:1])
        first_leaf = true
        for (la, lb, leaf) in zip(a.leaves, b.leaves, leaves)
            t = leaf.type
            push_leaf!(fc, la)
            t === F64 && emit!(fc.b, :i64_reinterpret_f64)
            t === F32 && emit!(fc.b, :i32_reinterpret_f32)
            push_leaf!(fc, lb)
            t === F64 && emit!(fc.b, :i64_reinterpret_f64)
            t === F32 && emit!(fc.b, :i32_reinterpret_f32)
            if t isa RefType
                emit!(fc.b, :ref_eq)
            else
                emit!(fc.b, (t === I64 || t === F64) ? :i64_eq : :i32_eq)
            end
            first_leaf || emit!(fc.b, :i32_and)
            first_leaf = false
        end
        return pop_val!(fc, Bool)
    end
    res = const_value(fc, true)
    for i in 1:fieldcount(T)
        e = emit_egal!(fc, get_field(fc, a, i), get_field(fc, b, i))
        if isconstant(res)
            res = e
        else
            push_val!(fc, res); push_val!(fc, e)
            emit!(fc.b, :i32_and)
            res = pop_val!(fc, Bool)
        end
    end
    return res
end

## type tests

# the tuple type `T`, a `UnionAll` of its length, as a `DataType` where it is one
# (`Tuple{A, Vararg{B, N}} where N` is `Tuple{A, Vararg{B}}`), else nothing
function tuple_datatype(@nospecialize(T))
    U = Base.unwrap_unionall(T)
    (U isa DataType && U.name === Tuple.name && Base.isvatuple(U)) || return nothing
    D = Tuple{U.parameters[1:end-1]..., Vararg{Base.unwrapva(U.parameters[end])}}
    Base.has_free_typevars(D) && return nothing
    return D == T ? D : nothing
end

# `isa(x, T)` of the tuple `x` of unknown length (an array object) and the tuple type `T`:
# its length, then the types of the elements it may not be (of a `T` of unknown length, those
# before its vararg, then those of the vararg)
function tuple_array_isa!(fc::FnCtx, x::CGVal, @nospecialize(T))
    lx = layout(fc, x.typ)
    ml = lx.elements::MemoryLayout
    E = ml.elem.T
    va = Base.isvatuple(T)
    k = va ? length(T.parameters) - 1 : fieldcount(T)
    # (a `Vararg` of a length that is a free type variable: none, natively)
    va && (V = T.parameters[end]; isdefined(V, :N) && !(V.N isa Int)) && return const_value(fc, false)
    B = va ? Base.unwrapva(T.parameters[end]) : Union{}
    all(i -> elem_may_be(E, T.parameters[i]), 1:k) || return const_value(fc, false)
    arr = new_local!(fc, RefType(ml.array, true))
    n = new_local!(fc, I32)
    push_val!(fc, x)
    emit!(fc.b, :struct_get, lx.wtype, DATA_FIELD)
    emit!(fc.b, :local_tee, arr)
    emit_memory_length!(fc, ml)
    emit!(fc.b, :local_tee, n)
    emit!(fc.b, :i32_const, k)
    emit!(fc.b, va ? :i32_ge_u : :i32_eq)
    tests = filter(i -> !elem_is(E, T.parameters[i]), 1:k)
    rest = va && !elem_is(E, B)
    (isempty(tests) && !rest) && return pop_val!(fc, Bool)
    r = new_local!(fc, I32)
    emit!(fc.b, :local_set, r)
    emit!(fc.b, :local_get, r)
    if!(fc.b)
    for i in tests
        push_val!(fc, elem_type_isa!(fc, array_element_get!(fc, arr, ml, const_value(fc, i)), T.parameters[i]))
        emit!(fc.b, :local_get, r); emit!(fc.b, :i32_and); emit!(fc.b, :local_set, r)
    end
    if rest
        if elem_may_be(E, B)
            # (the elements after the k-th, while they are)
            i = new_local!(fc, I64)
            emit!(fc.b, :i64_const, k + 1); emit!(fc.b, :local_set, i)
            block!(fc.b); open_label!(fc)
            loop!(fc.b); open_label!(fc)
            emit!(fc.b, :local_get, i); emit!(fc.b, :local_get, n); emit!(fc.b, :i64_extend_i32_u)
            emit!(fc.b, :i64_gt_s)
            emit!(fc.b, :local_get, r); emit!(fc.b, :i32_eqz); emit!(fc.b, :i32_or)
            br_if!(fc.b, 1)
            push_val!(fc, elem_type_isa!(fc, array_element_get!(fc, arr, ml, CGVal(Int, Inline, LeafVal[i])), B))
            emit!(fc.b, :local_set, r)
            emit!(fc.b, :local_get, i); emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_add); emit!(fc.b, :local_set, i)
            br!(fc.b, 0)
            end!(fc.b); close_label!(fc)
            end!(fc.b); close_label!(fc)
        else
            # (none may be of B: only if there are none)
            emit!(fc.b, :local_get, n); emit!(fc.b, :i32_const, k); emit!(fc.b, :i32_eq)
            emit!(fc.b, :local_get, r); emit!(fc.b, :i32_and); emit!(fc.b, :local_set, r)
        end
    end
    end!(fc.b)
    emit!(fc.b, :local_get, r)
    return pop_val!(fc, Bool)
end

# An element `e` of a tuple, of the tuple type's parameter `P`: whether `typeof(e) <: P`, as
# natively the tuple's type is `Tuple{typeof.(elements)...}`. That is `e isa P`, but of a type
# object (`(Int,)` is a `Tuple{DataType}`, not a `Tuple{Type{Int}}`), and of a `P` of free type
# variables (opaque, natively: `Int <: T` is false): by the element's type id then, and a tuple
# whose concrete type the module does not have by its elements.
function elem_type_isa!(fc::FnCtx, e::CGVal, @nospecialize(P))
    E = e.typ
    P isa Type && !Base.has_free_typevars(P) && (!tests_type_objects(P) || typeintersect(E, Type) === Union{}) &&
        return emit_isa!(fc, e, P)
    elem_is(E, P) && return const_value(fc, true)
    elem_may_be(E, P) || return const_value(fc, false)
    E isa DataType && isconcretetype(E) && return const_value(fc, Tuple{E} <: Tuple{P})
    ts = fc.cgm.types
    v = convert_repr(fc, e, Any)
    by_id!() = (push_val!(fc, v); emit!(fc.b, :struct_get, ts.jlvalue, 0);
                call!(fc.b, elem_isa_predicate!(fc.cgm, P)); pop_val!(fc, Bool))
    may_be_tuple_object(P) || return by_id!()
    res = new_val!(fc, Bool)
    push_val!(fc, v)
    emit!(fc.b, :struct_get, ts.jlvalue, 0)
    emit!(fc.b, :i32_const, typeid!(ts, Tuple))
    emit!(fc.b, :i32_eq)
    if!(fc.b); open_label!(fc)
    assign!(fc, res, tuple_type_isa!(fc, unbox!(fc, v, Tuple), P; object=true))
    else!(fc.b)
    assign!(fc, res, by_id!())
    end!(fc.b); close_label!(fc)
    return res
end

# whether every element of static type `E` is of the parameter `P` (`typeof(e) <: P`), and
# whether one may be (a parameter that is a free type variable, or has one: may)
elem_is(@nospecialize(E), @nospecialize(P)) =
    P isa Type && !Base.has_free_typevars(P) && E <: P && !tests_type_objects(E)
elem_may_be(@nospecialize(E), @nospecialize(P)) =
    !(P isa Type) || Base.has_free_typevars(P) || typeintersect(E, P) !== Union{} ||
    (typeintersect(E, Type) !== Union{} && any(K -> K <: P, (DataType, UnionAll, Union, Core.TypeofBottom)))

# whether `L` is a leaf bound (`is_leaf_bound`, src/subtype.c): `Union{}`, a concrete type or a
# `Type{X}`. A variable of such a lower bound at more than one element is of one concrete type
# (the diagonal rule); of another (`Real<:T`), it is not
leaf_bound(@nospecialize(L)) =
    L === Union{} || (L isa DataType && (isabstracttype(L) ? L.name === Type.body.name : isconcretetype(L)))

# whether a value of `T` may be a tuple whose concrete type the module does not have (an object
# of `Tuple`, see `tuple_canon_func!`), which is tested by its elements: of a type that may
# hold tuples, but not every tuple (a free type variable: as natively, by its lower bound).
# (Not of a concrete tuple type itself: tested by its type id, `object_isa!`, it is a type of
# the module, of which a tuple is an object of its own. A lower bound is not so tested.)
may_be_tuple_object(@nospecialize(T)) = !isconcretetype(T) && may_hold_tuple_objects(T)
may_hold_tuple_objects(@nospecialize(T)) =
    T isa TypeVar ? may_hold_tuple_objects(T.lb) : !(Tuple <: T) && has_tuple_members(T)
# What the test of a concrete tuple type by its elements registers is registered where it is
# tested by its type id alone too, in the same order: `Tuple`, then of each element what
# `object_isa!` tests it against (the type id of its type, or the type object that is the only
# object of it, `Union{}`), after its own elements'. So the module's types and objects are the
# same, which the tables and the cases made of them follow (`typeof` of a tuple of an element's
# type, built of unknown length).
function register_tuple_elements!(cgm, @nospecialize(T))
    T isa DataType && isconcretetype(T) && T.name === Tuple.name || return
    typeid!(cgm.types, Tuple)
    for P in T.parameters
        register_tuple_elements!(cgm, P)
        (X = type_singleton(P)) !== nothing ? object_global!(cgm.image, something(X)) : typeid!(cgm.types, P)
    end
end
function has_tuple_members(@nospecialize(T))
    T isa TypeVar && return has_tuple_members(T.lb)
    T isa Union && return any(has_tuple_members, Base.uniontypes(T))
    T isa UnionAll && return has_tuple_members(Base.unwrap_unionall(T))
    return T isa DataType && T.name === Tuple.name
end

"""
    tuple_type_isa!(fc, t, T; object=false) -> CGVal

`isa(t, T)` of the tuple `t` held as an array (a tuple of unknown length, or an object of
`Tuple` unboxed, `object`): natively `<:` of its type, the type its elements make. Of a union,
of each member (in turn: one that is a type with type variables may be the closed world's
error); of a tuple type, by its length and the types of its elements (`tuple_array_isa!`); of a
free type variable, of its lower bound (as native subtyping); of a tuple type with type
variables, `Tuple{T,Vararg{T}} where T`: of a tuple of unknown length, as an object, by the
module's types, and of a tuple whose concrete type the module does not have, first by its
elements against the variables' bounds (`tuple_bounds_type`), then of the common shape by the
variables at more than one element (`diagonal_vars_isa!`), of another shape the closed world's
error, as `typeof` of it (`Runtime.throw_isa_unknown`).
"""
function tuple_type_isa!(fc::FnCtx, t::CGVal, @nospecialize(T); object::Bool=false)
    T isa TypeVar && return tuple_type_isa!(fc, t, T.lb; object)
    Tuple <: T && return const_value(fc, true)
    if T isa Union
        # (the members that are tuple types first)
        us = sort!(Any[U for U in Base.uniontypes(T) if has_tuple_members(U)]; by=U -> !(U isa DataType))
        res = const_value(fc, false)
        for U in us
            if isconstant(res)
                constant_value(res) && return res
                res = tuple_type_isa!(fc, t, U; object)
            else
                r = new_val!(fc, Bool)
                assign!(fc, r, res)
                push_val!(fc, r); emit!(fc.b, :i32_eqz)
                if!(fc.b); open_label!(fc)
                assign!(fc, r, tuple_type_isa!(fc, t, U; object))
                end!(fc.b); close_label!(fc)
                res = r
            end
        end
        return res
    end
    T isa UnionAll && (D = tuple_datatype(T)) !== nothing && (T = D)
    if T isa DataType
        T.name === Tuple.name || return const_value(fc, false)
        return tuple_array_isa!(fc, t, T)
    end
    has_tuple_members(T) || return const_value(fc, false)
    # (a tuple type with type variables: of a tuple of unknown length, as an object, by the
    # module's types where it has the tuple's concrete type, natively `<:`; else by its elements)
    object || return emit_isa!(fc, convert_repr(fc, t, Any), T)
    B = tuple_bounds_type(T)
    need = B === nothing ? const_value(fc, true) : tuple_array_isa!(fc, t, B)
    isconstant(need) && !constant_value(need) && return need
    shape = bound_tuple_shape(T)
    res = new_val!(fc, Bool)
    assign!(fc, res, need)
    push_val!(fc, res)
    if!(fc.b); open_label!(fc)
    if shape !== nothing
        assign!(fc, res, diagonal_vars_isa!(fc, t, shape))
    else
        call_runtime!(fc, Runtime.throw_isa_unknown, CGVal[])
        unreachable!(fc.b)
    end
    end!(fc.b); close_label!(fc)
    return res
end

"""
    tuple_bounds_type(T) -> Union{Nothing,DataType}

Of the tuple type with type variables `T`, the tuple type its variables' bounds make: each
parameter that is a variable its upper bound, each other one with the variables it mentions
(`Vector{T}`: `Vector{T} where T<:Real`), a `Vararg` of any length. Every type `T` has is one of
it; of the common shape (`bound_tuple_shape`) a tuple of it is of `T` unless a variable at more
than one element breaks the diagonal rule. (`nothing` but of a tuple type: a union.)
"""
function tuple_bounds_type(@nospecialize(T))
    U = Base.unwrap_unionall(T)
    (U isa DataType && U.name === Tuple.name) || return nothing
    vars = TypeVar[]
    W = T
    while W isa UnionAll
        push!(vars, W.var); W = W.body
    end
    # (a variable whose bounds are not ordered, `Int<:T<:Float64`, bounds nothing: natively its
    # upper bound is not one of its elements'; one of bounds of other variables, as ordered)
    ordered(v::TypeVar) = !(v.lb isa Type && v.ub isa Type) || v.lb <: v.ub
    bound(P) = Base.rewrap_unionall(P isa TypeVar && any(v -> v === P, vars) ? (ordered(P) ? P.ub : Any) : P, T)
    ps = Any[]
    for P in U.parameters
        if P isa Core.TypeofVararg
            push!(ps, Vararg{isdefined(P, :T) ? bound(P.T) : Any})
        else
            push!(ps, bound(P))
        end
    end
    return Tuple{ps...}
end

"""
    bound_tuple_shape(T) -> Union{Nothing,NamedTuple}

The parts of a tuple type with type variables of the common shape, whose `isa` the types of a
tuple's elements decide (`diagonal_vars_isa!`): `Tuple{P1, …, Pk[, Vararg{Pv}]} where V1, …, Vm`,
each parameter a variable or of none of them, each variable's bounds types of none (no variable,
of these or free) and ordered (`lb <: ub`), a `Vararg` of no variable length. Else `nothing`.
"""
function bound_tuple_shape(@nospecialize(T))
    vars = TypeVar[]
    W = T
    while W isa UnionAll
        push!(vars, W.var); W = W.body
    end
    (W isa DataType && W.name === Tuple.name) || return nothing
    any(v -> any(w -> Base.has_typevar(v.lb, w) || Base.has_typevar(v.ub, w), vars), vars) && return nothing
    all(v -> v.lb isa Type && v.ub isa Type && v.lb <: v.ub, vars) || return nothing
    ps = collect(Any, W.parameters)
    va = !isempty(ps) && ps[end] isa Core.TypeofVararg
    if va
        V = ps[end]
        isdefined(V, :N) && return nothing
        ps[end] = isdefined(V, :T) ? V.T : Any
    end
    for P in ps
        P isa TypeVar && any(v -> v === P, vars) && continue
        any(v -> Base.has_typevar(P, v), vars) && return nothing
    end
    return (; vars, ps, va)
end

"""
    diagonal_vars_isa!(fc, t, shape) -> CGVal

Of the tuple `t` (as an array) whose elements are of `bound_tuple_shape`'s type's bounds
(`tuple_bounds_type`), whether it is of that type: natively (the diagonal rule), a variable at two
elements or more, of a lower bound `leaf_bound`, is of one concrete type, the elements', which is
above its lower bound (`subtype_unionall`, src/subtype.c; of another lower bound, as at one
element: any type within its bounds). By the elements' type ids; of tuples whose concrete types
the module does not have (objects of `Tuple`), by their elements' (`Runtime.same_tuple_type`).
"""
function diagonal_vars_isa!(fc::FnCtx, t::CGVal, shape)
    (; vars, ps, va) = shape
    k = va ? length(ps) - 1 : length(ps)
    diag = Any[]
    for V in vars
        pos = Int[i for i in 1:k if ps[i] === V]
        inva = va && ps[end] === V
        (length(pos) >= 2 || inva) && leaf_bound(V.lb) && push!(diag, (V, pos, inva))
    end
    isempty(diag) && return const_value(fc, true)
    lx = layout(fc, t.typ)
    ml = lx.elements::MemoryLayout
    E = ml.elem.T
    ts = fc.cgm.types
    arr = new_local!(fc, RefType(ml.array, true))
    n = new_local!(fc, I32)
    push_val!(fc, t)
    emit!(fc.b, :struct_get, lx.wtype, DATA_FIELD)
    emit!(fc.b, :local_tee, arr)
    emit_memory_length!(fc, ml)
    emit!(fc.b, :local_set, n)
    r = new_local!(fc, I32)
    emit!(fc.b, :i32_const, 1); emit!(fc.b, :local_set, r)
    for (V, pos, inva) in diag
        # (with a `Vararg`: where two elements or more are at its positions)
        if inva
            emit!(fc.b, :local_get, n); emit!(fc.b, :i32_const, k - length(pos) + 2); emit!(fc.b, :i32_ge_s)
            if!(fc.b); open_label!(fc)
        end
        if E isa DataType && isconcretetype(E)
            # (every element of the type `E`)
            if !(V.lb <: E)
                emit!(fc.b, :i32_const, 0); emit!(fc.b, :local_set, r)
            end
        else
            i1 = isempty(pos) ? k + 1 : pos[1]
            e1 = convert_repr(fc, array_element_get!(fc, arr, ml, const_value(fc, i1)), Any)
            t1, g1 = new_local!(fc, I32), new_local!(fc, I32)
            push_val!(fc, e1); emit!(fc.b, :struct_get, ts.jlvalue, 0); emit!(fc.b, :local_tee, t1)
            # (a tuple whose concrete type the module does not have: of the elements' types)
            emit!(fc.b, :i32_const, typeid!(ts, Tuple)); emit!(fc.b, :i32_eq); emit!(fc.b, :local_set, g1)
            # (of the type of the first: by type id, and of objects of `Tuple`, by their elements)
            same!(i::CGVal) = begin
                v = convert_repr(fc, array_element_get!(fc, arr, ml, i), Any)
                eq = new_local!(fc, I32)
                push_val!(fc, v); emit!(fc.b, :struct_get, ts.jlvalue, 0); emit!(fc.b, :local_get, t1)
                emit!(fc.b, :i32_eq); emit!(fc.b, :local_tee, eq)
                emit!(fc.b, :local_get, g1); emit!(fc.b, :i32_and)
                if!(fc.b); open_label!(fc)
                push_val!(fc, call_runtime!(fc, Runtime.same_tuple_type, CGVal[e1, v])); emit!(fc.b, :local_set, eq)
                end!(fc.b); close_label!(fc)
                emit!(fc.b, :local_get, eq); emit!(fc.b, :local_get, r); emit!(fc.b, :i32_and); emit!(fc.b, :local_set, r)
            end
            for p in pos
                p == i1 || same!(const_value(fc, p))
            end
            if inva
                # (the elements after the k-th)
                i = new_local!(fc, I64)
                emit!(fc.b, :i64_const, i1 == k + 1 ? k + 2 : k + 1); emit!(fc.b, :local_set, i)
                block!(fc.b); open_label!(fc)
                loop!(fc.b); open_label!(fc)
                emit!(fc.b, :local_get, i); emit!(fc.b, :local_get, n); emit!(fc.b, :i64_extend_i32_u)
                emit!(fc.b, :i64_gt_s)
                br_if!(fc.b, 1)
                same!(CGVal(Int, Inline, LeafVal[i]))
                emit!(fc.b, :local_get, i); emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_add); emit!(fc.b, :local_set, i)
                br!(fc.b, 0)
                end!(fc.b); close_label!(fc)
                end!(fc.b); close_label!(fc)
            end
            # (its lower bound: of its upper bound, its elements are, `tuple_bounds_type`; a
            # concrete one, of a type the module does not have, is it, `isa` of it)
            if V.lb !== Union{}
                above = new_val!(fc, Bool)
                emit!(fc.b, :local_get, g1)
                if!(fc.b); open_label!(fc)
                assign!(fc, above, tuple_type_isa!(fc, unbox!(fc, e1, Tuple), V.lb; object=true))
                else!(fc.b)
                emit!(fc.b, :local_get, t1); call!(fc.b, above_predicate!(fc.cgm, V.lb))
                assign!(fc, above, pop_val!(fc, Bool))
                end!(fc.b); close_label!(fc)
                push_val!(fc, above); emit!(fc.b, :local_get, r); emit!(fc.b, :i32_and); emit!(fc.b, :local_set, r)
            end
        end
        inva && (end!(fc.b); close_label!(fc))
    end
    emit!(fc.b, :local_get, r)
    return pop_val!(fc, Bool)
end

"""
    emit_isa!(fc, x, T) -> CGVal

`isa(x, T)`: known at compile time from the type of `x`, or a test of its type id.
"""
function emit_isa!(fc::FnCtx, x::SplitUnion, @nospecialize(T))
    possible = findall(M -> M <: x.typ, x.members)
    hits = filter(m -> x.members[m] <: T, possible)
    isempty(hits) && return const_value(fc, false)
    length(hits) == length(possible) && return const_value(fc, true)
    for (j, m) in enumerate(hits)
        push_leaf!(fc, x.tag); emit!(fc.b, :i32_const, m); emit!(fc.b, :i32_eq)
        j > 1 && emit!(fc.b, :i32_or)
    end
    return pop_val!(fc, Bool)
end

function emit_isa!(fc::FnCtx, x::CGVal, @nospecialize(T))
    S = x.typ
    S <: T && return const_value(fc, true)
    typeintersect(S, T) === Union{} && return const_value(fc, false)
    lx = layout(fc, S)
    ts = fc.cgm.types
    # (a tuple of unknown length, an array object: by the type its elements make)
    lx.kind === Boxed && lx.elements !== nothing && S <: Tuple && return tuple_type_isa!(fc, x, T)
    if is_union_tuple(S)
        # of the concrete types of its union elements
        res = const_value(fc, false)
        for C in tuple_combinations(S)
            C <: T || continue
            t = union_tuple_isa!(fc, x, C)
            isconstant(res) ? (res = t) : (push_val!(fc, res); push_val!(fc, t); emit!(fc.b, :i32_or); res = pop_val!(fc, Bool))
        end
        return res
    end
    (lx.kind === Boxed && lx.wtype == fc.cgm.types.jlvalue) ||
        unsupported("isa(::", S, ", ", T, ")")
    if !may_be_tuple_object(T)
        register_tuple_elements!(fc.cgm, T)
        return object_isa!(fc, x, T)
    end
    # (or a tuple whose concrete type the module does not have: an object of `Tuple`, see
    # `tuple_canon_func!`, by its elements)
    res = new_val!(fc, Bool)
    push_val!(fc, x)
    emit!(fc.b, :struct_get, ts.jlvalue, 0)
    emit!(fc.b, :i32_const, typeid!(ts, Tuple))
    emit!(fc.b, :i32_eq)
    if!(fc.b); open_label!(fc)
    assign!(fc, res, tuple_type_isa!(fc, unbox!(fc, x, Tuple), T; object=true))
    else!(fc.b)
    assign!(fc, res, object_isa!(fc, x, T))
    end!(fc.b); close_label!(fc)
    return res
end

# `isa(x, T)` of the object `x` (not of `Tuple`, a tuple whose concrete type the module does not
# have): by its type id
function object_isa!(fc::FnCtx, x::CGVal, @nospecialize(T))
    ts = fc.cgm.types
    T isa UnionAll && (D = tuple_datatype(T)) !== nothing && (T = D)
    if (X = type_singleton(T)) !== nothing
        # `Type{X}`: the type object of X itself
        push_val!(fc, x)
        emit!(fc.b, :global_get, object_global!(fc.cgm.image, something(X)))
        emit!(fc.b, :ref_eq)
        return pop_val!(fc, Bool)
    elseif T isa Union && any(U -> type_singleton(U) !== nothing, Base.uniontypes(T))
        # a union with some: of each member
        res = nothing
        for U in Base.uniontypes(T)
            r = x.typ <: U ? const_value(fc, true) : typeintersect(x.typ, U) === Union{} ? const_value(fc, false) :
                object_isa!(fc, x, U)
            if res === nothing
                res = r
            else
                push_val!(fc, res); push_val!(fc, r); emit!(fc.b, :i32_or)
                res = pop_val!(fc, Bool)
            end
        end
        return res
    end
    if T isa DataType && isconcretetype(T)
        push_val!(fc, x)
        emit!(fc.b, :struct_get, ts.jlvalue, 0)
        emit!(fc.b, :i32_const, typeid!(ts, T))
        emit!(fc.b, :i32_eq)
        return pop_val!(fc, Bool)
    end
    if tests_type_objects(T)
        # some types but not all of their kind (`Type{<:Real}`): a type object by the type it
        # is (see `reflection.jl`)
        push_val!(fc, x)
        call!(fc.b, type_isa_func!(fc.cgm, T))
        return pop_val!(fc, Bool)
    end
    # an abstract type or a union: the concrete types of the closed world that are its
    # subtypes (known when the module is complete)
    isa_types!() = (push_val!(fc, x); emit!(fc.b, :struct_get, ts.jlvalue, 0);
                    call!(fc.b, isa_predicate!(fc.cgm, T)); pop_val!(fc, Bool))
    return isa_types!()
end

# whether `x isa T` of a type `x` depends on more than the kind of type it is
tests_type_objects(@nospecialize(T)) =
    any(K -> typeintersect(K, T) !== Union{} && !(K <: T), (DataType, UnionAll, Union, Core.TypeofBottom))

## ifelse

function emit_ifelse!(fc::FnCtx, c::CGVal, a::CGVal, b::CGVal, @nospecialize(typ))
    c = convert_repr(fc, c, Bool)
    if isconstant(c)
        return convert_repr(fc, constant_value(c) ? a : b, typ)
    end
    a = convert_repr(fc, a, typ)
    b = convert_repr(fc, b, typ)
    l = layout(fc, typ)
    l.kind === Ghost && return a
    for (i, leaf) in enumerate(l.leaves)
        push_leaf!(fc, a.leaves[i])
        push_leaf!(fc, b.leaves[i])
        push_val!(fc, c)
        if leaf.type isa RefType
            emit!(fc.b, :select_t, ValType[leaf.type])
        else
            emit!(fc.b, :select)
        end
    end
    return pop_val!(fc, typ)
end

memory_type(@nospecialize(R)) = GenericMemory{R.parameters[1],R.parameters[2],R.parameters[3]}

"""
    new_expr!(fc, args) -> CGVal

`Core._expr(head, args...)`, what `Expr(head, args...)` calls: an `Expr` whose arguments are a
new `Vector{Any}` of the values `args`; as natively (`jl_f__expr`), without a head an
ArgumentError, of a head that is not a `Symbol` a TypeError.
"""
function new_expr!(fc::FnCtx, args::Vector{CGVal})
    isempty(args) && return throw_error!(fc, Runtime.Exprs.throw_no_head)
    head = args[1]
    if !(head.typ <: Symbol)
        head = call_runtime!(fc, Runtime.Exprs.expr_head, CGVal[convert_repr(fc, head, Any)])
        head.kind === Bottom && return head
    end
    v = call_runtime!(fc, Runtime.Exprs.expr_args, CGVal[const_value(fc, length(args) - 1)])
    for i in 2:length(args)
        call_runtime!(fc, Runtime.Exprs.set_arg!, CGVal[v, const_value(fc, i - 1), convert_repr(fc, args[i], Any)])
    end
    return emit_new!(fc, Expr, CGVal[convert_repr(fc, head, Symbol), v])
end

"""
    emit_apply_iterate!(fc, args, typ) -> CGVal

`Core._apply_iterate(iterate, f, xs...)`, the call of `f` with the elements of the `xs`
(splatting). Supported for `f = Core.tuple` (building a tuple) with tuples and vectors.
"""
function emit_apply_iterate!(fc::FnCtx, args::Vector{Any}, @nospecialize(typ))
    f = args[2]::CGVal
    (isconstant(f) && constant_value(f) === Core.tuple) ||
        unsupported("splatting into a call of ", isconstant(f) ? constant_value(f) : f.typ)
    xs = CGVal[a for a in args[3:end]]
    # elements known at compile time
    if all(x -> x.typ isa DataType && x.typ <: Tuple && !Base.isvatuple(x.typ), xs)
        elems = CGVal[]
        for x in xs
            append!(elems, tuple_elements(fc, x))
        end
        return make_tuple(fc, typ, elems)
    end
    # a tuple of unknown length, from one vector
    l = layout(fc, typ)
    (length(xs) == 1 && l.kind === Boxed && l.elements !== nothing) ||
        unsupported("splatting ", join([diagnostic_string(x.typ) for x in xs], ", "), " into a tuple")
    v = xs[1]
    V = v.typ
    (V isa DataType && V <: Array && ndims(V) == 1 && eltype(V) <: l.elements.elem.T &&
     memory_layout(fc.cgm.types, eltype(V)).array == l.elements.array) ||
        unsupported("splatting a ", V, " into a tuple")
    ml = l.elements::MemoryLayout
    # copy the elements: a new array of the vector's length, from its first element
    ref = get_field(fc, v, 1)
    n = get_field(fc, get_field(fc, v, 2), 1)
    arr = new_local!(fc, RefType(ml.array, true))
    push_val!(fc, n)
    emit!(fc.b, :i32_wrap_i64)
    if ml.stride != 1
        emit!(fc.b, :i32_const, ml.stride); emit!(fc.b, :i32_mul)
    end
    emit!(fc.b, :array_new_default, ml.array)
    emit!(fc.b, :local_set, arr)
    emit!(fc.b, :local_get, arr)
    emit!(fc.b, :i32_const, 0)
    push_element_address!(fc, ref, ml)
    push_val!(fc, n)
    emit!(fc.b, :i32_wrap_i64)
    if ml.stride != 1
        emit!(fc.b, :i32_const, ml.stride); emit!(fc.b, :i32_mul)
    end
    emit!(fc.b, :array_copy, ml.array, ml.array)
    ts = fc.cgm.types
    E = eltype(V)
    mv = memory_layout(ts, E)
    if mv.elem.kind !== Ghost && (mv.boxed || mv.elem.kind === Boxed || mv.storage isa RefType)
        # an element never stored (a null): read as an element of the vector is, an
        # UndefRefError, or its zero bits where natively it is that (`check_defined!`), which
        # the tuple then has
        k = new_local!(fc, I32)
        # (a reference to the element `k` of the copy; its memory is not read)
        elem = CGVal(ref.typ, Inline, LeafVal[ref.leaves[1], arr, k])
        nobc = const_value(fc, false)
        emit!(fc.b, :i32_const, 0); emit!(fc.b, :local_set, k)
        block!(fc.b); open_label!(fc)
        loop!(fc.b); open_label!(fc)
        emit!(fc.b, :local_get, k); push_val!(fc, n); emit!(fc.b, :i32_wrap_i64)
        emit!(fc.b, :i32_ge_u)
        br_if!(fc.b, 1)
        e = emit_memoryrefget!(fc, elem, nobc, E)
        zero_defined(E) && emit_memoryrefset!(fc, elem, e, nobc)
        emit!(fc.b, :local_get, k); emit!(fc.b, :i32_const, 1); emit!(fc.b, :i32_add); emit!(fc.b, :local_set, k)
        br!(fc.b, 0)
        end!(fc.b); close_label!(fc)
        end!(fc.b); close_label!(fc)
    end
    emit!(fc.b, :i32_const, typeid!(ts, typ))
    emit!(fc.b, :i32_const, 0)
    emit!(fc.b, :local_get, arr)
    emit!(fc.b, :struct_new, l.wtype)
    return pop_val!(fc, typ)
end

"""
`fieldtype(T, f)` of a concrete type `T` known at compile time and a field name (or index) `f`
known at run time (`setproperty!` converts to it): the type of the field it names, by a chain
of tests; a name that is not a field's is a FieldError, an index out of range a BoundsError,
as natively.
"""
function fieldtype_dynamic!(fc::FnCtx, @nospecialize(T), f::CGVal, @nospecialize(typ))
    n = fieldcount(T)
    if f.typ === Symbol
        idx = field_index_of!(fc, T, f)
        push_val!(fc, idx); emit!(fc.b, :i64_eqz)
        if!(fc.b); throw_error!(fc, Runtime.throw_field_error, () -> convert_repr(fc, const_value(fc, T), Any), f); end!(fc.b)
    else
        idx = index_value(fc, f)
        push_val!(fc, idx); emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_sub)
        emit!(fc.b, :i64_const, n); emit!(fc.b, :i64_ge_u)
        if!(fc.b); throw_error!(fc, Runtime.throw_bounds_error, () -> convert_repr(fc, const_value(fc, T), Any), idx); end!(fc.b)
    end
    # (one type for every field: that one)
    fts = Any[fieldtype(T, k) for k in 1:n]
    allequal(fts) && !isempty(fts) && return convert_repr(fc, const_value(fc, fts[1]), typ)
    r = new_local!(fc, jlvalue_ref(fc.cgm.types))
    for k in 1:n
        push_val!(fc, idx); emit!(fc.b, :i64_const, k); emit!(fc.b, :i64_eq)
        if!(fc.b)
        push_val!(fc, convert_repr(fc, const_value(fc, fts[k]), Any)); emit!(fc.b, :local_set, r)
        end!(fc.b)
    end
    emit!(fc.b, :local_get, r)
    return convert_repr(fc, pop_val!(fc, Any), typ)
end
