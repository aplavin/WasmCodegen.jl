# The pseudo-runtime's printing of values in the context of their type (`:typeinfo` of an
# `IOContext`, a value of type `Any`): Base tests and takes apart that type with `isa`, `==`
# and `fieldtype`, here through typed type operations (`<:` and `==` of types are tables of
# the module's types, `Runtime.map_type` a table of a function of types; see
# `reflection.jl`). The same results as Base's. Applied with juliac's trim patches (see
# `patches.jl`).

let R = WasmCodegen.Runtime
    @eval Base begin
        # (`get(io, :typeinfo, Any) == typeof(p)`: the context's type, if a type, equal to the pair's)
        function isdelimited(io::IO, p::Pair)
            t = get(io, :typeinfo, Any)
            return !(has_tight_type(p) || (t isa Type && t == typeof(p)))
        end
        # (`p isa typeinfo <: Pair`: a pair's type is concrete, so `p isa t` is `typeof(p) <: t`)
        function gettypeinfos(io::IO, p::Pair)
            t = get(io, :typeinfo, Any)
            # (as Base's `p isa typeinfo` where the context's is no type)
            t isa Type || throw(TypeError(:isa, "", Type, t))
            typeof(p) <: t && t <: Pair || return Pair{Type,Type}(Any, Any)
            return Pair{Type,Type}($(R.map_type)($(R.pair_first_type), t), $(R.map_type)($(R.pair_second_type), t))
        end
        # (Base's loop over the two fields, of two types, unrolled; the context's entries
        # `Pair{Symbol,Any}`s, whatever the type)
        function show(io::IO, p::Pair)
            isdelimited(io, p) && return show_pairtyped(io, p)
            typeinfos = gettypeinfos(io, p)
            _show_pair_part(io, typeinfos.first, p.first)
            print(io, get(io, :compact, false)::Bool ? "=>" : " => ")
            _show_pair_part(io, typeinfos.second, p.second)
            return nothing
        end
        function _show_pair_part(io::IO, typeinfo::Type, x)
            io_i = IOContext(io, Pair{Symbol,Any}(:typeinfo, typeinfo))
            isdelimited(io_i, x) || print(io, "(")
            show(io_i, x)
            isdelimited(io_i, x) || print(io, ")")
        end
        # (`X isa typeinfo` is `typeof(X) <: typeinfo`; `typeinfo_eltype` a table, `nothing` as
        # `Runtime.NoEltype`)
        function typeinfo_prefix(io::IO, X)
            typeinfo = get(io, :typeinfo, Any)::Type
            if !(typeof(X) <: typeinfo)
                typeinfo = Any
            end
            e = $(R.map_type)($(R.typeinfo_eltype), typeinfo)
            eltype_ctx = e === $(R.NoEltype) ? nothing : e
            eltype_X = eltype(X)
            if X isa AbstractDict
                if eltype_X == eltype_ctx
                    sprint(show_type_name, typeof(X).name; context=io), false
                elseif !isempty(X) && _typeinfo_implicit(keytype(X)) && _typeinfo_implicit(valtype(X))
                    sprint(show_type_name, typeof(X).name; context=io), true
                else
                    sprint(print, typeof(X); context=io), false
                end
            else
                if eltype_X == eltype_ctx
                    "", false
                elseif !isempty(X) && _typeinfo_implicit(eltype_X)
                    "", true
                elseif print_without_params(eltype_X)
                    sprint(show_type_name, unwrap_unionall(eltype_X).name; context=io), false
                else
                    sprint(print, eltype_X; context=io), false
                end
            end
        end
        # (Base's `show_delim_array` and `show` of a named tuple, with the context's entry a
        # `Pair{Symbol,Any}`: `:typeinfo => t` of a type `t` known only at run time is
        # `Pair{Symbol,typeof(t)}`, whose constructor converts `t` to its own field type by a
        # dynamic call. Of a named tuple, Base's two loops over its fields unrolled: in them, a
        # field of a named tuple of fields of different types is of all their types, which
        # inference merges into abstract ones, and is shown by a dynamic call)
        function show(io::IO, t::NamedTuple)
            if !namedtuple_fields_exact(t)
                show(io, typeof(t))
                print(io, "(")
                show(io, Tuple(t))
                print(io, ")")
                return
            end
            if nfields(t) == 0
                print(io, "NamedTuple()")
            else
                typeinfo = get(io, :typeinfo, Any)
                print(io, "(")
                show_namedtuple_fields(io, t, t isa typeinfo <: NamedTuple, typeinfo)
                print(io, ")")
            end
        end
        # whether each field of the named tuple holds a value of its field's type itself (not of
        # a subtype of an abstract one, nor of a member of a `Union`)
        @generated namedtuple_fields_exact(t::NamedTuple) =
            Expr(:&&, true, (:(typeof(getfield(t, $i)) === fieldtype(typeof(t), $i)) for i in 1:fieldcount(t))...)
        # the fields of the named tuple, each in the context of its field's type in `typeinfo` if
        # `typed` (the named tuple being of that type), else of `Any`
        @generated function show_namedtuple_fields(io::IO, t::NamedTuple, typed::Bool, typeinfo)
            n = fieldcount(t)
            Expr(:block, (quote
                show_sym(io, fieldname(typeof(t), $i))
                print(io, " = ")
                show(IOContext(io, Pair{Symbol,Any}(:typeinfo, typed ? fieldtype(typeinfo, $i) : Any)), getfield(t, $i))
                $(n == 1 ? :(print(io, ",")) : i < n ? :(print(io, ", ")) : nothing)
            end for i in 1:n)..., nothing)
        end
        show_delim_array(io::IO, itr, op, delim, cl, delim_one, i1=1, n=typemax(Int)) =
            show_delim_iterated(io, itr, op, delim, cl, delim_one, i1, n)
        function show_delim_iterated(io::IO, itr, op, delim, cl, delim_one, i1, n)
            print(io, op)
            if !show_circular(io, itr)
                recur_io = IOContext(io, Pair{Symbol,Any}(:SHOWN_SET, itr))
                y = iterate(itr)
                first = true
                i0 = i1-1
                while i1 > 1 && y !== nothing
                    y = iterate(itr, y[2])
                    i1 -= 1
                end
                if y !== nothing
                    typeinfo = get(io, :typeinfo, Any)
                    while true
                        x = y[1]
                        y = iterate(itr, y[2])
                        show(IOContext(recur_io, Pair{Symbol,Any}(:typeinfo, itr isa typeinfo <: Tuple ?
                                                                  fieldtype(typeinfo, i1+i0) :
                                                                  typeinfo)),
                             x)
                        i1 += 1
                        if y === nothing || i1 > n
                            delim_one && first && print(io, delim)
                            break
                        end
                        first = false
                        print(io, delim)
                        print(io, ' ')
                    end
                end
            end
            print(io, cl)
        end
        # (of a tuple, each element shown as the type of its place, one by one: in Base's loop, an
        # element of a tuple of elements of different types is of all their types, and is shown by a
        # dynamic call. Of 32 elements or more, Base's loop, as Base's functions of tuples have it)
        show_delim_array(io::IO, itr::Any32, op, delim, cl, delim_one, i1=1, n=typemax(Int)) =
            show_delim_iterated(io, itr, op, delim, cl, delim_one, i1, n)
        function show_delim_array(io::IO, itr::Tuple, op, delim, cl, delim_one, i1=1, n=typemax(Int))
            print(io, op)
            if !show_circular(io, itr)
                recur_io = IOContext(io, Pair{Symbol,Any}(:SHOWN_SET, itr))
                typeinfo = get(io, :typeinfo, Any)
                # the places shown: `n` from `i1`, as far as there are
                stop = n > length(itr) - i1 ? length(itr) : i1 - 1 + n
                show_delim_elements(io, recur_io, typeinfo, itr isa typeinfo <: Tuple, itr, 1, i1, stop, delim)
                delim_one && i1 == stop && print(io, delim)
            end
            print(io, cl)
        end
        # the elements `rest` of a tuple from its place `k` on, those from `i1` to `stop` shown, in the
        # context's `typeinfo`, or in its type at their place if `istuple`, the tuple being of it
        show_delim_elements(io::IO, recur_io::IO, typeinfo, istuple, ::Tuple{}, k, i1, stop, delim) = nothing
        function show_delim_elements(io::IO, recur_io::IO, typeinfo, istuple, rest::Tuple, k, i1, stop, delim)
            if i1 <= k <= stop
                k > i1 && (print(io, delim); print(io, ' '))
                show(IOContext(recur_io, Pair{Symbol,Any}(:typeinfo, istuple ? fieldtype(typeinfo, k) : typeinfo)), first(rest))
            end
            show_delim_elements(io, recur_io, typeinfo, istuple, tail(rest), k + 1, i1, stop, delim)
        end
        # (Base's `show` of an object whose type has no `show` of its own, for the object's own type:
        # each field shown as the type of its field, one by one, and the bytes of a primitive type
        # by its value. Base's has the object as `Any` (`@nospecialize`, `inferencebarrier`), its
        # fields read by reflection at run time)
        show(io::IO, x) = show_default(io, x)
        show_default(io::IO, x) = _show_default(io, x)
        function _show_default(io::IO, x)
            t = typeof(x)
            show(io, t)
            print(io, '(')
            if fieldcount(t) != 0 || sizeof(x) == 0
                if !show_circular(io, x)
                    recur_io = IOContext(io, Pair{Symbol,Any}(:SHOWN_SET, x), Pair{Symbol,Any}(:typeinfo, Any))
                    show_default_fields(io, recur_io, x)
                end
            else
                # (the bytes from the last, as Base prints them)
                print(io, "0x")
                bytes = reinterpret(NTuple{sizeof(x),UInt8}, x)
                for i in sizeof(x):-1:1
                    print(io, string(bytes[i], base = 16, pad = 2))
                end
            end
            print(io, ')')
        end
        @generated function show_default_fields(io::IO, recur_io::IO, x)
            n = fieldcount(x)
            Expr(:block, (:(isdefined(x, $i) ? show(recur_io, getfield(x, $i)) : print(io, undef_ref_str);
                            $(i < n ? :(print(io, ", ")) : nothing)) for i in 1:n)..., nothing)
        end
        # (a set is no tuple: `itr isa typeinfo <: Tuple` never holds, and each element is shown
        # in the context's `typeinfo`)
        function show_delim_array(io::IO, itr::AbstractSet, op, delim, cl, delim_one, i1=1, n=typemax(Int))
            print(io, op)
            if !show_circular(io, itr)
                recur_io = IOContext(io, :SHOWN_SET => itr)
                y = iterate(itr)
                first = true
                while i1 > 1 && y !== nothing
                    y = iterate(itr, y[2])
                    i1 -= 1
                end
                if y !== nothing
                    typeinfo = get(io, :typeinfo, Any)
                    while true
                        x = y[1]
                        y = iterate(itr, y[2])
                        show(IOContext(recur_io, Pair{Symbol,Any}(:typeinfo, typeinfo)), x)
                        i1 += 1
                        if y === nothing || i1 > n
                            delim_one && first && print(io, delim)
                            break
                        end
                        first = false
                        print(io, delim)
                        print(io, ' ')
                    end
                end
            end
            print(io, cl)
        end
    end
end
