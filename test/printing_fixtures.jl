# The fixtures of test/printing.jl and their results natively, computed here, before the trim
# patches, with Base's own printing. Printing in a closed world (trim/wasm-base.jl,
# wasm-show.jl, wasm-print.jl): types known
# only at run time (through a table of the module's types), enums and functions (their
# module prefixes: the bindings' visibility, computed at compile time), values shown in the
# context of their type (`:typeinfo`), and `print`/`string` of many arguments.

# (an enum with an instance visible from Main, and a function so)
@eval Main module PrintVisible
export pv_shown, pv_f
@enum PVE pv_shown pv_hidden
pv_f() = 1
end
@eval Main using .PrintVisible

# types without a `show` of their own, visible from Main (their names print alike natively and as
# juliac prints types): `show_structs`
@eval Main module PrintStructs
export PSLabel, PSMixed, PSHolder, PSPartial, PS32
struct PSLabel; label::Symbol; end
struct PSMixed; n::Int; s::String; x::Float64; c::Char; k::Union{Nothing,Int}; label::PSLabel; end
struct PSHolder; items::Vector{PSLabel}; first::PSMixed; end
mutable struct PSPartial; a::Int; b::String; PSPartial(a) = new(a); end
primitive type PS32 32 end
end
@eval Main using .PrintStructs

module PrintingTests

using Test

module Outer
module Inner
struct T; x::Int; end
end
end

# types known only at run time, and their names as juliac prints them (`show(io, ::Type)` of
# juliac-trim-base.jl: no modules, no aliases, `?` for a parameter other than a type, an
# `Int`, a `Symbol` or a type variable, a `where` without bounds)
const TYPES = Any[Int, Vector{String}, Dict{String,Int}, Union{Nothing,Int}, Outer.Inner.T, Pair{Symbol,Any},
                  Val{true}, Val{:a}, Union{Int,String,Nothing}, Vector{T} where T]
const TYPE_NAMES = ["Int64", "Array{String, 1}", "Dict{String, Int64}", "Union{Nothing, Int64}", "T",
                    "Pair{Symbol, Any}", "Val{?}", "Val{:a}", "Union{Nothing, Union{Int64, String}}",
                    "Array{T, 1} where T"]
type_str(i::Int) = (io = IOBuffer(); show(io, TYPES[i]::Type); s = String(take!(io)); (sizeof(s), hash(s)))

# enums and functions
@enum Fruit apple banana
const ENUMS = Any[apple, banana, Base.MPFR.MPFRRoundNearest, Main.PrintVisible.pv_shown, Main.PrintVisible.pv_hidden]
const FUNCS = Function[push!, Base.Iterators.filter, type_str, Main.PrintVisible.pv_f, sort!, Base.Filesystem.joinpath, +]
shown(x) = (io = IOBuffer(); show(io, x); s = String(take!(io)); (sizeof(s), hash(s)))
enum_shown(i::Int) = (x = ENUMS[i]; x isa Fruit ? shown(x) : x isa Base.MPFR.MPFRRoundingMode ? shown(x) : shown(x::Main.PrintVisible.PVE))
fruit_shown(i::Int) = shown((apple, banana)[i])   # (the enum's type known at compile time)
# (a function of a type not known at compile time, with a fallback other than show_default)
fallback_show(io::IO, @nospecialize(f)) = print(io, "?")
func_str(i::Int, compact::Bool) = (io = IOBuffer(); Base.show_function(io, FUNCS[i], compact, fallback_show);
                                   s = String(take!(io)); (sizeof(s), hash(s)))
func_shown(i::Int) = func_str(i, false)
func_printed(i::Int) = func_str(i, true)

# values shown in the context of their type: a Set{String}, a Dict{String,Float64}
# (Pair{String,Float64}), nested Dicts, a Pair in a context of another Pair type
struct Stamp
    t::Int
end
Base.show(io::IO, s::Stamp) = print(io, "Stamp(", s.t, ")")
Base.typeinfo_implicit(::Type{Stamp}) = true
@noinline pt_names(n::Int) = n > 1 ? Set(["a", "b"]) : Set(["c"])
@noinline pt_values(n::Int) = n > 1 ? Dict("A" => 1.5, "B" => -2.0) : Dict("C" => 0.25)
@noinline pt_nested(n::Int) = Dict("x" => Dict("y" => n), "z" => Dict{String,Int}())
function show_typeinfo(io::IO, n::Int)
    print(io, string("urls: ", pt_names(n)), '\n')
    print(io, string("values: ", pt_values(n)), '\n')
    print(io, pt_nested(n), '\n')
    show(io, "x" => 1.0); println(io)
    show(IOContext(io, :typeinfo => Pair{String,Float64}), "y" => 2.0); println(io)
    show(IOContext(io, :typeinfo => Pair{Any,Any}), "z" => n); println(io)
    show(IOContext(io, :typeinfo => Pair{String,Int}), "w" => 1 => 2); println(io)
    # (the type of the elements is implied by their values: `typeinfo_implicit`, which has
    # methods of packages, as Dates')
    show(io, [n => 2.0, 3 => 4.0]); println(io)
    show(io, [Stamp(n)]); println(io)
    show(io, [Stamp(n) => 1]); println(io)
end
show_typeinfo_wasm(n::Int) = (show_typeinfo(Core.stdout, n); Int32(0))

# print and string of more arguments than Base specializes on (32 here)
many(n::Int) = (s = string("a", n, "b", n + 1, "c", n + 2, "d", n + 3, "e", n + 4, "f", n + 5, "g", n + 6); (sizeof(s), hash(s)))

# tuples and named tuples, shown in the context of their type (`show_delim_array`: an element
# in the context of its field's type, of the context's `typeinfo` known only at run time)
@noinline group_key(n::Int) = (; ix = (n, n + 1), id = n)
# elements of more types than a call is split into, some in places of `Union` types: the tuple of
# a named tuple of such fields, which is of no concrete type where it is shown (as `show` of the
# named tuple shows it after its type)
@noinline mixed_row(n::Int) = @NamedTuple{label::Symbol, pair::Union{Nothing,NTuple{2,Symbol}}, x::Float64, s::String, c::Char, k::Union{Nothing,Int}}(
    (:A, isodd(n) ? nothing : (:R, :L), 1.5, "s", 'c', n > 2 ? n : nothing))
function show_tuples(io::IO, n::Int)
    print(io, group_key(n), '\n')
    print(io, string((n, 2.5, "s")), '\n')
    show(IOContext(io, :typeinfo => Tuple{Int,Float64}), (n, 1.5)); println(io)
    show(IOContext(io, :typeinfo => Tuple{Any,Any}), (n, 1.5f0)); println(io)
    show(IOContext(io, :typeinfo => Tuple{Int,Float32}), (n, 1.5f0)); println(io)
    show(io, [(n, 1.5f0)]); println(io)
    show(IOContext(io, :typeinfo => @NamedTuple{a::Int, b::Float32}), (a = n, b = 1.5f0)); println(io)
    show(IOContext(io, :typeinfo => Tuple{Int,Vararg{Float64}}), (n, 1.0, 2.0)); println(io)
    show(IOContext(io, :compact => true), [(n, 1.0), (2, 3.0)]); println(io)
    show(io, [group_key(n), group_key(n + 1)]); println(io)
    show(io, ((n, 2), (; a = n, b = (3.0, "t")))); println(io)
    show(io, Tuple(mixed_row(n))); println(io)
    print(io, string("rows ", Tuple(mixed_row(n + 1)), " and ", Tuple(mixed_row(n + 2))), '\n')
    show(io, (n, 1.5, "s", 'c', :t, 0x01)); println(io)
    show(io, (n,)); println(io)
    show(io, ()); println(io)
    show(io, zip(1:n, "ab", (1.5, 2.5))); println(io)
end
show_tuples_wasm(n::Int) = (show_tuples(Core.stdout, n); Int32(0))

# objects of types without a `show` of their own (`_show_default`): of fields of several types,
# one of a `Union` type, nested, undefined, in vectors, named tuples and messages; of a primitive type
function show_structs(io::IO, n::Int)
    label = Main.PSLabel(n > 1 ? :I : :Q)
    mixed = Main.PSMixed(n, "s", 1.5, 'c', n > 1 ? n : nothing, label)
    show(io, label); println(io)
    print(io, mixed, '\n')
    show(io, Main.PSHolder([label, Main.PSLabel(:V)], mixed)); println(io)
    show(io, Main.PSPartial(n)); println(io)
    show(io, [label, Main.PSLabel(:U)]); println(io)
    show(io, (; IF = n, product = label)); println(io)
    print(io, string("no data of ", label, " in IF ", n), '\n')
    show(io, reinterpret(Main.PS32, (UInt8(n), 0x02, 0xab, 0x0c))); println(io)
end
show_structs_wasm(n::Int) = (show_structs(Core.stdout, n); Int32(0))

# a value in units, shown with them: its type's parameter, which a `show` of a value of an
# abstract type of it (`NTUnit`) finds only at run time
struct NTUnit{U}; x::Float64; end
Base.show(io::IO, q::NTUnit{U}) where {U} = print(io, q.x, ' ', U)
# named tuples of fields of more types than a call is split into, three of them values in
# different units (in a loop over the fields, all three of the abstract `NTUnit`); one field;
# none; in the context of their type; nested; and in a message
@noinline unit_row(n::Int) = (time = n, freq = NTUnit{:GHz}(1.5n), baseline = (:A, :B), IF = n + 1, product = (:R, :L),
                              uv = NTUnit{:m}(2.5), w = NTUnit{:s}(0.5))
function show_namedtuples(io::IO, n::Int)
    show(io, unit_row(n)); println(io)
    show(io, (x = NTUnit{:GHz}(n),)); println(io)
    show(io, NamedTuple()); println(io)
    show(IOContext(io, :typeinfo => @NamedTuple{x::Float32, f::NTUnit{:Hz}}), (x = Float32(n), f = NTUnit{:Hz}(1.0))); println(io)
    show(io, (row = unit_row(n), key = (n, NTUnit{:m}(n)))); println(io)
    print(io, string("more than one visibility of ", unit_row(n)), '\n')
end
show_namedtuples_wasm(n::Int) = (show_namedtuples(Core.stdout, n); Int32(0))

# the text of a caught exception whose message shows a named tuple
@noinline check_group(n::Int) = n > 0 ? throw(ArgumentError(string("no group ", group_key(n)))) : n
function group_error_text(n::Int)
    try
        check_group(n)
    catch e
        return sprint(showerror, e)
    end
    return ""
end
group_error_text_wasm(n::Int) = (println(Core.stdout, group_error_text(n)); Int32(0))

# (natively, with Base's printing: the references)
const REFS = Dict{Any,Any}()
for i in 1:length(ENUMS); REFS[(:enum_shown, i)] = enum_shown(i); end
for i in 1:2; REFS[(:fruit_shown, i)] = fruit_shown(i); end
for i in 1:length(FUNCS); REFS[(:func_shown, i)] = func_shown(i); REFS[(:func_printed, i)] = func_printed(i); end
for n in (1, 2); REFS[(:show_typeinfo, n)] = sprint(show_typeinfo, n); end
REFS[(:many, 3)] = many(3)
for n in (1, 2); REFS[(:show_tuples, n)] = sprint(show_tuples, n); end
for n in (1, 2); REFS[(:show_structs, n)] = sprint(show_structs, n); end
for n in (1, 2); REFS[(:show_namedtuples, n)] = sprint(show_namedtuples, n); end
REFS[(:group_error_text, 3)] = group_error_text(3) * "\n"
# (an invalid value of an enum: Base prefixes its module)
const INVALID = reinterpret(Fruit, Int32(17))
invalid_shown() = shown(INVALID)
REFS[(:invalid_shown,)] = invalid_shown()

end
