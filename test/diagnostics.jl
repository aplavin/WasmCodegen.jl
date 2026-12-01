# Diagnostics of unsupported constructs stay bounded when the code has values and types of
# deeply nested parametric types: recording them and printing the report are cut off.
module BoundedDiagnostics
struct W{A,B} end
nest(T, k) = k == 0 ? T : (S = nest(T, k - 1); W{S,S})
big() = nest(Int, 18)   # printed in full: 2.6 MB (no const binding: not printed as an alias)
# (an `apply_type` still unsupported, of a wrapper known only at run time, whose statement holds
# the big type)
const SINK = Ref{Any}(W)
apply_dynamic(x) = SINK[]{typeof(x), typeof(x)}
id(x) = x
wherearg(x::T) where T = x
loop(n::Int) = (s = 0; for k in 1:n; s += k; end; s)
import WasmCodegen
# the allocations of `f(args...)` in the world the code generator runs in (juliac's patches,
# which print a type by rendering it whole, are after it)
function allocated(f, args...)
    run() = Base.invoke_in_world(WasmCodegen.COMPILER_WORLD[], f, args...)
    run()
    return @allocated run()
end
end

@testset "bounded diagnostics" begin
    B = BoundedDiagnostics
    maxlen = WasmCodegen.DIAGNOSTIC_MAXLEN
    @test WasmCodegen.limited_sprint(print, "abc") == "abc"
    s = WasmCodegen.limited_sprint(show, B.big())
    @test occursin("W{W{W{", s) && endswith(s, "…") && sizeof(s) <= maxlen + sizeof("…")
    @test WasmCodegen.limited_sprint(print, "αβγ"; maxlen = 3) == "α…"
    instance(f, argtypes...) = Base.specialize_method(which(f, argtypes), Tuple{typeof(f), argtypes...}, Core.svec())
    s = WasmCodegen.diagnostic_string("in ", instance(B.apply_dynamic, B.big()))
    @test startswith(s, "in MethodInstance for ") && occursin("apply_dynamic(::", s)
    @test endswith(s, "…") && sizeof(s) <= maxlen + sizeof("…")
    # printed as `show` prints them
    for mi in (instance(B.nest, Type{Int}, Int), instance(sum, Vector{Int}), instance(Iterators.reverse, Vector{Int}))
        @test WasmCodegen.diagnostic_string(mi) == sprint(show, mi)
    end

    c = WasmCodegen.compile(B.apply_dynamic, (B.big(),); config = test_config(trim = :unsafe, optimize = nothing))
    @test length(c.cgm.diagnostics) == 1
    err = only(c.cgm.diagnostics).second
    @test all(x -> !(x isa AbstractString) || sizeof(x) < 3maxlen, err.context)
    msg = sprint(showerror, err)
    @test occursin("apply_type of types not known", msg) && occursin("the statement", msg)
    @test sizeof(msg) < 10maxlen

    report = try
        WasmCodegen.compile(B.apply_dynamic, (B.big(),); config = test_config(optimize = nothing))
        ""
    catch e
        e isa WasmCodegen.UnsupportedConstructs || rethrow()
        sprint(showerror, e)
    end
    @test startswith(report, "1 unsupported constructs (1 distinct):")
    @test occursin("apply_type of types not known", report) &&
          occursin(r"in MethodInstance for \S*apply_dynamic\(::", report)
    @test sizeof(report) < 10maxlen

    # a helper whose body is unsupported: every caller reports it (none calls the trapping
    # helper unseen), and an error that is not an unsupported construct is not taken for one
    let cgm = WasmCodegen.compile(B.loop, (Int,); config = test_config(optimize = nothing)).cgm
        info = first(values(cgm.funcs))
        ctx() = WasmCodegen.FnCtx(cgm, info, nothing, WasmCodegen.Builder(cgm.mod,
                    WasmCodegen.add_func!(cgm.mod, WasmCodegen.helper_name(cgm, "t"), WasmCodegen.ValType[], WasmCodegen.ValType[])))
        outlined(key, body) = WasmCodegen.call_outlined!(ctx(), key, "t_helper", WasmCodegen.CGVal[], Nothing, body)
        for _ in 1:2
            @test try outlined(:t_unsupported, (hfc, hargs) -> WasmCodegen.unsupported("a thing")); false catch e
                e isa WasmCodegen.Unsupported && sprint(showerror, e) == sprint(showerror, WasmCodegen.Unsupported("a thing")) && isempty(e.context)
            end
        end
        @test_throws ErrorException outlined(:t_error, (hfc, hargs) -> error("a bug"))
        @test !haskey(cgm.helpers, (:outline_unsupported, :t_error))
    end

    # method and code instances in a statement: printed as `show` prints them, rendering no more
    # of their signatures than is printed
    B.id(1)
    small = instance(B.id, Int)
    m = only(methods(B.wherearg))
    unspecialized = Base.specialize_method(m, m.sig, Core.svec())
    @test WasmCodegen.diagnostic_string(unspecialized) == sprint(show, unspecialized) ==
          "MethodInstance for $(B).wherearg(::T) where T"
    for x in (small, small.cache, unspecialized)
        stmt = Expr(:invoke, x, Core.Argument(2))
        @test WasmCodegen.diagnostic_statement(stmt, Int) == sprint(show, stmt) * "::Int64"
        # (and quoted, a constant operand)
        stmt = Expr(:call, Core.Argument(1), QuoteNode(x))
        @test WasmCodegen.diagnostic_statement(stmt, Int) == sprint(show, stmt) * "::Int64"
    end
    # the work of rendering, as allocations: `show` of the statement renders the whole 2.6 MB
    # signature in a buffer first; its diagnostic, no more than it prints
    stmt = Expr(:invoke, instance(B.id, B.big()), Core.Argument(2))
    @test B.allocated(WasmCodegen.limited_sprint, show, stmt) > 2_000_000
    @test B.allocated(WasmCodegen.diagnostic_statement, stmt, Int) < 200_000
    @test B.allocated(WasmCodegen.diagnostic_string, instance(B.id, B.big())) < 200_000
    stmt = Expr(:call, Core.Argument(1), QuoteNode(instance(B.id, B.big())))
    @test B.allocated(WasmCodegen.limited_sprint, show, stmt) > 2_000_000
    @test B.allocated(WasmCodegen.diagnostic_statement, stmt, Int) < 200_000

    # an error of the structurizer
    ir = Base.code_ircode(B.loop, (Int,))[1][1]
    k = findfirst(x -> x isa Core.GotoNode, ir.stmts.stmt)
    ir.stmts.stmt[k] = Core.GotoNode(999)
    err = try WasmCodegen.structurize_or_unsupported(ir) catch e; e end
    @test err isa WasmCodegen.Unsupported
    @test startswith(sprint(showerror, err), "WasmCodegen: unsupported: structurizing the IR: BoundsError")

    # the result of a statement that cannot be converted to its type, in a statement with an
    # instance of a huge signature
    c = WasmCodegen.compile(B.loop, (Int,); config = test_config(optimize = nothing))
    info = c.cgm.funcs[instance(B.loop, Int)]
    fc = WasmCodegen.FnCtx(c.cgm, info, nothing, WasmBuilder.Builder(c.cgm.mod, info.func))
    stmt = Expr(:invoke, instance(B.id, B.big()), Core.Argument(2))
    err = try
        WasmCodegen.convert_result(fc, WasmCodegen.CGVal(Nothing, WasmCodegen.Ghost, WasmCodegen.LeafVal[]), stmt, Any)
    catch e
        e
    end
    @test err isa WasmCodegen.Unsupported
    msg = sprint(showerror, err)
    @test occursin("boxing the ghost Nothing without its value", msg)
    @test occursin("in the result of :(\$(Expr(:invoke, MethodInstance for ", msg) && occursin("id(::", msg)
    @test sizeof(msg) < 3maxlen

    # the kind of an argument of a C function the runtime implements, misspelled
    @test WasmCodegen.RuntimeCcall(identity, [:val, :skip]).args == [:val, :skip]
    @test_throws ArgumentError WasmCodegen.RuntimeCcall(identity, [:val, :ignore])
end

# The verifier's report shows the program's values in the program's world: a function defined
# after the code generator was loaded is printed without a binding read in an older world
# (Julia's "access to binding ... prior to its definition world" warning)
dg_target(x) = x + 1
dg_dynamic(x::Int) = Base.inferencebarrier(dg_target)(x)

@testset "trim report in the program's world" begin
    err = Pipe()
    report = redirect_stderr(err) do
        WasmCodegen.with_trim_patches() do _, w
            WasmCodegen.trim_check([WasmCodegen.entry_instance(dg_dynamic, (Int,); world=w)]; world=w, onlywarn=true)
        end
    end
    close(err.in)
    @test occursin("dg_target", report)
    @test !occursin("Detected access to binding", read(err, String))
end
