# Generating functions: declarations, the walk of the structured IR, statements, calls and
# changes of representation.

## declarations

"""
The Julia argument types of the function of `mi`: its signature, varargs packed in a tuple of
the type native codegen gives them (`va_tuple_type`).
"""
function function_argtypes(mi::Core.MethodInstance)
    sig = Any[Base.unwrap_unionall(mi.specTypes).parameters...]
    m = mi.def
    (m isa Method && m.isva) || return sig
    n = Int(m.nargs)
    return Any[sig[1:n-1]..., va_tuple_type(sig[n:end])]
end

"""
    va_tuple_type(ts) -> Type

The type of the tuple of varargs of the types `ts`, as native codegen has it
(`compute_va_type`) and inference types the argument: an element `Type{X}` of which `X` is
the only value is of the type of `X` (`Tuple{Type{UInt64}, Float64}`, which no value has, is
`Tuple{DataType, Float64}`), another that a type may be of is joined with `Type`.
"""
va_tuple_type(ts) = Tuple{Any[is_uniquerep_Type(T) ? typeof(T.parameters[1]) :
                              ccall(:jl_has_intersect_type_not_kind, Cint, (Any,), T) != 0 ? Union{T,Type} : T
                              for T in ts]...}

# whether `T` is `Type{X}` with `X` its only value (`is_uniquerep_Type` of codegen.cpp)
is_uniquerep_Type(@nospecialize T) = T isa DataType && T.name === Type.body.name && type_has_unique_rep(T.parameters[1])

function type_has_unique_rep(@nospecialize t)
    t === Core.TypeofBottom && return false
    t === Union{} && return true
    t isa TypeVar && return false
    t isa Union{DataType,UnionAll,Union,Core.TypeofBottom} || return true
    isconcretetype(t) && return true
    return t isa DataType && t.name !== Tuple.name && all(type_has_unique_rep, t.parameters)
end

# a readable name for the function of `mi`: its method's name (of the characters `A-Za-z0-9_!`)
# and a number, then `NOINLINE_SUFFIX` where the method is declared `@noinline` (`no_inline_options`)
function function_name(cgm::CGModule, mi::Core.MethodInstance)
    m = mi.def
    base = m isa Method ? string(m.name) : "toplevel"
    noinline = m isa Method && CC.is_declared_noinline(m)
    return string(replace(base, r"[^A-Za-z0-9_!]" => "_"), "_", length(cgm.mod.funcs) + 1,
                  noinline ? NOINLINE_SUFFIX : "")
end

"The end of the names of the functions of methods declared `@noinline`, and of no other function's."
const NOINLINE_SUFFIX = ".noinline"

"""
    get_function!(cgm, mi) -> FuncInfo

The function of `mi`, declared on first use and queued for emission. `mi` must be in
the closed world.
"""
function get_function!(cgm::CGModule, mi::Core.MethodInstance)
    info = get(cgm.funcs, mi, nothing)
    if info !== nothing
        img = cgm.image
        if info in img.optional
            if !(img.optional_mode || img.owner in img.optional)
                # an optional function that a program function needs too is no longer optional
                promote_optional!(cgm, info)
            elseif img.owner in img.optional && img.owner !== info
                # one that another optional function needs too: promoted with either
                cs = get!(() -> Any[], img.optional_children, img.owner)
                any(c -> c === info, cs) || push!(cs, info)
            end
        end
        return info
    end
    src = get(cgm.world.sources, mi, nothing)
    src === nothing && unsupported("a call of ", mi, ", which is not in the closed world")
    ci, _ = src
    argtypes = function_argtypes(mi)
    rettype = CC.widenconst(ci.rettype)
    params = ValType[]
    for A in argtypes
        append!(params, valtypes(cgm, A))
    end
    results = layout(cgm, rettype).kind === Bottom ? ValType[] : valtypes(cgm, rettype)
    func = add_func!(cgm.mod, function_name(cgm, mi), params, results)
    info = FuncInfo(mi, func, argtypes, rettype)
    cgm.funcs[mi] = info
    # first needed by an optional function (or while its values are serialized): optional too
    img = cgm.image
    if img.optional_mode || img.owner in img.optional
        push!(img.optional, info)
        img.owner in img.optional && push!(get!(() -> Any[], img.optional_children, img.owner), info)
    end
    push!(cgm.worklist, info)
    return info
end

# The errors an optional function had become the program's (its code stays as compiled: an
# unsupported statement traps), and so do the optional functions it needed first.
function promote_optional!(cgm::CGModule, info::FuncInfo)
    img = cgm.image
    info in img.optional || return
    delete!(img.optional, info)
    errs = pop!(img.suppressed, info, Any[])
    append!(cgm.diagnostics, errs)
    info in img.failed_owners && (img.failed = true)
    for c in pop!(img.optional_children, info, Any[])
        promote_optional!(cgm, c)
    end
end

"""
    process_worklist!(cgm)

Emit the bodies of the queued functions. A function using an unsupported construct is an
error, or with `on_unsupported = :trap`, a function that traps (recorded in
`cgm.diagnostics`).
"""
function process_worklist!(cgm::CGModule)
    img = cgm.image
    while !isempty(cgm.worklist)
        info = popfirst!(cgm.worklist)
        img.optional_mode && push!(img.optional, info)
        if info in img.optional && !img.optional_mode
            with_optional_config(() -> emit_or_trap!(cgm, info), cgm)
        else
            emit_or_trap!(cgm, info)
        end
    end
end

function emit_or_trap!(cgm::CGModule, info::FuncInfo)
    try
        with_image_owner(() -> emit_function!(cgm, info), cgm.image, info)
    catch err
        err isa Unsupported || rethrow()
        push!(err.context, info.mi)
        cgm.config.on_unsupported === :trap || rethrow()
        push!(cgm.diagnostics, info.mi => err)
        empty!(info.func.body)
        empty!(info.func.locals)
        b = Builder(cgm.mod, info.func)
        unreachable!(b)
        finish!(b)
    end
end

"""
    emit_function!(cgm, info)

Emit the body of the function `info` from the structured IR of its method instance.
"""
function emit_function!(cgm::CGModule, info::FuncInfo)
    sci = structured_ir(cgm, info.mi)
    b = Builder(cgm.mod, info.func)
    fc = FnCtx(cgm, info, sci, b)
    collect_ssatypes!(fc.ssatypes, sci.entry)
    analyze_uses!(fc, sci.entry)
    analyze_ptr_carries!(fc, sci.entry)
    analyze_split_unions!(fc, sci.entry)
    bind_arguments!(fc)
    bind_ptr_views!(fc)
    bind_handler_args!(fc, sci.entry)
    emit_block!(fc, sci.entry)
    is_unreachable(b) || unreachable!(b)
    entry_ptr_views!(fc)
    finish!(b)
    return info
end

"The structured IR of `mi` in the module's exception mode: from the session's cache with `ir_cache`."
function structured_ir(cgm::CGModule, mi::Core.MethodInstance)
    cgm.config.ir_cache || return structurize_timed(cgm, mi)
    key = (first(cgm.world.sources[mi]), cgm.exceptions)
    sci = @lock IR_CACHE_LOCK begin
        sci = get(IR_CACHE, key, nothing)
        sci === nothing || (IR_CACHE_STATS.hits += 1)
        sci
    end
    sci === nothing || return sci
    # structurized outside the lock: compilations missing the same function at once each do it
    t = time_ns()
    sci = structurize_timed(cgm, mi)
    @lock IR_CACHE_LOCK begin
        IR_CACHE_STATS.misses += 1
        IR_CACHE_STATS.miss_ns += time_ns() - t
        IR_CACHE[key] = sci
    end
    return sci
end

structurize_prepared(cgm::CGModule, mi::Core.MethodInstance) =
    structurize_or_unsupported(prepare_ir(cgm.world, mi, cgm.exceptions))

"`structurize(ir)`, where an error of the structurizer is an unsupported construct."
function structurize_or_unsupported(ir::CC.IRCode)
    try
        structurize(ir)
    catch err
        err isa Unsupported && rethrow()
        unsupported("structurizing the IR: ", limited_sprint(showerror, err))
    end
end

function structurize_timed(cgm::CGModule, mi::Core.MethodInstance)
    cgm.config.progress || return structurize_prepared(cgm, mi)
    t = time_ns()
    try
        return structurize_prepared(cgm, mi)
    finally
        cgm.structurize_ns += time_ns() - t
    end
end

# (CodeInstance, exception mode) => structured IR, for the session (`Config(ir_cache = true)`);
# it and its counters are shared by compilations on other threads, under `IR_CACHE_LOCK`
const IR_CACHE = IdDict{Any,Any}()
const IR_CACHE_LOCK = ReentrantLock()
mutable struct IRCacheStats
    hits::Int
    misses::Int
    miss_ns::UInt64
end
const IR_CACHE_STATS = IRCacheStats(0, 0, 0)

"The structured-IR cache's hits, misses, entries, and the time spent structurizing its misses."
ir_cache_stats() = @lock IR_CACHE_LOCK (; hits = IR_CACHE_STATS.hits, misses = IR_CACHE_STATS.misses,
                                          entries = length(IR_CACHE), miss_s = IR_CACHE_STATS.miss_ns / 1e9)
"Empty the structured-IR cache and its counters."
function empty_ir_cache!()
    @lock IR_CACHE_LOCK begin
        empty!(IR_CACHE)
        IR_CACHE_STATS.hits = 0; IR_CACHE_STATS.misses = 0; IR_CACHE_STATS.miss_ns = 0
    end
    nothing
end

# Julia's IR does not require the values of a phi on an edge to be of the phi's type (a
# branch on a type test narrows them), which IRStructurizer's terminator validation
# requires of the yields replacing phis: validate everything else.
# Loops stay `LoopOp`s, with their own exit conditions (`promote=false`: no `WhileOp` or
# `ForOp` is made): promoting them gains nothing on Wasm, and a `ForOp` has neither the
# signedness of the comparison it came from (`ult_int`) nor room for an inclusive bound at
# `typemax`
function structurize(ir::CC.IRCode)
    sci = StructuredIRCode(ir; validate=false, promote=false, exceptions=:structured)
    IRStructurizer.validate_scf(sci.entry)
    IRStructurizer.validate_no_phis(sci.entry)
    return sci
end

function bind_arguments!(fc::FnCtx)
    p = 0
    for T in fc.info.argtypes
        l = layout(fc, T)
        if l.kind === Ghost
            push!(fc.args, ghost(T, something(ghost_value(T))))
        else
            n = length(l.leaves)
            push!(fc.args, CGVal(T, l.kind, LeafVal[p:p+n-1;]))
            p += n
        end
    end
end

## the walk

"""
    operand(fc, x) -> Union{CGVal,MultiVal}

The value of the operand `x` of a statement.
"""
function operand(fc::FnCtx, @nospecialize(x))
    if x isa Core.SSAValue
        v = get(fc.ssavals, x.id, nothing)
        v === nothing && unsupported("a use of the undefined SSA value %", x.id)
        return v
    elseif x isa Core.Argument
        return fc.args[x.n]
    elseif x isa IRStructurizer.BlockArgument
        return fc.blockargs[x.id]
    elseif x isa IRStructurizer.Undef
        return undef_val(fc, x.type)
    elseif x isa GlobalRef
        c = const_global(fc.cgm.world.world, x.mod, x.name)
        c === nothing || return const_value(fc, something(c))
        return nonconst_global(fc, x)
    elseif x isa QuoteNode
        return const_value(fc, x.value)
    elseif x isa Expr
        unsupported("a nested expression ", x.head)
    end
    return const_value(fc, x)
end

# the builtins of globals (and `getfield`/`isdefined` of a module's): their module is
# compile-time information only, never serialized
const GLOBAL_BUILTINS = Any[getfield(Core, s) for s in (:getglobal, :setglobal!, :isdefinedglobal,
                                                         :swapglobal!, :modifyglobal!, :replaceglobal!,
                                                         :setglobalonce!, :get_binding_type, :getfield,
                                                         :isdefined) if isdefined(Core, s)]

# an operand of a builtin of globals: a constant module is a ghost
function builtin_operand(fc::FnCtx, @nospecialize(x))
    m = x isa QuoteNode ? x.value : x
    if m isa GlobalRef
        c = const_global(fc.cgm.world.world, m.mod, m.name)
        c === nothing || (m = something(c))
    end
    m isa Module && return CGVal(Module, Ghost, LeafVal[], Some{Any}(m))
    return operand(fc, x)
end

function const_global(world::UInt, m::Module, s::Symbol)
    Base.invoke_in_world(world, isconst, m, s) || return nothing
    return Some{Any}(Base.invoke_in_world(world, getglobal, m, s))
end

"The result `res` of the statement `stmt` in the representation of its type `typ`."
function convert_result(fc::FnCtx, res::CGVal, @nospecialize(stmt), @nospecialize(typ))
    try
        return convert_repr(fc, res, typ)
    catch err
        err isa Unsupported || rethrow()
        push!(err.context, string("the result of ", diagnostic_statement(stmt, typ)))
        rethrow()
    end
end

"Emit the statements of `block` and its terminator."
function emit_block!(fc::FnCtx, block)
    for inst in IRStructurizer.instructions(block)
        is_unreachable(fc.b) && return
        idx = inst.ssa_idx
        stmt = inst[:stmt]
        typ = CC.widenconst(inst[:type])
        if stmt isa IRStructurizer.ControlFlowOp
            fc.opidx = idx
            fc.ssavals[idx] = emit_cfop!(fc, stmt, typ)
        elseif stmt isa Core.UpsilonNode
            emit_upsilon!(fc, idx, stmt)
        else
            res = emit_stmt_or_trap!(fc, stmt, typ, idx)
            if res !== nothing
                if res isa CGVal && res.kind !== Bottom && typ !== Union{}
                    res = convert_result(fc, res, stmt, typ)
                end
                fc.ssavals[idx] = res
            end
            if typ === Union{} && !is_unreachable(fc.b)
                unreachable!(fc.b)
            end
        end
    end
    is_unreachable(fc.b) && return
    emit_terminator!(fc, block.terminator)
end

function emit_terminator!(fc::FnCtx, @nospecialize(term))
    if term isa Core.ReturnNode
        if isdefined(term, :val)
            v = operand(fc, term.val)
            v = convert_repr(fc, v, fc.info.rettype)
            v.kind === Bottom && return
            push_val!(fc, v)
            return!(fc.b)
        else
            unreachable!(fc.b)
        end
    elseif term isa IRStructurizer.YieldOp
        dsts = fc.yields[end]
        length(term.values) == length(dsts) ||
            unsupported("a yield of ", length(term.values), " values to ", length(dsts), " results")
        assign_all!(fc, dsts, term.values)
    elseif term isa IRStructurizer.ContinueOp
        lt = fc.loops[end]
        assign_all!(fc, lt.carries, term.values)
        br!(fc.b, br_depth(fc, lt.cont))
    elseif term isa IRStructurizer.BreakOp
        lt = fc.loops[end]
        assign_all!(fc, lt.results, term.values)
        br!(fc.b, br_depth(fc, lt.exit))
    elseif term isa IRStructurizer.LeaveOp
        # out of the innermost enclosing try body, with its results
        t = fc.tries[end]
        assign_all!(fc, t.results, term.values)
        br!(fc.b, br_depth(fc, t.exit))
    elseif term === nothing
        # a block that does not end (its last statement never returns)
    else
        unsupported("the terminator ", typeof(term))
    end
end

# assign the values `vals` to the destinations `dsts` (as one parallel assignment: every
# value is evaluated before any is assigned, a value may read a local that is assigned); an
# undefined value leaves its destination as it is (it is not read), and a bottom
# destination is an aliased result, not assigned
function assign_all!(fc::FnCtx, dsts::Vector{FlowVal}, vals)
    pairs = [(d, v) for (d, v) in zip(dsts, vals)
             if !(d isa CGVal && d.kind === Bottom) && !(v isa IRStructurizer.Undef) && !same_locals(fc, d, v)]
    srcs = FlowVal[flow_source!(fc, operand(fc, v), d) for (d, v) in pairs]
    for (s, (d, _)) in zip(srcs, pairs)
        if s isa SplitUnion
            # the tag, and the value of each member it may be
            push_leaf!(fc, s.tag)
            foreach(m -> push_val!(fc, s.vals[m]), possible_members(s))
            continue
        end
        s.kind === Bottom && continue
        push_val!(fc, s)
        d.origin === nothing || push_origin_index!(fc, d.origin, s)
    end
    for i in reverse(eachindex(pairs))
        s, d = srcs[i], pairs[i][1]
        if s isa SplitUnion
            foreach(m -> pop_to!(fc, d.vals[m]), reverse(possible_members(s)))
            emit!(fc.b, :local_set, d.tag::Int)
            continue
        end
        s.kind === Bottom && continue
        d.origin === nothing || emit!(fc.b, :local_set, d.origin.index::Int)
        pop_to!(fc, d)
    end
end

# the value `v` as the destination `d` holds it: in the representation of its type, or as
# a split union of its members
function flow_source!(fc::FnCtx, @nospecialize(v), d::FlowVal)
    d isa SplitUnion && return as_split!(fc, v, d.members)
    v isa CGVal || unsupported("a split union as a value of type ", d.typ)
    return convert_repr(fc, v, d.typ)
end

# the members a split union may be: those of its type
possible_members(s::SplitUnion) = findall(M -> M <: s.typ, s.members)

# new locals for a split union of type `T`, of the members `ms`
new_split!(fc::FnCtx, @nospecialize(T), ms::Vector{Any}) =
    SplitUnion(T, ms, new_local!(fc, I32), CGVal[new_val!(fc, M) for M in ms])

# the value `v` as a split union of the members `ms`: one already, or a value of a member
# (the tag is a constant, the other members have no value)
function as_split!(fc::FnCtx, @nospecialize(v), ms::Vector{Any})
    if v isa SplitUnion
        v.members == ms || unsupported("a split union of ", v.members, " as one of ", ms)
        return v
    end
    v isa CGVal || unsupported("the results of a control flow operation as a value")
    v.kind === Bottom && return v
    m = findfirst(M -> M === v.typ, ms)
    m === nothing && unsupported("a value of type ", v.typ, " as a split union of ", ms)
    return SplitUnion(v.typ, ms, Inst(:i32_const, m), CGVal[k == m ? v : undef_val(fc, ms[k]) for k in eachindex(ms)])
end

# the members of the split union the value `key` is (an SSA value's id, `(:arg, id)` for a
# block argument, `(:res, op, i)` for a result of a control flow operation), or nothing
split_members(fc::FnCtx, @nospecialize(key)) = get(fc.uses.split, key, nothing)

# push the byte offset of the pointer `s` into the array of the origin `o` of a carry: that of
# its own origin into the same array, else the low bits of its address (it points into the same object)
function push_origin_index!(fc::FnCtx, o::PtrOrigin, s::CGVal)
    so = array_origin(s)
    if so !== nothing && so.mem == o.mem && so.array == o.array
        push_leaf!(fc, so.index)
    else
        # an object's addresses are its base (in the high 32 bits) plus the offset
        push_leaf!(fc, s.leaves[1])
        emit!(fc.b, :i32_wrap_i64)
    end
end

# A statement; where it cannot be compiled, a trap, and the error is recorded: with
# `trim = :safe` the compilation fails at the end with every such error (as juliac's
# verifier reports them all), with `trim = :unsafe` the trap stays.
function emit_stmt_or_trap!(fc::FnCtx, @nospecialize(stmt), @nospecialize(typ), idx::Int)
    # (a statement that fails leaves no partial code: its instructions are dropped)
    mark = length(fc.b.func.body)
    stack = copy(fc.b.stack)
    frames = copy(fc.b.frames)
    inits = copy(fc.b.inits)
    depth = fc.depth
    try
        ms = get(fc.uses.splitfields, idx, nothing)
        ms === nothing || return emit_split_field!(fc, stmt, typ, ms)
        return emit_stmt!(fc, stmt, typ)
    catch err
        err isa Unsupported || rethrow()
        resize!(fc.b.func.body, mark)
        fc.b.stack = stack
        fc.b.frames = frames
        fc.b.inits = inits
        fc.depth = depth
        push!(err.context, string("the statement ", diagnostic_statement(stmt, typ)))
        push!(err.context, fc.info.mi)
        push!(fc.cgm.diagnostics, fc.info.mi => err)
        unreachable!(fc.b)
        return bottom()
    end
end

## structured control flow

result_types(@nospecialize(typ)) =
    typ isa DataType && typ <: Tuple ? Any[typ.parameters...] : Any[]

function new_vals!(fc::FnCtx, types)
    return CGVal[new_val!(fc, T) for T in types]
end

function emit_cfop!(fc::FnCtx, op::IRStructurizer.IfOp, @nospecialize(typ))
    rtypes = result_types(typ)
    opidx = fc.opidx
    # a result that both arms yield as the same value (or one of them as undefined) is
    # that value: no locals, no copies (Wasm locals live in the whole function, and on the
    # undefined arm the result is not read)
    aliases = Any[if_alias(fc, op, opidx, i, rtypes[i]) for i in eachindex(rtypes)]
    results = FlowVal[aliases[i] === nothing ? result_val!(fc, opidx, i, rtypes[i]) : bottom()
                      for i in eachindex(rtypes)]
    c = convert_repr(fc, operand(fc, op.condition), Bool)
    if isconstant(c)
        # a branch on a constant: only one arm
        push!(fc.yields, results); push!(fc.yields_if, true)
        emit_region!(fc, constant_value(c) ? op.then_region : op.else_region)
        pop!(fc.yields); pop!(fc.yields_if)
    else
        push_val!(fc, c)
        if!(fc.b)
        open_label!(fc)
        push!(fc.yields, results); push!(fc.yields_if, true)
        emit_region!(fc, op.then_region)
        else!(fc.b)
        emit_region!(fc, op.else_region)
        pop!(fc.yields); pop!(fc.yields_if)
        end!(fc.b)
        close_label!(fc)
    end
    for (i, a) in enumerate(aliases)
        a === nothing && continue
        # (defined in an arm that does not complete: no value, the result is not read)
        v = a isa Core.SSAValue && !haskey(fc.ssavals, a.id) ? undef_val(fc, rtypes[i]) : operand(fc, a)
        ms = split_members(fc, (:res, opidx, i))
        results[i] = if ms !== nothing
            # (a split union: the same locals, as the result's type)
            v isa SplitUnion ? SplitUnion(rtypes[i], v.members, v.tag, v.vals) : new_split!(fc, rtypes[i], ms)
        elseif v isa CGVal && v.kind !== Bottom
            convert_repr(fc, v, rtypes[i])
        else
            undef_val(fc, rtypes[i])
        end
    end
    return MultiVal(results)
end

# the value the result `i` of the if `opidx` is, when every arm that yields it yields that
# one value or undefined, and the value has the representation of the result's type (of a
# result that is a split union: is one too)
function if_alias(fc::FnCtx, op::IRStructurizer.IfOp, opidx::Int, i::Int, @nospecialize(T))
    # (a yielded value may be `nothing` itself: whether one was found is a flag)
    found = false
    v = nothing
    for r in (op.then_region, op.else_region)
        t = r.terminator
        t isa IRStructurizer.YieldOp || continue
        x = t.values[i]
        x isa IRStructurizer.Undef && continue
        if !found
            v, found = x, true
        elseif !(v === x)
            return nothing
        end
    end
    found || return nothing
    if split_members(fc, (:res, opidx, i)) !== nothing
        k = v isa Core.SSAValue ? v.id : v isa IRStructurizer.BlockArgument ? (:arg, v.id) : nothing
        return k !== nothing && split_members(fc, k) !== nothing ? v : nothing
    end
    S = static_type(fc, v)
    S === nothing && return nothing
    return same_repr(fc, S, T) ? v : nothing
end

# the type of an operand, before it is emitted (or nothing if not known)
function static_type(fc::FnCtx, @nospecialize(x))
    if x isa Core.SSAValue
        return get(fc.ssatypes, x.id, nothing)
    elseif x isa IRStructurizer.BlockArgument
        return CC.widenconst(x.type)
    elseif x isa Core.Argument
        return x.n <= length(fc.info.argtypes) ? fc.info.argtypes[x.n] : nothing
    elseif x isa QuoteNode
        return Core.Typeof(x.value)
    elseif x isa GlobalRef || x isa Expr || x isa IRStructurizer.Undef
        return nothing
    end
    return Core.Typeof(x)
end

# whether the value `v` (an operand) is in the locals of `d` already
function same_locals(fc::FnCtx, d::CGVal, @nospecialize(v))
    v isa Core.SSAValue && haskey(fc.ssavals, v.id) || return false
    x = fc.ssavals[v.id]
    return x isa CGVal && x.typ === d.typ && x.leaves == d.leaves
end
function same_locals(fc::FnCtx, d::SplitUnion, @nospecialize(v))
    x = v isa Core.SSAValue ? get(fc.ssavals, v.id, nothing) :
        v isa IRStructurizer.BlockArgument ? get(fc.blockargs, v.id, nothing) : nothing
    return x isa SplitUnion && x.tag === d.tag
end

# whether a value of type S is a value of type T without a conversion that emits code
function same_repr(fc::FnCtx, @nospecialize(S), @nospecialize(T))
    S === T && return true
    S <: T || return false
    ls, lt = layout(fc, S), layout(fc, T)
    if ls.kind === Inline && lt.kind === Inline
        return length(ls.leaves) == length(lt.leaves) &&
               all(i -> ls.leaves[i].type == lt.leaves[i].type, eachindex(lt.leaves))
    elseif ls.kind === Boxed && lt.kind === Boxed
        # (a tuple of unknown length as an object is of its concrete type: see `convert_repr`)
        return ls.wtype == lt.wtype || (lt.wtype == fc.cgm.types.jlvalue && !is_vararg_tuple(S))
    end
    return false
end

"""
    Uses

What the code generator needs to know about the uses of SSA values: how many times each
is used, which is used by the terminator of the block defining it (and at which position
of its values), and the projections `getfield(op, i)` of the results of control flow
operations.
"""
struct Uses
    count::Dict{Int,Int}
    interm::Dict{Int,Tuple{Any,Int}}
    defblock::Dict{Int,Any}
    projections::Dict{Tuple{Int,Int},Vector{Int}}
    "The pointer loop carries that keep the origin of their initial value (`analyze_ptr_carries!`)."
    ptrcarries::Set{Int}
    "The fields at run-time indices that are split unions, with their members (`analyze_split_unions!`)."
    splitfields::Dict{Int,Vector{Any}}
    """
    The values that are split unions, with their members: SSA values (by id), block arguments
    (`(:arg, id)`) and results of control flow operations (`(:res, op, i)`).
    """
    split::Dict{Any,Vector{Any}}
end
Uses() = Uses(Dict{Int,Int}(), Dict{Int,Tuple{Any,Int}}(), Dict{Int,Any}(), Dict{Tuple{Int,Int},Vector{Int}}(),
              Set{Int}(), Dict{Int,Vector{Any}}(), Dict{Any,Vector{Any}}())

"""
    analyze_uses!(fc, block)

Find the block arguments that are read (`fc.usedargs`: a loop carry nothing reads is not
kept) and the uses of SSA values (`fc.uses`).
"""
function analyze_uses!(fc::FnCtx, block)
    u = fc.uses
    function use!(@nospecialize(v))
        v isa IRStructurizer.BlockArgument && push!(fc.usedargs, v.id)
        v isa Core.SSAValue && (u.count[v.id] = get(u.count, v.id, 0) + 1)
    end
    for inst in IRStructurizer.instructions(block)
        st = inst[:stmt]
        u.defblock[inst.ssa_idx] = block
        if st isa IRStructurizer.ControlFlowOp
            foreach(use!, IRStructurizer.operands(st))
            foreach(b -> analyze_uses!(fc, b), IRStructurizer.blocks(st))
        else
            foreach(use!, IRStructurizer.operands(block, st))
            # a projection of a result of a control flow operation
            if st isa Expr && st.head === :call && length(st.args) == 3 &&
               st.args[2] isa Core.SSAValue && st.args[3] isa Int
                push!(get!(Vector{Int}, u.projections, (st.args[2].id, st.args[3])), inst.ssa_idx)
            end
        end
    end
    t = block.terminator
    t === nothing && return
    for name in fieldnames(typeof(t))
        isdefined(t, name) || continue
        x = getfield(t, name)
        # (a field of values, as a yield's; any other is one value, as a `return`ed constant
        # vector)
        if fieldtype(typeof(t), name) <: Vector
            for (j, v) in enumerate(x)
                use!(v)
                v isa Core.SSAValue && (u.interm[v.id] = (block, j))
            end
        else
            use!(x)
        end
    end
end

const IR_NODES = Union{Core.PiNode,Core.UpsilonNode,Core.PhiNode,Core.PhiCNode,Core.ReturnNode,
                       Core.GotoIfNot,Core.EnterNode}

"""
    analyze_split_unions!(fc, block)

Find the values of a union of concrete types that are held unboxed, as `SplitUnion`s
(`fc.uses.split`): the union split of an element of a tuple of mixed types (`t[k]`), also
where it is carried by a loop or merged by an `if` (`for x in t`).

The values that may be are the fields at run-time indices of inline tuples of concrete
element types (`fc.uses.splitfields`, see `emit_split_field!`), the block arguments of loops
(their carries) and the results of `if`s and loops, the projections of those results, and
the narrowings of any of these to a smaller union. Those that flow into one another (an
initial or continued value into a carry, a yielded or broken value into a result) are held
the same way, so they are decided together: a set of them is split when each is only tested
with `isa` against a type known at compile time that every member is or is not a subtype
of, narrowed, or flows into another of the set, and every other value that flows into one
of them is of a member type. (A set that nothing tests or narrows is left as it is.)
"""
function analyze_split_unions!(fc::FnCtx, block)
    world = fc.cgm.world.world
    resolve(@nospecialize(x)) = x isa QuoteNode ? Some{Any}(x.value) :
        x isa GlobalRef ? const_global(world, x.mod, x.name) :
        x isa Union{Core.SSAValue,Core.Argument,IRStructurizer.BlockArgument,Expr} ? nothing : Some{Any}(x)
    iscall(st, f) = st isa Expr && st.head === :call && resolve(st.args[1]) == Some{Any}(f)
    # the type of an operand: of a constant, its own
    function optype(@nospecialize(x))
        c = resolve(x)
        return c === nothing ? static_type(fc, x) : Core.Typeof(something(c))
    end
    key(@nospecialize(x)) = x isa Core.SSAValue ? x.id : x isa IRStructurizer.BlockArgument ? (:arg, x.id) : nothing
    splittable(@nospecialize(T)) = T isa Union && all(isconcretetype, Base.uniontypes(T))
    # the values that may be split (by key, with their types), those with a use a split union
    # does not serve, and the uses it serves: `isa`s (by type), narrowings to a concrete type,
    # narrowings to a union and projections (`links`: the same value), flows (value, destination)
    nodes = Dict{Any,Any}()
    bad = Set{Any}()
    isas = Dict{Any,Vector{Any}}()
    narrowed = Dict{Any,Vector{Any}}()
    links = Tuple{Any,Any}[]
    flows = Tuple{Any,Any}[]
    fields = Int[]
    nresults = Dict{Int,Int}()
    register!(k, @nospecialize(T)) = splittable(T) && (nodes[k] = T; true)
    function escape!(@nospecialize(x))
        k = key(x)
        if k !== nothing
            push!(bad, k)
        elseif x isa Expr
            foreach(escape!, x.args)
        elseif x isa IR_NODES || (parentmodule(typeof(x)) === IRStructurizer && !(x isa IRStructurizer.Block))
            for i in 1:nfields(x)
                isdefined(x, i) || continue
                # (a field of operands, as a phi's values; any other is one operand, and an
                # operand that is a constant, of an array or tuple type too, is a value)
                y = getfield(x, i)
                fieldtype(typeof(x), i) <: Vector ? foreach(escape!, y) : escape!(y)
            end
        end
    end
    # the values `vals` into the destinations `ks`, as `assign_all!` assigns them
    function flow!(vals, ks)
        for (j, v) in enumerate(vals)
            j <= length(ks) && haskey(nodes, ks[j]) ? push!(flows, (v, ks[j])) : escape!(v)
        end
    end
    argkeys(args) = Any[(register!((:arg, a.id), CC.widenconst(a.type)); (:arg, a.id)) for a in args]
    function reskeys(id)
        rtypes = result_types(fc.ssatypes[id])
        nresults[id] = length(rtypes)
        return Any[(register!((:res, id, i), R); (:res, id, i)) for (i, R) in enumerate(rtypes)]
    end
    # a field at a run-time index of an inline tuple of concrete element types, each a member
    function isfield(st, @nospecialize(T))
        (iscall(st, Core.getfield) && length(st.args) in (3, 4) && resolve(st.args[3]) === nothing &&
         splittable(T) && optype(st.args[3]) === Int) || return false
        X = optype(st.args[2])
        ms = Base.uniontypes(T)
        return X isa DataType && X <: Tuple && !Base.isvatuple(X) && isconcretetype(X) &&
               layout(fc, X).kind === Inline && fieldcount(X) > 0 &&
               all(k -> any(M -> M === fieldtype(X, k), ms), 1:fieldcount(X))
    end
    # the statements of the block `b` and its terminator, with the destinations the emitter
    # assigns its values to: `yields` of a yield, `loop` (carries, results) of a `continue` and
    # a `break`
    function scan!(b, yields, loop)
        for inst in IRStructurizer.instructions(b)
            st, id = inst[:stmt], inst.ssa_idx
            T = fc.ssatypes[id]
            if st isa IRStructurizer.IfOp
                escape!(st.condition)
                rs = reskeys(id)
                scan!(st.then_region, rs, loop)
                scan!(st.else_region, rs, loop)
            elseif st isa IRStructurizer.LoopOp
                cs = argkeys(st.body.args)
                flow!(st.init_values, cs)
                scan!(st.body, yields, (cs, reskeys(id)))
            elseif st isa IRStructurizer.ControlFlowOp
                # (a `try`'s results, and the values of any other operation, are not split)
                foreach(escape!, IRStructurizer.operands(st))
                for r in IRStructurizer.blocks(st)
                    scan!(r, nothing, st isa IRStructurizer.TryOp ? loop : nothing)
                end
            elseif iscall(st, Core.isa) && length(st.args) == 3 && key(st.args[2]) !== nothing &&
                   (S = resolve(st.args[3])) !== nothing && something(S) isa Type
                push!(get!(Vector{Any}, isas, key(st.args[2])), something(S))
            elseif st isa Core.PiNode && key(st.val) !== nothing
                k = key(st.val)
                if isconcretetype(T)
                    push!(get!(Vector{Any}, narrowed, k), T)
                elseif haskey(nodes, k) && register!(id, T)
                    push!(links, (id, k))
                else
                    push!(bad, k)
                end
            elseif st isa Expr && st.head === :call && length(st.args) == 3 && st.args[2] isa Core.SSAValue &&
                   st.args[3] isa Int && haskey(nresults, st.args[2].id)
                # a projection of a result of a control flow operation
                r = (:res, st.args[2].id, st.args[3])
                haskey(nodes, r) && (register!(id, T) ? push!(links, (id, r)) : push!(bad, r))
            else
                escape!(st)
                isfield(st, T) && (register!(id, T); push!(fields, id))
            end
        end
        t = b.terminator
        if t isa IRStructurizer.YieldOp
            flow!(t.values, yields === nothing ? () : yields)
        elseif t isa IRStructurizer.ContinueOp
            flow!(t.values, loop === nothing ? () : loop[1])
        elseif t isa IRStructurizer.BreakOp
            flow!(t.values, loop === nothing ? () : loop[2])
        elseif t !== nothing
            escape!(t)
        end
    end
    scan!(block, nothing, nothing)
    isempty(isas) && isempty(narrowed) && return
    # the sets of values that flow into one another
    parent = Dict{Any,Any}(k => k for k in keys(nodes))
    function root(k)
        while parent[k] != k
            k = parent[k]
        end
        return k
    end
    for (a, b) in links
        parent[root(a)] = root(b)
    end
    # (a value that is not one of them is of its type: a member, or its destination is not split)
    leaves = Tuple{Any,Any}[]
    for (v, d) in flows
        k = key(v)
        if k !== nothing && haskey(nodes, k)
            parent[root(k)] = root(d)
        elseif !(v isa IRStructurizer.Undef)
            L = optype(v)
            L !== nothing && isconcretetype(L) ? push!(leaves, (d, L)) : push!(bad, d)
        end
    end
    sets = Dict{Any,Vector{Any}}()
    for k in keys(nodes)
        push!(get!(Vector{Any}, sets, root(k)), k)
    end
    leaftypes = Dict{Any,Vector{Any}}()
    for (d, L) in leaves
        push!(get!(Vector{Any}, leaftypes, root(d)), L)
    end
    for (r, ks) in sets
        any(in(bad), ks) && continue
        ms = Base.uniontypes(Union{Any[nodes[k] for k in ks]...})
        ismember(@nospecialize(T)) = any(M -> M === T, ms)
        ts = reduce(vcat, Any[get(isas, k, Any[]) for k in ks])
        ps = reduce(vcat, Any[get(narrowed, k, Any[]) for k in ks])
        isempty(ts) && isempty(ps) && continue
        all(T -> all(M -> M <: T || typeintersect(M, T) === Union{}, ms), ts) || continue
        all(ismember, ps) && all(ismember, get(leaftypes, r, Any[])) || continue
        for k in ks
            fc.uses.split[k] = ms
        end
    end
    for id in fields
        ms = get(fc.uses.split, id, nothing)
        ms === nothing || (fc.uses.splitfields[id] = ms)
    end
end

"""
    analyze_ptr_carries!(fc, block)

Find the loop carries of pointer type that are always the same pointer, moved: every value
flowing into the carry (initial, continued) is derived through `add_ptr`, `sub_ptr` and
pointer-to-pointer `bitcast` from one pointer `r`, or from carries that are themselves
derived only from `r`. Such a carry points into the object `r` points into, so it keeps the
origin of its initial value, with the byte offset carried alongside (`fc.uses.ptrcarries`):
accesses through it inside the loop compile to array accesses, as accesses through `r` do.
"""
function analyze_ptr_carries!(fc::FnCtx, block)
    stmts = Dict{Int,Any}()
    incoming = Dict{Int,Vector{Any}}()
    carrytypes = Dict{Int,Any}()
    collect_ptr_flow!(stmts, incoming, carrytypes, block, IRStructurizer.BlockArgument[])
    ptrcarry(id) = haskey(carrytypes, id) && is_ptr_type(CC.widenconst(carrytypes[id]))
    # the roots of the pointer carries: the least fixed point of
    # roots(c) = union of the bases of its incoming values, where the base of a value is the
    # pointer it is derived from, expanded to the roots of a carry. An undefined initial value
    # is no known pointer (`nothing`): such a carry holds what an earlier iteration left in it,
    # which a pointer defined in the loop's body (its other root) no longer points into.
    world = fc.cgm.world.world
    bases = Dict{Int,Vector{Any}}(id => Any[ptr_base(fc, stmts, world, x) for x in xs]
                                  for (id, xs) in incoming if ptrcarry(id))
    roots = Dict{Int,Set{Any}}(id => Set{Any}() for id in keys(bases))
    changed = true
    while changed
        changed = false
        for (id, bs) in bases, b in bs
            add = b isa IRStructurizer.BlockArgument && haskey(roots, b.id) ? roots[b.id] : (b,)
            for r in add
                r in roots[id] && continue
                push!(roots[id], r); changed = true
            end
        end
    end
    for (id, rs) in roots
        length(rs) == 1 && only(rs) !== nothing && push!(fc.uses.ptrcarries, id)
    end
end

function add_incoming!(incoming, carrytypes, args, vals)
    for (a, v) in zip(args, vals)
        push!(get!(Vector{Any}, incoming, a.id), v)
        carrytypes[a.id] = a.type
    end
end

# the values flowing into the carries of `LoopOp`s (the loops `structurize` makes): initial
# values and the values of the `continue`s of the innermost enclosing loop; the carries of other
# loops get no origin
function collect_ptr_flow!(stmts, incoming, carrytypes, block, carries)
    for inst in IRStructurizer.instructions(block)
        st = inst[:stmt]
        stmts[inst.ssa_idx] = st
        if st isa IRStructurizer.LoopOp
            add_incoming!(incoming, carrytypes, st.body.args, st.init_values)
            collect_ptr_flow!(stmts, incoming, carrytypes, st.body, st.body.args)
        elseif st isa IRStructurizer.ControlFlowOp
            for b in IRStructurizer.blocks(st)
                collect_ptr_flow!(stmts, incoming, carrytypes, b, carries)
            end
        end
    end
    t = block.terminator
    t isa IRStructurizer.ContinueOp && add_incoming!(incoming, carrytypes, carries, t.values)
end

# the pointer `v` is derived from through `add_ptr`, `sub_ptr` and pointer-to-pointer
# `bitcast`s (`v` itself if none); `nothing` for a value that is not a known pointer
function ptr_base(fc::FnCtx, stmts, world, @nospecialize(v))
    while v isa Core.SSAValue
        st = get(stmts, v.id, nothing)
        (st isa Expr && st.head === :call && length(st.args) == 3) || break
        f = st.args[1]
        if f isa GlobalRef
            c = const_global(world, f.mod, f.name)
            f = c === nothing ? nothing : something(c)
        end
        if f === Core.Intrinsics.add_ptr || f === Core.Intrinsics.sub_ptr
            v = st.args[2]
        elseif f === Core.Intrinsics.bitcast && is_ptr_type(CC.widenconst(ptr_value_type(fc, st.args[3])))
            v = st.args[3]
        else
            break
        end
    end
    return v isa Core.SSAValue || v isa IRStructurizer.BlockArgument ? v : nothing
end

ptr_value_type(fc::FnCtx, @nospecialize(v)) =
    v isa Core.SSAValue ? get(fc.ssatypes, v.id, Any) :
    v isa IRStructurizer.BlockArgument ? v.type : Any

# the locals of the result `i` of the control flow operation `opidx`: those of the
# enclosing `if`'s result it is forwarded to, or new ones
function result_val!(fc::FnCtx, opidx::Int, i::Int, @nospecialize(T))
    d = forwarded_result(fc, opidx, i, T)
    d === nothing || return d
    ms = split_members(fc, (:res, opidx, i))
    return ms === nothing ? new_val!(fc, T) : new_split!(fc, T, ms)
end

"""
    forwarded_result(fc, opidx, i, T) -> Union{Nothing,CGVal,SplitUnion}

Where the result `i` of the control flow operation `opidx` only goes to the yield that ends
its block, to the results of the enclosing `if`: that destination, which the operation
can assign directly (destination passing: a chain of nested merges shares its locals
instead of copying at each level). An `if`'s results cannot be read inside the `if`, so
nothing reads them before the yield; a loop's carries could be, and are never forwarded
to.
"""
function forwarded_result(fc::FnCtx, opidx::Int, i::Int, @nospecialize(T))
    u = fc.uses
    (isempty(fc.yields) || !fc.yields_if[end]) && return nothing
    ps = get(u.projections, (opidx, i), nothing)
    (ps !== nothing && length(ps) == 1) || return nothing
    p = only(ps)
    get(u.count, p, 0) == 1 || return nothing
    t = get(u.interm, p, nothing)
    t === nothing && return nothing
    block, j = t
    block === get(u.defblock, opidx, nothing) || return nothing
    block.terminator isa IRStructurizer.YieldOp || return nothing
    dsts = fc.yields[end]
    j <= length(dsts) || return nothing
    d = dsts[j]
    # (a split union to a split union: they are of the same members, the result flows into it)
    split = split_members(fc, (:res, opidx, i)) !== nothing
    d isa SplitUnion && return split && d.typ === T ? d : nothing
    (!split && d.kind !== Bottom && d.typ === T) || return nothing
    return d
end

function collect_ssatypes!(d::Dict{Int,Any}, block)
    for inst in IRStructurizer.instructions(block)
        d[inst.ssa_idx] = CC.widenconst(inst[:type])
        st = inst[:stmt]
        if st isa IRStructurizer.ControlFlowOp
            for b in IRStructurizer.blocks(st)
                collect_ssatypes!(d, b)
            end
        end
    end
end

# emit a region in its own scope of block arguments
function emit_region!(fc::FnCtx, block)
    emit_block!(fc, block)
end

function bind_block_args!(fc::FnCtx, args, vals::Vector{FlowVal})
    for (a, v) in zip(args, vals)
        fc.blockargs[a.id] = v
    end
end

# the locals of the carries of a loop; a carry nothing reads has none (bottom: its
# assignments are dropped)
function carry_vals!(fc::FnCtx, args, inits=fill(nothing, length(args)))
    return FlowVal[a.id in fc.usedargs ? carry_val!(fc, a, init) : bottom() for (a, init) in zip(args, inits)]
end

# the locals of a carry, and for a pointer carry that keeps its origin, the byte offset
# into the array of the origin of its initial value `init`
function carry_val!(fc::FnCtx, a, @nospecialize(init))
    ms = split_members(fc, (:arg, a.id))
    ms === nothing || return new_split!(fc, CC.widenconst(a.type), ms)
    v = new_val!(fc, CC.widenconst(a.type))
    a.id in fc.uses.ptrcarries || return v
    (init === nothing || init isa IRStructurizer.Undef) && return v
    x = operand(fc, init)
    o = x isa CGVal ? array_origin(x) : nothing
    o === nothing && return v
    return CGVal(v.typ, v.kind, v.leaves, nothing,
                 PtrOrigin(o.mem, o.array, new_local!(fc, I32), o.eltype, o.terminated))
end

function emit_cfop!(fc::FnCtx, op::IRStructurizer.LoopOp, @nospecialize(typ))
    carries = carry_vals!(fc, op.body.args, op.init_values)
    assign_all!(fc, carries, op.init_values)
    bind_block_args!(fc, op.body.args, carries)
    results = FlowVal[result_val!(fc, fc.opidx, i, R) for (i, R) in enumerate(result_types(typ))]
    block!(fc.b); exit = open_label!(fc)
    loop!(fc.b); cont = open_label!(fc)
    push!(fc.loops, LoopTarget(exit, cont, carries, results))
    emit_block!(fc, op.body)
    pop!(fc.loops)
    # falling off the end of the body does not happen (it continues or breaks)
    is_unreachable(fc.b) || unreachable!(fc.b)
    end!(fc.b); close_label!(fc)
    end!(fc.b); close_label!(fc)
    return MultiVal(results)
end

## statements

const NOOP_HEADS = (:code_coverage_effect, :meta, :inbounds, :loopinfo, :aliasscope,
                    :popaliasscope, :latestworld, :gc_preserve_end)

"""
    emit_stmt!(fc, stmt, typ) -> Union{Nothing,CGVal,MultiVal}

Emit a (non control flow) statement of type `typ`, returning its value.
"""
function emit_stmt!(fc::FnCtx, @nospecialize(stmt), @nospecialize(typ))
    if stmt isa Expr
        return emit_expr!(fc, stmt, typ)
    elseif stmt isa Core.PiNode
        return emit_pi!(fc, operand(fc, stmt.val), typ)
    elseif stmt === nothing
        return nothing
    elseif stmt isa IRStructurizer.Undef
        # an undefined value (never read): of the statement's type, as the structurizer's own
        # type of it may be wider (`Any`), and a conversion of it would read it
        return undef_val(fc, typ)
    elseif stmt isa Core.GotoNode || stmt isa Core.GotoIfNot || stmt isa Core.PhiNode
        unsupported("unstructured control flow (", typeof(stmt), ")")
    elseif stmt isa Core.EnterNode || stmt isa Core.PhiCNode
        unsupported("exception handling (", typeof(stmt), ")")
    else
        return operand(fc, stmt)
    end
end

"""
    emit_pi!(fc, v, T) -> CGVal

A `PiNode`: `v` narrowed to `T`. Julia's optimizer places narrowing as an assumption, not a
check, sometimes where it does not hold (a value forwarded with a flag saying whether it is
`nothing`, read only where it is not): a boxed value is converted only if it is a `T`, and
is otherwise left undefined (not read).
"""
function emit_pi!(fc::FnCtx, v::CGVal, @nospecialize(T))
    S = v.typ
    ((v.kind === Boxed && layout(fc, S).wtype == fc.cgm.types.jlvalue) || is_union_tuple(S)) && !(S <: T) ||
        return convert_repr(fc, v, T)
    layout(fc, T).kind === Ghost && return convert_repr(fc, v, T)
    t = emit_isa!(fc, v, T)
    isconstant(t) && return constant_value(t) ? convert_repr(fc, v, T) : undef_val(fc, T)
    res = new_val!(fc, T)
    push_val!(fc, t)
    if!(fc.b)
    assign!(fc, res, v)
    end!(fc.b)
    return res
end

function emit_pi!(fc::FnCtx, v::SplitUnion, @nospecialize(T))
    m = findfirst(M -> M === T, v.members)
    return m === nothing ? SplitUnion(T, v.members, v.tag, v.vals) : v.vals[m]
end

function emit_expr!(fc::FnCtx, ex::Expr, @nospecialize(typ))
    head = ex.head
    if head === :call
        return emit_call!(fc, ex, typ)
    elseif head === :invoke
        return emit_invoke!(fc, ex, typ)
    elseif head === :invoke_modify
        # `modifyfield!(x, f, op, v, order)` with the method of `op` resolved
        args = Any[operand(fc, a) for a in ex.args[3:end]]
        return emit_builtin!(fc, Core.modifyfield!, args, typ)
    elseif head === :new
        T = operand(fc, ex.args[1])
        args = CGVal[operand(fc, a) for a in ex.args[2:end]]
        isconstant(T) || return emit_new_rt!(fc, T, args, typ)
        return emit_new!(fc, constant_value(T), args)
    elseif head === :splatnew
        T = operand(fc, ex.args[1])
        tup = operand(fc, ex.args[2])
        # (of a type known only at run time, as `new` of it: `NamedTuple{names}(t)` of a tuple
        # whose element types are, `splatnew(NamedTuple{names, typeof(t)}, t)`)
        isconstant(T) || return emit_splatnew_rt!(fc, T, tuple_elements(fc, tup), typ)
        return emit_new!(fc, constant_value(T), tuple_elements(fc, tup))
    elseif head === :boundscheck
        cb = Base.JLOptions().check_bounds
        cb == 1 && return const_value(fc, true)
        cb == 2 && return const_value(fc, false)
        return const_value(fc, isempty(ex.args) ? true : ex.args[1] !== false)
    elseif head === :static_parameter
        return const_value(fc, fc.info.mi.sparam_vals[ex.args[1]::Int])
    elseif head === :foreigncall
        return emit_foreigncall!(fc, ex, typ)
    elseif head === :cfunction
        return emit_cfunction!(fc, ex, typ)
    elseif head in NOOP_HEADS
        return nothing
    elseif head === :gc_preserve_begin
        return ghost(Nothing, nothing)
    elseif head === :throw_undef_if_not
        c = convert_repr(fc, operand(fc, ex.args[2]), Bool)
        isconstant(c) && constant_value(c) && return nothing
        push_val!(fc, c)
        emit!(fc.b, :i32_eqz)
        if!(fc.b); throw_error!(fc, Runtime.throw_undefvar_error, const_value(fc, ex.args[1]::Symbol)); end!(fc.b)
        return nothing
    elseif head === :isdefined
        x = ex.args[1]
        x isa GlobalRef && return isdefined_global!(fc, x)
        unsupported("isdefined of ", x)
    elseif head === :the_exception
        return emit_the_exception!(fc)
    elseif head === :pop_exception
        return emit_pop_exception!(fc, ex.args[1])
    else
        unsupported("the expression head ", head)
    end
end

## calls

"""
    dynamic_showerror(f, argtypes) -> Bool

Whether a dynamic call of `f` with arguments of types `argtypes` is `showerror(io, e)` of a
stream: of an exception of a type not known at compile time (`catch e`), which the module
compiles as a call of `Runtime.Host.showerror_dynamic` (`emit_call!`; and the verifier does not
report it, `verify_trim`).
"""
dynamic_showerror(@nospecialize(f), argtypes::Vector{Any}) =
    f === Base.showerror && length(argtypes) == 2 && argtypes[1] isa Type && argtypes[1] <: Base.IO

function emit_call!(fc::FnCtx, ex::Expr, @nospecialize(typ))
    f = operand(fc, ex.args[1])
    (f isa CGVal && isconstant(f)) ||
        unsupported("a call of a function value of type ", f isa CGVal ? f.typ : f)
    fv = constant_value(f)
    # finalizers never run (WasmGC has no way to run code when an object dies): nothing is
    # registered, and the arguments, among them the optimizer's code instance of the
    # finalizer (`Core.finalizer(f, o, inline, ci)`), are not values of the module
    fv === Core.finalizer && return ghost(Nothing, nothing)
    args = Any[any(g -> fv === g, GLOBAL_BUILTINS) ? builtin_operand(fc, a) : operand(fc, a) for a in ex.args[2:end]]
    if fv isa Core.IntrinsicFunction
        return emit_intrinsic!(fc, fv, args, typ)
    elseif fv isa Core.Builtin
        return emit_builtin!(fc, fv, args, typ)
    elseif typ === Union{}
        # an error path whose call was not resolved
        unreachable!(fc.b)
        return bottom()
    elseif all(a -> a isa CGVal, args) && dynamic_showerror(fv, Any[a.typ for a in args])
        r = call_runtime!(fc, Runtime.Host.showerror_dynamic, CGVal[args[1], convert_repr(fc, args[2], Any)])
        return convert_repr(fc, r, typ)
    else
        unsupported("a dynamic call of ", fv, " with argument types (",
                    join([a isa CGVal ? diagnostic_string(a.typ) : "?" for a in args], ", "), ")")
    end
end

function emit_invoke!(fc::FnCtx, ex::Expr, @nospecialize(typ))
    target = ex.args[1]
    mi = target isa Core.CodeInstance ? CC.get_ci_mi(target) : target
    mi isa Core.MethodInstance || unsupported("an invoke of ", target)
    r = emit_intrinsic_call!(fc, mi, ex, typ)
    r === nothing || return r
    info = get_function!(fc.cgm, mi)
    args = CGVal[operand(fc, a) for a in ex.args[2:end]]
    return emit_call_info!(fc, info, args)
end

"""
    emit_call_info!(fc, info, args) -> CGVal

Call the function `info` with the values `args` (the function object first).
"""
function emit_call_info!(fc::FnCtx, info::FuncInfo, args::Vector{CGVal})
    m = info.mi.def
    if m isa Method && m.isva
        n = Int(m.nargs)
        rest = args[n:end]
        T = info.argtypes[end]
        args = CGVal[args[1:n-1]..., make_tuple(fc, T, rest)]
    end
    length(args) == length(info.argtypes) ||
        unsupported("a call of ", info.mi, " with ", length(args), " arguments")
    for (a, T) in zip(args, info.argtypes)
        v = convert_repr(fc, a, T)
        v.kind === Bottom && return v
        push_val!(fc, v)
    end
    call!(fc.b, info.func)
    if layout(fc, info.rettype).kind === Bottom
        unreachable!(fc.b)
        return bottom()
    end
    return pop_val!(fc, info.rettype)
end

## changes of representation

"""
    convert_repr(fc, v, T) -> CGVal

The value `v` in the representation of type `T` (`v` is of type `T`, or of a type whose
values may be of type `T`): boxing an inline value for an abstract type, unboxing a boxed
value for a concrete one.
"""
function convert_repr(fc::FnCtx, v, @nospecialize(T))
    v isa MultiVal && unsupported("a use of the results of a control flow operation as a value")
    v = v::CGVal
    v.typ === T && return v
    v.kind === Bottom && return v
    lt = layout(fc, T)
    lv = layout(fc, v.typ)
    if lt.kind === Bottom
        is_unreachable(fc.b) || unreachable!(fc.b)
        return bottom()
    elseif lt.kind === Ghost
        return ghost(T, something(ghost_value(T)))
    elseif lt.kind === Inline
        if lv.kind === Inline
            if !(length(lv.leaves) == length(lt.leaves) &&
                 all(i -> lv.leaves[i].type == lt.leaves[i].type, eachindex(lt.leaves)))
                # tuples of different representations of their elements (an element of a
                # union and one of its types): element by element
                return convert_tuple_elements(fc, v, T)
            end
            return CGVal(T, Inline, v.leaves, v.constant, v.origin)
        elseif lv.kind === Ghost
            # a tuple of singletons as a tuple with elements of unions of them
            return convert_tuple_elements(fc, v, T)
        elseif lv.kind === Boxed && lv.elements !== nothing
            # a tuple of unknown length (an array) as a tuple of known length: its elements
            leaves = LeafVal[]
            for i in 1:fieldcount(T)
                e = convert_repr(fc, tuple_array_get!(fc, v, const_value(fc, i)), fieldtype(T, i))
                append!(leaves, e.leaves)
            end
            return CGVal(T, Inline, leaves)
        elseif lv.kind === Boxed && is_union_tuple(T)
            return unbox_union_tuple!(fc, v, T)
        elseif lv.kind === Boxed
            return unbox!(fc, v, T)
        else
            return no_conversion!(fc, v.typ, T)
        end
    else # Boxed
        if lt.wtype == fc.cgm.types.jlvalue
            # an abstract type: any object (a tuple of unknown length: of its concrete type)
            if is_vararg_tuple(v.typ) && lv.elements !== nothing
                isconstant(v) && return box!(fc, v, T)
                push_val!(fc, v)
                call!(fc.b, tuple_canon_func!(fc.cgm, v.typ))
                return pop_val!(fc, T)
            elseif lv.kind === Boxed
                return CGVal(T, Boxed, v.leaves, v.constant)
            end
            return box!(fc, v, T)
        elseif lv.kind === Boxed && lv.wtype == lt.wtype
            if lt.elements !== nothing && isconcretetype(T) && !isconcretetype(v.typ)
                # a tuple of unknown length as the large tuple it is: its type's object
                return retag_tuple_array!(fc, v, T)
            end
            return CGVal(T, Boxed, v.leaves, v.constant)
        elseif lt.elements !== nothing && lv.kind in (Inline, Ghost) && v.typ <: Tuple
            # a tuple of known length as a tuple of unknown length (an array)
            return new_tuple_array!(fc, T, CGVal[get_field(fc, v, i) for i in 1:fieldcount(v.typ)])
        elseif lv.kind === Boxed && lv.wtype == fc.cgm.types.jlvalue
            if is_vararg_tuple(T) && lt.elements !== nothing
                # any tuple as one of unknown length: an array object
                push_val!(fc, v)
                call!(fc.b, tuple_from_func!(fc.cgm, T))
                return pop_val!(fc, T)
            end
            return unbox!(fc, v, T)
        elseif lt.elements !== nothing && lv.elements !== nothing
            # a tuple as an array object of another storage of its elements
            return convert_tuple_array!(fc, v, T)
        else
            return no_conversion!(fc, v.typ, T)
        end
    end
end

# the tuple `v` as a tuple of type `T`, of another representation of its elements: each element
# in the representation of `T`'s
function convert_tuple_elements(fc::FnCtx, v::CGVal, @nospecialize(T))
    (v.typ <: Tuple && T <: Tuple && !Base.isvatuple(v.typ) && !Base.isvatuple(T) &&
     fieldcount(v.typ) == fieldcount(T)) || return no_conversion!(fc, v.typ, T)
    leaves = LeafVal[]
    for i in 1:fieldcount(T)
        e = convert_repr(fc, get_field(fc, v, i), fieldtype(T, i))
        e.kind === Bottom && return e
        append!(leaves, e.leaves)
    end
    return CGVal(T, Inline, leaves)
end

# the tuple-array object `v` (of a tuple type of unknown length) as an object of the large
# tuple type `T` (of the same Wasm type), which it is: the same array, `T`'s type id
function retag_tuple_array!(fc::FnCtx, v::CGVal, @nospecialize(T))
    l = layout(fc, T)
    emit!(fc.b, :i32_const, typeid!(fc.cgm.types, T))
    emit!(fc.b, :i32_const, 0)
    push_val!(fc, v)
    emit!(fc.b, :struct_get, l.wtype, DATA_FIELD)
    emit!(fc.b, :struct_new, l.wtype)
    return pop_val!(fc, T)
end

# the tuple-array object `v` as one of the tuple type `T` whose elements are stored otherwise
# (a tuple of unknown length, a large tuple): a new array of its elements, each converted
function convert_tuple_array!(fc::FnCtx, v::CGVal, @nospecialize(T))
    lv, lt = layout(fc, v.typ), layout(fc, T)
    mv, mt = lv.elements::MemoryLayout, lt.elements::MemoryLayout
    E = mt.elem.T
    src, dst = new_local!(fc, RefType(mv.array, true)), new_local!(fc, RefType(mt.array, true))
    n, k = new_local!(fc, I32), new_local!(fc, I64)
    push_val!(fc, v)
    emit!(fc.b, :struct_get, lv.wtype, DATA_FIELD)
    emit!(fc.b, :local_tee, src)
    emit_memory_length!(fc, mv)
    emit!(fc.b, :local_tee, n)
    mt.stride != 1 && (emit!(fc.b, :i32_const, mt.stride); emit!(fc.b, :i32_mul))
    emit!(fc.b, :array_new_default, mt.array)
    emit!(fc.b, :local_set, dst)
    if mt.elem.kind !== Ghost
        # (the k-th element, from 1, while there is one)
        emit!(fc.b, :i64_const, 1); emit!(fc.b, :local_set, k)
        block!(fc.b); open_label!(fc)
        loop!(fc.b); open_label!(fc)
        emit!(fc.b, :local_get, k); emit!(fc.b, :local_get, n); emit!(fc.b, :i64_extend_i32_u)
        emit!(fc.b, :i64_gt_s)
        br_if!(fc.b, 1)
        K = CGVal(Int, Inline, LeafVal[k])
        e = mv.elem.kind === Ghost ? ghost(mv.elem.T, something(ghost_value(mv.elem.T))) :
            array_element_get!(fc, src, mv, K)
        e = convert_repr(fc, e, E)
        if e.kind !== Bottom
            leaves = mt.boxed ? box!(fc, e, Any).leaves : e.leaves
            for (j, leaf) in enumerate(leaves)
                emit!(fc.b, :local_get, dst)
                emit!(fc.b, :local_get, k); emit!(fc.b, :i32_wrap_i64); emit!(fc.b, :i32_const, 1); emit!(fc.b, :i32_sub)
                mt.stride != 1 && (emit!(fc.b, :i32_const, mt.stride); emit!(fc.b, :i32_mul))
                j > 1 && (emit!(fc.b, :i32_const, j - 1); emit!(fc.b, :i32_add))
                push_leaf!(fc, leaf)
                mt.boxed && !is_union_tuple(E) && emit!(fc.b, :ref_cast_null, box_type!(fc.cgm.types, E))
                mt.widened && widen_leaf!(fc, mt.elem.leaves[j].type)
                emit!(fc.b, :array_set, mt.array)
            end
        end
        emit!(fc.b, :local_get, k); emit!(fc.b, :i64_const, 1); emit!(fc.b, :i64_add); emit!(fc.b, :local_set, k)
        br!(fc.b, 0)
        end!(fc.b); close_label!(fc)
        end!(fc.b); close_label!(fc)
    end
    emit!(fc.b, :i32_const, typeid!(fc.cgm.types, T))
    emit!(fc.b, :i32_const, 0)
    emit!(fc.b, :local_get, dst)
    emit!(fc.b, :struct_new, lt.wtype)
    return pop_val!(fc, T)
end

"""
    box!(fc, v, T) -> CGVal

The value `v` as an object (a `\$JlValue`), of the abstract type `T`.
"""
function box!(fc::FnCtx, v::CGVal, @nospecialize(T))
    ts = fc.cgm.types
    S = v.typ
    lv = layout(fc, S)
    if isconstant(v)
        g = boxed_object_global!(fc.cgm.image, constant_value(v))
        return CGVal(T, Boxed, LeafVal[Inst(:global_get, g)], v.constant)
    end
    lv.kind === Ghost && unsupported("boxing the ghost ", S, " without its value")
    is_union_tuple(S) && return CGVal(T, Boxed, box_union_tuple!(fc, v).leaves)
    # by a helper per type (outline.jl)
    r = call_outlined!(fc, (:box, S), "box_" * typename_str(S), CGVal[v], Any, box_inline!)
    return CGVal(T, Boxed, r.leaves)
end

function box_inline!(fc::FnCtx, args::Vector{CGVal})
    ts = fc.cgm.types
    v = only(args)
    S = v.typ
    box = box_type!(ts, S)
    emit!(fc.b, :i32_const, typeid!(ts, S))
    emit!(fc.b, :i32_const, 0)
    push_val!(fc, v)
    emit!(fc.b, :struct_new, box)
    return pop_val!(fc, Any)
end

"""
    unbox!(fc, v, T) -> CGVal

The object `v` (a `\$JlValue`) as a value of the concrete type `T` (which it is).
"""
function unbox!(fc::FnCtx, v::CGVal, @nospecialize(T))
    is_union_tuple(T) && return unbox_union_tuple!(fc, v, T)
    lt = layout(fc, T)
    if lt.kind === Boxed
        push_val!(fc, v)
        emit!(fc.b, :ref_cast_null, lt.wtype)
        return pop_val!(fc, T)
    end
    # an inline value, a Memory or a String: in a box, unpacked by a helper per type
    return call_outlined!(fc, (:unbox, T), "unbox_" * typename_str(T),
                          CGVal[CGVal(Any, Boxed, v.leaves)], T, (h, a) -> unbox_inline!(h, a[1], T))
end

function unbox_inline!(fc::FnCtx, v::CGVal, @nospecialize(T))
    ts = fc.cgm.types
    box = box_type!(ts, T)
    push_val!(fc, v)
    emit!(fc.b, :ref_cast_null, box)
    tmp = new_local!(fc, RefType(box, true))
    emit!(fc.b, :local_set, tmp)
    fields = (typedef(ts.mod, box).comp::StructType).fields
    for i in HEADER_FIELDS+1:length(fields)
        emit!(fc.b, :local_get, tmp)
        st = fields[i].storage
        emit!(fc.b, st isa PackedType ? :struct_get_u : :struct_get, box, i - 1)
    end
    return pop_val!(fc, T)
end

## tuples with union elements

# whether the union tuple `v` is of the concrete tuple type `C` (its union elements)
function union_tuple_isa!(fc::FnCtx, v::CGVal, @nospecialize(C))
    res = const_value(fc, true)
    for i in 1:fieldcount(C)
        P = fieldtype(v.typ, i)
        isconcretetype(P) && continue
        e = get_field(fc, v, i)
        t = P isa Union ? emit_isa!(fc, e, fieldtype(C, i)) : union_tuple_isa!(fc, e, fieldtype(C, i))
        isconstant(res) ? (res = t) : (push_val!(fc, res); push_val!(fc, t); emit!(fc.b, :i32_and); res = pop_val!(fc, Bool))
    end
    return res
end

"The union tuple `v` boxed: as the concrete tuple type its elements make it."
function box_union_tuple!(fc::FnCtx, v::CGVal)
    res = new_val!(fc, Any)
    combos = tuple_combinations(v.typ)
    for (k, C) in enumerate(combos)
        if k < length(combos)
            push_val!(fc, union_tuple_isa!(fc, v, C))
            if!(fc.b)
        end
        assign!(fc, res, box!(fc, convert_repr(fc, v, C), Any))
        k < length(combos) && else!(fc.b)
    end
    for _ in 1:length(combos)-1
        end!(fc.b)
    end
    return res
end

"The boxed value `v` as the union tuple type `T`: of whichever of its concrete types it is."
function unbox_union_tuple!(fc::FnCtx, v::CGVal, @nospecialize(T))
    res = new_val!(fc, T)
    combos = tuple_combinations(T)
    x = convert_repr(fc, v, Any)
    for (k, C) in enumerate(combos)
        push_val!(fc, emit_isa!(fc, x, C))
        if!(fc.b)
        assign!(fc, res, convert_repr(fc, convert_repr(fc, x, C), T))
        else!(fc.b)
    end
    unreachable!(fc.b)
    for _ in 1:length(combos)
        end!(fc.b)
    end
    return res
end

# a value of type `S` where one of type `T` is expected, of another representation: where
# the types have no value in common, code that does not run (inference put it there,
# after a test that cannot pass), a trap; else unsupported
function no_conversion!(fc::FnCtx, @nospecialize(S), @nospecialize(T))
    typeintersect(S, T) === Union{} || unsupported("a conversion from ", S, " to ", T)
    is_unreachable(fc.b) || unreachable!(fc.b)
    return bottom()
end
