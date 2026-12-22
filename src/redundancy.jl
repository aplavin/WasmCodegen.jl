# Values computed more than once, on Julia's IR before structurizing: a statement that computes
# what one that dominates it has is replaced by that one's value, and one that computes the same
# in every iteration of a loop is computed before the loop.
#
# The statements computed once are calls of two kinds:
#
# - without effects and consistent (equal arguments give equal, `===`, values), as inference
#   proved (a `setfield!` Julia's SROA flags without effects is of an object nothing reads);
# - a load of a field of a mutable object (the size and the memory of an array), which is so
#   while no field of an object is written. The fields of all objects have a *version*, which
#   each statement that may write one changes, as do the merges of paths whose versions may
#   differ and the handlers (`own_versions`), and which is one more argument of a load.
#
# Why this is exact. The statement a replaced one takes its value from ran before it, with the
# same arguments: it gave the same value, and did not throw. A statement computed before a loop
# may run where it did not (the loop runs zero times, or an exception or a branch comes first),
# so it is one that neither throws nor traps whatever led to it (`isspeculatable`).

"A natural loop: its header, the block every iteration starts at, and all of its blocks."
struct Loop
    header::Int
    body::BitSet
end

"The natural loops of `blocks`, each after those around it."
function natural_loops(blocks::Vector{CC.BasicBlock}, domtree::CC.DomTree)
    bodies = Dict{Int,BitSet}()
    for (latch, b) in enumerate(blocks), header in b.succs
        (CC.bb_unreachable(domtree, latch) || !CC.dominates(domtree, header, latch)) && continue
        body = get!(() -> BitSet(header), bodies, header)
        work = [latch]
        while !isempty(work)
            k = pop!(work)
            # (0: entered by an exception)
            (k == 0 || k in body || CC.bb_unreachable(domtree, k)) && continue
            push!(body, k)
            append!(work, blocks[k].preds)
        end
    end
    return sort!([Loop(h, body) for (h, body) in bodies]; by = l -> domtree.nodes[l.header].level)
end

# whether a statement may write a field of an object made before it (a store of an element does
# not: the elements of a memory are no fields)
function writes_fields(inst::CC.Instruction, world::UInt)
    stmt = inst[:stmt]
    Meta.isexpr(stmt, (:call, :invoke, :invoke_modify, :foreigncall)) || return false
    CC.has_flag(inst, CC.IR_FLAG_EFFECT_FREE) && return false
    return !(stmt.head === :call && callee(stmt.args[1], world) === Core.memoryrefset!)
end

"""
    own_versions(ir, domtree, world) -> BitSet

The blocks entered with a version of the fields of objects of their own: the handlers, entered
from anywhere in their `try`, and the merges of paths whose versions may differ, the iterated
dominance frontier of the blocks that write a field and of the handlers (where SSA form has a
phi of the version). Any other block but the entry is entered with the version its immediate
dominator ends with.
"""
function own_versions(ir::CC.IRCode, domtree::CC.DomTree, world::UInt)
    blocks = ir.cfg.blocks
    reachable = filter(b -> !CC.bb_unreachable(domtree, b), eachindex(blocks))
    handlers = BitSet()
    for b in reachable
        term = ir[Core.SSAValue(last(blocks[b].stmts))][:stmt]
        term isa Core.EnterNode && term.catch_dest != 0 && push!(handlers, term.catch_dest)
    end
    writes = filter(b -> any(i -> writes_fields(ir[Core.SSAValue(i)], world), blocks[b].stmts), reachable)
    defs = CC.BlockLiveness(collect(union(handlers, writes)), nothing)
    return union!(BitSet(CC.iterated_dominance_frontier(ir.cfg, defs, domtree)), handlers)
end

"""
The state of `reuse_values!`: the IR, and the values computed so far on the path of the
dominator tree to the block it is at.
"""
struct ValueReuse
    ir::CC.IRCode
    world::UInt
    domtree::CC.DomTree
    loops::Vector{Loop}
    exit_versions::Vector{Int}  # the version of the fields of objects at the exit of each block
    blocks::Vector{Int}         # the block of each statement, those added included
    # the values, by the call and, of a load, the version of the fields of objects, compared by
    # `===` (`1` and `1.0` are two constants); the keys of each block of the path, by its level
    values::IdDict{Tuple,Core.SSAValue}
    scopes::Vector{Vector{Tuple}}
end

"Where a statement is: its block, the loops around it, and the version of the fields of objects."
struct Place
    block::Int
    around::Vector{Loop}
    version::Int
end

"""
    reuse_values!(ir, world) -> IRCode

Compute once what `ir` computes more than once: a value a dominating statement has, and a value
that is the same in every iteration of a loop (before the loop). Constants (the functions
called) are read in the program's world `world`.

A version of the fields of objects is the statement that wrote one last, 0 at the function's
entry, or the number, negative, of a block entered with one of its own (`own_versions`). As an
SSA value, it is one state of the fields wherever it holds in an iteration of the loops around
its definition.
"""
function reuse_values!(ir::CC.IRCode, world::UInt)
    domtree = CC.construct_domtree(ir)
    own = own_versions(ir, domtree, world)
    blocks = [b for (b, block) in enumerate(ir.cfg.blocks) for _ in block.stmts]
    r = ValueReuse(ir, world, domtree, natural_loops(ir.cfg.blocks, domtree), zeros(Int, length(ir.cfg.blocks)),
                   blocks, IdDict(), Vector{Tuple}[])
    changed = false
    for b in CC.dominated(domtree, 1)
        # (in preorder: the values of the blocks of the previous path that do not dominate `b` are
        # dropped)
        while length(r.scopes) >= domtree.nodes[b].level
            foreach(k -> delete!(r.values, k), pop!(r.scopes))
        end
        push!(r.scopes, Tuple[])
        around = filter(l -> b in l.body, r.loops)
        version = b in own ? -b : b == 1 ? 0 : r.exit_versions[domtree.idoms_bb[b]]
        for idx in ir.cfg.blocks[b].stmts
            inst = ir[Core.SSAValue(idx)]
            if writes_fields(inst, world)
                version = idx
            elseif Meta.isexpr(inst[:stmt], :call)
                place = Place(b, around, version)
                old = inst[:stmt]
                stmt = any(a -> replaced(ir, a) !== a, old.args) ?
                       Expr(:call, Any[replaced(ir, a) for a in old.args]...) : old
                call = regroup_index!(r, stmt, inst, place)
                changed |= call !== stmt
                call === old || (inst[:stmt] = call)
                v = value_of!(() -> Core.SSAValue(idx), r, CC.NewInstruction(inst), place)
                v.id == idx || (inst[:stmt] = v; changed = true)
            end
        end
        r.exit_versions[b] = version
    end
    # (compacting places the statements added, and drops those replaced and those left unused)
    return changed || !isempty(ir.new_nodes.stmts) ? CC.compact!(ir, true) : ir
end

# what stands for the operand `x`: the value its statement was replaced by
function replaced(ir::CC.IRCode, @nospecialize(x))
    while x isa Core.SSAValue
        stmt = ir[x][:stmt]
        stmt isa Core.SSAValue || break
        x = stmt
    end
    return x
end

"""
    value_of!(stay, r, new, place) -> SSAValue

The value of the call `new` at `place`: that of an equal statement that dominates it, or its own
computed before the outermost loop it is the same in every iteration of; otherwise `stay()`, of
the statement where it is.
"""
function value_of!(stay, r::ValueReuse, new::CC.NewInstruction, place::Place)
    stmt = new.stmt::Expr
    load = is_field_load(r.ir, stmt, r.world)
    load || CC.has_flag(new.flag, CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_EFFECT_FREE) || return stay()
    key = (load ? place.version : nothing, CC.widenconst(new.type), stmt.args...)
    v = get(r.values, key, nothing)
    v === nothing || return v
    l = findfirst(place.around) do l
        before = r.domtree.idoms_bb[l.header]
        return before != 0 && (!load || r.exit_versions[before] == place.version) &&
               all(a -> !(a isa Core.SSAValue && r.blocks[a.id] in l.body), stmt.args)
    end
    (l === nothing || !isspeculatable(r.ir, stmt, new.type, r.world)) && return remember!(r, key, stay(), place.block)
    before = r.domtree.idoms_bb[place.around[l].header]
    pos = Core.SSAValue(last(r.ir.cfg.blocks[before].stmts))
    return remember!(r, key, add!(r, pos, new, before, !CC.isterminator(r.ir[pos][:stmt])), before)
end

# `v` is the value of `key` in the blocks `b` dominates (`b` is on the path)
function remember!(r::ValueReuse, key::Tuple, v::Core.SSAValue, b::Int)
    r.values[key] = v
    push!(r.scopes[r.domtree.nodes[b].level], key)
    return v
end

# add the statement `new` before (or after) that at `pos`, in the block `b`
function add!(r::ValueReuse, pos::Core.SSAValue, new::CC.NewInstruction, b::Int, after::Bool=false)
    push!(r.blocks, b)
    v = CC.insert_node!(r.ir, pos, new, after)
    @assert v.id == length(r.blocks)
    return v
end

# whether `stmt` loads a field of a mutable object
is_field_load(ir::CC.IRCode, stmt::Expr, world::UInt) =
    is_known_field(ir, stmt, world) && ismutabletype(CC.widenconst(CC.argextype(stmt.args[2], ir)))

# whether `stmt` is `getfield` (without an ordering) of a field known at compile time of a value
# of a concrete type
function is_known_field(ir::CC.IRCode, stmt::Expr, world::UInt)
    callee(stmt.args[1], world) === Core.getfield || return false
    3 <= length(stmt.args) <= 4 && stmt.args[3] isa Union{Int,QuoteNode} || return false
    length(stmt.args) == 3 || stmt.args[4] isa Bool || return false
    T = CC.widenconst(CC.argextype(stmt.args[2], ir))
    isconcretetype(T) && T !== Module || return false
    name = stmt.args[3] isa QuoteNode ? stmt.args[3].value : stmt.args[3]
    return name isa Int ? 1 <= name <= fieldcount(T) : name isa Symbol && Base.fieldindex(T, name, false) != 0
end

"""
    isspeculatable(ir, stmt, typ, world) -> Bool

Whether the call `stmt` of type `typ`, a load or without effects and consistent, can also run
where it did not:

- its arguments are defined there: of statements that dominate it, but those that may be
  undefined (a variable assigned on some paths only, `maybe_undefined`), whose fields would be
  read from no object;
- it cannot throw with arguments of their types, which hold there too, as they are those of the
  statements that compute them (inference's flags may hold only under the branches around it);
  they are concrete, so that its own type is not one a branch narrowed;
- its code cannot trap: of the builtins `SPECULATABLE_BUILTINS` (a field known at compile time:
  at another index, unchecked, `getfield` may trap) or of an intrinsic but the divisions, which
  Julia's effects take as not throwing (`udiv_int(a, 0)`), and Wasm's trap.
"""
function isspeculatable(ir::CC.IRCode, stmt::Expr, @nospecialize(typ), world::UInt)
    f = callee(stmt.args[1], world)
    (f isa Core.IntrinsicFunction ? !any(g -> f === g, TRAPPING_INTRINSICS) :
     any(g -> f === g, SPECULATABLE_BUILTINS)) || return false
    f === Core.getfield && !is_known_field(ir, stmt, world) && return false
    all(a -> isconcretetype(CC.widenconst(CC.argextype(a, ir))) && !maybe_undefined(ir, a), stmt.args) || return false
    flags = CC.recompute_effects_flags(CC.fallback_lattice, stmt, typ, ir)
    return CC.has_flag(flags, CC.IR_FLAGS_REMOVABLE)
end

const SPECULATABLE_BUILTINS = (Core.getfield, Core.memoryrefnew, Core.tuple, Core.:(===), Core.ifelse,
                               Core.nfields, Core.typeof)
const TRAPPING_INTRINSICS = (Core.Intrinsics.sdiv_int, Core.Intrinsics.udiv_int, Core.Intrinsics.srem_int,
                             Core.Intrinsics.urem_int)

# whether the operand `x` may be undefined where it is used: a phi with an edge of no value, or of
# such an operand, a handler's argument (`PhiCNode`), or a narrowing of one of them
function maybe_undefined(ir::CC.IRCode, @nospecialize(x), seen::BitSet=BitSet())
    x isa Core.SSAValue || return false
    x.id in seen && return false
    push!(seen, x.id)
    stmt = ir[x][:stmt]
    stmt isa Core.PhiCNode && return true
    stmt isa Core.PiNode && return maybe_undefined(ir, stmt.val, seen)
    stmt isa Core.PhiNode || return false
    return any(k -> !isassigned(stmt.values, k) || maybe_undefined(ir, stmt.values[k], seen), eachindex(stmt.values))
end

"""
    regroup_index!(r, stmt, inst, place) -> Expr

The call `stmt` (of `inst`, at `place`); an unchecked `memoryrefnew(ref, i, false)` whose index is
a sum of terms computed in different loops, as a chain of one `memoryrefnew` per loop, the
outermost's first: only the last varies in the innermost loop, the others are computed before it.

Exact as the arithmetic of `Int`s and of an unchecked reference's index is modular: the order of
a sum does not matter, nor whether a reference on the way is within its memory.
"""
function regroup_index!(r::ValueReuse, stmt::Expr, inst::CC.Instruction, place::Place)
    callee(stmt.args[1], r.world) === Core.memoryrefnew && length(stmt.args) == 4 && stmt.args[4] === false || return stmt
    f, ref, i = stmt.args
    CC.widenconst(CC.argextype(i, r.ir)) === Int || return stmt
    terms, offset = index_terms(r, i)
    # how many of the loops around, the outermost first, an operand is computed in
    depth(x) = x isa Core.SSAValue ? count(l -> r.blocks[x.id] in l.body, place.around) : 0
    depths = [max(depth(x), depth(ref)) for (x, _) in terms]
    levels = sort!(unique(depths))
    length(levels) > 1 || return stmt
    R = CC.widenconst(inst[:type])
    function compute!(typ, args...)
        call = Expr(:call, args...)
        flag = CC.recompute_effects_flags(CC.fallback_lattice, call, typ, r.ir)
        new = CC.NewInstruction(call, typ, CC.NoCallInfo(), inst[:line], flag)
        return value_of!(() -> add!(r, Core.SSAValue(inst.idx), new, place.block), r, new, place)
    end
    index = offset + length(levels) - 1   # (each reference is to the element 1 of the next)
    for level in levels
        for (x, sign) in terms[depths .== level]
            op = GlobalRef(Core.Intrinsics, sign > 0 ? :add_int : :sub_int)
            index = index === 0 && sign > 0 ? x : compute!(Int, op, index, x)
        end
        level == last(levels) && return Expr(:call, f, ref, index, false)
        ref = compute!(R, f, ref, index, false)
        index = 0
    end
end

# the index `i`, of statements that add and subtract `Int`s, as the sum of terms `(x, ±1)` and of
# a constant; of at most `MAX_INDEX_TERMS` terms, some of them then sums (a sum of sums of one
# value has exponentially many)
const MAX_INDEX_TERMS = 16
function index_terms(r::ValueReuse, @nospecialize(i))
    terms, offset = Tuple{Any,Int}[], 0
    work = Tuple{Any,Int}[(i, 1)]
    while !isempty(work)
        x, sign = pop!(work)
        x = replaced(r.ir, x)
        stmt = x isa Core.SSAValue ? r.ir[x][:stmt] : nothing
        f = Meta.isexpr(stmt, :call, 3) ? callee(stmt.args[1], r.world) : nothing
        if x isa Int
            offset += sign * x
        elseif (f === Core.Intrinsics.add_int || f === Core.Intrinsics.sub_int) &&
               length(terms) + length(work) + 2 <= MAX_INDEX_TERMS
            push!(work, (stmt.args[2], sign), (stmt.args[3], f === Core.Intrinsics.add_int ? sign : -sign))
        else
            push!(terms, (x, sign))
        end
    end
    return terms, offset
end
