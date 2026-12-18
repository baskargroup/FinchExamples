#==============================================================================
fem/schedule.jl

Explicit step schedules for multi-variable problems (`step_schedule`).

Every entry compiles to IRPrograms, so a backend handles each with its
existing machinery and only the driver sequences them:

  • a variable's equation → the usual builder (`build_fem_ir`). The other
    fields it reads are kernel inputs, held fixed for that solve
    (staggered coupling).
  • `monolithic(u, p)` → one program whose unknown is the group (an
    internal field over the members' components), between a node-wise
    copy of the members into it and copies back out.
  • `segregated(...)` → a loop around its entries' programs, with two
    integrals per checked field (its change over the pass and its size).
  • `update(f => expr)` → a node-wise evaluation of `expr` into f.
  • `monitor(name, expr)` → per-element integrals of `expr`, summed into
    one number per step.
  • field initialisation → a node-wise evaluation of each field's IC.

Pointwise expressions (`update`, `monitor`, ICs) are evaluated over slots
(sym/forms.jl) into scalar functions of the fields, coordinates and `t`
they read.
==============================================================================#

# A compiled schedule entry.
struct ScheduleItem
    kind::Symbol               # :geometry | :init | :step | :solve | :update | :monitor | :norm
    name::Symbol               # field written (monitor: its name; norm: the field measured)
    prog::IRProgram            # after lower_fem_to_linalg
    fields::Vector{Symbol}     # fields its kernels read, in argument order
end

# A convergence check of a segregated group on one field: the `:norm` items
# giving ∫|f − f_prev|² and ∫|f|².
struct ChangeCheck
    field::Symbol
    prev::Symbol               # the copy taken at the start of each pass
    change::Int                # item numbers in `ScheduleProgram.items`
    size::Int
end

# A segregated group, compiled: `body` (item numbers and nested loops) runs up
# to `max_iter` times, until every check passes; the pass count goes to
# monitors.csv column `column`.
mutable struct SweepLoop
    label::String
    column::Int
    body::Vector{Any}
    max_iter::Int
    tol::Float64
    atol::Float64
    checks::Vector{ChangeCheck}
end

struct ScheduleProgram
    fields::Vector{Symbol}     # the variables, then the internal fields
    components::Vector{Int}    # their component counts
    noutputs::Int              # the variables: the fields written to results/
    geometry::Vector{ScheduleItem}    # the mesh geometry every entry reads (0 or 1)
    init::Vector{ScheduleItem} # one :init per variable and monolithic group
    items::Vector{ScheduleItem}       # every other program
    steps::Vector{Any}         # one step: item numbers and SweepLoops, in order
    monitors::Vector{String}   # monitors.csv columns: the monitors, then the pass counts
    time::Union{Nothing,NamedTuple}   # (t0, dt, Nsteps, shift)
end

# Every program of a schedule, in the order the drivers number them.
schedule_programs(sched::ScheduleProgram) = vcat(sched.geometry, sched.init, sched.items)
# The driver's number of item `i` of `sched.items`.
program_number(sched::ScheduleProgram, i::Int) = length(sched.geometry) + length(sched.init) + i

# Manifest `variables` entries of a schedule.
schedule_manifest_vars(sched) =
    [Dict("name" => String(f), "components" => D, "kind" => D == 1 ? "scalar" : "vector")
     for (f, D) in zip(sched.fields[1:sched.noutputs], sched.components[1:sched.noutputs])]

function build_schedule(ctx::FinchContext)
    nodes = ctx.problem.schedule
    isempty(nodes) && error("solve(): no step_schedule(...) declared")
    has_time = ctx.config.stepper != STEP_NONE
    vars, internal = ctx.problem.variables, ctx.problem.internal
    fields = Symbol[collect(keys(vars)); collect(keys(internal))]
    components = Int[[v.components for v in values(vars)]; collect(values(internal))]

    # One :init per variable and monolithic group.
    init = ScheduleItem[]
    for name in [collect(keys(vars)); [g.name for g in schedule_groups(nodes)]]
        prog = _build_nodal_program(ctx, Symbol("init_", name), initial_exprs(ctx, name))
        push!(init, ScheduleItem(:init, name, _named(prog, "initial value of $name"), Symbol[]))
    end

    items, monitors, loops = ScheduleItem[], String[], Pair{SweepLoop,String}[]
    add!(kind, name, prog) = (push!(items, ScheduleItem(kind, name, prog, program_fields(prog))); length(items))
    compile(n::SolveEntry) = Any[add!(_solve_item(ctx, n)...)]
    compile(n::UpdateEntry) = Any[add!(:update, n.var, _named(_build_nodal_program(
        ctx, Symbol("upd", length(items) + 1), n.exprs), "update of $(n.var)"))]
    compile(n::MonitorEntry) = (push!(monitors, String(n.name));
        Any[add!(:monitor, n.name, _named(_build_monitor_program(
            ctx, Symbol("mon", length(items) + 1), n.expr), "monitor $(n.name)"))])
    compile(n::Monolithic) = _compile_group(ctx, n, add!)
    function compile(n::Segregated)
        body = reduce(vcat, map(compile, n.children))
        checks = ChangeCheck[]
        for f in (checks_change(n) ? solved_fields(n) : Symbol[])
            p, D = prev_field(f, n), field_components(ctx, f)
            change = sum((slot_var(Slot(:var, f, c)) - slot_var(Slot(:var, p, c)))^2 for c in 1:D)
            size = sum(slot_var(Slot(:var, f, c))^2 for c in 1:D)
            norm(e, what) = add!(:norm, f, _named(_build_monitor_program(
                ctx, Symbol("norm", length(items) + 1), e), "$what of $f over a pass"))
            push!(checks, ChangeCheck(f, p, norm(change, "change"), norm(size, "size")))
        end
        solved = solved_fields(n)
        loop = SweepLoop("segregated(" * join(solved, ", ") * ")", 0, body, n.max_iter, n.tol, n.atol, checks)
        push!(loops, loop => "passes_" * join(solved, "_"))
        return Any[loop]
    end
    compiled = map(compile, nodes)
    has_time || _warn_back_reads(items, nodes, compiled)
    # The pass counts follow the monitors.
    for (l, name) in loops
        while name in monitors; name *= "_"; end
        push!(monitors, name)
        l.column = length(monitors)
    end

    # The mesh geometry every entry reads is computed once, by its own
    # program; the entries take it as shared inputs.
    lifted = [share_mesh_geometry!(it.prog) for it in items]
    geometry = ScheduleItem[]
    if any(!isnothing, lifted)
        geo = _build_mesh_geometry_program(ctx, filter(!isnothing, lifted))
        geo.info.about = "mesh geometry"
        geometry = [ScheduleItem(:geometry, :mesh, lower_fem_to_linalg(geo, ctx), Symbol[])]
    end
    shared = isempty(geometry) ? Dict{Symbol,BufferDecl}() : geometry[1].prog.buffers
    lower(it) = ScheduleItem(it.kind, it.name, lower_fem_to_linalg(it.prog, ctx; shared), it.fields)
    init, items = lower.(init), lower.(items)

    time = nothing
    if has_time
        r  = ctx.config.stepper_recipe
        t0 = Float64(ctx.problem.time_interval[1])
        time = (t0 = t0, dt = r.dt, Nsteps = r.Nsteps, shift = r.dt)
    end
    return ScheduleProgram(fields, components, length(vars), geometry, init, items,
                           reduce(vcat, compiled), monitors, time)
end

_named(prog::IRProgram, about::String) = (prog.info.about = about; prog)

_weak_form(ctx::FinchContext, var::Symbol) =
    get(() -> error("step_schedule: :$var has no weak_form"), ctx.problem.weak_forms, var)

# An equation's program is a :step item when it advances the time loop
# (time levels), a :solve one otherwise (static, or quasi-static).
_solve_kind(prog::IRProgram) = program_phase(prog, PHASE_STEP) === nothing ? :solve : :step

# A variable's equation.
function _solve_item(ctx::FinchContext, n::SolveEntry)
    prog = build_fem_ir(ctx, _weak_form(ctx, n.var); schedule = true,
                        prefix = Symbol("pw_", n.var), options = n.options)
    return _solve_kind(prog), n.var, prog
end

# A monolithic group: copy the members into the group field, solve, copy back.
function _compile_group(ctx::FinchContext, g::Monolithic, add!)
    prog = build_group_ir(ctx, g, [_weak_form(ctx, f) for f in g.vars]; prefix = Symbol("pw_", g.name))
    what = "monolithic(" * join(g.vars, ", ") * ")"
    pack = _build_nodal_program(ctx, Symbol("pack_", g.name),
                                Any[slot_var(Slot(:var, f, c)) for (f, D) in zip(g.vars, g.components) for c in 1:D])
    out = Any[add!(:update, g.name, _named(pack, "$what: the members into the group field")),
              add!(_solve_kind(prog), g.name, prog)]
    for (f, offset) in member_offsets(g)
        D = field_components(ctx, f)
        unpack = _build_nodal_program(ctx, Symbol("unpack_", g.name, "_", f),
                                      Any[slot_var(Slot(:var, g.name, offset + c)) for c in 1:D])
        push!(out, add!(:update, f, _named(unpack, "$what: :$f from the group field")))
    end
    return out
end

# Without a time loop, one pass gives an entry the old value of a field that a
# later entry solves: almost always a coupling written as a sequence. Each
# top-level entry counts as a whole (a group reading its own fields is fine).
function _warn_back_reads(items::Vector{ScheduleItem}, nodes, compiled)
    item_numbers(x::Int) = [x]
    item_numbers(l::SweepLoop) = reduce(vcat, map(item_numbers, l.body))
    writes = map(compiled) do xs
        Set(items[i].name for x in xs for i in item_numbers(x) if items[i].kind in (:solve, :step, :update))
    end
    reads = map(compiled, writes) do xs, w
        setdiff(Set(f for x in xs for i in item_numbers(x) for f in items[i].fields), w)
    end
    for i in eachindex(nodes)
        earlier = union(Set{Symbol}(), writes[1:i-1]...)
        later = union(Set{Symbol}(), writes[i+1:end]...)
        for f in sort!(collect(intersect(setdiff(reads[i], earlier), later)))
            @warn "step_schedule: $(_describe(nodes[i])) reads :$f, which a later entry solves; " *
                  "without a time loop it gets :$f's initial value. If they are coupled, " *
                  "use segregated(...) or monolithic(...)."
        end
    end
end

# Lift the mesh geometry out of a program's :geometry phase — the vertex
# gather and the geometry IRSpecials, identical in every program on the mesh
# — and make the geometry buffers the program reads shared inputs
# (`prog.info.shared`). Returns what was lifted (`nothing` if the program
# computes no geometry): whether `_xq` is needed, and the face bids with
# whether each needs the physical face gradient.
function share_mesh_geometry!(prog::IRProgram)
    i = findfirst(ph -> ph.name === PHASE_GEOMETRY, prog.phases)
    i === nothing && return nothing
    ph = prog.phases[i]
    mesh_geo(n) = (n isa IRSpecial && n.op in (:geo_factors, :phys_grad, :phys_hess, :metric,
                                               :compute_xq, :face_geometry)) ||
                  (n isa IRGather && n.name === SYM_VC)
    lifted = filter(mesh_geo, ph.body)
    isempty(lifted) && return nothing
    xq    = any(n -> n isa IRSpecial && n.op === :compute_xq, lifted)
    hess  = any(n -> n isa IRSpecial && n.op === :phys_hess, lifted)
    metric = any(n -> n isa IRSpecial && n.op === :metric, lifted)
    faces = Dict{Int,Bool}(n.info[:bid] => n.info[:need_grad] for n in lifted
                           if n isa IRSpecial && n.op === :face_geometry)
    names = Symbol[:detJ, :grad_phys]
    xq && push!(names, SYM_XQ)
    hess && push!(names, SYM_HESS)
    metric && push!(names, SYM_METRIC)
    for (bid, grad) in faces
        push!(names, _face_detJ_sym(bid), _face_xq_sym(bid), _face_normal_sym(bid))
        grad && push!(names, _face_gradp_sym(bid))
    end
    filter!(!mesh_geo, ph.body)
    filter!(o -> !(o in names), ph.outputs)
    ret = ph.body[end]::IRReturn
    filter!(v -> !(v isa IRSym && v.name in names), ret.vals)
    isempty(ph.outputs) && all(n -> n isa IRComment || n isa IRReturn, ph.body) &&
        deleteat!(prog.phases, i)
    prog.info.shared = names
    return (xq = xq, hess = hess, metric = metric, faces = faces)
end

# The mesh geometry program of a schedule: everything the lifted geometry
# phases computed, once (`_xq` and face gradients if any entry needs them).
function _build_mesh_geometry_program(ctx::FinchContext, lifted)
    xq = any(l -> l.xq, lifted)
    hess = any(l -> l.hess, lifted)
    metric = any(l -> l.metric, lifted)
    faces = Dict{Int,Bool}()
    for l in lifted, (bid, grad) in l.faces
        faces[bid] = get(faces, bid, false) || grad
    end
    bids = sort!(collect(keys(faces)))
    shape = _face_shape(ctx, bids, Int[], 1)
    body = _build_volume_geometry(xq; hess, metric)
    append!(body, _build_face_geometry(bids, Set(b for (b, g) in faces if g)))
    outs = Symbol[:detJ, :grad_phys]
    xq && push!(outs, SYM_XQ)
    hess && push!(outs, SYM_HESS)
    metric && push!(outs, SYM_METRIC)
    for bid in bids
        push!(outs, _face_detJ_sym(bid), _face_xq_sym(bid), _face_normal_sym(bid))
        faces[bid] && push!(outs, _face_gradp_sym(bid))
    end
    push!(body, IRReturn([IRSym(o) for o in outs]))
    return _make_program(:mesh_geometry, [IRPhase(PHASE_GEOMETRY, SCHEDULE_ONCE, outs, body)],
                         Symbol[], Variable(:mesh, 1, VAR_SCALAR, zeros(1, 0)), ctx, shape)
end

# ── programs for pointwise entries ──────────────────────────────────────

# A program with no equation around pointwise functions `fns` of `slots`,
# integrating over the faces of boundaries `bids` if any.
function _op_program(ctx::FinchContext, name::Symbol, phases, fns::Vector{ScalarFn}, slots;
                     bids::Vector{Int} = Int[])
    prog = _make_program(name, collect(IRPhase, phases), Symbol[],
                         Variable(name, 1, VAR_SCALAR, zeros(1, 0)), ctx, _face_shape(ctx, bids, Int[], 1))
    prog.info.fields = fields_of(slots, Symbol(""))
    prog.info.history = history_reads(slots, Symbol(""))
    add_functions!(prog.info, fns)
    return prog
end

# A program evaluating one pointwise expression per component at every node
# into u_curr.
function _build_nodal_program(ctx::FinchContext, name::Symbol, exprs::AbstractVector)
    body, fns, slots = nodal_eval(ctx, name, exprs, SYM_U_CURR)
    push!(body, IRReturn([IRSym(SYM_U_CURR)]))
    return _op_program(ctx, name, [IRPhase(PHASE_ASSEMBLE, SCHEDULE_ONCE, [SYM_U_CURR], body)],
                       fns, slots)
end

# A pointwise expression with its step-level slots fixed: `dt` is the step,
# `t` at level k is t − k·dt. Past levels of variables are inputs the
# schedule keeps (`old(f, k)`, `ProgramInfo.history`).
function _pointwise_at_step(ctx::FinchContext, ex; nodal::Bool, boundary::Bool = false,
                            t_shift::Float64 = 0.0)
    val = pointwise_value(ctx, ex; nodal, boundary)
    sub = Dict{Num,Any}()
    t_shift == 0 || (sub[slot_var(Slot(:time, :t))] = slot_var(Slot(:time, :t)) - t_shift)
    for s in slots_of(val)
        if s.kind === :dt || (s.kind === :time && s.level > 0)
            ctx.config.stepper == STEP_NONE && error("`$ex` reads dt or old(t) without a time_stepper")
            dt = ctx.config.stepper_recipe.dt
            sub[slot_var(s)] = s.kind === :dt ? dt : slot_var(Slot(s; level = 0)) - s.level * dt - t_shift
        end
    end
    return _subst(val, sub)
end

# IR evaluating `out[(c-1)·len + k] = exprs[c](fields at n, x_n, t)` for the
# k-th of `len` nodes — every node, or with `bid` the nodes of that boundary
# (`n` bound from `bdry_nodes_bid_<bid>`) — one pointwise expression per
# component. Returns the IR, its functions and the slots it reads. A vector
# field's components are read through a gather at their block offset (an
# nnodes-long view of the D·nnodes vector).
function nodal_eval(ctx::FinchContext, name::Symbol, exprs::AbstractVector, out::Symbol;
                    bid::Int = 0, t_shift::Float64 = 0.0)
    D, nn = length(exprs), ctx.grid.nnodes
    vals = Any[_pointwise_at_step(ctx, ex; nodal = true, t_shift) for ex in exprs]
    fns = ScalarFn[_register_fn!(_Kernels(ctx, Symbol("pw_", D == 1 ? name : Symbol(name, "_c", c)),
                                          Symbol("")), v) for (c, v) in enumerate(vals)]
    slots = slots_of(vals)
    body = IRNode[]
    vec_field(s) = s.kind === :var && field_components(ctx, s.name) > 1
    src(s) = _slot_source(s, Symbol(""), :none)        # the field or its past level
    nodal(s) = vec_field(s) ? IRRef(_slot_buf(_slot_stem(s, Symbol("")), "n"), :n) :
                              IRRef(src(s), :n)
    for s in slots
        vec_field(s) || continue
        push!(body, IRGather(_slot_buf(_slot_stem(s, Symbol("")), "n"), [:n], src(s),
                             Any[s.comp == 1 ? :n : IRCall(:+, :n, IRLit((s.comp - 1) * nn))],
                             Dict{Symbol,Any}(:n => SYM_NNODES)))
    end
    ax, len, bind = bid == 0 ? (:n, nn, Pair{Symbol,Any}[]) :
        (:k, length(ctx.grid.bdry_nodes[bid]),
         Pair{Symbol,Any}[:n => IRRef(Symbol("bdry_nodes_bid_", bid), :k)])
    range = bid == 0 ? SYM_NNODES : IRLit(len)
    D > 1 && push!(body, IRAlloc(out, Float64, Any[IRLit(D * len)]))
    for (c, (v, f)) in enumerate(zip(vals, fns))
        callargs = Any[s.kind === :var ? nodal(s) :
                       s.kind === :coord ? IRRef(:grid_nodes, IRLit(s.comp), :n) : :t
                       for s in slots_of(v)]
        slab = D == 1 ? out : Symbol("__", out, "_", c)
        push!(body, IRGenericLoop(slab, [ax], Dict{Symbol,Any}(ax => range),
                      IRFnCall(f.name, callargs),
                      :assign; body_bindings = bind))
        D > 1 && push!(body, IRInsertBlock(out, slab, Any[IRLit((c - 1) * len)],
                                           Any[IRLit(len)]))
    end
    return body, fns, slots
end

# `∫ expr dx` (+ `∫ expr ds(b)` for the terms carrying a boundary measure) as
# a scalar: per-element and per-face integrals `Σ_q w_q·detJ·expr(q)`, then
# their sum `__mon`. One piece is summed directly; several are placed one
# after another in `__mon_all` first.
function _build_monitor_program(ctx::FinchContext, name::Symbol, expr)
    parts = monitor_integrands(ctx, expr)
    K = _Kernels(ctx, Symbol("pw_", name), Symbol(""))
    plan = _QptPlan()
    refs = [(bid, _qpt_value!(K, plan, _pointwise_at_step(ctx, ex; nodal = false, boundary = bid > 0), bid))
            for (bid, ex) in parts]
    site_slots(bid) = unique([[s for b in plan.bufs if b.bid == bid for s in b.slots];
                              [s for (s, b) in plan.direct if b == bid]])
    slots = unique([[s for b in plan.bufs for s in b.slots]; [s for (s, _) in plan.direct]])
    bids = [bid for (bid, _) in refs if bid > 0]
    needs_xq = any(s -> s.kind === :coord, site_slots(0))
    needs_h  = any(s -> s.kind === :h, slots)
    hess = any(s -> s.kind === :var && s.d >= 10, slots)
    hess && _warn_low_order_hessians(ctx)
    any(s -> s.kind === :var && s.d >= 10, [s for b in bids for s in site_slots(b)]) &&
        error("monitor :$name: second derivatives on a boundary (ds) are not available")
    grad_bids = Set(b for b in bids if any(s -> s.kind === :var && s.d > 0, site_slots(b)))
    geo  = _build_volume_geometry(needs_xq; hess)
    needs_h && append!(geo, _build_cell_size(ctx.config.dimension))
    append!(geo, _build_face_geometry(bids, grad_bids))
    outs = Symbol[:detJ, :grad_phys]
    needs_xq && push!(outs, SYM_XQ)
    needs_h && push!(outs, SYM_CELL_H)
    hess && push!(outs, SYM_HESS)
    for b in bids
        push!(outs, _face_detJ_sym(b), _face_xq_sym(b), _face_normal_sym(b))
        b in grad_bids && push!(outs, _face_gradp_sym(b))
    end
    push!(geo, IRReturn([IRSym(o) for o in outs]))

    body = IRNode[]
    for (bid, _) in refs
        append!(body, _interp_ir(K, site_slots(bid), bid; state = :u_iter))
        append!(body, IRNode[_qpt_buffer_loop(K, b) for b in plan.bufs if b.bid == bid])
    end
    piece(bid) = bid == 0 ? :__mon_e : Symbol("__mon_f_", bid)
    for (bid, ref) in refs
        push!(body, bid == 0 ?
            IRGenericLoop(:__mon_e, [:e], Dict{Symbol,Any}(:e => SYM_NEL, :q => SYM_NQ),
                          IRCall(:*, IRRef(:qweights, :q), IRRef(SYM_DETJ, :e, :q), ref), :assign) :
            IRGenericLoop(piece(bid), [:face_idx],
                          Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid), :q => SYM_NQ_FACE),
                          IRCall(:*, IRRef(:face_qweights, :q), IRRef(_face_detJ_sym(bid), :face_idx, :q), ref),
                          :assign; body_bindings = _face_body_bindings(bid)))
    end
    if length(refs) == 1
        push!(body, IRVecSum(:__mon, piece(first(only(refs)))))
    else
        lens = [bid == 0 ? ctx.grid.nel : length(ctx.grid.bdry_face_list[bid]) for (bid, _) in refs]
        push!(body, IRAlloc(:__mon_all, Float64, Any[IRLit(sum(lens))]))
        for (k, (bid, _)) in enumerate(refs)
            push!(body, IRInsertBlock(:__mon_all, piece(bid), Any[IRLit(sum(lens[1:k-1]))], Any[IRLit(lens[k])]))
        end
        push!(body, IRVecSum(:__mon, :__mon_all))
    end
    push!(body, IRReturn([IRSym(:__mon)]))
    return _op_program(ctx, name, [IRPhase(PHASE_GEOMETRY, SCHEDULE_ONCE, outs, geo),
                                   IRPhase(PHASE_ASSEMBLE, SCHEDULE_ONCE, [:__mon], body)],
                       K.fns, slots; bids)
end
