#==============================================================================
fem/build_ir.jl

The IR program of one equation, built from its weak form (sym/forms.jl).

The time scheme acts on the form first (`discretize_in_time`): a
time-stepping equation becomes a form in the new time level u, with the
past levels `old(u, k)` as inputs. Its Jacobian (`jacobian_entries`) then
decides the program:
  • linear — no Jacobian coefficient reads u: the operator is assembled from
    the Jacobian, the right-hand side is −F(0), one solve (per step);
  • otherwise Newton, with Jacobian and residual assembled at the iterate.

Assembly is pointwise. Every coefficient of a residual or Jacobian term
that is not a literal or a single slot is a scalar function of the slots it
reads (`ScalarFn`), evaluated into a quadrature-point buffer once, per step
or per iteration, by what it reads (`_when`). The element tensors contract
those buffers with the basis, one kernel per (test component, trial
component) block, accumulated into the block tensors `Ke_all` / `be_all`
and their per-boundary face counterparts.
==============================================================================#

const SYM_VC     = :vertex_coords
const SYM_DETJ   = :detJ

# Physical coords at each volume qpt: xq[d, q] = vN[q, v] · vc[d, v]
# (`:compute_xq`, lower_fem_to_linalg.jl).
const SYM_XQ     = :_xq
# Cell size per element, (Σ_q w_q·detJ)^(1/dim) (the :geometry phase).
const SYM_CELL_H = :cell_h
# Physical second derivatives of the basis, hess_phys[e, a, b, i, q] (the
# :geometry phase, when a form reads second derivatives).
const SYM_HESS = :hess_phys
# The element metric G = J⁻ᵀJ⁻¹ per volume quadrature point: (nel, dim, dim, Nq).
const SYM_METRIC = :metric_phys
const SYM_BVEC   = :b_global

const SYM_NEL    = :nel
const SYM_NP     = :Np
const SYM_NQ     = :Nq
const SYM_NV     = :Nv
const SYM_DIM    = :dim
const SYM_NNODES = :nnodes
const SYM_COMPONENTS = :components
const SYM_NQ_FACE = :Nq_face

# Solution vectors
const SYM_U_CURR = :u_curr       # current solution vector (Float64)
const SYM_U_NEXT = :u_next       # next solution vector

# Dirichlet BC list applying to the unknown `var` — one entry per constrained
# component: (bc index, bid, component, the buffer holding its values at the
# boundary's nodes). A monolithic group's are its members', at their offsets.
function _collect_dirichlet_bc_list(ctx::FinchContext, var::Variable)
    dirichlet_bcs = Tuple{Int,Int,Int,Symbol}[]
    for (m, offset) in unknown_members(ctx, var.name), (i, bc) in enumerate(ctx.problem.bcs)
        bc.var_name === m || continue
        push!(dirichlet_bcs, (i, bc.bid, offset + bc.comp, Symbol("dirichlet_values_bc_", i)))
    end
    return dirichlet_bcs
end

# Boundaries carrying Dirichlet conditions (a vector variable's conditions
# share theirs), in first-declaration order.
dirichlet_bids(shape) = unique(bid for (_, bid, _, _) in shape.dirichlet_bcs)

# Evaluate the program's Dirichlet values: `dirichlet_values_bc_<i>[k]` is
# condition i's value at the k-th node of its boundary, compiled like any
# pointwise expression (coordinates, `t`, fields) — at t − δ for a buffer
# with an offset δ in `t_offsets` (a Runge–Kutta stage). Values that read
# neither `t` nor a field are computed once in :geometry (which every
# kernel receives); the others right before the first solve that uses
# them, in that phase. Returns the functions and the fields they read.
function _place_dirichlet_values!(phases::Vector{IRPhase}, ctx::FinchContext;
                                  t_offsets::AbstractDict = Dict{Symbol,Float64}())
    shapes = Dict{Symbol,OperatorShape}()
    for ph in phases, n in ir_nodes(ph.body)
        n isa IRAssembleOperator && (shapes[n.handle] = n.shape)
    end
    bcs = unique(b for sh in values(shapes) for b in sh.dirichlet_bcs)
    fns, fields = ScalarFn[], Symbol[]
    isempty(bcs) && return fns, fields
    once, dyn = IRNode[], IRNode[]
    for (i, bid, _, vbuf) in sort(bcs)
        tag = String(vbuf)[length("dirichlet_values_bc_") + 1:end]     # "<i>" or a stage's "<i>_at<k>"
        nodes, fs, slots = nodal_eval(ctx, Symbol("dirichlet_", tag), [ctx.problem.bcs[i].value], vbuf;
                                      bid, t_shift = get(t_offsets, vbuf, 0.0))
        dynamic = any(s -> s.kind === :time || s.kind === :var, slots)
        dynamic || _export_from_geometry!(phases, vbuf)
        append!(dynamic ? dyn : once, nodes)
        append!(fns, fs)
        append!(fields, fields_of(slots, Symbol("")))
    end
    geo = phases[findfirst(ph -> ph.name === PHASE_GEOMETRY, phases)]
    splice!(geo.body, length(geo.body):length(geo.body) - 1, once)  # before its IRReturn
    solves(n) = (n isa IRSolveOperator || n isa IRNonlinearSolve) &&
                !isempty(shapes[n.handle].dirichlet_bcs)
    for ph in phases
        i = findfirst(solves, ph.body)
        i === nothing || splice!(ph.body, i:i - 1, dyn)
    end
    return fns, unique(fields)
end

function _export_from_geometry!(phases, name::Symbol)
    geo = phases[findfirst(ph -> ph.name === PHASE_GEOMETRY, phases)]
    push!(geo.outputs, name)
    push!(geo.body[end].vals, IRSym(name))
end

# ── time discretization ─────────────────────────────────────────────────────

"""
    discretize_in_time(ctx, weak; unknowns = [weak.var.name]) -> WeakForm

The form of one time step, in the new level of the unknowns at time t
(= t_{n+1}). A form with `Dt` is rewritten by the scheme (`_step_expr`). A
form without it is the step as written (`old(u)`, `dt`): only `dt` and the
past times get their values. Without a time stepper the form must not read
time levels. `Dt` may only act on the unknowns (all members of a monolithic
group).

The scheme moves the new level of every variable it reads — the unknowns'
and the other fields' — so the coupling has the scheme's order whether the
fields are solved together, iterated (`segregated`) or in sequence. `old(...)`
is the value at the start of the step under every scheme.
"""
function discretize_in_time(ctx::FinchContext, weak::WeakForm;
                            unknowns::AbstractVector{Symbol} = [weak.var.name])
    u = weak.var.name
    if ctx.config.stepper == STEP_NONE
        is_time_form(weak) && error("the weak form of :$u reads Dt, old(...) or dt, but no " *
                                    "time_stepper is declared")
        return weak
    end
    check_rates(weak, unknowns)
    recipe = ctx.config.stepper_recipe
    recipe isa RKRecipe && return weak                  # a stage scheme (`_build_rk_program`)
    slots = form_slots(weak)
    any(s -> s.kind === :var && s.dt > 0, slots) ||
        return map_form(e -> _evaluated_back(e, recipe.dt, 0), weak)
    any(s -> s.level > 0, slots) &&
        @warn "The weak form of :$u has both Dt(...) and old(...): the time stepper " *
              "discretizes Dt, while old(...) stays the value at the start of the step."
    t0 = Float64(ctx.problem.time_interval[1])
    return map_form(e -> _step_expr(e, recipe, t0), weak)
end

# A time derivative exists only for what the solve advances: its unknowns.
function check_rates(weak::WeakForm, unknowns::AbstractVector{Symbol})
    for s in form_slots(weak)
        s.kind === :var && s.dt > 0 && !(s.name in unknowns) &&
            error("the weak form of :$(weak.var.name) reads Dt($(s.name)), but :$(s.name) is not " *
                  "solved with it; solve them together with monolithic(...)")
    end
end

# `e` evaluated `back` steps before the new level: a variable's new level
# becomes old(u) at back = 1 and the average (1 − back)·u + back·old(u) in
# between, and `t` becomes t − back·dt. Levels written with `old` stay put
# (`old(t, k)` is t − k·dt), and `dt` gets its value.
function _evaluated_back(e, dt::Float64, back::Real)
    sub = Dict{Num,Any}()
    for s in slots_of(e)
        if s.kind === :var && s.dt == 0 && s.level == 0 && back > 0
            old = slot_var(Slot(s; level = 1))
            sub[slot_var(s)] = back == 1 ? old : (1 - back) * slot_var(s) + back * old
        elseif s.kind === :time && (s.level > 0 || back > 0)
            sub[slot_var(s)] = slot_var(Slot(s; level = 0)) - (s.level == 0 ? back : s.level) * dt
        elseif s.kind === :dt
            sub[slot_var(s)] = dt
        end
    end
    return _subst(e, sub)
end

# One integrand of a form with `Dt(u)`, as the scheme's step. D is the part
# that reads Dt(u) and S the rest. The θ-scheme takes D at the θ-average with
# Dt(u) → (u − old(u))/dt, and S as θ·S(new) + (1 − θ)·S(start of step):
# backward Euler at θ = 1, forward Euler at 0, Crank–Nicolson at 1/2. BDF2
# replaces Dt(u) by (3u − 4·old(u) + old(u, 2))/(2dt), by backward Euler's
# quotient in the first step, and keeps the rest at the new level.
function _step_expr(e, recipe::AbstractStepperRecipe, t0::Float64)
    _is_const(e) && return e
    dt = recipe.dt
    rates = [s for s in slots_of(e) if s.kind === :var && s.dt == 1]
    S = _subst(e, Dict(slot_var(s) => 0 for s in rates))
    D = e - S
    lvl(s, k) = slot_var(Slot(s; dt = 0, level = k))
    if recipe isa BDF2Recipe
        first = slot_var(Slot(:time, :t)) < t0 + 1.5dt
        quot = Dict{Num,Any}(slot_var(s) => ifelse(first, (lvl(s, 0) - lvl(s, 1)) / dt,
                                                   (3lvl(s, 0) - 4lvl(s, 1) + lvl(s, 2)) / (2dt))
                             for s in rates)
        return _evaluated_back(_subst(D, quot) + S, dt, 0)
    end
    θ = recipe.θ
    quot = Dict{Num,Any}(slot_var(s) => (lvl(s, 0) - lvl(s, 1)) / dt for s in rates)
    Sθ = (θ == 0 ? 0 : θ * _evaluated_back(S, dt, 0)) +
         (θ == 1 ? 0 : (1 - θ) * _evaluated_back(S, dt, 1))
    # The shift leaves D's Dt(u) slots alone; `quot` replaces them after it.
    return _subst(_evaluated_back(D, dt, 1 - θ), quot) + Sθ
end

# ── pointwise kernels ───────────────────────────────────────────────────────

# The scalar functions a program's kernels call, deduplicated by parameters
# and body, named `<prefix>_<k>`; `u` is the program's unknown.
mutable struct _Kernels
    prefix::Symbol
    fns::Vector{ScalarFn}
    u::Symbol
    nnodes::Int
    dim::Int
    Np::Int
end
_Kernels(ctx::FinchContext, prefix::Symbol, u::Symbol) =
    _Kernels(prefix, ScalarFn[], u, ctx.grid.nnodes, ctx.config.dimension, ctx.refels[1].Np)

function _register_fn!(K::_Kernels, e)
    params = Symbol[_slot_name(s) for s in slots_of(e)]
    body = _sym_to_body(e)
    for f in K.fns
        f.params == params && isequal(f.body, body) && return f
    end
    f = ScalarFn(Symbol(K.prefix, "_", length(K.fns) + 1), params, body)
    push!(K.fns, f)
    return f
end

# When a value changes: :iter (reads the unknown at the iterate), :var
# (another variable or a past level, read through interpolation), :time
# (the time, but no variable), or :once.
function _when(e, u::Symbol)
    w = :once
    for s in slots_of(e)
        is_unknown_slot(s, u) && return :iter
        s.kind === :var && (w = :var)
        s.kind === :time && w === :once && (w = :time)
    end
    return w
end
const _WHEN_RANK = Dict(:once => 0, :time => 1, :var => 2, :iter => 3)
_later(a::Symbol, b::Symbol) = _WHEN_RANK[a] >= _WHEN_RANK[b] ? a : b
_slot_when(s::Slot, u::Symbol) = is_unknown_slot(s, u) ? :iter : s.kind === :var ? :var :
                                 s.kind === :time ? :time : :once

# Buffers of a variable slot's values: the unknown (`st<c>`), another
# variable (`fd_<name>_<c>`), or a past level k of either (`o<k>` prefix):
#   _e_<stem>[e, i], _q_<stem>[e, q], _g_<stem>[e, d, q]           (volume)
#   _ef_<stem>_bid_<b>, _fq_<stem>_bid_<b>, _fg_<stem>_bid_<b>     (faces)
_slot_stem(s::Slot, u::Symbol) =
    string(s.level > 0 ? "o$(s.level)" : "", s.name === u ? "st" : "fd_$(s.name)_", s.comp)
_slot_buf(stem, what, bid::Int = 0) = Symbol("_", what, "_", stem, bid == 0 ? "" : "_bid_$bid")

# The nodal vector a variable slot reads: the iterate, the previous step's
# solution (`u_curr`), a field, or a past level the driver keeps
# (`_hist_vec`).
_slot_source(s::Slot, u::Symbol, state::Symbol) =
    s.name === u && s.level <= 1 ? (s.level == 0 ? state : SYM_U_CURR) :
    s.level == 0 ? _field_vec(s.name) : _hist_vec(s.name, s.level)

# A field `f` is passed to a program as the nodal vector `field_<f>`
# (all components, blocked layout).
_field_vec(f::Symbol) = Symbol("field_", f)

# Past level k of variable `f` (the unknown's from k = 2; another variable's
# from k = 1), a nodal vector the driver keeps: the variable's value at the
# start of the step k − 1 steps back (`TimeInfo` / ProgramInfo.history).
_hist_vec(f::Symbol, k::Int) = Symbol("hist_", f, "_", k)

# The past levels a form reads that the driver must keep.
history_reads(slots, u::Symbol) =
    unique(Tuple{Symbol,Int}[(s.name, s.level) for s in slots
                             if s.kind === :var && s.level >= (s.name === u ? 2 : 1)])

# IR value of a slot at a volume (bid 0) or face quadrature point.
function _slot_ref(K::_Kernels, s::Slot, bid::Int)
    if s.kind === :var
        stem = _slot_stem(s, K.u)
        s.d >= 10 && bid > 0 && error("second derivatives on a boundary (ds) are not assembled")
        s.d >= 10 && return IRRef(_slot_buf(stem, "h"), :e, IRLit(s.d ÷ 10), IRLit(s.d % 10), :q)
        bid == 0 && return s.d == 0 ? IRRef(_slot_buf(stem, "q"), :e, :q) :
                                      IRRef(_slot_buf(stem, "g"), :e, IRLit(s.d), :q)
        return s.d == 0 ? IRRef(_slot_buf(stem, "fq", bid), :face_idx, :q) :
                          IRRef(_slot_buf(stem, "fg", bid), :face_idx, IRLit(s.d), :q)
    elseif s.kind === :coord
        return bid == 0 ? IRRef(SYM_XQ, :e, IRLit(s.comp), :q) :
                          IRRef(_face_xq_sym(bid), :face_idx, IRLit(s.comp), :q)
    elseif s.kind === :time && s.level == 0
        return :t
    elseif s.kind === :normal
        bid == 0 && error("internal: `normal` read in a volume integral")
        return IRRef(_face_normal_sym(bid), :face_idx, IRLit(s.comp), :q)
    elseif s.kind === :h                  # the cell's (on a face: its element's)
        return IRRef(SYM_CELL_H, bid == 0 ? :e : :e_face)
    elseif s.kind === :metric
        bid == 0 || error("internal: `metric` read on a boundary")
        dim = K.dim
        return IRRef(SYM_METRIC, :e, IRLit((s.comp - 1) ÷ dim + 1), IRLit((s.comp - 1) % dim + 1), :q)
    end
    error("internal: slot $s has no quadrature-point value")
end

# Element-local gather of one component of a nodal vector: `out[e, i]`, or
# `out[face_idx, i]` over the faces of boundary `bid` (their elements),
# through the node-level map plus the component's block offset.
function _comp_gather(out::Symbol, comp::Int, src::Symbol, nnodes::Int; bid::Int = 0)
    idx = IRRef(:grid_loc2glb, :i, bid == 0 ? :e : :e_face)
    comp > 1 && (idx = IRCall(:+, idx, IRLit((comp - 1) * nnodes)))
    bid == 0 && return IRGather(out, [:e, :i], src, Any[idx],
                                Dict{Symbol,Any}(:e => SYM_NEL, :i => SYM_NP))
    return IRGather(out, [:face_idx, :i], src, Any[idx],
                    Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid), :i => SYM_NP);
                    body_bindings = _face_body_bindings(bid))
end

# Gather + interpolation of the variable slots `slots` at quadrature points
# of a site: one gather per (variable, component, level), the value and the
# gradient only when read. `state` is the iterate's vector.
function _interp_ir(K::_Kernels, slots, bid::Int; state::Symbol)
    body = IRNode[]
    vs = [s for s in slots if s.kind === :var]
    for src in unique(Slot(s; d = 0) for s in vs)
        stem = _slot_stem(src, K.u)
        need_v = any(s -> Slot(s; d = 0) == src && s.d == 0, vs)
        need_g = any(s -> Slot(s; d = 0) == src && 0 < s.d < 10, vs)
        need_h = any(s -> Slot(s; d = 0) == src && s.d >= 10, vs)
        push!(body, IRComment("$(src.name)[$(src.comp)]$(src.level > 0 ? " at level -$(src.level)" : "") " *
                              "at $(bid == 0 ? "volume" : "ds($bid)") qpts"))
        if bid == 0
            e = _slot_buf(stem, "e")
            push!(body, _comp_gather(e, src.comp, _slot_source(src, K.u, state), K.nnodes))
            need_v && push!(body, IRGenericLoop(_slot_buf(stem, "q"), [:e, :q],
                Dict{Symbol,Any}(:e => SYM_NEL, :q => SYM_NQ, :i => SYM_NP),
                IRCall(:*, IRRef(:Q, :q, :i), IRRef(e, :e, :i)), :assign))
            need_g && push!(body, IRGenericLoop(_slot_buf(stem, "g"), [:e, :d, :q],
                Dict{Symbol,Any}(:e => SYM_NEL, :d => SYM_DIM, :q => SYM_NQ, :i => SYM_NP),
                IRCall(:*, IRRef(:grad_phys, :e, :d, :i, :q), IRRef(e, :e, :i)), :assign))
            need_h && push!(body, IRGenericLoop(_slot_buf(stem, "h"), [:e, :a, :b, :q],
                Dict{Symbol,Any}(:e => SYM_NEL, :a => SYM_DIM, :b => SYM_DIM, :q => SYM_NQ,
                                 :i => SYM_NP),
                IRCall(:*, IRRef(SYM_HESS, :e, :a, :b, :i, :q), IRRef(e, :e, :i)), :assign))
        else
            fbb = _face_body_bindings(bid)
            e = _slot_buf(stem, "ef", bid)
            push!(body, _comp_gather(e, src.comp, _slot_source(src, K.u, state), K.nnodes; bid))
            need_v && push!(body, IRGenericLoop(_slot_buf(stem, "fq", bid), [:face_idx, :q],
                Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid), :q => SYM_NQ_FACE, :i => SYM_NP),
                IRCall(:*, IRRef(:face_Q, :q, :i, :lf), IRRef(e, :face_idx, :i)),
                :assign; body_bindings = fbb))
            need_g && push!(body, IRGenericLoop(_slot_buf(stem, "fg", bid), [:face_idx, :d, :q],
                Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid), :d => SYM_DIM,
                                 :q => SYM_NQ_FACE, :i => SYM_NP),
                IRCall(:*, IRRef(_face_gradp_sym(bid), :face_idx, :d, :i, :q), IRRef(e, :face_idx, :i)),
                :assign; body_bindings = fbb))
        end
    end
    return body
end

# A quadrature-point buffer filled by one scalar function.
struct _QptBuffer
    name::Symbol
    fn::ScalarFn
    slots::Vector{Slot}
    bid::Int
    when::Symbol
end

# What one body reads at quadrature points: the buffers it fills or takes
# from :geometry, and the slots it reads directly.
mutable struct _QptPlan
    bufs::Vector{_QptBuffer}
    direct::Vector{Tuple{Slot,Int}}
end
_QptPlan() = _QptPlan(_QptBuffer[], Tuple{Slot,Int}[])

# IR value of `e` at a quadrature point of a site: a literal, a slot read, or
# a read of the buffer its function fills.
function _qpt_value!(K::_Kernels, plan::_QptPlan, e, bid::Int)
    n = _num(e)
    n === nothing || return IRLit(n)
    ss = slots_of(e)
    if length(ss) == 1 && isequal(Symbolics.unwrap(e), Symbolics.unwrap(slot_var(ss[1])))
        (ss[1], bid) in plan.direct || push!(plan.direct, (ss[1], bid))
        return _slot_ref(K, ss[1], bid)
    end
    f = _register_fn!(K, e)
    name = bid == 0 ? Symbol(f.name, "_q") : Symbol(f.name, "_qf_bid_", bid)
    any(b -> b.name === name, plan.bufs) ||
        push!(plan.bufs, _QptBuffer(name, f, ss, bid, _when(e, K.u)))
    return IRRef(name, bid == 0 ? :e : :face_idx, :q)
end

function _qpt_buffer_loop(K::_Kernels, b::_QptBuffer)
    call = IRFnCall(b.fn.name, Any[_slot_ref(K, s, b.bid) for s in b.slots])
    b.bid == 0 && return IRGenericLoop(b.name, [:e, :q],
        Dict{Symbol,Any}(:e => SYM_NEL, :q => SYM_NQ), call, :assign)
    return IRGenericLoop(b.name, [:face_idx, :q],
        Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(b.bid), :q => SYM_NQ_FACE), call,
        :assign; body_bindings = _face_body_bindings(b.bid))
end

# Basis factor `k` (0 = value, k = ∂_k, 10a + b = ∂²_ab) of index `ax` at a
# quadrature point.
_basis_ref(k::Int, ax::Symbol, bid::Int) =
    k >= 10 ? IRRef(SYM_HESS, :e, IRLit(k ÷ 10), IRLit(k % 10), ax, :q) :
    bid == 0 ? (k == 0 ? IRRef(:Q, :q, ax) : IRRef(:grad_phys, :e, IRLit(k), ax, :q)) :
               (k == 0 ? IRRef(:face_Q, :q, ax, :lf) :
                         IRRef(_face_gradp_sym(bid), :face_idx, IRLit(k), ax, :q))

_site(I::FormIntegral) = I.measure.kind === :dx ? 0 : I.measure.bid

# Element tensors of `entries` at a site, added into `out`: one kernel per
# (test component, trial component) block. A linear form's terms carry the
# b-convention sign (the assembled vector is −F).
function _contract_ir!(body, K::_Kernels, plan::_QptPlan, entries::Vector{FormEntry},
                       bid::Int, out::Symbol, Np::Int, nf::Int; bilinear::Bool)
    blocks = Tuple{Int,Int}[]
    for en in entries
        (en.c, en.trc) in blocks || push!(blocks, (en.c, en.trc))
    end
    for (c, trc) in blocks
        terms = Any[]
        for en in entries
            (en.c, en.trc) == (c, trc) || continue
            coef = _qpt_value!(K, plan, en.coef, bid)
            basis = _basis_ref(en.tk, :i, bid)
            bilinear && (basis = IRCall(:*, basis, _basis_ref(en.trk, :j, bid)))
            push!(terms, coef isa IRLit && coef.val == 1 ? basis : IRCall(:*, coef, basis))
        end
        inner = length(terms) == 1 ? terms[1] : IRCall(:+, terms...)
        bilinear || (inner = IRCall(:-, inner))
        name = bilinear ? Symbol(out, "__", c, "_", trc) : Symbol(out, "__", c)
        offs = bilinear ? Any[IRLit(0), IRLit((c - 1) * Np), IRLit((trc - 1) * Np)] :
                          Any[IRLit(0), IRLit((c - 1) * Np)]
        if bid == 0
            w = IRCall(:*, IRRef(:qweights, :q), IRRef(SYM_DETJ, :e, :q), inner)
            ranges = Dict{Symbol,Any}(:e => SYM_NEL, :i => SYM_NP, :q => SYM_NQ)
            bilinear && (ranges[:j] = SYM_NP)
            push!(body, IRGenericLoop(name, bilinear ? [:e, :i, :j] : [:e, :i], ranges, w, :accumulate))
            push!(body, IRInsertBlock(out, name, offs,
                bilinear ? Any[IRSym(SYM_NEL), IRSym(SYM_NP), IRSym(SYM_NP)] :
                           Any[IRSym(SYM_NEL), IRSym(SYM_NP)]))
        else
            w = IRCall(:*, IRRef(:face_qweights, :q), IRRef(_face_detJ_sym(bid), :face_idx, :q), inner)
            ranges = Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid), :i => SYM_NP, :q => SYM_NQ_FACE)
            bilinear && (ranges[:j] = SYM_NP)
            push!(body, IRGenericLoop(name, bilinear ? [:face_idx, :i, :j] : [:face_idx, :i],
                                      ranges, w, :accumulate; body_bindings = _face_body_bindings(bid)))
            push!(body, IRInsertBlock(out, name, offs,
                bilinear ? Any[IRLit(nf), IRLit(Np), IRLit(Np)] : Any[IRLit(nf), IRLit(Np)]))
        end
    end
    return body
end

# What the :geometry phase computes besides the mesh geometry: the
# quadrature coordinates if anything reads them, the per-boundary face
# geometry (with the physical face gradient where read), and the buffers
# whose values are fixed for the program.
mutable struct _GeoPlan
    xq::Bool
    h::Bool
    hess::Bool
    metric::Bool
    grad_bids::Set{Int}
    bufs::Vector{_QptBuffer}
end
_GeoPlan() = _GeoPlan(false, false, false, false, Set{Int}(), _QptBuffer[])

# Record the optional geometry one integral needs (bid = 0 for the volume), from
# the slots of its coefficients and the basis derivatives of its entries.
function _record_geometry_needs!(geo::_GeoPlan, slots, bid::Int, entries)
    bid == 0 && any(s -> s.kind === :coord, slots) && (geo.xq = true)
    any(s -> s.kind === :h, slots) && (geo.h = true)
    any(s -> s.kind === :metric, slots) && (geo.metric = true)
    if any(s -> s.kind === :var && s.d >= 10, slots) || any(en -> en.trk >= 10, entries)
        bid == 0 || error("second derivatives on a boundary (ds($bid)) are not assembled")
        geo.hess = true
    end
    bid > 0 && (any(s -> s.kind === :var && s.d > 0, slots) ||
                any(en -> en.tk > 0 || en.trk > 0, entries)) && push!(geo.grad_bids, bid)
end

"""
    _assembly_ir(K, form, entries_of, geo; bilinear, state, hoist) -> (body, when)

IR assembling `entries_of(I)` of every integral into `Ke_all` and the face
`Ke_face_bid_<b>` (bilinear) or `be_all` / `be_face_bid_<b>` (the negated
form), reading the unknown from `state`. Buffers with `hoist(when)` go to the
:geometry phase (`geo`); the rest are filled here, after the interpolation
of the slots they read. `when`: how often the body's result changes.
"""
function _assembly_ir(K::_Kernels, form::WeakForm, entries_of, geo::_GeoPlan, shape::AssemblyShape;
                      bilinear::Bool, state::Symbol, hoist)
    D, Np = form.var.components, K.Np
    plan = _QptPlan()
    contraction = IRNode[]
    push!(contraction, bilinear ?
        IRAlloc(:Ke_all, Float64, Any[IRSym(SYM_NEL), IRLit(D * Np), IRLit(D * Np)]) :
        IRAlloc(:be_all, Float64, Any[IRSym(SYM_NEL), IRLit(D * Np)]))
    for I in form.integrals
        es = entries_of(I)
        isempty(es) && continue
        bid = _site(I)
        nf = bid == 0 ? 0 : shape.face_counts[bid]
        out = bid == 0 ? (bilinear ? :Ke_all : :be_all) : (bilinear ? _ke_face_sym(bid) : _be_face_sym(bid))
        bid == 0 || push!(contraction, IRAlloc(out, Float64,
            bilinear ? Any[IRLit(nf), IRLit(D * Np), IRLit(D * Np)] : Any[IRLit(nf), IRLit(D * Np)]))
        push!(contraction, IRComment("$(I.measure): $(length(es)) $(bilinear ? "Jacobian" : "residual") term(s)"))
        _contract_ir!(contraction, K, plan, es, bid, out, Np, nf; bilinear)
        _record_geometry_needs!(geo, slots_of(Any[en.coef for en in es]), bid, es)
    end
    when = :once
    pre = IRNode[]
    sites = unique([[b.bid for b in plan.bufs]; [bid for (_, bid) in plan.direct]])
    for bid in sort!(sites)
        local_bufs = [b for b in plan.bufs if b.bid == bid && !hoist(b.when)]
        slots = unique([[s for b in local_bufs for s in b.slots];
                        [s for (s, b) in plan.direct if b == bid]])
        append!(pre, _interp_ir(K, slots, bid; state))
        foreach(s -> (when = _later(when, _slot_when(s, K.u))), slots)
        for b in local_bufs
            push!(pre, _qpt_buffer_loop(K, b))
            when = _later(when, b.when)
        end
    end
    for b in plan.bufs
        hoist(b.when) && !any(g -> g.name === b.name, geo.bufs) && push!(geo.bufs, b)
    end
    return IRNode[pre; contraction], when
end

# The boundaries on which `form` has `entries`.
_face_bids(form::WeakForm, entries) =
    sort!(unique(Int[_site(I) for I in form.integrals if _site(I) > 0 && !isempty(entries(I))]))

# Face bids of the operator (bilinear) and right-hand side terms.
_assembly_shape(ctx::FinchContext, form::WeakForm, op_entries, rhs_entries) =
    _face_shape(ctx, _face_bids(form, rhs_entries), _face_bids(form, op_entries), form.var.components)

function _face_shape(ctx::FinchContext, b_bids::Vector{Int}, K_bids::Vector{Int}, D::Int)
    counts = Dict{Int,Int}()
    for bid in Iterators.flatten((b_bids, K_bids))
        1 <= bid <= length(ctx.grid.bdry_face_list) || error(
            "weak form integrates over ds($bid) but the mesh has boundary ids " *
            "1:$(length(ctx.grid.bdry_face_list))")
        counts[bid] = length(ctx.grid.bdry_face_list[bid])
    end
    return AssemblyShape(b_bids, K_bids, counts, D)
end

_operator_shape(ctx::FinchContext, var::Variable, shape::AssemblyShape, linear::LinearConfig) =
    OperatorShape(:Ke_all, Tuple{Int,Symbol}[(b, _ke_face_sym(b)) for b in shape.face_K_bids],
                  _collect_dirichlet_bc_list(ctx, var),
                  linear, var.components, ctx.grid.nnodes)
_rhs_shape(ctx::FinchContext, var::Variable, bids::Vector{Int}) =
    RhsShape(:be_all, Tuple{Int,Symbol}[(b, _be_face_sym(b)) for b in bids],
             var.components, ctx.grid.nnodes)
_rhs_shape(ctx::FinchContext, var::Variable, shape::AssemblyShape) =
    _rhs_shape(ctx, var, shape.face_b_bids)

_alloc_vec(name::Symbol) = IRAlloc(name, Float64, [IRCall(:*, IRSym(SYM_COMPONENTS), IRSym(SYM_NNODES))])

# ── programs ────────────────────────────────────────────────────────────────

"""
    build_fem_ir(ctx, weak; schedule = false, prefix = :pw, options) -> IRProgram

The program solving `weak` — once, or every step of the time loop. In a
step schedule (`schedule`) the unknown is a field the driver keeps: an
equation without time levels under a time stepper is quasi-static (solved
at every step's time), and Newton starts from the field's current value.
`prefix` names the program's scalar functions (unique per equation when
programs share a module); `options` are the entry's own solver settings
(`with`, `solve(u; …)`).
"""
function build_fem_ir(ctx::FinchContext, weak::WeakForm; schedule::Bool = false,
                      prefix::Symbol = :pw, options::EntryOptions = EntryOptions())
    u = weak.var.name
    what = "the solve of :$u"
    solvers = entry_solvers(ctx, options, what)
    quasi_static = schedule && ctx.config.stepper != STEP_NONE && !is_time_form(weak)
    stepping = ctx.config.stepper != STEP_NONE && !quasi_static
    stepping && !is_time_form(weak) &&
        error("a time stepper is declared but the weak form of :$u reads neither Dt(...) " *
              "nor old(...). Remove `time_stepper(...)` or add a `Dt($u)*v` term.")
    if stepping && ctx.config.stepper_recipe isa RKRecipe
        check_rates(weak, [u])
        K = _Kernels(ctx, prefix, u)
        prog = _build_rk_program(ctx, K, weak, solvers.linear)
        prog.info.fields = unique(fields_of(form_slots(weak), u))
        add_functions!(prog.info, K.fns)
    else
        form = quasi_static ? weak : discretize_in_time(ctx, weak)
        prog = _build_program(ctx, form, solvers; stepping, schedule, prefix)
    end
    _warn_unused_nonlinear(prog, options, what)
    return prog
end

"""
    build_group_ir(ctx, g::Monolithic, weaks; prefix) -> IRProgram

The program solving a monolithic group (a schedule entry): the members'
forms `weaks`, each discretized in time with every member as an unknown, as
one form (`group_form`) whose unknown is the group, with the group's solver
settings. Quasi-static when no member has time levels.
"""
function build_group_ir(ctx::FinchContext, g::Monolithic, weaks::Vector{WeakForm}; prefix::Symbol)
    what = "monolithic(" * join(g.vars, ", ") * ")"
    solvers = entry_solvers(ctx, g.options, what)
    quasi_static = ctx.config.stepper != STEP_NONE && !any(is_time_form, weaks)
    stepping = ctx.config.stepper != STEP_NONE && !quasi_static
    stepping && ctx.config.stepper_recipe isa RKRecipe &&
        error("STEP_RK cannot advance $what; use a level scheme")
    forms = [quasi_static ? w : discretize_in_time(ctx, w; unknowns = g.vars) for w in weaks]
    prog = _build_program(ctx, group_form(ctx, g, forms), solvers; stepping, schedule = true, prefix)
    _warn_unused_nonlinear(prog, g.options, what)
    return prog
end

# The settings an entry's solve runs with: its own over the context defaults,
# `:default` replaced by the target's method. The method must exist on the
# target.
function entry_solvers(ctx::FinchContext, options::EntryOptions, what::String)
    lin = resolve(ctx.config.linear, options.linear)
    lin.method === :default &&
        (lin = resolve(lin, SolverSettings{LinearConfig}((method = default_linear_method(ctx.target),))))
    available = linear_methods(ctx.target)
    lin.method in available || error("$what: linear method :$(lin.method) is not available on " *
                                     "$(nameof(typeof(ctx.target))) (:default, :" *
                                     join(available, ", :") * ")")
    return Solvers(lin, resolve(ctx.config.nonlinear, options.nonlinear))
end

# Newton settings an entry gave for an equation that turned out linear do
# nothing; say so.
_warn_unused_nonlinear(prog::IRProgram, options::EntryOptions, what::String) =
    isempty(options.nonlinear) || is_newton(prog) ||
        @warn "$what: the equation is linear in its unknowns, so nonlinear = " *
              "$(options.nonlinear) has no effect"

# The weak form of a monolithic group: one unknown whose components are the
# members' in order, and whose equations are the members', one under the
# other. A member's current level becomes the group's components; its past
# levels stay its own (old(u) reads u's history).
function group_form(ctx::FinchContext, g::Monolithic, forms::Vector{WeakForm})
    # Rename each member's current-level slots onto the group's components.
    offset = Dict(member_offsets(g))
    to_group = Dict{Num,Num}()
    for f in forms, s in form_slots(f)
        if s.kind === :var && s.level == 0 && haskey(offset, s.name)
            to_group[slot_var(s)] = slot_var(Slot(:var, g.name, offset[s.name] + s.comp, s.d, s.dt, 0))
        end
    end
    renamed = [map_form(f, to_group) for f in forms]
    # One integral per measure that any member integrates over.
    measures = unique(I.measure for f in forms for I in f.integrals)
    integrals = [stacked_integral(renamed, m, ctx.config.dimension) for m in measures]
    D = sum(g.components)
    source = join(("$(f.var.name): $(f.source)" for f in forms), "; ")
    return WeakForm(Variable(g.name, D, VAR_VECTOR, zeros(D, 0)), source, integrals)
end

# The forms' integrals over measure `m`, one under the other; a form without
# one adds zero rows.
function stacked_integral(forms::Vector{WeakForm}, m::Measure, dim::Int)
    f0, f1 = Any[], Matrix{Any}(undef, 0, dim)
    for f in forms
        i = findfirst(I -> I.measure == m, f.integrals)
        D = f.var.components
        I = i === nothing ? FormIntegral(m, zeros(Int, D), zeros(Int, D, dim)) : f.integrals[i]
        append!(f0, I.f0)
        f1 = vcat(f1, I.f1)
    end
    return FormIntegral(m, f0, f1)
end

# The program for a form already in its step form: linear or Newton, by
# whether its Jacobian reads the unknown. Under a time stepper every program
# runs at each step's time, so only values that read nothing are hoisted.
function _build_program(ctx::FinchContext, form::WeakForm, solvers::Solvers;
                        stepping::Bool, schedule::Bool, prefix::Symbol)
    u = form.var.name
    K = _Kernels(ctx, prefix, u)
    linear = all(I -> all(en -> _when(en.coef, u) !== :iter, jacobian_entries(I, u)),
                 form.integrals)
    time_varying = ctx.config.stepper != STEP_NONE
    hoist(w) = w === :once || (w === :time && !time_varying)
    prog = linear ?
        _build_linear_program(ctx, K, form, solvers.linear; stepping, hoist) :
        _build_newton_program(ctx, K, form, solvers; stepping, schedule, hoist)
    slots = form_slots(form)
    pushfirst!(prog.info.fields, fields_of(slots, u)...)
    prog.info.history = history_reads(slots, u)
    schedule && !linear && pushfirst!(prog.info.fields, u)   # Newton's first iterate
    unique!(prog.info.fields)
    add_functions!(prog.info, K.fns)
    return prog
end

function _build_linear_program(ctx::FinchContext, K::_Kernels, form::WeakForm,
                               lin::LinearConfig; stepping::Bool, hoist)
    var, u = form.var, form.var.name
    op_entries(I) = jacobian_entries(I, u)
    rhs_entries(I) = residual_entries(at_zero(I, u))
    shape = _assembly_shape(ctx, form, op_entries, rhs_entries)
    geo = _GeoPlan()
    op_ir, op_when = _assembly_ir(K, form, op_entries, geo, shape; bilinear = true, state = :u_iter, hoist)
    rhs_ir, _ = _assembly_ir(K, form, rhs_entries, geo, shape; bilinear = false, state = :u_iter, hoist)
    assemble_op = IRNode[op_ir; IRAssembleOperator(:A_op, _operator_shape(ctx, var, shape, lin))]
    assemble_rhs = IRNode[rhs_ir; IRAssembleRHS(SYM_BVEC, _rhs_shape(ctx, var, shape))]
    phases = IRPhase[]
    if !stepping
        body = IRNode[IRComment("$(var.name): linear, \"$(form.source)\"");
                      assemble_op; assemble_rhs;
                      _alloc_vec(SYM_U_CURR); IRSolveOperator(SYM_U_CURR, :A_op, SYM_BVEC);
                      IRReturn([IRSym(SYM_U_CURR)])]
        push!(phases, _geometry_phase(ctx, K, geo, shape, var.components))
        push!(phases, IRPhase(PHASE_ASSEMBLE, SCHEDULE_ONCE, [SYM_U_CURR], body))
        return _make_program(:assemble_fem, phases, [:A_op], var, ctx, shape)
    end
    init_ph, init_fns = _init_phase(ctx, var)
    push!(phases, init_ph, _geometry_phase(ctx, K, geo, shape, var.components))
    once = op_when === :once
    once && push!(phases, IRPhase(PHASE_ASSEMBLE, SCHEDULE_ONCE, [:A_op],
                                  IRNode[assemble_op; IRReturn([IRSym(:A_op)])]))
    step = IRNode[IRComment("$(var.name): linear step, \"$(form.source)\""); _alloc_vec(SYM_U_NEXT)]
    once || append!(step, assemble_op)
    append!(step, assemble_rhs)
    push!(step, IRSolveOperator(SYM_U_NEXT, :A_op, SYM_BVEC), IRReturn([IRSym(SYM_U_NEXT)]))
    push!(phases, IRPhase(PHASE_STEP, SCHEDULE_PER_STEP, [SYM_U_NEXT], step))
    prog = _make_program(:assemble_and_step, phases, [:A_op], var, ctx, shape)
    add_functions!(prog.info, init_fns)
    _set_time_info!(prog.info, ctx)
    return prog
end

# Newton's first iterate: in a schedule the unknown's field — its latest
# value (the previous step's, the last pass's, the members a group just
# copied in); otherwise the start of the step, or the initial value.
function _build_newton_program(ctx::FinchContext, K::_Kernels, form::WeakForm, solvers::Solvers;
                               stepping::Bool, schedule::Bool, hoist)
    var, u = form.var, form.var.name
    nlcfg = solvers.nonlinear
    jac_entries(I) = jacobian_entries(I, u)
    shape = _assembly_shape(ctx, form, jac_entries, residual_entries)
    geo = _GeoPlan()
    jac_ir, _ = _assembly_ir(K, form, jac_entries, geo, shape; bilinear = true, state = :u_iter, hoist)
    res_ir, _ = _assembly_ir(K, form, residual_entries, geo, shape; bilinear = false, state = :u_iter, hoist)
    jac_body = IRNode[jac_ir; IRAssembleOperator(:J_op, _operator_shape(ctx, var, shape, solvers.linear))]
    res_body = IRNode[res_ir; IRAssembleRHS(:R_neg, _rhs_shape(ctx, var, shape))]
    header = IRComment("$(var.name): $(nlcfg.method) (rtol=$(nlcfg.rtol) max_iter=$(nlcfg.max_iter) " *
                       "linesearch=$(nlcfg.linesearch) jacobian_every=$(nlcfg.jacobian_every)), " *
                       "\"$(form.source)\"")
    phases = IRPhase[]
    if !stepping
        body = IRNode[header]
        guess_fns = ScalarFn[]
        x0 = if schedule
            _field_vec(u)
        else
            guess, guess_fns, _ = nodal_eval(ctx, Symbol("init_", u), initial_exprs(ctx, u), :u0)
            append!(body, guess)
            :u0
        end
        push!(body, IRNonlinearSolve(SYM_U_CURR, x0, :J_op, :R_neg, jac_body, res_body, nlcfg),
              IRReturn([IRSym(SYM_U_CURR)]))
        push!(phases, _geometry_phase(ctx, K, geo, shape, var.components))
        push!(phases, IRPhase(PHASE_ASSEMBLE, SCHEDULE_ONCE, [SYM_U_CURR], body))
        prog = _make_program(:assemble_fem, phases, [:J_op], var, ctx, shape)
        add_functions!(prog.info, guess_fns)
        return prog
    end
    init_ph, init_fns = _init_phase(ctx, var)
    push!(phases, init_ph, _geometry_phase(ctx, K, geo, shape, var.components))
    step = IRNode[header, _alloc_vec(SYM_U_NEXT),
                  IRNonlinearSolve(SYM_U_NEXT, schedule ? _field_vec(u) : SYM_U_CURR,
                                   :J_op, :R_neg, jac_body, res_body, nlcfg),
                  IRReturn([IRSym(SYM_U_NEXT)])]
    push!(phases, IRPhase(PHASE_STEP, SCHEDULE_PER_STEP, [SYM_U_NEXT], step))
    prog = _make_program(:assemble_and_step, phases, [:J_op], var, ctx, shape)
    add_functions!(prog.info, init_fns)
    _set_time_info!(prog.info, ctx)
    return prog
end

# Explicit Runge–Kutta for F(u, Dt(u), t) = M·Dt(u) + S(u, t) = 0, with a
# mass M = ∂F/∂Dt(u) that reads neither u nor t. Solved for the stage values,
# so every stage solve imposes the Dirichlet values at its own time:
#   R_j = −S(U_j, t_n + c_j·dt),   U_1 = u_n,
#   U_i = M⁻¹ (M·u_n + dt·Σ_{j<i} a_ij R_j)   with g(t_n + c_i·dt),
#   u_{n+1} = M⁻¹ (M·u_n + dt·Σ_i b_i R_i)    with g(t_{n+1}).
# M·u_n and the R_j are assembled as residual vectors; one operator handle
# per distinct stage time shares the element matrices.
function _build_rk_program(ctx::FinchContext, K::_Kernels, weak::WeakForm, lin::LinearConfig)
    var, u, slots = weak.var, weak.var.name, form_slots(weak)
    rk = ctx.config.stepper_recipe::RKRecipe
    dt = rk.dt
    any(s -> s.level > 0 && s.kind in (:var, :time), slots) &&
        error("STEP_RK: the weak form of :$u reads old(...); write the step by hand " *
              "with another stepper")

    # F = M·Dt(u) + S: S is F without Dt(u), and the mass form is the rest read at u.
    rates = filter(s -> s.kind === :var && s.dt == 1, slots)
    full = map_form(weak, Dict{Num,Any}(slot_var(s) => dt for s in slots if s.kind === :dt))
    Sform = map_form(full, Dict{Num,Any}(slot_var(s) => 0 for s in rates))
    mass_term = WeakForm(var, weak.source, [FormIntegral(I.measure, I.f0 .- J.f0, I.f1 .- J.f1)
                                            for (I, J) in zip(full.integrals, Sform.integrals)])
    # The mass operator is assembled once, so it must not change.
    any(s -> (s.kind === :var && s.dt == 0) || s.kind === :time, form_slots(mass_term)) &&
        error("STEP_RK: the mass term ∂F/∂Dt($u) must not read a variable or t " *
              "(it is assembled once)")
    Mform = map_form(mass_term, Dict{Num,Any}(slot_var(s) => slot_var(Slot(s; dt = 0)) for s in rates))

    op_entries(I) = jacobian_entries(I, u)
    rhs_faces(form) = _face_bids(form, residual_entries)
    shape = _face_shape(ctx, sort!(union(rhs_faces(Mform), rhs_faces(Sform))),
                        _face_bids(Mform, op_entries), var.components)
    geo, hoist = _GeoPlan(), w -> w === :once

    # The operators: one per distinct time a stage solve imposes Dirichlet values at.
    assemble, _ = _assembly_ir(K, Mform, op_entries, geo, shape; bilinear = true, state = :u_iter, hoist)
    times = unique([rk.c[2:end]; 1.0])
    handles = Symbol[Symbol("M_op_", k) for k in eachindex(times)]
    handle(c) = handles[findfirst(==(c), times)]
    t_offsets = Dict{Symbol,Float64}()
    for (k, c) in enumerate(times)
        sh = _operator_shape(ctx, var, shape, lin)
        if c != 1
            bcs = [(i, bid, comp, Symbol(vb, "_at", k)) for (i, bid, comp, vb) in sh.dirichlet_bcs]
            foreach(b -> t_offsets[b[4]] = (1 - c) * dt, bcs)
            sh = OperatorShape(sh.K_element_tensor, sh.K_face_tensors, bcs, sh.config, sh.components, sh.nnodes)
        end
        push!(assemble, IRAssembleOperator(handles[k], sh))
    end
    push!(assemble, IRReturn([IRSym(h) for h in handles]))

    # −form at `state`, into `out`. M and S can have different faces, and a form
    # only fills the face vectors it has terms on, so each passes its own.
    function residual(form, state, out)
        ir, _ = _assembly_ir(K, form, residual_entries, geo, shape; bilinear = false, state, hoist)
        return IRNode[ir; IRAssembleRHS(out, _rhs_shape(ctx, var, rhs_faces(form)))]
    end
    R(j) = Symbol("__R", j)
    # out = M·u_n + dt·Σ_j weights_j R_j
    function combination(out, weights)
        ir = IRNode[_alloc_vec(out), IRVecAxpby(-1.0, :__Mu, 0.0, out)]
        for (j, w) in enumerate(weights)
            w == 0 || push!(ir, IRVecAxpby(dt * w, R(j), 1.0, out))
        end
        return ir
    end

    # The step: −M·u_n, each stage's value and R_i, then u_{n+1}. `t` is t_{n+1}.
    t = slot_var(Slot(:time, :t))
    step = IRNode[IRComment("$u: explicit Runge–Kutta, $(length(rk.c)) stages, \"$(weak.source)\"");
                  _alloc_vec(SYM_U_NEXT); residual(Mform, SYM_U_CURR, :__Mu)]
    for (i, c) in enumerate(rk.c)
        U = i == 1 ? SYM_U_CURR : Symbol("__U", i)
        if i > 1
            b = Symbol("__b", i)
            append!(step, combination(b, rk.A[i, 1:i-1]))
            push!(step, IRSolveOperator(U, handle(c), b))
        end
        append!(step, residual(map_form(Sform, Dict{Num,Any}(t => t - (1 - c) * dt)), U, R(i)))
    end
    append!(step, combination(:__b, rk.b))
    push!(step, IRSolveOperator(SYM_U_NEXT, handle(1.0), :__b), IRReturn([IRSym(SYM_U_NEXT)]))

    init_ph, init_fns = _init_phase(ctx, var)
    phases = IRPhase[init_ph, _geometry_phase(ctx, K, geo, shape, var.components),
                     IRPhase(PHASE_ASSEMBLE, SCHEDULE_ONCE, handles, assemble),
                     IRPhase(PHASE_STEP, SCHEDULE_PER_STEP, [SYM_U_NEXT], step)]
    prog = _make_program(:assemble_and_step, phases, handles, var, ctx, shape; t_offsets)
    add_functions!(prog.info, init_fns)
    _set_time_info!(prog.info, ctx)
    return prog
end

# The :init_solution phase: the variable's initial value at every node into
# u_curr, and the functions it calls.
function _init_phase(ctx::FinchContext, var::Variable)
    body, fns, _ = nodal_eval(ctx, Symbol("init_", var.name), initial_exprs(ctx, var.name), SYM_U_CURR)
    push!(body, IRReturn([IRSym(SYM_U_CURR)]))
    return IRPhase(PHASE_INIT_SOLUTION, SCHEDULE_ONCE, [SYM_U_CURR], body), fns
end

# The initial value of field `name`, one expression per component: a
# variable's `initial(...)` (zero if none), a monolithic group's members' in
# order.
function initial_exprs(ctx::FinchContext, name::Symbol)
    exprs = Any[]
    for (m, _) in unknown_members(ctx, name)
        append!(exprs, get(ctx.problem.initial, m, zeros(field_components(ctx, m))))
    end
    return exprs
end

# The time loop and trajectory output every time-stepping program carries.
# Per-step phases run at the new time level t_{n+1}.
function _set_time_info!(info::ProgramInfo, ctx::FinchContext)
    recipe = ctx.config.stepper_recipe
    t0 = ctx.problem.time_interval === nothing ? 0.0 : Float64(ctx.problem.time_interval[1])
    info.time = TimeInfo(t0, recipe.dt, recipe.Nsteps, recipe.dt)
    info.output = OutputInfo(ctx.config.store_trajectory, ctx.config.snapshot_every,
                             String(something(ctx.config.trajectory_basename, ctx.name)),
                             ctx.config.trajectory_viz_mode)
    return info
end

# ── geometry ────────────────────────────────────────────────────────────────

# Second derivatives with order-1 elements: the pure ones vanish (lap(u) = 0).
function _warn_low_order_hessians(ctx::FinchContext)
    ctx.refels[1].N == 1 && @warn "second derivatives with order-1 elements are not available: " *
        "the pure second derivatives of the basis are zero (lap(u) = 0); continuing"
end

function _build_volume_geometry(needs_xq::Bool; hess::Bool = false, metric::Bool = false)
    body = IRNode[]
    push!(body, IRComment("fetch element vertex coords (batched over :e)"))
    push!(body, IRGather(
        SYM_VC, [:e, :d, :v],
        :mesh_nodes,
        Any[:d, IRRef(:mesh_elements, :v, :e)],
        Dict{Symbol,Any}(:e => SYM_NEL, :d => SYM_DIM, :v => SYM_NV),
    ))
    push!(body, IRSpecial(:geo_factors))
    push!(body, IRSpecial(:phys_grad))
    hess && push!(body, IRSpecial(:phys_hess))
    metric && push!(body, IRSpecial(:metric))
    needs_xq && push!(body, IRSpecial(:compute_xq))
    return body
end

# Every bid carrying a `ds` term, deduplicated and sorted. A bid can carry
# both operator and right-hand-side terms (a Robin boundary), so anything
# enumerating "the boundaries with face data" uses this, not a flatten of the
# two lists.
face_all_bids(shape::AssemblyShape) = sort!(unique([shape.face_b_bids; shape.face_K_bids]))

# The cell size `h` of every element: its volume to the power 1/dim.
_build_cell_size(dim::Int) = IRNode[
    IRGenericLoop(:cell_volume, [:e], Dict{Symbol,Any}(:e => SYM_NEL, :q => SYM_NQ),
                  IRCall(:*, IRRef(:qweights, :q), IRRef(SYM_DETJ, :e, :q)), :accumulate),
    IRGenericLoop(SYM_CELL_H, [:e], Dict{Symbol,Any}(:e => SYM_NEL),
                  IRCall(:^, IRRef(:cell_volume, :e), IRLit(1 / dim)), :assign)]

function _build_face_geometry(bids, grad_bids)
    return IRNode[IRSpecial(:face_geometry;
                            info = Dict{Symbol,Any}(:bid => bid, :need_grad => bid in grad_bids))
                  for bid in bids]
end

# The :geometry phase: restriction maps for the program's components, the
# volume and face geometry, and the buffers fixed for the program.
function _geometry_phase(ctx::FinchContext, K::_Kernels, geo::_GeoPlan, shape::AssemblyShape, D::Int)
    body = IRNode[IRComment("restriction maps for D = $D, geometry, fixed quadrature-point values")]
    map_body, map_outs = restriction_maps_ir(DofMap(ctx.grid.nnodes, D), ctx.refels[1].Np,
                                             ctx.grid.nel, shape.face_counts)
    append!(body, map_body)
    append!(body, _build_volume_geometry(geo.xq; geo.hess, geo.metric))
    geo.hess && _warn_low_order_hessians(ctx)
    geo.h && append!(body, _build_cell_size(ctx.config.dimension))
    bids = face_all_bids(shape)
    append!(body, _build_face_geometry(bids, geo.grad_bids))
    append!(body, IRNode[_qpt_buffer_loop(K, b) for b in geo.bufs])
    outs = Symbol[map_outs; SYM_DETJ; :grad_phys]
    geo.xq && push!(outs, SYM_XQ)
    geo.h && push!(outs, SYM_CELL_H)
    geo.hess && push!(outs, SYM_HESS)
    geo.metric && push!(outs, SYM_METRIC)
    for bid in bids
        # The outward normal is hoisted geometry like detJ_s.
        push!(outs, _face_detJ_sym(bid), _face_xq_sym(bid), _face_normal_sym(bid))
        bid in geo.grad_bids && push!(outs, _face_gradp_sym(bid))
    end
    append!(outs, Symbol[b.name for b in geo.bufs])
    push!(body, IRReturn([IRSym(o) for o in outs]))
    return IRPhase(PHASE_GEOMETRY, SCHEDULE_ONCE, outs, body)
end

function _new_program(name::Symbol, phases::Vector{IRPhase},
                      solver_handles::Vector{Symbol}, var::Symbol, D::Int,
                      shape::AssemblyShape; hessians::Bool = false)
    return IRProgram(
        name,
        # Shared kernel inputs. `t` is a per-call argument every phase
        # receives from the driver (0/t0 for :once phases, the running
        # time for :per_step) — deliberately NOT in this list. The
        # driver owns trajectory/snapshot output, so no results_dir here.
        Symbol[SYM_NEL, SYM_NP, SYM_NQ, SYM_NV, SYM_DIM, SYM_NNODES,
               :mesh_nodes, :mesh_elements,
               # Node-level restriction maps (grid/types.jl); the
               # :geometry phase expands them for the program's
               # components (fem/dofmap.jl).
               :grid_loc2glb, :node_scatter_starts, :node_scatter_indices,
               :grid_restriction, :grid_face_restriction,
               # FEM-node coords (size dim × nnodes), read by nodal
               # evaluations (`grid_nodes[d, n]`).
               :grid_nodes,
               :Q, :Qr, :Qs, :Qt, :qweights, :vN, :vNgrad, :qnodes,
               # Reference second derivatives, for programs that read them.
               (hessians ? Symbol[:Qhess] : Symbol[])...,
               SYM_COMPONENTS,
               SYM_NQ_FACE, :face_qweights, :face_qnodes,
               :face_Q, :face_Qr, :face_Qs, :face_Qt,
               :face_vN, :face_vNgrad, :face_normal_ref,
               # Boundary data passed by reference at runtime —
               # no array literals embedded in the kernel.
               :grid_bdry_nodes, :grid_bdry_face_list],
        phases,
        solver_handles,
        ProgramInfo(var, D, shape, ScalarFn[]),
    )
end

function _make_program(name::Symbol, phases::Vector{IRPhase},
                       solver_handles::Vector{Symbol}, var::Variable,
                       ctx::FinchContext, shape::AssemblyShape;
                       t_offsets::AbstractDict = Dict{Symbol,Float64}())
    fns, fields = _place_dirichlet_values!(phases, ctx; t_offsets)
    hessians = any(ph -> any(n -> n isa IRSpecial && n.op === :phys_hess, ph.body), phases)
    prog = _new_program(name, phases, solver_handles, var.name, var.components, shape; hessians)
    add_functions!(prog.info, fns)
    append!(prog.info.fields, fields)
    return prog
end
