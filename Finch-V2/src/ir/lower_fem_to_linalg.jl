#==============================================================================
ir/lower_fem_to_linalg.jl

Replace every FEM `IRSpecial` (see ir/types.jl) with portable primitive
nodes. Phase structure, schedules and outputs pass through untouched; after
this pass no IRSpecial is left, and backends dispatch on the primitive
vocabulary only. See `docs/specs/09_primitive_lowering.md`.
==============================================================================#

"""
    lower_fem_to_linalg(prog::IRProgram, ctx::FinchContext; shared) -> IRProgram

Expand every FEM `IRSpecial` in every phase body into portable primitives,
then declare and check the program's buffers (`declare_buffers!`; `shared`
holds the declarations of the buffers in `prog.info.shared`).
"""
function lower_fem_to_linalg(prog::IRProgram, ctx::FinchContext;
                             shared::AbstractDict{Symbol,BufferDecl} = Dict{Symbol,BufferDecl}())
    phases = IRPhase[IRPhase(ph.name, ph.schedule, ph.outputs, _lower_fem_body(ph.body, ctx))
                     for ph in prog.phases]
    lowered = IRProgram(prog.name, prog.inputs, phases, prog.solver_handles, prog.info)
    return declare_buffers!(lowered, ctx; shared)
end

function _lower_fem_body(nodes, ctx::FinchContext)
    out = IRNode[]
    for node in nodes
        _lower_fem_node!(out, node, ctx)
    end
    return out
end

function _lower_fem_node!(out, node::IRNode, ctx::FinchContext)
    if node isa IRNonlinearSolve
        push!(out, IRNonlinearSolve(node.x_out, node.x0, node.handle, node.r_sym,
                                    _lower_fem_body(node.jac_body, ctx),
                                    _lower_fem_body(node.res_body, ctx), node.config))
        return
    end
    if node isa IRSpecial
        op = node.op
        if op === :geo_factors
            _expand_geo_factors!(out, ctx)
        elseif op === :phys_grad
            _expand_phys_grad!(out, ctx)
        elseif op === :phys_hess
            _expand_phys_hess!(out)
        elseif op === :metric
            _expand_metric!(out)
        elseif op === :compute_xq
            _expand_compute_xq!(out)
        elseif op === :face_geometry
            _expand_face_geometry!(out, node.info, ctx)
        else
            error("lower_fem_to_linalg: unrecognised IRSpecial :$op")
        end
        return
    end
    # Everything else passes through unchanged.
    push!(out, node)
end

# Standard body_bindings for face-batched ops: derive (:e_face, :lf)
# scalars from the runtime `bdry_face_list_<bid>` tensor at each
# `face_idx` iteration. Backends walk each IR op's `body_bindings`
# uniformly at every payload emit — no target-specific face-capture
# helper. The tensor has Julia shape `(2, n_faces_bid)` (matches the
# disk export layout in `src/output/export_data.jl` — row 1 = e_face,
# row 2 = lf, cols = face index), which reverses to the MLIR type
# `tensor<n_faces_bid x 2 x i32>`. Values are 1-based Julia indices.
function _face_body_bindings(bid::Int)
    fl_name = Symbol("bdry_face_list_", bid)
    return Pair{Symbol,Any}[
        :e_face => IRRef(fl_name, IRLit(1), :face_idx),
        :lf     => IRRef(fl_name, IRLit(2), :face_idx),
    ]
end

# ============================================================================
# `:geo_factors` — element Jacobian, detJ, and J^{-T} per quadrature pt.
#
#   IRGenericLoop  J_local[i, k, q] = vNgrad[k, q, v] · vc[i, v]    (over v)
#   IRDetInvPerQpt(J_local → detJ, Jinv)                            (closed form)
# ============================================================================
function _expand_geo_factors!(out, ctx::FinchContext)
    # Batched over :e: element-local outputs and inputs carry :e as the
    # outermost axis.
    push!(out, IRComment("geo_factors: J ← vNgrad ⊗ vc, then det + inv per qpt (batched over :e)"))
    push!(out, IRGenericLoop(
        :_J_local, [:e, :i, :k, :q],
        Dict{Symbol,Any}(:e => :nel, :i => :dim, :k => :dim, :q => :Nq, :v => :Nv),
        IRCall(:*, IRRef(:vNgrad, :k, :q, :v),
                   IRRef(:vertex_coords, :e, :i, :v)),
        :assign,
    ))
    push!(out, IRDetInvPerQpt(:_J_local, :detJ, :Jinv;
                              out_axes = [:e],
                              axis_ranges = Dict{Symbol,Any}(:e => :nel)))
end

# ============================================================================
# `:phys_grad` — lift reference-frame basis gradients to physical frame.
#
#   grad_phys[d, i, q] = Σ_k Jinv[d, k, q] · Q*_k[q, i]
#
# where Q*_k = Qr (k=1) / Qs (k=2) / Qt (k=3). `Jinv` holds J⁻ᵀ, so
# Jinv[d, k] = ∂r_k/∂x_d (reading it as Jinv[k, d] is right only when J is
# symmetric — every axis-aligned box cell, which is how that slip hid). `dim` is known at IR-build
# time (ctx.refels[1].dim) so the lowering emits 1, 2, or 3 IRGenericLoops.
# ============================================================================
function _expand_phys_grad!(out, ctx::FinchContext)
    # Batched over :e. grad_phys is element-local (nel × dim × Np × Nq);
    # Qr/Qs/Qt are refel constants (Nq × Np).
    dim = ctx.refels[1].dim
    push!(out, IRComment("phys_grad: grad_phys = Σ_k Jinv[:,k,:] · Q*_k (batched over :e)"))
    qref_for_k = (:Qr, :Qs, :Qt)
    for k in 1:dim
        Qk = qref_for_k[k]
        op = k == 1 ? :assign : :accumulate
        push!(out, IRGenericLoop(
            :grad_phys, [:e, :d, :i, :q],
            Dict{Symbol,Any}(:e => :nel, :d => :dim, :i => :Np, :q => :Nq),
            IRCall(:*, IRRef(:Jinv, :e, :d, IRLit(k), :q),
                       IRRef(Qk,   :q, :i)),
            op;
            init = :no_init,
        ))
    end
end

# `:phys_hess` — physical second derivatives of the basis on an affine
# element: hess_phys[a, b, i, q] = Σ_kl Jinv[a, k, q]·Jinv[b, l, q]·Qhess[k, l, q, i]
# (Jinv = J⁻ᵀ, as for `:phys_grad`)
# (a non-affine element adds terms in ∂J, which are left out).
function _expand_phys_hess!(out)
    push!(out, IRComment("phys_hess: hess_phys = Jinvᵀ · Qhess · Jinv (affine; batched over :e)"))
    push!(out, IRGenericLoop(
        SYM_HESS, [:e, :a, :b, :i, :q],
        Dict{Symbol,Any}(:e => :nel, :a => :dim, :b => :dim, :i => :Np, :q => :Nq,
                         :k => :dim, :l => :dim),
        IRCall(:*, IRRef(:Jinv, :e, :a, :k, :q), IRRef(:Jinv, :e, :b, :l, :q),
                   IRRef(:Qhess, :k, :l, :q, :i)),
        :accumulate))
end

# `:metric` — the element metric G = J⁻ᵀJ⁻¹ at each volume quadrature point:
# metric[a, b, q] = Σ_k Jinv[a, k, q]·Jinv[b, k, q] (Jinv holds J⁻ᵀ).
function _expand_metric!(out)
    push!(out, IRComment("metric: G = Jinv · Jinvᵀ = J⁻ᵀJ⁻¹ (batched over :e)"))
    push!(out, IRGenericLoop(
        SYM_METRIC, [:e, :a, :b, :q],
        Dict{Symbol,Any}(:e => :nel, :a => :dim, :b => :dim, :q => :Nq, :k => :dim),
        IRCall(:*, IRRef(:Jinv, :e, :a, :k, :q), IRRef(:Jinv, :e, :b, :k, :q)),
        :accumulate))
end

# ============================================================================
# `:compute_xq` — fill _xq[d, q] = vN ⊗ vc.
#
# Emitted once and shared by every coefficient-eval loop (one per helper).
# ============================================================================
function _expand_compute_xq!(out)
    # Batched over :e. _xq is element-local (nel × dim × Nq); vN is a
    # refel constant (Nq × Nv).
    push!(out, IRComment("compute_xq: physical coords at each volume qpt (batched over :e)"))
    push!(out, IRGenericLoop(
        :_xq, [:e, :d, :q],
        Dict{Symbol,Any}(:e => :nel, :d => :dim, :q => :Nq, :v => :Nv),
        IRCall(:*, IRRef(:vN, :q, :v),
                   IRRef(:vertex_coords, :e, :d, :v)),
        :assign,
    ))
end

# ============================================================================
# Face constructs — geometry / bilinear / rhs are SEPARATE IRSpecials so
# the planner can schedule each independently:
#
#   :face_geometry  (per bid)       → detJ_s_bid_<b>, _xq_face_bid_<b>
#                                     hoisted into the :geometry phase;
#                                     face integrals consume them as inputs.
#
# The `ds` surface integrals themselves are NOT IRSpecials: `build_ir.jl`'s
# `_build_surface_integrals` emits their IRGenericLoops directly from the
# weak form's surface terms, the same way `_emit_group_block!` does for
# volume terms. Only the per-bid geometry is hoisted here.
#
# All ops are batched over :face_idx (axis range `IRBdryFaceCount(bid)`)
# with `body_bindings` deriving (:e_face, :lf) from `bdry_face_list_<bid>`.
# ============================================================================

_face_detJ_sym(bid::Int)   = Symbol("detJ_s_bid_", bid)
_face_xq_sym(bid::Int)     = Symbol("_xq_face_bid_", bid)
_face_normal_sym(bid::Int) = Symbol("normal_phys_bid_", bid)
# Physical basis gradients at this boundary's face quadrature points —
# the face twin of the volume `grad_phys`, and what a `ds` term spelling
# `grad(u)` or `grad(v)` (Nitsche, flux BCs) reads.
_face_gradp_sym(bid::Int)  = Symbol("grad_phys_face_bid_", bid)

# Per-bid face element tensors — the products the operator verbs consume
# (`shape.K_face_tensors` / `shape.b_face_tensors` reference these names).
_ke_face_sym(bid::Int) = Symbol("Ke_face_bid_", bid)
_be_face_sym(bid::Int) = Symbol("be_face_bid_", bid)

# `:face_geometry` — per-bid face geometry, hoisted (time-independent by
# construction): gather vc, build face J, run face_metric, compute xq_face.
# Outputs and intermediates carry per-bid names: several bids coexist in
# one program, with different face counts.
function _expand_face_geometry!(out, info::Dict{Symbol,Any}, ctx::FinchContext)
    bid = info[:bid]::Int
    need_grad = get(info, :need_grad, false)::Bool
    fbb = _face_body_bindings(bid)
    vc, Jf = Symbol("vertex_coords_face_bid_", bid), Symbol("_J_face_bid_", bid)
    push!(out, IRComment("face geometry (bid=$bid): gather vc, J_face, detJ_s, normal_phys, xq_face"))
    push!(out, IRGather(
        vc, [:face_idx, :d, :v],
        :mesh_nodes,
        Any[:d, IRRef(:mesh_elements, :v, :e_face)],
        Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid), :d => :dim, :v => :Nv);
        body_bindings = fbb,
    ))
    push!(out, IRGenericLoop(
        Jf, [:face_idx, :i, :k, :q],
        Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid),
                         :i => :dim, :k => :dim, :q => :Nq_face, :v => :Nv),
        IRCall(:*, IRRef(:face_vNgrad,          :k, :q, :v, :lf),
                   IRRef(vc,                    :face_idx, :i, :v)),
        :assign;
        body_bindings = fbb,
    ))
    push!(out, IRFaceMetric(Jf, :face_normal_ref, :lf,
                            _face_detJ_sym(bid), _face_normal_sym(bid);
                            grad_phys = need_grad ? _face_gradp_sym(bid) : nothing,
                            out_axes = [:face_idx],
                            axis_ranges = Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid)),
                            body_bindings = fbb))
    push!(out, IRGenericLoop(
        _face_xq_sym(bid), [:face_idx, :d, :q],
        Dict{Symbol,Any}(:face_idx => IRBdryFaceCount(bid),
                         :d => :dim, :q => :Nq_face, :v => :Nv),
        IRCall(:*, IRRef(:face_vN,              :q, :v, :lf),
                   IRRef(vc,                    :face_idx, :d, :v)),
        :assign;
        body_bindings = fbb,
    ))
end

# Coord args for a face-value helper call: (x, y, z, t) read from the
# hoisted per-bid face quad coords, zero-padded above `dim`.
function _face_value_args(bid::Int, dim::Int)
    xq = _face_xq_sym(bid)
    args = Any[]
    push!(args, dim >= 1 ? IRRef(xq, :face_idx, IRLit(1), :q) : IRLit(0.0))
    push!(args, dim >= 2 ? IRRef(xq, :face_idx, IRLit(2), :q) : IRLit(0.0))
    push!(args, dim >= 3 ? IRRef(xq, :face_idx, IRLit(3), :q) : IRLit(0.0))
    push!(args, :t)
    return args
end
