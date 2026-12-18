#==============================================================================
codegen/julia_target.jl

Julia-CPU backend: lowers an IRProgram to Julia `Expr`s — one function
per phase plus one solver callable per operator handle — and writes them,
a preamble of named coef/BC/IC/state-coef functions and a `main.jl` driver
to disk as a standalone project (see `_emit_julia_project`), printed with
`Base.show_unquoted`. It runs through `bash <out_dir>/run.sh` or
`Finch.run_emitted_julia!`.

Phase functions take `prog.inputs`, the outputs of earlier phases, the
fields the program reads, and `t`.
==============================================================================#

function generate(target::JuliaCPUTarget, ctx::FinchContext, prog::IRProgram)
    # Build the preamble (coef / BC / IC function defs), one solver
    # callable per operator handle, and one function per phase. All go
    # to disk via `_emit_julia_project`; the emitted main.jl is the
    # driver executing the program schedule.
    preamble_exprs = _build_julia_preamble(prog.info.functions)
    _CURRENT_PROGRAM[] = prog
    fn_exprs = Pair{String,Expr}[]      # comment => function
    for h in prog.solver_handles
        push!(fn_exprs, "solve_$h: solves $h x = b for $(prog.info.var)" =>
                        _build_solver_fn(ctx, prog, h))
    end
    for ph in prog.phases
        push!(fn_exprs, phase_doc(prog, ph, String(ph.name)) =>
                        _lower_phase_to_julia(ctx, prog, ph))
        hook = _newton_ops_hook_julia(ctx, prog, ph)
        hook === nothing || push!(fn_exprs, "$(_newton_ops_name(ph)): Jacobian test hook, " *
                                            "never called by the program" => hook)
    end
    return (preamble_exprs, fn_exprs)
end

# Verification hook for a static Newton solve: the residual F(u) (Dirichlet
# rows zeroed) and the raw pre-elimination Jacobian J(u), from the same
# lowered bodies the Newton loop runs — for a Taylor test of J. Never called
# by the program itself.
_newton_ops_name(ph::IRPhase) = Symbol("__finch_newton_ops_", ph.name)
_newton_node(ph::IRPhase) = ph.schedule === SCHEDULE_ONCE ?
    findfirst(n -> n isa IRNonlinearSolve, ph.body) : nothing

function _newton_ops_hook_julia(ctx::FinchContext, prog::IRProgram, ph::IRPhase)
    i = _newton_node(ph)
    i === nothing && return nothing
    node  = ph.body[i]
    shape = _find_operator_shape(ctx, node.handle)
    res, jac, _ = _newton_bodies_julia(node, ctx)
    D = prog.info.components
    dir = [(bid, c) for (_, bid, c, _) in shape.dirichlet_bcs]
    K(x) = _op_local(node.handle, x)
    body = quote
        $(_phase_preamble_julia(ctx)...)
        __N = $D * nnodes
        __free = trues(__N)
        for (bid, c) in $dir, n in grid_bdry_nodes[bid]
            __free[(c - 1) * nnodes + n] = false
        end
        __F = u_iter -> ($(res...); -$(node.r_sym) .* __free)
        __J = u_iter -> ($(jac...); SparseArrays.sparse($(K("K_rows")), $(K("K_cols")),
                                                        $(K("K_vals")), __N, __N))
        return (F = __F, J = __J, free = __free)
    end
    return Expr(:function, Expr(:call, _newton_ops_name(ph), _phase_args(prog, ph)...), body)
end

# Lower one phase to `function <name>(<program inputs>, <prior phase
# outputs>, <fields>, <shared buffers>, t) ... end`. The driver supplies the
# fields and shared buffers the program reads (step schedules) and `t`.
function _lower_phase_to_julia(ctx::FinchContext, prog::IRProgram, ph::IRPhase)
    body = Expr(:block, _phase_preamble_julia(ctx)..., _lower_block(ph.body, ctx)...)
    return Expr(:function, Expr(:call, ph.name, _phase_args(prog, ph)...), body)
end

_phase_args(prog::IRProgram, ph::IRPhase) =
    vcat(prog.inputs, prior_outputs(prog, ph.name),
         Symbol[_field_vec(f) for f in program_fields(prog)], _step_history(prog, ph),
         prog.info.shared, [:t])

# The past levels a phase reads: a step's, or (an update / monitor entry of
# a schedule) the evaluation of a program without one.
_step_history(prog::IRProgram, ph::IRPhase) =
    reads_history(prog, ph) ? Symbol[_hist_vec(f, k) for (f, k) in prog.info.history] : Symbol[]

# Kernel-entry preamble: per-bid `bdry_face_list_<bid>` as a (2, n_faces)
# Int matrix, its node-level face restriction (`face_nodes_bid_<bid>`,
# (n_faces, Np), and the CSR transpose) and `bdry_nodes_bid_<bid>` as its
# node list, so the IR reads them by the same names as on MLIR.
function _phase_preamble_julia(ctx::FinchContext)
    preamble = Any[]
    for (bid, list) in enumerate(ctx.grid.bdry_face_list)
        isempty(list) && continue
        push!(preamble, :($(Symbol("bdry_face_list_", bid)) =
            [grid_bdry_face_list[$bid][__i][__c] for __c in 1:2,
                                                    __i in 1:length(grid_bdry_face_list[$bid])]))
        push!(preamble, :($(Symbol("face_nodes_bid_", bid)) =
            reshape(grid_face_restriction[$bid].gather, :, Np)))
        push!(preamble, :($(Symbol("node_face_scatter_starts_bid_", bid)) =
            grid_face_restriction[$bid].offsets[1:end-1]))
        push!(preamble, :($(Symbol("node_face_scatter_indices_bid_", bid)) =
            grid_face_restriction[$bid].indices))
    end
    for bid in eachindex(ctx.grid.bdry_nodes)
        push!(preamble, :($(Symbol("bdry_nodes_bid_", bid)) = grid_bdry_nodes[$bid]))
    end
    return preamble
end

# Walk a list of IRNodes, dropping pure-metadata nodes (IRComment) and
# lowering each remaining node. Every batched op (IRGenericLoop /
# IRGather / IRDetInvPerQpt / IRFaceMetric) knows its own outer batch
# axes via `out_axes` / `axis_ranges` and materialises the full-mesh
# iteration natively — no grouping / hoist bridge here.
function _lower_block(nodes, ctx)
    result = Any[]
    for node in nodes
        node isa IRComment && continue
        push!(result, _lower_julia(node, ctx))
    end
    return result
end

# Lower an IR statement node.
function _lower_julia(node::IRNode, ctx::FinchContext)
    if node isa IRAlloc
        return _lower_alloc(node, ctx)
    elseif node isa IRReturn
        return Expr(:return, length(node.vals) == 1 ?
                              _lj(node.vals[1], ctx) :
                              Expr(:tuple, [_lj(v, ctx) for v in node.vals]...))
    elseif node isa IRComment
        return nothing        # filtered by _lower_block; should not be reached
    elseif node isa IRCall
        return _lj(node, ctx)
    elseif node isa IRSpecial
        error("Julia backend: IRSpecial(:$(node.op)) survived lower_fem_to_linalg")
    elseif node isa IRGenericLoop
        return _lower_generic_loop_julia(node, ctx)
    elseif node isa IRGather
        return _lower_gather_julia(node, ctx)
    elseif node isa IRDetInvPerQpt
        return _lower_det_inv_per_qpt_julia(node, ctx)
    elseif node isa IRFaceMetric
        return _lower_face_metric_julia(node, ctx)
    elseif node isa IRVecAxpby
        return :($(node.y) .= $(_lj_value(node.α, ctx)) .* $(node.x) .+
                              $(_lj_value(node.β, ctx)) .* $(node.y))
    elseif node isa IRVecSum
        return :($(node.name) = sum($(node.x)))
    elseif node isa IRFactorise
        return _lower_factorise_julia(node, ctx)
    elseif node isa IRLinearSolve
        return _lower_linear_solve_julia(node, ctx)
    elseif node isa IRAssembleOperator
        return _lower_assemble_operator_julia(node, ctx)
    elseif node isa IRAssembleRHS
        return _lower_assemble_rhs_julia(node, ctx)
    elseif node isa IRMatVecOperator
        return _lower_matvec_operator_julia(node, ctx)
    elseif node isa IRSolveOperator
        return _lower_solve_operator_julia(node, ctx)
    elseif node isa IRNonlinearSolve
        return _lower_nonlinear_solve_julia(node, ctx)
    elseif node isa IRInsertBlock
        return _lower_insert_block_julia(node, ctx)
    else
        error("_lower_julia: unhandled IR node $(typeof(node))")
    end
end

# IRInsertBlock: accumulate a smaller tensor into an offset region of a
# bigger one. Emit a nested-for loop over `src_dims` doing
# `dst[dst_offsets[k] + i_k] += src[i_k]`. For scalar D=1 with offsets
# all zero, this collapses to a straight per-element add.
function _lower_insert_block_julia(node::IRInsertBlock, ctx::FinchContext)
    rank = length(node.src_dims)
    # Iteration variables — synthesized to avoid clashing with any
    # ambient loop var. Ordered outer-to-inner to match the src's
    # natural Julia col-major layout: leftmost axis of `src` is the
    # fastest-varying dimension, so make it the innermost loop.
    ivars = [Symbol("__ib_i", k) for k in 1:rank]
    src_ref = Expr(:ref, node.src, ivars...)
    dst_indices = Any[
        Expr(:call, :+, _lj(node.dst_offsets[k], ctx), ivars[k])
        for k in 1:rank
    ]
    dst_ref = Expr(:ref, node.dst, dst_indices...)
    inner = Expr(:(+=), dst_ref, src_ref)
    # Wrap outer-to-inner: outermost loop iterates the LAST src axis
    # (slowest-varying in col-major); innermost loop iterates the FIRST
    # src axis (fastest).
    expr = inner
    for k in 1:rank
        bound = _lj(node.src_dims[k], ctx)
        expr  = Expr(:for, Expr(:(=), ivars[k],
                                Expr(:call, :(:), 1, bound)),
                     expr)
    end
    return Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), expr)
end

# Operator-verb Julia handlers. See docs/specs/15_operator_verbs.md.
#
# The Julia handle is a NamedTuple bound to the handle Symbol —
# generated Julia code carries the matrix + factor + dirichlet
# metadata across statements. No emitter-side registry needed;
# subsequent MatVec / Solve verbs look up the handle by name in
# the emitted Julia scope.

# Suffix helper for handle-local Julia bindings.
_op_local(handle::Symbol, suffix::AbstractString) = Symbol("__", handle, "_", suffix)

# Emit the sparse-K + factor build for an OperatorShape. Returns the
# statement block; the caller wraps into the top-level solve statement.
function _lower_assemble_operator_julia(node::IRAssembleOperator, ctx::FinchContext)
    shape = node.shape
    D     = shape.components
    Np    = ctx.refels[1].Np
    stmts = Any[]

    K_rows = _op_local(node.handle, "K_rows")
    K_cols = _op_local(node.handle, "K_cols")
    K_vals = _op_local(node.handle, "K_vals")
    K_mat  = _op_local(node.handle, "matrix")
    factor = _op_local(node.handle, "factor")

    push!(stmts, :(local $K_rows = Int[]))
    push!(stmts, :(local $K_cols = Int[]))
    push!(stmts, :(local $K_vals = Float64[]))

    push!(stmts, :(__finch_push_element_triplets!(
        $K_rows, $K_cols, $K_vals,
        $(shape.K_element_tensor), gather_map_vol, $D, $Np, nnodes, nel)))
    for (bid, ke_face_sym) in shape.K_face_tensors
        push!(stmts, :(__finch_push_face_triplets!(
            $K_rows, $K_cols, $K_vals,
            $(ke_face_sym), grid_face_restriction[$bid].gather, $D, $Np, nnodes)))
    end

    push!(stmts, :(local $K_mat = __finch_make_sparse(
        $K_rows, $K_cols, $K_vals,
        $D * nnodes, $D * nnodes)))

    # Strong Dirichlet, baked into the operator. Symmetric elimination with
    # the operator's own diagonal retained, then sign canonicalisation — see
    # `__finch_prepare_solve_matrix!`. Only matrices that are SOLVED reach
    # here: every matvec-only handle is built with `include_dirichlet=false`
    # and so carries no `dirichlet_bcs`, which is what makes it safe to delete
    # the columns (no matvec depends on them).
    bc_info = _op_local(node.handle, "bcinfo")
    if isempty(shape.dirichlet_bcs)
        push!(stmts, :(local $bc_info = (dofs = Int[],
                                         lift = nothing,
                                         diag = Float64[],
                                         negated = false)))
    else
        bc_pairs = Expr(:vect, [Expr(:tuple, bid, c)
                                for (_, bid, c, _) in shape.dirichlet_bcs]...)
        push!(stmts, :(local $bc_info = __finch_prepare_solve_matrix!(
                        $K_mat,
                        __finch_dirichlet_dofs($bc_pairs, grid_bdry_nodes, nnodes))))
    end

    # Factorise per method — reuse IRFactorise emit helper.
    method = shape.config.method
    factor_node = IRFactorise(factor, K_mat, method)
    push!(stmts, _lower_factorise_julia(factor_node, ctx))

    # Bind handle as a NamedTuple. Build the Dirichlet BC list as a
    # literal `Expr(:vect, Expr(:tuple, ...))` — `Base.show_unquoted`
    # (used to write the file) mishandles QuoteNode-inside-NamedTuple
    # and prints `$(QuoteNode(...))` textually.
    bcs_vect = Expr(:vect, [Expr(:tuple, i, bid, c, QuoteNode(fn))
                             for (i, bid, c, fn) in shape.dirichlet_bcs]...)
    push!(stmts, :($(node.handle) = (matrix = $K_mat, factor = $factor,
                                      dirichlet_bcs = $bcs_vect,
                                      method = $(QuoteNode(method)),
                                      D = $D, bcinfo = $bc_info)))

    return Expr(:block, stmts...)
end

# RHS assembly: b = element source + face source. No Dirichlet here —
# that's applied at SolveOperator time using the operator handle's
# Dirichlet metadata.
function _lower_assemble_rhs_julia(node::IRAssembleRHS, ctx::FinchContext)
    shape = node.shape
    D     = shape.components
    Np    = ctx.refels[1].Np
    stmts = Any[]

    push!(stmts, :(local $(node.b_out) = zeros(Float64, $D * nnodes)))

    if shape.b_element_tensor !== nothing
        b_sym = shape.b_element_tensor::Symbol
        push!(stmts, :(__finch_add_element_to_b!(
            $(node.b_out), $(b_sym), grid_restriction.offsets, grid_restriction.indices,
            $D, $Np, nnodes, nel)))
    end
    for (bid, be_face_sym) in shape.b_face_tensors
        push!(stmts, :(__finch_add_face_to_b!(
            $(node.b_out), $(be_face_sym),
            grid_face_restriction[$bid].gather, $D, $Np, nnodes)))
    end

    return Expr(:block, stmts...)
end

# MatVec: y = handle.matrix * x, then zero at Dirichlet DOFs.
function _lower_matvec_operator_julia(node::IRMatVecOperator, ctx::FinchContext)
    stmts = Any[]
    push!(stmts, :(local $(node.y_out) = $(node.handle).matrix * $(node.x_in)))
    push!(stmts, quote
        for (_, bid, c, _) in $(node.handle).dirichlet_bcs, n in grid_bdry_nodes[bid]
            $(node.y_out)[(c - 1) * nnodes + n] = 0.0
        end
    end)
    return Expr(:block, stmts...)
end

# SolveOperator: call the emitted solver callable; a non-converged solve
# is an error (Newton calls the same callable and tolerates it).
function _lower_solve_operator_julia(node::IRSolveOperator, ctx::FinchContext)
    fname = Symbol("solve_", node.handle)
    cfg   = _find_operator_shape(ctx, node.handle).config
    return quote
        ($(node.x_out), __lin) = $fname($(node.handle), $(node.b_in),
                                       $(_dirichlet_values_tuple(ctx, node.handle)),
                                       grid_bdry_nodes, nnodes)
        __lin.ok || __finch_linear_failure($(QuoteNode(node.handle)), __lin,
                                           $(QuoteNode(cfg.method)), $(cfg.tol),
                                           $(cfg.max_iter), t)
    end
end

# Lowered residual and Jacobian bodies of a Newton solve, with `local` dropped
# so re-running them inside loops rebinds function-scope names. Also returns
# the Jacobian's bound names (they must be predeclared to outlive a loop
# iteration). Shared by the Newton loop and its verification hook.
function _newton_bodies_julia(node::IRNonlinearSolve, ctx::FinchContext)
    bound = Symbol[]
    strip(ex) = !(ex isa Expr) ? ex :
        ex.head === :local && length(ex.args) == 1 && ex.args[1] isa Expr &&
        ex.args[1].head === :(=) ?
            (ex.args[1].args[1] isa Symbol && push!(bound, ex.args[1].args[1]); ex.args[1]) :
            Expr(ex.head, map(strip, ex.args)...)
    res = Any[strip(e) for e in _lower_block(node.res_body, ctx)]
    empty!(bound)
    jac = Any[strip(e) for e in _lower_block(node.jac_body, ctx)]
    return res, jac, bound
end

# IRNonlinearSolve: the whole Newton loop, in-program. Converged when
# ‖R‖ ≤ max(atol, rtol·‖R₀‖) or the full step is negligible; otherwise an
# error. Each step runs an Armijo backtracking search on ‖R‖, re-evaluating
# res_body at the trial point — the accepted residual is reused, so a full
# step costs no extra assembly.
function _lower_nonlinear_solve_julia(node::IRNonlinearSolve, ctx::FinchContext)
    cfg   = node.config
    shape = _find_operator_shape(ctx, node.handle)

    preload = Any[]
    mask    = Any[]
    for (_, bid, c, vbuf) in shape.dirichlet_bcs
        row = _dof_expr(c)
        push!(preload, Expr(:for, :((k, n) = enumerate(grid_bdry_nodes[$bid])),
            Expr(:block, Expr(:(=), :(u_iter[$row]), :($vbuf[k])))))
        push!(mask, Expr(:for, :(n = grid_bdry_nodes[$bid]),
            Expr(:block, Expr(:(=), :($(node.r_sym)[$row]), 0.0))))
    end

    # Initial iterate: the prior iterate or the evaluated initial value.
    guess = Any[:(u_iter = copy($(node.x0)))]

    res_stmts, jac_stmts, jac_bound = _newton_bodies_julia(node, ctx)
    # Jacobian bindings must outlive an iteration (quasi-Newton reuses them).
    predecl = Any[:( $(b) = nothing ) for b in unique(jac_bound)]
    push!(predecl, :( $(node.handle) = nothing ))
    fname = Symbol("solve_", node.handle)
    r = node.r_sym

    return quote
        $(guess...)
        $(preload...)
        $(predecl...)
        $(res_stmts...)
        $(mask...)
        __nl_r   = norm($r)
        isfinite(__nl_r) || __finch_newton_failure(:nonfinite, 0, __nl_r, __nl_r,
                                                   0, $(cfg.rtol), $(cfg.atol), t)
        __nl_r0  = __nl_r
        __nl_thr = max($(cfg.atol), $(cfg.rtol) * __nl_r0)
        __nl_k = 0; __nl_kfail = 0; __nl_status = :max_iter
        __u_prev = u_iter; __lam = 0.0; __r_t = 0.0
        while true
            if __nl_r <= __nl_thr
                __nl_status = :converged; break
            end
            __nl_k >= $(cfg.max_iter) && break
            if __nl_k % $(cfg.jacobian_every) == 0
                $(jac_stmts...)
            end
            (__delta, __lin) = $fname($(node.handle), $r, (), grid_bdry_nodes,
                                      nnodes; homogeneous = true)
            __lin.ok || (__nl_kfail += 1)
            __u_prev = u_iter
            __lam = $(cfg.damping)
            __accepted = false
            for __ls in 0:$NL_MAX_BACKTRACKS
                u_iter = __u_prev .+ __lam .* __delta
                $(res_stmts...)
                $(mask...)
                __r_t = norm($r)
                if !$(cfg.linesearch) ||
                   (isfinite(__r_t) && __r_t <= (1 - $NL_ARMIJO_C * __lam) * __nl_r)
                    __accepted = true; break
                end
                __lam = __finch_next_lambda(__lam, __r_t^2, __nl_r^2)
            end
            if !__accepted
                # At the round-off floor no trial decreases ‖R‖; a negligible
                # Newton step still means converged.
                u_iter = __u_prev
                __nl_status = __lin.ok && norm(__delta) <= $(cfg.stol) * norm(__u_prev) ?
                              :converged : :linesearch
                break
            end
            __nl_k += 1
            __nl_r = __r_t
            if !isfinite(__nl_r)
                __nl_status = :diverged; break
            end
            if __lin.ok && __lam == $(cfg.damping) &&
               norm(__delta) <= $(cfg.stol) * norm(u_iter)
                __nl_status = :converged; break
            end
        end
        __nl_status === :converged ||
            __finch_newton_failure(__nl_status, __nl_k, __nl_r0, __nl_r,
                                   __nl_kfail, $(cfg.rtol), $(cfg.atol), t)
        $(node.x_out) = u_iter
    end
end

# Build the solver callable for one operator handle:
#
#     function solve_<handle>(<handle>, b, dvals, grid_bdry_nodes, nnodes;
#                             homogeneous = false)
#         <write the Dirichlet values `dvals` into b (zeros if homogeneous)>
#         <x = factor \ b   per the configured method>
#         return (x, info)    # info = (ok, iters, relres)
#     end
#
# The caller's `b` is NOT mutated: the RHS is sign-canonicalised and has the
# prescribed values lifted out of it, so it is copied first. (It used to be
# overwritten in place; nothing reads it back, and copying removes a whole
# class of aliasing bugs now that the vector is negated as well as written.)
function _build_solver_fn(ctx::FinchContext, prog::IRProgram, handle::Symbol)
    shape = _find_operator_shape(ctx, handle)
    stmts = Any[]

    push!(stmts, :(__bc = $(handle).bcinfo))
    push!(stmts, :(__b  = copy(b)))
    push!(stmts, :(__g  = zeros(Float64, length(__bc.dofs))))

    # Gather the prescribed values (`dvals`, one vector per condition in
    # `dirichlet_bcs` order) in `__bc.dofs` order. Declaration order is
    # preserved, so a corner DOF shared by two BCs keeps the later-declared
    # value.
    for (j, (_, bid, c, _)) in enumerate(shape.dirichlet_bcs)
        # Homogeneous mode (Newton δ-solve): Dirichlet rows solve
        # δ = 0 — the iterate already carries the BC values.
        # No `@inbounds` here: the index comes from a search rather than
        # from the loop bounds, so the check costs nothing next to the
        # search itself and turns any dofs/BC mismatch into an error
        # instead of a silent out-of-bounds write.
        assign = Expr(:(=),
                      :(__g[searchsortedfirst(__bc.dofs, $(_dof_expr(c)))]),
                      Expr(:if, :homogeneous, 0.0, :(dvals[$j][k])))
        push!(stmts, Expr(:for, :((k, n) = enumerate(grid_bdry_nodes[$bid])),
                          Expr(:block, assign)))
    end
    push!(stmts, :(__finch_apply_dirichlet_to_rhs!(__b, __bc, __g)))

    push!(stmts, :(__x = zeros(Float64, length(__b))))
    push!(stmts, :(__factor = $(handle).factor))
    # Forward the whole iterative stopping rule, not just the method: the
    # Julia backend's only route to `tol`/`max_iter` is this node.
    solve_node = IRLinearSolve(:__x, :__factor, :__b, shape.config)
    push!(stmts, _lower_linear_solve_julia(solve_node, ctx))
    push!(stmts, Expr(:return, :((__x, __x_info))))

    return Expr(:function,
                Expr(:call, Symbol("solve_", handle),
                     Expr(:parameters, Expr(:kw, :homogeneous, false)),
                     handle, :b, :dvals, :grid_bdry_nodes, :nnodes),
                Expr(:block, stmts...))
end

# The solve call's Dirichlet values: one vector per condition of `handle`.
_dirichlet_values_tuple(ctx::FinchContext, handle::Symbol) =
    Expr(:tuple, (v for (_, _, _, v) in _find_operator_shape(ctx, handle).dirichlet_bcs)...)

# Find the IRAssembleOperator that produces `handle` in the program being
# lowered (`generate` sets `_CURRENT_PROGRAM`; the node lowerings don't
# receive the program).
const _CURRENT_PROGRAM = Ref{Any}(nothing)

function _find_operator_shape(ctx::FinchContext, handle::Symbol)
    prog = _CURRENT_PROGRAM[]
    prog === nothing && error("_find_operator_shape: no active IRProgram in scope")
    for ph in prog.phases
        for node in _iter_all_nodes(ph.body)
            node isa IRAssembleOperator || continue
            node.handle === handle && return node.shape
        end
    end
    error("_find_operator_shape: no IRAssembleOperator produced :$handle")
end

# Recursive iterator over all IR nodes (walks into Newton sub-bodies).
function _iter_all_nodes(nodes)
    out = Any[]
    for n in nodes
        push!(out, n)
        if n isa IRNonlinearSolve
            append!(out, _iter_all_nodes(n.jac_body))
            append!(out, _iter_all_nodes(n.res_body))
        end
    end
    return out
end

# Coerce an IR-value-or-literal into a Julia expression / value usable in
# the lowered Expr. Numbers/Bools pass through; Symbols become :sym in
# the AST; IR value nodes dispatch into `_lj`.
_lj_value(v, ctx::FinchContext) =
    v isa IRSym         ? v.name :
    v isa IRLit         ? v.val  :
    v isa IRRef         ? _lj(v, ctx) :
    v isa IRCall        ? _lj(v, ctx) :
    v isa IRFnCall      ? _lj(v, ctx) :
    v isa IRIterOffset  ? _lj(v, ctx) :
    v

# Global (1-based) DOF of node `n` in component `c`: blocked layout.
_dof_expr(c::Int) = c == 1 ? :n : :($(c - 1) * nnodes + n)

# Lower an IR *value* (used as rhs / arg / index).
function _lj(x, ctx::FinchContext)
    if x isa IRRef
        return Expr(:ref, x.name, [_lj(i, ctx) for i in x.idx]...)
    elseif x isa IRSym
        return x.name
    elseif x isa IRLit
        return _lj_literal(x.val)
    elseif x isa IRCall
        return Expr(:call, x.callee, [_lj(a, ctx) for a in x.args]...)
    elseif x isa IRFnCall
        return Expr(:call, x.fn, Any[_lj(a, ctx) for a in x.args]...)
    elseif x isa IRBdryFaceCount
        # Number of boundary faces on this bid.
        face_list = ctx.grid.bdry_face_list[x.bid]
        return length(face_list)
    elseif x isa IRIterOffset
        # 0-based offset of iter axis `sym`. Julia loop vars are 1-based,
        # so subtract 1.
        return Expr(:call, :-, x.sym, 1)
    elseif x isa Symbol
        return x
    elseif x isa Expr
        return x
    else
        return x
    end
end

_lj_literal(v::Vector{Symbol}) = Expr(:vect, [QuoteNode(s) for s in v]...)
_lj_literal(v::Tuple)          = Expr(:tuple, [_lj_literal(x) for x in v]...)
_lj_literal(v)                 = v

_lower_alloc(node::IRAlloc, ctx::FinchContext) =
    Expr(:(=), node.name, Expr(:call, :zeros, node.T, [_lj(d, ctx) for d in node.dims]...))

# ---- IRFactorise / IRLinearSolve algorithm dispatch ----------------------
#
# alg ∈ {:lu, :cholesky, :cg, :gmres, :bicgstab, :bicgstabl} (`:default` was
# resolved at build). Direct methods (`:lu`, `:cholesky`) factorise once and
# reuse via `\`. Iterative methods have no factorisation: the "factor" carries
# a NamedTuple (A, alg) for the matching IRLinearSolve. CG, GMRES and BiCGSTAB
# run Krylov.jl through LinearSolve.jl; BiCGSTAB(ℓ) is Finch's own
# (`__finch_bicgstabl`), the MLIR backend's algorithm.

const _JULIA_ITERATIVE = (:cg, :gmres, :bicgstab, :bicgstabl)

function _lower_factorise_julia(node::IRFactorise, ctx::FinchContext)
    alg = node.alg
    if alg === :lu
        return :(local $(node.factor) = lu($(node.A)))
    elseif alg === :cholesky
        return :(local $(node.factor) = cholesky($(node.A)))
    elseif alg in _JULIA_ITERATIVE
        return :(local $(node.factor) = (A = $(node.A), alg = $(QuoteNode(alg))))
    else
        error("Julia backend: IRFactorise unsupported alg :$alg " *
              "(recognised: :lu :cholesky :$(join(_JULIA_ITERATIVE, " :")))")
    end
end

function _lower_linear_solve_julia(node::IRLinearSolve, ctx::FinchContext)
    cfg  = node.config
    alg  = cfg.method
    info = Symbol(node.out, :_info)
    if alg === :lu || alg === :cholesky
        return quote
            $(node.out) .= $(node.factor) \ $(node.rhs)
            $info = (ok = true, iters = 0, relres = 0.0)
        end
    elseif alg === :bicgstabl
        return quote
            (__xl, $info) = __finch_bicgstabl($(node.factor).A, $(node.rhs);
                                              ell = $(cfg.ell), tol = $(cfg.tol),
                                              max_iter = $(cfg.max_iter),
                                              jacobi = $(cfg.preconditioner === :jacobi))
            $(node.out) .= __xl
        end
    elseif alg in (:cg, :gmres, :bicgstab)
        # Stop where the MLIR backend stops. Its Krylov loops test
        # <r,r>/<b,b> < tol^2, i.e. a pure relative residual; Krylov.jl tests
        # ||r|| <= atol + rtol*||b||, so atol must be 0 for the two backends to
        # agree. Leaving these unset picks up LinearSolve's default
        # sqrt(eps(Float64)) ~ 1.5e-8 and silently ignores `tol`.
        # Jacobi preconditioner, matching the MLIR backend. LinearSolve 3.x
        # takes it as `precs`, a callable returning (Pl, Pr). The diagonal is
        # used as assembled: `__finch_prepare_solve_matrix!` has already made
        # it uniformly positive for a definite operator, so no magnitude
        # correction is needed or wanted — taking |d| here would silently
        # defeat Krylov's only SPD check. Zero diagonals fall back to 1.
        jacobi = :((A, p) -> (LinearAlgebra.Diagonal(
                      [iszero(d) ? one(d) : d for d in LinearAlgebra.diag(A)]),
                      LinearAlgebra.I))
        # Must be Expr(:kw) inside Expr(:parameters); a bare Expr(:(=)) in call
        # position has no valid surface syntax and the emitter writes these
        # expressions out as source text, so it would print as $(Expr(...)).
        ctor(f) = cfg.preconditioner === :jacobi ?
            Expr(:call, f, Expr(:parameters, Expr(:kw, :precs, jacobi))) :
            Expr(:call, f)
        krylov = alg === :cg     ? ctor(:(LinearSolve.KrylovJL_CG)) :
                 alg === :gmres  ? ctor(:(LinearSolve.KrylovJL_GMRES)) :
                                   ctor(:(LinearSolve.KrylovJL_BICGSTAB))
        # Solve for a unit-norm RHS: Krylov.jl also stops once ‖r‖ + 1 ≤ 1,
        # an absolute floor that ends tiny-magnitude solves after one step.
        return quote
            __s = max(norm($(node.rhs)), floatmin(Float64))
            __sol = LinearSolve.solve(
                LinearSolve.LinearProblem($(node.factor).A, $(node.rhs) ./ __s),
                $krylov; abstol = 0.0, reltol = $(cfg.tol),
                maxiters = $(cfg.max_iter))
            $(node.out) .= __s .* __sol.u
            __ok = LinearSolve.SciMLBase.successful_retcode(__sol)
            $info = (ok = __ok, iters = __sol.iters,
                     relres = __ok ? 0.0 :
                         norm($(node.rhs) .- $(node.factor).A * $(node.out)) /
                         max(norm($(node.rhs)), floatmin(Float64)))
        end
    else
        error("Julia backend: IRLinearSolve unsupported alg :$alg " *
              "(recognised: :lu :cholesky :$(join(_JULIA_ITERATIVE, " :")))")
    end
end

# ---- Tensor primitive lowerings (Julia target) ----------------------------
#
# Each new node type expands to inline Julia code so the JIT specialises
# on the actual buffer types and inlines the loops. No runtime helper
# dispatch — the IR is self-contained.

# IRGenericLoop: structured tensor-iteration op modelled on MLIR's
# `linalg.generic`. Emits a parallel-outer / reduction-inner loop nest
# with a scalar accumulator that sums the user-supplied `body` Expr
# over the reduction axes, then writes/accumulates the result into
# `out[out_axes...]`.
#
# `body` may be any IR expression: a single IRRef (copy), a product of
# IRRefs, or a sum of products (the multi-Term fused kernel block). LLVM
# lifts loop-invariant sub-expressions out of inner loops automatically.
#
# Batched IR: out_axes contains the outer parallel batch
# axis (`:e` for element-batched ops, `:face_idx` for face-batched ops)
# alongside the inner iteration axes. The emit materialises a full-mesh
# scratch tensor `zeros(dims...)` (dims taken from axis_ranges) and
# writes into it via nested for-loops — no outer-loop hoisting or
# per-element scratch reuse.
#
# `body_bindings` — per-iteration scalar derivations (typically face-path
# `:e_face` / `:lf` extracted from `bdry_face_list_<bid>[face_idx, k]`).
# Bound at the top of every iteration point (inside the outermost loop).
function _lower_generic_loop_julia(node::IRGenericLoop, ctx::FinchContext)
    out_axes    = node.out_axes
    axis_ranges = node.axis_ranges
    op          = node.op

    # Reduce axes = every axis declared in `axis_ranges` that isn't an
    # output axis. Deterministic order via Symbol-sort.
    reduce_axes = sort(collect(setdiff(Set(keys(axis_ranges)),
                                        Set(out_axes))))

    # Inputs become plain indexed reads; axis symbols (bound by the
    # enclosing for-loops) and body bindings (e.g. :e_face / :lf) resolve
    # as Julia identifiers.
    body_expr = _lj_value(input_reads(node), ctx)

    acc_sym = :__gen_acc
    inner = Expr(:block, Expr(:(+=), acc_sym, body_expr))
    for ax in reverse(reduce_axes)
        bound = _lj(axis_ranges[ax], ctx)
        inner = Expr(:for, Expr(:(=), ax, Expr(:call, :(:), 1, bound)),
                     inner)
    end

    out_ref = Expr(:ref, node.name, out_axes...)
    body_block = Expr(:block,
                      Expr(:(=), acc_sym, 0.0),
                      inner,
                      op === :accumulate ? Expr(:(+=), out_ref, acc_sym) :
                                           Expr(:(=),  out_ref, acc_sym))

    # Innermost of the parallel out_axes: emit body_bindings before the
    # (reduce-loop + accumulator + write) block runs, so the derivations
    # (e.g. `e_face = bdry_face_list_<bid>[face_idx, 1]`) are visible
    # to the body. Wrapped inside the outer loops so they re-evaluate
    # per iteration point.
    if !isempty(node.body_bindings)
        binding_stmts = Any[]
        for (sym, expr) in node.body_bindings
            push!(binding_stmts, Expr(:(=), sym, _lj_value(expr, ctx)))
        end
        body_block = Expr(:block, binding_stmts..., body_block)
    end

    expr = body_block
    for ax in reverse(out_axes)
        bound = _lj(axis_ranges[ax], ctx)
        expr  = Expr(:for, Expr(:(=), ax, Expr(:call, :(:), 1, bound)),
                     expr)
    end

    # Allocation policy under native batched emit — allocate unless
    # this is an accumulation CONTINUATION (:accumulate + :no_init),
    # which reads-and-writes an existing tensor materialised by the
    # first-writer IRGenericLoop earlier in the chain. Cases:
    #   * op=:assign  → always allocate. Every output point is written.
    #                   init=:no_init just means "don't bother pre-zeroing";
    #                   we still need storage.
    #   * op=:accumulate + init=<number> → first writer; allocate zero-
    #                   initialised (`zeros` gives the right initial state
    #                   for the standard init=0.0 case).
    #   * op=:accumulate + init=:no_init → continuation. Skip allocation
    #                   (e.g. phys_grad k=2,3 continuing the k=1 write).
    inbounds = Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), expr)
    is_continuation = op === :accumulate && node.init === :no_init
    if is_continuation
        return inbounds
    end
    dims = Any[_lj(axis_ranges[ax], ctx) for ax in out_axes]
    alloc_stmt = Expr(:(=), node.name,
                      Expr(:call, :zeros, Symbol(node.eltype), dims...))
    return Expr(:block, alloc_stmt, inbounds)
end

# IRGather (tensor producer):
#   `name[<out_axes>] = src[<src_axes>]` over the iteration space defined
# by `axis_ranges`. `src_axes` entries can be loop axis Symbols or
# arbitrary IR expressions (indirect indices).
#
# The batched form has an outer
# batch axis (`:e` or `:face_idx`) in `out_axes`. The gather materialises
# a full-mesh output tensor inline, then nested loops write.
# `body_bindings` (e.g. face-path `:e_face`) evaluated inside the
# outermost loop, before the src indirect refs (which may reference
# them) are lowered.
function _lower_gather_julia(node::IRGather, ctx::FinchContext)
    dst_ref = Expr(:ref, node.name, node.out_axes...)
    src_axes_lj = Any[a isa Symbol ? a : _lj(a, ctx) for a in node.src_axes]
    src_ref = Expr(:ref, node.src, src_axes_lj...)
    body = Expr(:(=), dst_ref, src_ref)

    # Wrap innermost body with body_bindings if present.
    if !isempty(node.body_bindings)
        binding_stmts = Any[]
        for (sym, expr) in node.body_bindings
            push!(binding_stmts, Expr(:(=), sym, _lj_value(expr, ctx)))
        end
        body = Expr(:block, binding_stmts..., body)
    end

    expr = body
    for ax in reverse(node.out_axes)
        expr = Expr(:for,
                    Expr(:(=), ax, Expr(:call, :(:),
                                        1, _lj(node.axis_ranges[ax], ctx))),
                    Expr(:block, expr))
    end
    inbounds = Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), expr)

    # Allocate the output tensor inline with the SOURCE's element type —
    # a gather never changes the value domain, so index-typed sources
    # (e.g. connectivity / map tensors) gather into integer tensors and
    # coordinate/value sources into float ones. Mirrors the MLIR emit,
    # which types the gather output from the source tensor's elt.
    dims = Any[_lj(node.axis_ranges[ax], ctx) for ax in node.out_axes]
    alloc_stmt = Expr(:(=), node.name,
                      Expr(:call, :zeros,
                           Expr(:call, :eltype, node.src), dims...))
    return Expr(:block, alloc_stmt, inbounds)
end

# ============================================================================
# Preamble emission — the program's scalar functions
# (`prog.info.functions`), one `function … end` each. They are evaluated at
# Newton trial iterates, so domain errors become NaN. The in-process
# generator `Core.eval`s them into the Finch module; the project-emit path
# writes the same Exprs to `src/preamble.jl`.
# ============================================================================

_build_julia_preamble(functions::Vector{ScalarFn}) =
    Pair{String,Expr}[scalar_fn_doc(f) => Expr(:function, Expr(:call, f.name, f.params...),
                                               Expr(:block, Expr(:return, _nan_safe_math(f.body))))
                      for f in functions]

const _NAN_SAFE = Dict(:log => :__finch_log, :sqrt => :__finch_sqrt,
                      :^ => :__finch_pow)
_nan_safe_math(ex) = ex isa Expr && ex.head === :call ?
    Expr(:call, get(_NAN_SAFE, ex.args[1], ex.args[1]),
         map(_nan_safe_math, ex.args[2:end])...) :
    ex isa Expr ? Expr(ex.head, map(_nan_safe_math, ex.args)...) : ex

# ============================================================================

# IRDetInvPerQpt: closed-form det + inverse-transpose per qpt.
# Emits a per-q loop with a dim switch.
function _lower_det_inv_per_qpt_julia(node::IRDetInvPerQpt, ctx::FinchContext)
    dim = ctx.refels[1].dim
    Jname    = node.J
    detJname = node.detJ
    Jinvname = node.Jinv

    # Always batched over :e: full-mesh detJ/Jinv, closed-form math
    # wrapped in `for e in 1:nel`, body refs carry `e` as first index.
    # IRDetInvPerQpt stays a specialised codegen node (readability); the
    # emit batches its own iter space.
    prefix = Any[:e]

    # Build small helpers to construct indexed refs with the `e`
    # prefix — keeps the closed-form body readable.
    Jref(idxs...)    = Expr(:ref, Jname,    prefix..., idxs...)
    detJref(idxs...) = Expr(:ref, detJname, prefix..., idxs...)
    Jinvref(idxs...) = Expr(:ref, Jinvname, prefix..., idxs...)

    body = if dim == 1
        quote
            local d = $(Jref(1, 1, :q))
            d > 0 || error("non-positive Jacobian det $(d) at qpt $q")
            $(detJref(:q)) = d
            $(Jinvref(1, 1, :q)) = 1.0 / d
        end
    elseif dim == 2
        quote
            local J11 = $(Jref(1, 1, :q)); local J12 = $(Jref(1, 2, :q))
            local J21 = $(Jref(2, 1, :q)); local J22 = $(Jref(2, 2, :q))
            local d = J11 * J22 - J12 * J21
            d > 0 || error("non-positive Jacobian det $(d) at qpt $q")
            $(detJref(:q)) = d
            local inv11 =  J22 / d; local inv12 = -J12 / d
            local inv21 = -J21 / d; local inv22 =  J11 / d
            $(Jinvref(1, 1, :q)) = inv11
            $(Jinvref(2, 1, :q)) = inv12
            $(Jinvref(1, 2, :q)) = inv21
            $(Jinvref(2, 2, :q)) = inv22
        end
    else  # dim == 3
        quote
            local a = $(Jref(1,1,:q)); local b = $(Jref(1,2,:q)); local c = $(Jref(1,3,:q))
            local dd = $(Jref(2,1,:q)); local ee = $(Jref(2,2,:q)); local f = $(Jref(2,3,:q))
            local g = $(Jref(3,1,:q)); local h = $(Jref(3,2,:q)); local ii = $(Jref(3,3,:q))
            local det = a*(ee*ii - f*h) - b*(dd*ii - f*g) + c*(dd*h - ee*g)
            det > 0 || error("non-positive Jacobian det $(det) at qpt $q")
            $(detJref(:q)) = det
            local invd = 1.0 / det
            local A11 =  (ee*ii - f*h) * invd
            local A12 = -(b*ii - c*h) * invd
            local A13 =  (b*f - c*ee) * invd
            local A21 = -(dd*ii - f*g) * invd
            local A22 =  (a*ii - c*g) * invd
            local A23 = -(a*f - c*dd) * invd
            local A31 =  (dd*h - ee*g) * invd
            local A32 = -(a*h - b*g) * invd
            local A33 =  (a*ee - b*dd) * invd
            $(Jinvref(1,1,:q)) = A11; $(Jinvref(2,1,:q)) = A12; $(Jinvref(3,1,:q)) = A13
            $(Jinvref(1,2,:q)) = A21; $(Jinvref(2,2,:q)) = A22; $(Jinvref(3,2,:q)) = A23
            $(Jinvref(1,3,:q)) = A31; $(Jinvref(2,3,:q)) = A32; $(Jinvref(3,3,:q)) = A33
        end
    end

    q_loop = Expr(:for,
                  Expr(:(=), :q, Expr(:call, :(:), 1, SYM_NQ)),
                  body)

    # Wrap in for-e, allocate full-mesh detJ/Jinv inline.
    e_loop = Expr(:for,
                  Expr(:(=), :e, Expr(:call, :(:), 1, SYM_NEL)),
                  Expr(:block, q_loop))
    inbounds = Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), e_loop)
    alloc_detJ = Expr(:(=), detJname,
                      Expr(:call, :zeros, :Float64, SYM_NEL, SYM_NQ))
    alloc_Jinv = Expr(:(=), Jinvname,
                      Expr(:call, :zeros, :Float64,
                           SYM_NEL, SYM_DIM, SYM_DIM, SYM_NQ))
    return Expr(:block, alloc_detJ, alloc_Jinv, inbounds)
end

# IRFaceMetric: cofactor formula for detJ_s + physical outward normal.
#
# Batched over :face_idx: allocate full-mesh detJ_s /
# normal_phys, wrap the closed-form math in `for face_idx in 1:n_faces_bid`
# with body_bindings evaluated at loop top (bind :e_face / :lf so
# `node.lf` (typically bare `:lf`) resolves correctly).
function _lower_face_metric_julia(node::IRFaceMetric, ctx::FinchContext)
    dim = ctx.refels[1].dim
    Jname  = node.J
    nrefb  = node.n_ref_buf
    lf_ex  = _lj(node.lf, ctx)
    detJsn = node.detJ_s
    nphys  = node.normal_phys

    # Always batched over :face_idx (the sole constructor in
    # lower_fem_to_linalg.jl emits the face-batched form).
    prefix = Any[:face_idx]

    Jref(idxs...)      = Expr(:ref, Jname,  prefix..., idxs...)
    detJsref(idxs...)  = Expr(:ref, detJsn, prefix..., idxs...)
    nphysref(idxs...)  = Expr(:ref, nphys,  prefix..., idxs...)

    # Optional physical face gradient. `Ji` is already in scope from the
    # normal's cofactor expansion, so this is a plain contraction against the
    # reference face-basis gradients — no second inverse.
    #     grad_phys[face_idx, d, i, q] = Σ_k Jinv[k, d] · face_Q*_k[q, i, lf]
    # `cols` is the tuple-of-tuples (Ji[:,1], Ji[:,2], …) spelled by the
    # dim-specific body, so the same builder serves 2-D and 3-D.
    gradp = node.grad_phys
    function gradp_stmt(cols_expr)
        gradp === nothing && return nothing
        qref = (:face_Qr, :face_Qs, :face_Qt)
        cols = cols_expr.args                       # one tuple per d
        stmts = Any[]
        for (d, col) in enumerate(cols)
            terms = Any[Expr(:call, :*, col.args[k],
                             Expr(:ref, qref[k], :q, :i_, lf_ex))
                        for k in 1:dim]
            rhs = length(terms) == 1 ? terms[1] : Expr(:call, :+, terms...)
            push!(stmts, Expr(:(=), Expr(:ref, gradp, :face_idx, d, :i_, :q), rhs))
        end
        return Expr(:for, Expr(:(=), :i_, Expr(:call, :(:), 1, SYM_NP)),
                    Expr(:block, stmts...))
    end

    dim == 1 && gradp !== nothing && error(
        "physical face gradients are not built in 1-D: a face is a point, so " *
        "the face metric never forms J. Nitsche-style `ds` terms need dim ≥ 2.")

    body = if dim == 1
        # 1D faces are points; detJ_s is 1; normal_phys = ±1 (= sign of n_ref).
        quote
            local n_r = $(nrefb)[1, $(lf_ex)]
            $(detJsref(:q)) = 1.0
            $(nphysref(1, :q)) = n_r >= 0 ? 1.0 : -1.0
        end
    elseif dim == 2
        quote
            local J11 = $(Jref(1, 1, :q)); local J12 = $(Jref(1, 2, :q))
            local J21 = $(Jref(2, 1, :q)); local J22 = $(Jref(2, 2, :q))
            local det = J11 * J22 - J12 * J21
            det > 0 || error("non-positive face Jacobian det $(det) at face qpt $q")
            local invd = 1.0 / det
            local Ji11 =  J22 * invd; local Ji12 = -J12 * invd
            local Ji21 = -J21 * invd; local Ji22 =  J11 * invd
            local nr1 = $(nrefb)[1, $(lf_ex)]; local nr2 = $(nrefb)[2, $(lf_ex)]
            local nu1 = Ji11 * nr1 + Ji21 * nr2
            local nu2 = Ji12 * nr1 + Ji22 * nr2
            local nrm = sqrt(nu1*nu1 + nu2*nu2)
            $(detJsref(:q)) = det * nrm
            local inv_nrm = nrm > 0 ? 1.0 / nrm : 0.0
            $(nphysref(1, :q)) = nu1 * inv_nrm
            $(nphysref(2, :q)) = nu2 * inv_nrm
            $(gradp_stmt(:((Ji11, Ji21), (Ji12, Ji22))))
        end
    else  # dim == 3
        quote
            local a = $(Jref(1,1,:q)); local b = $(Jref(1,2,:q)); local c = $(Jref(1,3,:q))
            local dd = $(Jref(2,1,:q)); local ee = $(Jref(2,2,:q)); local f = $(Jref(2,3,:q))
            local g = $(Jref(3,1,:q)); local h = $(Jref(3,2,:q)); local ii = $(Jref(3,3,:q))
            local det = a*(ee*ii - f*h) - b*(dd*ii - f*g) + c*(dd*h - ee*g)
            det > 0 || error("non-positive face Jacobian det $(det) at face qpt $q")
            local invd = 1.0 / det
            local Ji11 =  (ee*ii - f*h) * invd; local Ji12 = -(b*ii - c*h) * invd; local Ji13 =  (b*f - c*ee) * invd
            local Ji21 = -(dd*ii - f*g) * invd; local Ji22 =  (a*ii - c*g) * invd; local Ji23 = -(a*f - c*dd) * invd
            local Ji31 =  (dd*h - ee*g) * invd; local Ji32 = -(a*h - b*g) * invd; local Ji33 =  (a*ee - b*dd) * invd
            local nr1 = $(nrefb)[1, $(lf_ex)]; local nr2 = $(nrefb)[2, $(lf_ex)]; local nr3 = $(nrefb)[3, $(lf_ex)]
            local nu1 = Ji11*nr1 + Ji21*nr2 + Ji31*nr3
            local nu2 = Ji12*nr1 + Ji22*nr2 + Ji32*nr3
            local nu3 = Ji13*nr1 + Ji23*nr2 + Ji33*nr3
            local nrm = sqrt(nu1*nu1 + nu2*nu2 + nu3*nu3)
            $(detJsref(:q)) = det * nrm
            local inv_nrm = nrm > 0 ? 1.0 / nrm : 0.0
            $(nphysref(1, :q)) = nu1 * inv_nrm
            $(nphysref(2, :q)) = nu2 * inv_nrm
            $(nphysref(3, :q)) = nu3 * inv_nrm
            $(gradp_stmt(:((Ji11, Ji21, Ji31), (Ji12, Ji22, Ji32), (Ji13, Ji23, Ji33))))
        end
    end

    q_loop = Expr(:for,
                  Expr(:(=), :q, Expr(:call, :(:), 1, SYM_NQ_FACE)),
                  body)

    # Wrap in for-face_idx, emit body_bindings at outer-loop top,
    # allocate full-mesh detJ_s / normal_phys inline.
    n_faces_expr = _lj(node.axis_ranges[:face_idx], ctx)

    binding_stmts = Any[]
    for (sym, expr) in node.body_bindings
        push!(binding_stmts, Expr(:(=), sym, _lj_value(expr, ctx)))
    end

    inner_block = Expr(:block, binding_stmts..., q_loop)
    face_loop = Expr(:for,
                     Expr(:(=), :face_idx,
                          Expr(:call, :(:), 1, n_faces_expr)),
                     inner_block)
    inbounds = Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), face_loop)
    alloc_detJs = Expr(:(=), detJsn,
                       Expr(:call, :zeros, :Float64, n_faces_expr, SYM_NQ_FACE))
    alloc_nphys = Expr(:(=), nphys,
                       Expr(:call, :zeros, :Float64,
                            n_faces_expr, SYM_DIM, SYM_NQ_FACE))
    allocs = Any[alloc_detJs, alloc_nphys]
    gradp === nothing || push!(allocs,
        Expr(:(=), gradp, Expr(:call, :zeros, :Float64,
                               n_faces_expr, SYM_DIM, SYM_NP, SYM_NQ_FACE)))
    return Expr(:block, allocs..., inbounds)
end


# ============================================================================
#                  Verbose-display summariser for the lowered Expr
# ============================================================================
#
# Verbose mode prints the lowered Expr; long embedded literals (arrays,
# tuples, dicts) would drown its structure, so at display time only they are
# replaced by short identifier-shaped placeholders (`Vec_Float64_4225`).

function _summarise_lowered_for_display(node; max_inline_len::Int = 32)
    if node isa Expr
        return Expr(node.head, Any[_summarise_lowered_for_display(a; max_inline_len = max_inline_len)
                                    for a in node.args]...)
    elseif node isa AbstractVector && length(node) > max_inline_len
        return _placeholder_vec(node)
    elseif node isa Tuple
        if length(node) > max_inline_len
            return Symbol("Tuple_$(length(node))_elements")
        end
        # Short tuple: recurse into its values so any oversized data array
        # nested inside is also placeholdered.
        return Tuple(_summarise_lowered_for_display(e; max_inline_len = max_inline_len)
                     for e in node)
    elseif node isa AbstractArray && length(node) > max_inline_len
        return Symbol("Arr_$(_typename(eltype(node)))_$(join(size(node), 'x'))")
    elseif node isa AbstractDict && length(node) > max_inline_len
        return Symbol("Dict_$(length(node))_entries")
    end
    return node
end

function _placeholder_vec(v::AbstractVector)
    return Symbol("Vec_$(_typename(eltype(v)))_$(length(v))")
end

# Type-name stringifier safe for Symbol construction (drops braces, dots).
function _typename(T::Type)
    s = string(T)
    return replace(s, r"[^A-Za-z0-9]" => "_")
end
_typename(::Type{Tuple{Int,Int}}) = "TupII"  # common boundary-face entry

# ============================================================================
# Project emission
# ============================================================================
#
# Writes the uniform standalone Julia project to `target.out_dir`:
#
#   <out_dir>/
#     manifest.json          — top-level project meta
#     data/                  — mesh + grid + refel binaries (written by the caller)
#     src/<name>.jl          — assembler source (Base.show of the lowered Expr)
#     src/preamble.jl        — named coef / BC / IC defs (matches names the
#                              assembler calls)
#     helpers/loader.jl      — thin wrapper around Finch.load_finch_data
#     main.jl                — entry: load → run → dump
#     build.sh / run.sh      — uniform shell wrappers
#     results/               — populated by the kernel at run time
#
# `Project.toml` is intentionally NOT emitted — the project uses Finch's
# environment directly. Both `build.sh` and `run.sh` invoke Julia with
# `--project=$FINCH_PROJECT` (set from the env var, with a baked-in
# fallback to the Finch install path detected at emit time).

function _emit_julia_project(target::JuliaCPUTarget,
                              ctx::FinchContext,
                              prog::IRProgram,
                              var::Variable,
                              fn_exprs::Vector{Pair{String,Expr}},
                              preamble_exprs::Vector{Pair{String,Expr}})
    out_dir = target.out_dir::String
    mkpath(out_dir)
    src_dir     = joinpath(out_dir, "src");     mkpath(src_dir)
    helpers_dir = joinpath(out_dir, "helpers"); mkpath(helpers_dir)
    data_dir    = joinpath(out_dir, "data")
    results_dir = joinpath(out_dir, "results"); mkpath(results_dir)
    name        = target.func_name

    D    = var.components

    paths = String[]

    # 1. data/ — the shared mesh / grid / refel format, exported by the caller.
    push!(paths, joinpath(data_dir, "manifest.json"))

    # 2. src/preamble.jl — named coef / BC / IC defs.
    preamble_path = joinpath(src_dir, "preamble.jl")
    open(preamble_path, "w") do io
        println(io, "# Auto-generated by Finch v2. Named coef / BC / IC value functions.")
        println(io, "# These mirror the names the assembler in `$name.jl` calls.")
        println(io, "# ", SCALAR_FN_LEGEND)
        println(io)
        foreach(f -> _write_julia_fn(io, f), preamble_exprs)
    end
    push!(paths, preamble_path)

    # 3. src/<name>.jl — phase functions + solver callables.
    asm_path = joinpath(src_dir, "$name.jl")
    _write_julia_kernel_file(asm_path, fn_exprs)
    push!(paths, asm_path)

    # 4. helpers/loader.jl — thin wrapper around `Finch.load_finch_data`.
    push!(paths, _write_julia_loader(helpers_dir))

    # 5. main.jl — the DRIVER. Renders the program schedule: run every
    #    :once phase in program order, then (for time-dependent
    #    programs) loop the :per_step phases, threading (u_curr, t),
    #    advancing t, and writing trajectory snapshots. Output is a
    #    driver responsibility — no IR node produces it.
    main_path = joinpath(out_dir, "main.jl")
    var_name  = String(prog.info.var)
    args_expr = _julia_main_args_list(prog.inputs, D)
    open(main_path, "w") do io
        write(io, """
# Auto-generated by Finch v2. Stand-alone driver.
#
# Usage:  julia --project=\$FINCH_PROJECT main.jl [project_dir]
#
# Runs the emitted phase functions per the program schedule and writes
# `results/$(var_name)_step<k>.bin` + `results/manifest.json` (Finch's
# solution-dump format). `Finch.finch_export(project_dir)` turns the
# dump into VTU / PVD.

using Finch

include(joinpath(@__DIR__, "helpers", "loader.jl"))
include(joinpath(@__DIR__, "src", "preamble.jl"))
include(joinpath(@__DIR__, "src", "$name.jl"))

const PROJECT_DIR = length(ARGS) >= 1 ? abspath(ARGS[1]) : @__DIR__
const DATA_DIR    = joinpath(PROJECT_DIR, "data")
const RESULTS_DIR = joinpath(PROJECT_DIR, "results")
rm(RESULTS_DIR; force = true, recursive = true)   # an earlier run's results would mask this one's
mkpath(RESULTS_DIR)

mesh, grid, refel = load_problem(DATA_DIR)
$args_expr

$(_julia_main_schedule_block(prog, var_name, D))
$(_julia_main_dump_block(var_name, D))
""")
    end
    push!(paths, main_path)

    # 6. build.sh / run.sh — uniform wrappers (Finch's own environment).
    append!(paths, _write_julia_scripts(out_dir))

    # 7. top-level manifest.json.
    top_path = write_top_manifest(out_dir;
        problem    = name,
        target     = "julia",
        dim        = ctx.config.dimension,
        components = D,
        variables  = [Dict("name"       => var_name,
                            "components" => D,
                            "kind"       => D == 1 ? "scalar" : "vector")],
        time_stepping = _julia_time_stepping_dict(ctx),
        paths      = Dict("data" => "data/", "results" => "results/",
                          "src"  => "src/",  "helpers" => "helpers/",
                          "main" => "main.jl", "build" => "build.sh",
                          "run"  => "run.sh"))
    push!(paths, top_path)

    _vlog(ctx, "julia: wrote standalone project at $out_dir " *
               "(src/{preamble.jl,$name.jl}, helpers/loader.jl, main.jl, " *
               "build.sh, run.sh, manifest.json, data/, results/)")
    return paths
end

# One kernel file: phase functions + solver callables. With `module_name`
# the code is wrapped in its own module (step schedules emit one per
# entry), which includes the shared preamble so helpers resolve inside it.
function _write_julia_fn(io::IO, (doc, ex)::Pair{String,Expr})
    println(io, "# ", doc)
    Base.show_unquoted(io, ex)
    println(io, "\n")
end

function _write_julia_kernel_file(path::AbstractString, fn_exprs;
                                  module_name::Union{Nothing,Symbol} = nothing)
    open(path, "w") do io
        println(io, "# Auto-generated by Finch v2. Phase functions and solver callables.")
        println(io)
        module_name === nothing || println(io, "module $module_name\n")
        println(io, "using LinearAlgebra, SparseArrays")
        println(io, "using LinearSolve")      # iterative solvers
        println(io, "import Finch: __finch_make_sparse, __finch_dirichlet_dofs, ",
                    "__finch_prepare_solve_matrix!, __finch_apply_dirichlet_to_rhs!, ",
                    "__finch_push_element_triplets!, __finch_push_face_triplets!, ",
                    "__finch_add_element_to_b!, __finch_add_face_to_b!, ",
                    "__finch_log, __finch_sqrt, __finch_pow, ",
                    "__finch_linear_failure, __finch_newton_failure, __finch_next_lambda, ",
                    "__finch_bicgstabl")
        module_name === nothing ||
            println(io, "include(joinpath(@__DIR__, \"preamble.jl\"))")
        println(io)
        foreach(f -> _write_julia_fn(io, f), fn_exprs)
        module_name === nothing || println(io, "end # module $module_name")
    end
    return path
end

function _write_julia_preamble(path::AbstractString, preamble_exprs)
    open(path, "w") do io
        println(io, "# Auto-generated by Finch v2. Named coef / BC / IC / state value functions.")
        println(io, "# ", SCALAR_FN_LEGEND)
        println(io)
        foreach(f -> _write_julia_fn(io, f), preamble_exprs)
    end
    return path
end

function _write_julia_loader(helpers_dir::AbstractString)
    path = joinpath(helpers_dir, "loader.jl")
    write(path, """
# Auto-generated by Finch v2. Reads the `data/` binaries written by
# `Finch.export_mesh_data` into in-memory `Mesh`, `Grid`, `Refel` structs.
using Finch: load_finch_data

# The mesh, grid and reference element from `data_dir`.
function load_problem(data_dir::AbstractString)
    _, mesh, grid, refels = load_finch_data(data_dir)
    return mesh, grid, refels[1]
end
""")
    return path
end

function _write_julia_scripts(out_dir::AbstractString)
    finch_proj = _finch_project_dir_for_emit()
    build_path = joinpath(out_dir, "build.sh")
    write(build_path, """
#!/usr/bin/env bash
# Auto-generated by Finch v2 (Julia target). No build step needed —
# the emitted Julia source uses Finch's environment directly.
export FINCH_PROJECT="\${FINCH_PROJECT:-$finch_proj}"
echo "[build.sh] Julia project — using FINCH_PROJECT=\$FINCH_PROJECT"
""")
    chmod(build_path, 0o755)
    run_path = joinpath(out_dir, "run.sh")
    write(run_path, """
#!/usr/bin/env bash
# Auto-generated by Finch v2. Run the assembler + export VTU/PVD.
set -e
cd "\$(dirname "\$0")"
export FINCH_PROJECT="\${FINCH_PROJECT:-$finch_proj}"
bash build.sh
julia --project="\$FINCH_PROJECT" main.jl "\$PWD"
julia --project="\$FINCH_PROJECT" -e 'using Finch; finch_export(ARGS[1])' "\$PWD"
""")
    chmod(run_path, 0o755)
    return [build_path, run_path]
end

# ---- main.jl helpers ------------------------------------------------------

# Map each kernel input symbol to the Julia expression main.jl uses to
# build it from the loaded `mesh` / `grid` / `refel`. Mirrors the field
# order of `prog.inputs` (`_make_program`).
const _JULIA_MAIN_ARG_BINDINGS = Dict{Symbol,String}(
    :nel                 => "grid.nel",
    :Np                  => "refel.Np",
    :Nq                  => "refel.Nq",
    :Nv                  => "refel.Nv",
    :dim                 => "refel.dim",
    :nnodes              => "grid.nnodes",
    :mesh_nodes          => "mesh.nodes",
    :mesh_elements       => "mesh.elements",
    :grid_nodes          => "grid.nodes",
    :results_dir         => "RESULTS_DIR",
    :Q                   => "refel.Q",
    :Qr                  => "refel.Qr",
    :Qs                  => "refel.Qs",
    :Qt                  => "refel.Qt",
    :Qhess               => "refel.Qhess",
    :qweights            => "refel.qweights",
    :vN                  => "refel.vN",
    :vNgrad              => "refel.vNgrad",
    :qnodes              => "refel.qnodes",
    :components          => "##D##",   # placeholder; replaced per-emit
    :Nq_face             => "refel.Nq_face",
    :face_qweights       => "refel.face_qweights",
    :face_qnodes         => "refel.face_qnodes",
    :face_Q              => "refel.face_Q",
    :face_Qr             => "refel.face_Qr",
    :face_Qs             => "refel.face_Qs",
    :face_Qt             => "refel.face_Qt",
    :face_vN             => "refel.face_vN",
    :face_vNgrad         => "refel.face_vNgrad",
    :face_normal_ref     => "refel.face_normal_ref",
    :grid_bdry_nodes     => "grid.bdry_nodes",
    :grid_bdry_face_list => "grid.bdry_face_list",
    # Node-level restriction maps (grid/types.jl `ElemRestriction`); each
    # program expands them for its components in :geometry.
    :grid_loc2glb          => "grid.loc2glb",
    :node_scatter_starts   => "grid.restriction.offsets[1:end-1]",
    :node_scatter_indices  => "grid.restriction.indices",
    :grid_restriction      => "grid.restriction",
    :grid_face_restriction => "grid.face_restriction",
)

function _julia_main_args_list(inputs::AbstractVector{Symbol}, components::Integer)
    io = IOBuffer()
    for s in inputs
        rhs = get(_JULIA_MAIN_ARG_BINDINGS, s, nothing)
        rhs === nothing && error("Julia project emit: no main.jl binding for input :$s")
        rhs = replace(rhs, "##D##" => string(Int(components)))
        println(io, s, " = ", rhs)
    end
    return String(take!(io))
end

_join_input_syms(inputs::AbstractVector{Symbol}) =
    join((String(s) for s in inputs), ", ")

# Render the driver's schedule: :once phases in program order, then the
# :per_step phases inside the time loop with (u_curr, t) threading,
# t-advance, and trajectory snapshots. Ends with `u_out` bound to the
# final solution for the dump block.
function _julia_main_schedule_block(prog::IRProgram, var_name::AbstractString, D::Integer)
    io = IOBuffer()
    shared = _join_input_syms(prog.inputs)
    time_info = prog.info.time
    t0 = time_info === nothing ? 0.0 : time_info.t0

    println(io, "t = $t0")
    acc = Symbol[]                       # prior outputs accumulated so far
    for ph in prog.phases
        ph.schedule === SCHEDULE_ONCE || continue
        call_args = isempty(acc) ? "$shared, t" :
                    "$shared, $(_join_input_syms(acc)), t"
        lhs = length(ph.outputs) == 1 ? String(ph.outputs[1]) :
              "(" * _join_input_syms(ph.outputs) * ")"
        _newton_node(ph) === nothing ||
            println(io, "__finch_newton_ops = () -> $(_newton_ops_name(ph))($call_args)")
        println(io, "$lhs = $(ph.name)($call_args)")
        append!(acc, ph.outputs)
    end

    if time_info === nothing
        println(io, "u_out = u_curr")
        return String(take!(io))
    end

    dt     = time_info.dt
    Nsteps = time_info.Nsteps
    out = prog.info.output
    store_traj = out !== nothing && out.store
    if store_traj
        println(io, "__traj = Finch.__finch_init_trajectory_writer(RESULTS_DIR, " *
                    ":$var_name, $D, $(out.every))")
        println(io, "Finch.__finch_capture_ic_frame!(__traj, t, u_curr)")
    end
    step_phases = [ph for ph in prog.phases if ph.schedule === SCHEDULE_PER_STEP]
    shift = time_info.shift
    # Past levels 2..K of the unknown (`hist_<u>_<k>`), all the initial value
    # at first; rotated after every step.
    K = maximum((k for (_, k) in prog.info.history); init = 1)
    hist(k) = _hist_vec(prog.info.var, k)
    for k in 2:K
        println(io, "$(hist(k)) = u_curr")
    end
    println(io, "for ti in 1:$Nsteps")
    # Time-dependent quantities evaluate at t + shift (t_{n+1} for
    # implicit steppers, t_n for explicit) — recipe-declared.
    println(io, "    global t_eval = t + $shift")
    step_acc = copy(acc)      # per-step phases see earlier per-step outputs too
    for ph in step_phases
        call_args = "$shared, $(_join_input_syms([step_acc; _step_history(prog, ph)])), t_eval"
        lhs = length(ph.outputs) == 1 ? String(ph.outputs[1]) :
              "(" * _join_input_syms(ph.outputs) * ")"
        println(io, "    global $lhs = $(ph.name)($call_args)")
        append!(step_acc, ph.outputs)
    end
    for k in K:-1:2
        println(io, "    global $(hist(k)) = ", k == 2 ? "u_curr" : hist(k - 1))
    end
    println(io, "    global u_curr = u_next")
    println(io, "    global t += $dt")
    if store_traj
        println(io, "    Finch.__finch_maybe_write_step_frame!(__traj, ti, $Nsteps, t, u_curr)")
    end
    println(io, "end")
    store_traj && println(io, "Finch.__finch_finalize_trajectory_writer!(__traj)")
    println(io, "u_out = u_curr")
    return String(take!(io))
end

# Dump block at the end of main.jl. For static / non-trajectory runs,
# writes the final state to `results/<var>_step0.bin`. For trajectory
# runs the kernel already streamed per-step bins + manifest, so this
# block detects an existing manifest and skips.
function _julia_main_dump_block(var_name::AbstractString, D::Integer)
    return """
# Write the final state to results/ in Finch's dump format (only when
# the trajectory writer hasn't already populated `results/`).
let
    final_u = u_out isa Tuple ? u_out[1] : u_out
    if !isfile(joinpath(RESULTS_DIR, "manifest.json"))
        nn  = div(length(final_u), $D)
        mat = Matrix{Float64}(undef, $D, nn)
        @inbounds for c in 1:$D, n in 1:nn
            mat[c, n] = final_u[(c - 1) * nn + n]
        end
        out_var = Finch.Variable(Symbol("$var_name"), $D,
                                  Finch.$(D == 1 ? "VAR_SCALAR" : "VAR_VECTOR"), mat)
        write_results_dump(RESULTS_DIR, out_var; t = 0.0, step = 0)
    end
end
"""
end

function _julia_time_stepping_dict(ctx::FinchContext)
    cfg = ctx.config
    if cfg.stepper === STEP_NONE
        return nothing
    end
    interval = ctx.problem.time_interval
    T = Float64(interval[2] - interval[1])
    dt = try
        Float64(cfg.stepper_recipe.dt)
    catch
        T
    end
    return Dict{String,Any}(
        "dt"               => dt,
        "T"                => T,
        "n_steps"          => Int(round(T / dt)),
        "store_trajectory" => Bool(cfg.store_trajectory),
    )
end

# Walk up from this source file to the Finch project root (Project.toml).
function _finch_project_dir_for_emit()
    here = @__DIR__
    while here != "/" && !isfile(joinpath(here, "Project.toml"))
        here = dirname(here)
    end
    return here
end

# ============================================================================
# Test / REPL helper: `Finch.run_emitted_julia!(target, vars...)`
# ============================================================================
#
# `solve()` is pure-emit; this helper does the run+read step explicitly
# so test code can keep its `@test maximum(abs.(u.values .- expected))`
# patterns. Behaviour:
#   1. `Base.include`s `<out_dir>/main.jl` into a fresh `Module`. The
#      module needs `include` / `eval` injected because fresh `Module()`s
#      don't get them automatically.
#   2. Reads `<out_dir>/results/manifest.json` + per-step `.bin` files.
#   3. Populates each `var.values` with the LAST snapshot; the full
#      trajectory time series goes on `var.trajectory_times` and the
#      project dir on `var.trajectory_pvd` (so `Finch.finch_export`
#      can be called on it).
#
# This is the SAME execution path as `bash <out_dir>/run.sh` (both
# evaluate `main.jl`); the helper just skips the subprocess.

function run_emitted_julia!(target::JuliaCPUTarget, vars::Variable...)
    project_dir = target.out_dir
    return run_emitted_julia!(project_dir, vars...)
end

# Test hook: the residual F(u) and raw Jacobian J(u) of a static nonlinear
# problem, from the emitted project (see `_newton_ops_hook_julia`). Runs the
# program once to obtain the geometry it closes over.
function _newton_operators(target::JuliaCPUTarget)
    mod = Module(:FinchNewtonOps)
    Core.eval(mod, quote
        const ARGS = [$(String(target.out_dir))]
        include(p) = Base.include($(mod), p)
        eval(x)    = Core.eval($(mod), x)
    end)
    Base.include(mod, joinpath(target.out_dir, "main.jl"))
    # Bindings made by the include live in a newer world (Julia ≥ 1.12).
    Base.invokelatest(isdefined, mod, :__finch_newton_ops) ||
        error("_newton_operators: no static Newton solve in this program")
    ops = Base.invokelatest(Base.invokelatest(getfield, mod, :__finch_newton_ops))
    return (F = u -> Base.invokelatest(ops.F, u),
            J = u -> Base.invokelatest(ops.J, u), free = ops.free)
end

# No-op for non-Julia targets so test code can always call
# `run_emitted_julia!(ctx.target, u)` after `solve(u)`.
run_emitted_julia!(::AbstractCodeTarget, vars::Variable...) = nothing

function run_emitted_julia!(project_dir::AbstractString, vars::Variable...)
    mod = Module(:FinchEmittedRun)
    Core.eval(mod, quote
        const ARGS = [$(String(project_dir))]
        include(p) = Base.include($(mod), p)
        eval(x)    = Core.eval($(mod), x)
    end)
    Base.include(mod, joinpath(project_dir, "main.jl"))
    for var in vars
        _populate_var_from_results!(project_dir, var)
    end
    return vars
end

function _populate_var_from_results!(project_dir::AbstractString, var::Variable)
    results_dir = joinpath(project_dir, "results")
    # Manifest-only read: trajectory metadata (times) comes from JSON,
    # not from loading every `.bin`. Only the LAST snapshot's binary
    # is actually slurped into memory.
    _, snap_metas = read_results_manifest(results_dir)
    isempty(snap_metas) && error(
        "run_emitted_julia!: no snapshots in $(results_dir)/manifest.json")

    last_snap = snap_metas[end]
    values    = load_snapshot_values(results_dir, last_snap)
    flat      = values[String(var.name)]
    nn        = div(length(flat), var.components)
    if size(var.values, 2) != nn
        var.values = zeros(Float64, var.components, nn)
    end
    @inbounds for c in 1:var.components, n in 1:nn
        var.values[c, n] = flat[(c - 1) * nn + n]
    end

    if length(snap_metas) > 1
        var.trajectory_pvd   = project_dir
        var.trajectory_times = Float64[Float64(s["t"]) for s in snap_metas]
    else
        var.trajectory_pvd   = nothing
        var.trajectory_times = Float64[]
    end
    return var
end
