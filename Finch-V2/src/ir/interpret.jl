#==============================================================================
ir/interpret.jl

Reference interpreter for lowered programs, in plain Julia: the semantics of
every node, written once and independent of both backends, so a test can
check a program's buffers — or its solution — against what a backend
computes. Small and slow by design (dense operators, no line search).

    interpret(prog, ctx; fields) -> Dict of every buffer at the end

Inputs come from `ctx` in the exported data layout; each must match its
declaration (`prog.buffers`). Time-stepping programs run the driver's
schedule: :once phases, then :per_step phases with `t` advanced.
==============================================================================#

# The kernel inputs of `prog`, from the context, checked against their
# declarations. `fields` maps a variable name to its blocked nodal vector.
function interpreter_inputs(prog::IRProgram, ctx::FinchContext;
                            fields::AbstractDict = Dict{Symbol,Vector{Float64}}())
    r, g, m = ctx.refels[1], ctx.grid, ctx.mesh
    Np = r.Np
    data = Dict{Symbol,Any}(
        :mesh_nodes => m.nodes, :mesh_elements => m.elements, :grid_nodes => g.nodes,
        :grid_loc2glb => g.loc2glb, :node_scatter_starts => g.restriction.offsets[1:end-1],
        :node_scatter_indices => g.restriction.indices,
        :Q => r.Q, :Qr => r.Qr, :Qs => r.Qs, :Qt => r.Qt, :Qhess => r.Qhess,
        :vN => r.vN, :vNgrad => r.vNgrad,
        :qweights => r.qweights, :face_Q => r.face_Q, :face_Qr => r.face_Qr,
        :face_Qs => r.face_Qs, :face_Qt => r.face_Qt, :face_qweights => r.face_qweights,
        :face_vN => r.face_vN, :face_vNgrad => r.face_vNgrad, :face_normal_ref => r.face_normal_ref)
    for (bid, list) in enumerate(g.bdry_face_list)
        data[Symbol("bdry_nodes_bid_", bid)] = g.bdry_nodes[bid]
        isempty(list) && continue
        data[Symbol("bdry_face_list_", bid)] = [f[c] for c in 1:2, f in list]
        fr = g.face_restriction[bid]
        data[Symbol("face_nodes_bid_", bid)] = reshape(fr.gather, :, Np)
        data[Symbol("node_face_scatter_starts_bid_", bid)] = fr.offsets[1:end-1]
        data[Symbol("node_face_scatter_indices_bid_", bid)] = fr.indices
    end
    for (f, v) in fields
        data[_field_vec(f)] = v
    end
    env = Dict{Symbol,Any}()
    for b in values(prog.buffers)
        b.role === :input || continue
        b.name in prog.info.shared && continue            # supplied by another program
        any(((f, k),) -> b.name === _hist_vec(f, k), prog.info.history) && continue  # the time loop's
        haskey(data, b.name) || error("interpret: no data for input :$(b.name)")
        x = data[b.name]
        size(x) == Tuple(buffer_shape(b)) ||
            error("interpret: input :$(b.name) has size $(size(x)), declared $(buffer_shape(b))")
        env[b.name] = x
    end
    return env
end

mutable struct _Interp
    prog::IRProgram
    env::Dict{Symbol,Any}
    fns::Module
    t::Float64
    ops::Dict{Symbol,Any}          # operator handle → (A, shape)
end

"""
    interpret(prog, ctx; fields, shared) -> Dict{Symbol,Any}

Run a lowered program (see the file header). `shared` holds the buffers
another program computes for it (`prog.info.shared`).
"""
function interpret(prog::IRProgram, ctx::FinchContext;
                   fields::AbstractDict = Dict{Symbol,Vector{Float64}}(),
                   shared::AbstractDict = Dict{Symbol,Any}())
    env = interpreter_inputs(prog, ctx; fields)
    merge!(env, shared)
    fns = Module(:FinchInterp)
    for f in prog.info.functions
        Core.eval(fns, Expr(:function, Expr(:call, f.name, f.params...), Expr(:block, f.body)))
    end
    it = _Interp(prog, env, fns, 0.0, Dict{Symbol,Any}())
    time = prog.info.time
    time === nothing || (it.t = time.t0)
    for ph in prog.phases
        ph.schedule === SCHEDULE_ONCE && _run_body!(it, ph.body)
    end
    if time !== nothing
        # Past levels of the unknown, as the drivers keep them.
        K = maximum((k for (_, k) in prog.info.history); init = 1)
        hist(k) = _hist_vec(prog.info.var, k)
        foreach(k -> env[hist(k)] = env[SYM_U_CURR], 2:K)
        t = time.t0
        for _ in 1:time.Nsteps
            it.t = t + time.shift
            for ph in prog.phases
                ph.schedule === SCHEDULE_PER_STEP && _run_body!(it, ph.body)
            end
            foreach(k -> env[hist(k)] = k == 2 ? env[SYM_U_CURR] : env[hist(k - 1)], K:-1:2)
            env[SYM_U_CURR] = env[SYM_U_NEXT]
            t += time.dt
        end
        it.t = t
    end
    return env
end

_run_body!(it::_Interp, body) = foreach(n -> _run!(it, n), body)

_shape(it::_Interp, name::Symbol) = Tuple(buffer_shape(it.prog.buffers[name]))
_eltype(it::_Interp, name::Symbol) = it.prog.buffers[name].eltype
_extent(it::_Interp, r) = axis_size(it.prog.dims, r)

# The value of an IR expression; `loc` binds loop axes and body bindings,
# `args` the evaluated inputs of the enclosing IRGenericLoop.
function _ev(it::_Interp, x, loc, args = nothing)
    x isa Number && return x
    x isa IRLit && return x.val
    x isa IRArg && return args[x.k]
    if x isa Symbol || x isa IRSym
        s = x isa IRSym ? x.name : x
        haskey(loc, s) && return loc[s]
        s === :t && return it.t
        haskey(it.env, s) && return it.env[s]
        return axis_size(it.prog.dims, s)
    end
    x isa IRIterOffset && return loc[x.sym] - 1
    x isa IRBdryFaceCount && return get(it.prog.dims.face_counts, x.bid, 0)
    if x isa IRRef
        isempty(x.idx) && haskey(loc, x.name) && return loc[x.name]
        a = it.env[x.name]
        return a[(Int(_ev(it, i, loc, args)) for i in x.idx)...]
    elseif x isa IRCall
        v = Any[_ev(it, a, loc, args) for a in x.args]
        f = x.callee === :pow ? (^) : x.callee isa Symbol ? getfield(Base, x.callee) : x.callee
        return f(v...)
    elseif x isa IRFnCall
        f = Base.invokelatest(getfield, it.fns, x.fn)      # defined after this world
        return Base.invokelatest(f, (_ev(it, a, loc, args) for a in x.args)...)
    end
    error("interpret: cannot evaluate $(typeof(x))")
end

# Iterate `iter_axes` (extents from `ranges`), binding them and then `bindings`.
function _each_point(f, it::_Interp, iter_axes, ranges, bindings)
    exts = [1:_extent(it, ranges[a]) for a in iter_axes]
    for I in Iterators.product(exts...)
        loc = Dict{Symbol,Any}(zip(iter_axes, I))
        for (s, e) in bindings
            loc[s] = _ev(it, e, loc)
        end
        f(loc)
    end
end

function _run!(it::_Interp, n::IRNode)
    env = it.env
    if n isa IRComment || n isa IRReturn
    elseif n isa IRAlloc
        env[n.name] = zeros(_eltype(it, n.name), _shape(it, n.name))
    elseif n isa IRGenericLoop
        out = n.op === :accumulate && n.init === :no_init ? env[n.name] :
              n.op === :accumulate ? fill(n.eltype(n.init isa IRLit ? n.init.val : n.init),
                                          _shape(it, n.name)) :
              zeros(n.eltype, _shape(it, n.name))
        # Each output point gets the sum of the body over the reduction axes:
        # assigned, or added to the initial value / existing contents.
        reduce = sort(collect(setdiff(keys(n.axis_ranges), n.out_axes)))
        add = n.op === :accumulate || !isempty(reduce)
        _each_point(it, vcat(n.out_axes, reduce), n.axis_ranges, n.body_bindings) do loc
            args = Any[_ev(it, IRRef(inp.name, inp.idx), loc) for inp in n.ins]
            v = _ev(it, n.body, loc, args)
            I = Tuple(loc[a] for a in n.out_axes)
            add ? (out[I...] += v) : (out[I...] = v)
        end
        env[n.name] = out
    elseif n isa IRGather
        out = zeros(_eltype(it, n.name), _shape(it, n.name))
        _each_point(it, n.out_axes, n.axis_ranges, n.body_bindings) do loc
            out[(loc[a] for a in n.out_axes)...] = _ev(it, IRRef(n.src, n.src_axes), loc)
        end
        env[n.name] = out
    elseif n isa IRInsertBlock
        dst, src = env[n.dst], env[n.src]
        off = Int[_ev(it, o, Dict{Symbol,Any}()) for o in n.dst_offsets]
        for I in CartesianIndices(src)
            dst[(Tuple(I) .+ Tuple(off))...] += src[I]
        end
    elseif n isa IRDetInvPerQpt
        J = env[n.J]
        detJ = zeros(_shape(it, n.detJ)); Jinv = zeros(_shape(it, n.Jinv))
        for e in axes(J, 1), q in axes(J, 4)
            Jq = J[e, :, :, q]
            detJ[e, q] = det(Jq)
            Jinv[e, :, :, q] = inv(Jq)'
        end
        env[n.detJ], env[n.Jinv] = detJ, Jinv
    elseif n isa IRFaceMetric
        _run_face_metric!(it, n)
    elseif n isa IRVecAxpby
        env[n.y] = _ev(it, n.α, Dict{Symbol,Any}()) .* env[n.x] .+
                   _ev(it, n.β, Dict{Symbol,Any}()) .* env[n.y]
    elseif n isa IRVecSum
        env[n.name] = fill(sum(env[n.x]))
    elseif n isa IRAssembleOperator
        it.ops[n.handle] = (A = _assemble_operator(it, n.shape), shape = n.shape)
    elseif n isa IRAssembleRHS
        env[n.b_out] = _assemble_rhs(it, n.shape)
    elseif n isa IRMatVecOperator
        op = it.ops[n.handle]
        y = op.A * env[n.x_in]
        y[_dirichlet_dofs(it, op.shape)] .= 0
        env[n.y_out] = y
    elseif n isa IRSolveOperator
        env[n.x_out] = _solve(it, it.ops[n.handle], env[n.b_in]; homogeneous = false)
    elseif n isa IRNonlinearSolve
        _newton!(it, n)
    else
        error("interpret: no rule for $(typeof(n))")
    end
    return nothing
end

function _run_face_metric!(it::_Interp, n::IRFaceMetric)
    env = it.env
    J, nref = env[n.J], env[n.n_ref_buf]
    detJs = zeros(_shape(it, n.detJ_s)); nphys = zeros(_shape(it, n.normal_phys))
    gradp = n.grad_phys === nothing ? nothing : zeros(_shape(it, n.grad_phys))
    dim = size(nref, 1)
    qref = (:face_Qr, :face_Qs, :face_Qt)
    _each_point(it, n.out_axes, n.axis_ranges, n.body_bindings) do loc
        f, lf = loc[:face_idx], Int(_ev(it, n.lf, loc))
        for q in axes(detJs, 2)
            if dim == 1
                detJs[f, q] = 1.0
                nphys[f, 1, q] = nref[1, lf] >= 0 ? 1.0 : -1.0
                continue
            end
            Ji = inv(J[f, :, :, q])
            nu = Ji' * nref[:, lf]
            nrm = norm(nu)
            detJs[f, q] = det(J[f, :, :, q]) * nrm
            nphys[f, :, q] = nrm > 0 ? nu ./ nrm : zero(nu)
            gradp === nothing && continue
            for d in 1:dim, i in axes(gradp, 3)
                gradp[f, d, i, q] = sum(Ji[k, d] * env[qref[k]][q, i, lf] for k in 1:dim)
            end
        end
    end
    env[n.detJ_s], env[n.normal_phys] = detJs, nphys
    gradp === nothing || (env[n.grad_phys] = gradp)
end

# Dense A = α_M·M + β_K·(K + face K), from the block element tensors and the
# expanded gather maps (volume 1-based, face 0-based).
function _assemble_operator(it::_Interp, sh::OperatorShape)
    env = it.env
    N = sh.components * sh.nnodes
    A = zeros(N, N)
    gm = env[:gather_map_vol]
    Ke = env[sh.K_element_tensor]
    for e in axes(Ke, 1), i in axes(Ke, 2), j in axes(Ke, 3)
        A[gm[i, e], gm[j, e]] += Ke[e, i, j]
    end
    for (bid, name) in sh.K_face_tensors
        Kf, fm = env[name], env[Symbol("gather_map_face_bid_", bid)]
        for f in axes(Kf, 1), i in axes(Kf, 2), j in axes(Kf, 3)
            A[fm[f, i] + 1, fm[f, j] + 1] += Kf[f, i, j]
        end
    end
    return A
end

function _assemble_rhs(it::_Interp, sh::RhsShape)
    env = it.env
    b = zeros(sh.components * sh.nnodes)
    if sh.b_element_tensor !== nothing
        be, gm = env[sh.b_element_tensor], env[:gather_map_vol]
        for e in axes(be, 1), i in axes(be, 2)
            b[gm[i, e]] += be[e, i]
        end
    end
    for (bid, name) in sh.b_face_tensors
        bf, fm = env[name], env[Symbol("gather_map_face_bid_", bid)]
        for f in axes(bf, 1), i in axes(bf, 2)
            b[fm[f, i] + 1] += bf[f, i]
        end
    end
    return b
end

# Dirichlet DOFs and values of an operator, in declaration order (a later
# condition wins at a shared node).
function _dirichlet(it::_Interp, sh::OperatorShape)
    dofs, vals = Int[], Float64[]
    for (_, bid, c, vbuf) in sh.dirichlet_bcs
        for (k, n) in enumerate(it.env[Symbol("bdry_nodes_bid_", bid)])
            push!(dofs, (c - 1) * sh.nnodes + n); push!(vals, it.env[vbuf][k])
        end
    end
    return dofs, vals
end
_dirichlet_dofs(it::_Interp, sh::OperatorShape) = first(_dirichlet(it, sh))

function _solve(it::_Interp, op, b; homogeneous::Bool)
    dofs, vals = _dirichlet(it, op.shape)
    x = zeros(length(b))
    for (d, v) in zip(dofs, vals)
        x[d] = homogeneous ? 0.0 : v
    end
    fixed = falses(length(b)); fixed[dofs] .= true
    free = findall(!, fixed)
    x[free] = op.A[free, free] \ (b[free] .- op.A[free, fixed] * x[fixed])
    return x
end

# Newton on the negated residual: δ solves J δ = r with homogeneous
# Dirichlet rows, from the initial iterate with the Dirichlet values imposed.
function _newton!(it::_Interp, n::IRNonlinearSolve)
    env, cfg = it.env, n.config
    u = copy(env[n.x0])
    r0 = Inf
    for k in 0:cfg.max_iter
        env[:u_iter] = u
        _run_body!(it, n.res_body)
        k == 0 && _run_body!(it, n.jac_body)            # the operator's Dirichlet rows
        op = it.ops[n.handle]
        dofs, vals = _dirichlet(it, op.shape)
        if k == 0
            u[dofs] = vals
            env[:u_iter] = u
            _run_body!(it, n.res_body)
        end
        r = copy(env[n.r_sym]); r[dofs] .= 0
        nr = norm(r)
        k == 0 && (r0 = nr)
        (nr <= cfg.atol || nr <= cfg.rtol * r0) && break
        k == cfg.max_iter && error("interpret: Newton did not converge (‖r‖ = $nr)")
        _run_body!(it, n.jac_body)
        u = u .+ cfg.damping .* _solve(it, it.ops[n.handle], r; homogeneous = true)
    end
    env[n.x_out] = u
end
