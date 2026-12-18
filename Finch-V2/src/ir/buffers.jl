#==============================================================================
ir/buffers.jl

Typed buffer declarations. After lowering, `declare_buffers!` gives every
tensor a program reads or produces a `BufferDecl` (ir/types.jl):
  • kernel inputs — mesh, refel tables, restriction maps, boundary lists,
    fields — from the shared data layout (output/export_data.jl);
  • produced tensors — from the node that produces them (its output axes
    and element type; IRAlloc buffers start zeroed).
The same walk checks every read: the buffer is declared, visible (a kernel
input, an output of an earlier phase, or produced earlier in the same
phase — Newton sub-bodies are scopes of their own), and indexed with its
rank. Backends take shapes and element types from `prog.buffers`.
==============================================================================#

function ProgramDims(ctx::FinchContext, prog::IRProgram)
    r, g = ctx.refels[1], ctx.grid
    info = prog.info
    nfaces = (r.Nq_face == 0 || r.Np == 0) ? 0 : length(r.face_Q) ÷ (r.Nq_face * r.Np)
    return ProgramDims(r.dim, g.nel, g.nnodes, ctx.mesh.nx, r.Np, r.Nq, r.Nv,
                       r.Nq_face, nfaces, info.components,
                       Dict{Int,Int}(info.shape.face_counts),
                       Dict{Int,Int}(bid => length(n) for (bid, n) in enumerate(g.bdry_nodes)))
end

# Static extent of an IR axis range (a size symbol, literal, face count, or
# arithmetic on those).
function axis_size(d::ProgramDims, r)
    r isa Integer         && return Int(r)
    r isa IRLit           && return Int(r.val)
    r isa IRSym           && return axis_size(d, r.name)
    r isa IRBdryFaceCount && return get(d.face_counts, r.bid, 0)
    if r isa Symbol
        r === :dim        && return d.dim
        r === :nel        && return d.nel
        r === :nnodes     && return d.nnodes
        r === :Np         && return d.Np
        r === :Nq         && return d.Nq
        r === :Nv         && return d.Nv
        r === :Nq_face    && return d.Nq_face
        r === :nfaces     && return d.nfaces
        r === :components && return d.components
    elseif r isa IRCall
        sizes = Int[axis_size(d, a) for a in r.args]
        r.callee === :* && return prod(sizes)
        r.callee === :+ && return sum(sizes)
        r.callee === :- && return length(sizes) == 1 ? -sizes[1] : sizes[1] - sizes[2]
    end
    error("axis_size: unresolvable extent $r ($(typeof(r)))")
end

_axis(d::ProgramDims, r) =
    Axis(r isa Symbol ? r : r isa IRSym ? r.name :
         r isa IRBdryFaceCount ? Symbol("nfaces_bid_", r.bid) : :_, axis_size(d, r))

function _declare!(bufs::Dict{Symbol,BufferDecl}, b::BufferDecl)
    old = get(bufs, b.name, nothing)
    if old !== nothing
        (old.eltype === b.eltype && buffer_shape(old) == buffer_shape(b)) ||
            error("buffer :$(b.name) declared as $(old.eltype)$(buffer_shape(old)) " *
                  "and as $(b.eltype)$(buffer_shape(b))")
        return old
    end
    bufs[b.name] = b
end

# Kernel inputs, in the data layout `output/export_data.jl` writes; the
# restriction maps are node-level (programs expand them, fem/dofmap.jl).
function _declare_inputs!(bufs, d::ProgramDims, ctx::FinchContext, prog::IRProgram)
    inp(name, T, axes...) = _declare!(bufs, BufferDecl(name, T, collect(Axis, axes), :none, :input))
    A = Axis
    inp(:mesh_nodes,           Float64, A(:dim, d.dim), A(:nx, d.nx))
    inp(:mesh_elements,        Int32,   A(:Nv, d.Nv), A(:nel, d.nel))
    inp(:grid_loc2glb,         Int32,   A(:Np, d.Np), A(:nel, d.nel))
    inp(:node_scatter_starts,  Int32,   A(:nnodes, d.nnodes))
    inp(:node_scatter_indices, Int32,   A(:_, d.Np * d.nel))
    inp(:grid_nodes,           Float64, A(:dim, d.dim), A(:nnodes, d.nnodes))
    for q in (:Q, :Qr, :Qs, :Qt)[1:d.dim + 1]
        inp(q, Float64, A(:Nq, d.Nq), A(:Np, d.Np))
    end
    :Qhess in prog.inputs &&
        inp(:Qhess, Float64, A(:dim, d.dim), A(:dim, d.dim), A(:Nq, d.Nq), A(:Np, d.Np))
    inp(:vN,       Float64, A(:Nq, d.Nq), A(:Nv, d.Nv))
    inp(:vNgrad,   Float64, A(:dim, d.dim), A(:Nq, d.Nq), A(:Nv, d.Nv))
    inp(:qweights, Float64, A(:Nq, d.Nq))

    face_bids = face_all_bids(prog.info.shape)
    if !isempty(face_bids)
        for q in (:face_Q, :face_Qr, :face_Qs, :face_Qt)[1:d.dim + 1]
            inp(q, Float64, A(:Nq_face, d.Nq_face), A(:Np, d.Np), A(:nfaces, d.nfaces))
        end
        inp(:face_qweights,   Float64, A(:Nq_face, d.Nq_face))
        inp(:face_vN,         Float64, A(:Nq_face, d.Nq_face), A(:Nv, d.Nv), A(:nfaces, d.nfaces))
        inp(:face_vNgrad,     Float64, A(:dim, d.dim), A(:Nq_face, d.Nq_face), A(:Nv, d.Nv),
                                       A(:nfaces, d.nfaces))
        inp(:face_normal_ref, Float64, A(:dim, d.dim), A(:nfaces, d.nfaces))
        for bid in face_bids
            nf = A(Symbol("nfaces_bid_", bid), d.face_counts[bid])
            inp(Symbol("bdry_face_list_", bid),                 Int32, A(:_, 2), nf)
            inp(Symbol("face_nodes_bid_", bid),                 Int32, nf, A(:Np, d.Np))
            inp(Symbol("node_face_scatter_starts_bid_", bid),  Int32, A(:nnodes, d.nnodes))
            inp(Symbol("node_face_scatter_indices_bid_", bid), Int32, A(:_, d.Np * nf.size))
        end
    end

    for bid in _program_dirichlet_bids(prog)
        inp(Symbol("bdry_nodes_bid_", bid), Int32, A(:_, d.bdry_nodes[bid]))
    end
    for f in program_fields(prog)
        inp(_field_vec(f), Float64, A(:_, field_components(ctx, f) * d.nnodes))
    end
    for (f, k) in prog.info.history
        inp(_hist_vec(f, k), Float64, A(:_, field_components(ctx, f) * d.nnodes))
    end
end

function _program_dirichlet_bids(prog::IRProgram)
    bids = Int[]
    for ph in prog.phases, n in ir_nodes(ph.body)
        n isa IRAssembleOperator || continue
        for b in dirichlet_bids(n.shape)
            b in bids || push!(bids, b)
        end
    end
    return bids
end

"""
    declare_buffers!(prog::IRProgram, ctx::FinchContext; shared) -> prog

Declare every buffer of a lowered program and check every read (see the
file header); the buffers in `prog.info.shared` are inputs declared as in
`shared` (the program computing them). Errors name the phase and the buffer.
"""
function declare_buffers!(prog::IRProgram, ctx::FinchContext;
                          shared::AbstractDict{Symbol,BufferDecl} = Dict{Symbol,BufferDecl}())
    d = ProgramDims(ctx, prog)
    prog.dims = d
    bufs = prog.buffers
    empty!(bufs)
    _declare_inputs!(bufs, d, ctx, prog)
    for name in prog.info.shared
        b = get(shared, name, nothing)
        b === nothing && error("program :$(prog.name) reads shared :$name, which no program provides")
        _declare!(bufs, BufferDecl(b.name, b.eltype, b.axes, :none, :input))
    end
    inputs = Set(b.name for b in values(bufs))
    st = (prog = prog, d = d, bufs = bufs, handles = Dict{Symbol,OperatorShape}())
    exported = Set{Symbol}()
    for ph in prog.phases
        visible = union(inputs, exported)
        _check_body!(st, ph.body, visible, ph.name)
        for o in ph.outputs
            (o in visible || haskey(st.handles, o)) ||
                error("phase :$(ph.name) lists output :$o, which it never produces")
        end
        union!(exported, ph.outputs)
    end
    return prog
end

function _check_body!(st, body, visible::Set{Symbol}, where::Symbol)
    for node in body
        _check_node!(st, node, visible, where)
    end
end

_vec_decl(name::Symbol, n::Int) = BufferDecl(name, Float64, [Axis(:_, n)], :none, :temp)

function _produce!(st, visible, b::BufferDecl)
    _declare!(st.bufs, b)
    push!(visible, b.name)
end

function _check_node!(st, node::IRNode, visible::Set{Symbol}, where::Symbol)
    d = st.d
    need(name) = name in visible ||
        error("phase :$where reads :$name, which is not an input, an output of an " *
              "earlier phase, or produced before it in this phase")
    reads(x, locals = Set{Symbol}()) = _check_reads(st, x, visible, locals, where)
    if node isa IRComment
    elseif node isa IRGenericLoop
        locals = union(Set(keys(node.axis_ranges)), Set(first.(node.body_bindings)))
        foreach(p -> reads(p.second, locals), node.body_bindings)
        for inp in node.ins
            need(inp.name)
            _check_rank(st, inp.name, length(inp.idx), where)
            foreach(i -> reads(i, locals), inp.idx)
        end
        _check_args(node, where)
        node.op === :accumulate && node.init === :no_init && need(node.name)
        _produce!(st, visible, BufferDecl(node.name, node.eltype,
            Axis[_axis(d, node.axis_ranges[a]) for a in node.out_axes], :none, :temp))
    elseif node isa IRGather
        locals = union(Set(keys(node.axis_ranges)), Set(first.(node.body_bindings)))
        foreach(p -> reads(p.second, locals), node.body_bindings)
        need(node.src)
        _check_rank(st, node.src, length(node.src_axes), where)
        foreach(a -> reads(a, locals), node.src_axes)
        _produce!(st, visible, BufferDecl(node.name, st.bufs[node.src].eltype,
            Axis[_axis(d, node.axis_ranges[a]) for a in node.out_axes], :none, :temp))
    elseif node isa IRDetInvPerQpt
        need(node.J)
        outer = Axis[_axis(d, node.axis_ranges[a]) for a in node.out_axes]
        _produce!(st, visible, BufferDecl(node.detJ, Float64, [outer; Axis(:Nq, d.Nq)], :none, :temp))
        _produce!(st, visible, BufferDecl(node.Jinv, Float64,
            [outer; Axis(:dim, d.dim); Axis(:dim, d.dim); Axis(:Nq, d.Nq)], :none, :temp))
    elseif node isa IRFaceMetric
        locals = union(Set(node.out_axes), Set(first.(node.body_bindings)))
        foreach(p -> reads(p.second, locals), node.body_bindings)
        need(node.J); need(node.n_ref_buf)
        outer = Axis[_axis(d, node.axis_ranges[a]) for a in node.out_axes]
        nq = Axis(:Nq_face, d.Nq_face)
        _produce!(st, visible, BufferDecl(node.detJ_s, Float64, [outer; nq], :none, :temp))
        _produce!(st, visible, BufferDecl(node.normal_phys, Float64,
            [outer; Axis(:dim, d.dim); nq], :none, :temp))
        node.grad_phys === nothing || _produce!(st, visible, BufferDecl(node.grad_phys, Float64,
            [outer; Axis(:dim, d.dim); Axis(:Np, d.Np); nq], :none, :temp))
    elseif node isa IRAlloc
        _produce!(st, visible, BufferDecl(node.name, node.T,
            Axis[_axis(d, x) for x in node.dims], :zero, :temp))
    elseif node isa IRInsertBlock
        need(node.src); need(node.dst)
        _check_rank(st, node.src, length(node.src_dims), where)
        _check_rank(st, node.dst, length(node.dst_offsets), where)
    elseif node isa IRReturn
        foreach(reads, node.vals)
    elseif node isa IRAssembleOperator
        sh = node.shape
        need(sh.K_element_tensor)
        foreach(((_, t),) -> need(t), sh.K_face_tensors)
        st.handles[node.handle] = sh
        push!(visible, node.handle)
    elseif node isa IRAssembleRHS
        sh = node.shape
        sh.b_element_tensor === nothing || need(sh.b_element_tensor)
        foreach(((_, t),) -> need(t), sh.b_face_tensors)
        _produce!(st, visible, _vec_decl(node.b_out, sh.components * sh.nnodes))
    elseif node isa IRMatVecOperator
        need(node.handle); need(node.x_in)
        sh = st.handles[node.handle]
        _produce!(st, visible, _vec_decl(node.y_out, sh.components * sh.nnodes))
    elseif node isa IRSolveOperator
        need(node.handle); need(node.b_in)
        sh = st.handles[node.handle]
        foreach(((_, _, _, v),) -> need(v), sh.dirichlet_bcs)     # the values it imposes
        _produce!(st, visible, _vec_decl(node.x_out, sh.components * sh.nnodes))
    elseif node isa IRVecAxpby
        need(node.x); need(node.y)
    elseif node isa IRVecSum
        need(node.x)
        _produce!(st, visible, BufferDecl(node.name, Float64, Axis[], :none, :temp))
    elseif node isa IRNonlinearSolve
        need(node.x0)
        n = d.components * d.nnodes
        # Each sub-body sees the iterate and what is visible here; what it
        # produces stays inside it.
        for (sub, produced) in ((node.jac_body, node.handle), (node.res_body, node.r_sym))
            inner = union(visible, Set([:u_iter]))
            _declare!(st.bufs, _vec_decl(:u_iter, n))
            _check_body!(st, sub, inner, where)
            produced in inner || haskey(st.handles, produced) ||
                error("phase :$where: Newton sub-body never produces :$produced")
        end
        foreach(((_, _, _, v),) -> need(v), st.handles[node.handle].dirichlet_bcs)
        _produce!(st, visible, _vec_decl(node.x_out, n))
    else
        error("declare_buffers!: no rule for $(typeof(node))")
    end
    return nothing
end

# Check the buffer reads inside an IR value tree. `locals` are iteration
# axes and body bindings in scope (scalars, not buffers).
function _check_reads(st, x, visible, locals, where)
    if x isa IRRef
        if !(isempty(x.idx) && x.name in locals)
            x.name in visible ||
                error("phase :$where reads :$(x.name), which is not an input, an output " *
                      "of an earlier phase, or produced before it in this phase")
            _check_rank(st, x.name, length(x.idx), where)
        end
        foreach(i -> _check_reads(st, i, visible, locals, where), x.idx)
    elseif x isa IRCall
        foreach(a -> _check_reads(st, a, visible, locals, where), x.args)
    elseif x isa IRFnCall
        foreach(a -> _check_reads(st, a, visible, locals, where), x.args)
    end
    return nothing
end

# A generic-loop body reads buffers only through its inputs.
function _check_args(node::IRGenericLoop, where)
    walk(x) = x isa IRArg ? (1 <= x.k <= length(node.ins) ||
                             error("phase :$where: :$(node.name) reads input $(x.k) of $(length(node.ins))")) :
              x isa IRRef ? error("phase :$where: :$(node.name)'s body reads :$(x.name) directly, not as an input") :
              x isa IRCall || x isa IRFnCall ? foreach(walk, x.args) : nothing
    walk(node.body)
end

function _check_rank(st, name::Symbol, n::Int, where)
    b = st.bufs[name]
    length(b.axes) == n ||
        error("phase :$where indexes :$name (rank $(length(b.axes))) with $n indices")
end
