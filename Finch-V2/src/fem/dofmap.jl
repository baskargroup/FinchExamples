#==============================================================================
fem/dofmap.jl

Degrees of freedom of a variable, and the restriction maps over them.

The exported restriction maps are node-level (`ElemRestriction`,
grid/types.jl). A program adds its components in its :geometry phase:
`restriction_maps_ir` expands the node-level maps (kernel inputs) into the
component-blocked maps the assembly and solver verbs read, so programs with
different component counts share one data set.
==============================================================================#

# A variable's DOFs on the shared node set: component c of node n is DOF
# (c-1)·nnodes + n (blocked layout).
struct DofMap
    nnodes::Int
    components::Int
end
ndofs(dm::DofMap) = dm.nnodes * dm.components

# The expanded maps, D = components, L = Np·n E-positions per component:
#   gather_map_vol[(c-1)·Np + i, e]        = (c-1)·nnodes + loc2glb[i, e]   (1-based)
#   scatter_vol_offsets[(c-1)·nnodes + n]  = (c-1)·L + starts[n],  last = D·L
#   scatter_vol_indices[(c-1)·L + p]       = (c-1)·L + indices[p] - 1       (0-based)
# and per boundary with `ds` terms the same over its faces, with the face
# gather 0-based: gather_map_face_bid_<b>[f, (c-1)·Np + i] = (c-1)·nnodes + node - 1.
# (`starts` are the CSR offsets without the trailing total, so every block
# reads its whole input — linalg cannot read an operand's prefix.)
# Returns the IR and the produced names.
function restriction_maps_ir(dm::DofMap, Np::Int, nel::Int, face_counts::AbstractDict{Int,Int})
    body, outs = IRNode[], Symbol[]
    D, nn = dm.components, dm.nnodes
    lits(v) = Any[IRLit(n) for n in v]
    # `out` from one block per component along `block_axis`, block c holding
    # `value(c)`; `tail` appends one literal element after the last block.
    function blocked!(out, axes, extents, block_axis, value; tail = nothing)
        total = copy(extents); total[block_axis] = D * extents[block_axis] + (tail === nothing ? 0 : 1)
        direct = D == 1 && tail === nothing
        direct || push!(body, IRAlloc(out, Int32, lits(total)))
        for c in 0:D-1
            slab = direct ? out : Symbol("__", out, "_", c)
            push!(body, IRGenericLoop(slab, axes, Dict{Symbol,Any}(zip(axes, lits(extents))),
                                      value(c), :assign; eltype = Int32))
            direct || push!(body, IRInsertBlock(out, slab,
                lits([k == block_axis ? c * extents[k] : 0 for k in eachindex(axes)]), lits(extents)))
        end
        if tail !== nothing
            slab = Symbol("__", out, "_end")
            push!(body, IRGenericLoop(slab, [:j], Dict{Symbol,Any}(:j => IRLit(1)), IRLit(tail),
                                      :assign; eltype = Int32))
            push!(body, IRInsertBlock(out, slab, Any[IRLit(D * extents[block_axis])], Any[IRLit(1)]))
        end
        push!(outs, out)
    end
    plus(ref, k) = k == 0 ? ref : IRCall(:+, ref, IRLit(k))
    csr!(offsets, indices, starts, src_indices, L) = begin
        blocked!(offsets, [:n], [nn], 1, c -> plus(IRRef(starts, :n), c * L); tail = D * L)
        blocked!(indices, [:p], [L], 1, c -> plus(IRRef(src_indices, :p), c * L - 1))
    end

    blocked!(:gather_map_vol, [:i, :e], [Np, nel], 1, c -> plus(IRRef(:grid_loc2glb, :i, :e), c * nn))
    csr!(:scatter_vol_offsets, :scatter_vol_indices, :node_scatter_starts, :node_scatter_indices,
         Np * nel)
    for bid in sort!(collect(keys(face_counts)))
        nf = face_counts[bid]
        blocked!(Symbol("gather_map_face_bid_", bid), [:f, :i], [nf, Np], 2,
                 c -> plus(IRRef(Symbol("face_nodes_bid_", bid), :f, :i), c * nn - 1))
        csr!(Symbol("scatter_face_offsets_bid_", bid), Symbol("scatter_face_indices_bid_", bid),
             Symbol("node_face_scatter_starts_bid_", bid), Symbol("node_face_scatter_indices_bid_", bid),
             Np * nf)
    end
    return body, outs
end
