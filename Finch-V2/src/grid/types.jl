#==============================================================================
grid/types.jl

`Grid` is the assembly-ready geometry: per-element high-order nodes, the
local-to-global map, and per-node boundary tags. Construction lives in
`build.jl`.
==============================================================================#

# Node-level element restriction (MFEM / libCEED style), independent of the
# number of components. E-vector position k = (i-1)·n + e for local node i
# of element (or boundary face) e, n elements (faces): `gather[k]` is the
# 1-based global node it reads; `offsets` / `indices` are the CSR transpose —
# for each global node, the E-positions accumulating into it:
#
#   scattered[n] = Σ_{p = offsets[n] .. offsets[n+1]-1} evec[indices[p+1]]
#
# `offsets` are 0-based counts (offsets[1] == 0), `indices` 1-based
# E-positions. Components are added per program (`DofMap`, fem/dofmap.jl).
struct ElemRestriction
    gather::Vector{Int}
    offsets::Vector{Int}
    indices::Vector{Int}
end
ElemRestriction() = ElemRestriction(Int[], Int[], Int[])

mutable struct Grid <: AbstractGrid
    dim::Int
    nnodes::Int
    nel::Int
    nodes::Matrix{Float64}            # (dim, nnodes) physical coords
    loc2glb::Matrix{Int}              # (Np, nel)   local index -> global node id (DOF)
    elem_refel::Vector{Int}           # one Refel index per element  (mixed-mesh)
    bdry_nodes::Vector{Vector{Int}}   # per-BID list of boundary node ids

    # Per-BID face list: (element id, local_face_id) pairs. Mirrors
    # `mesh.bdry_faces` but drops the unneeded vertex-id baggage and is
    # what face-integration kernels iterate over. Built in `build_grid`.
    bdry_face_list::Vector{Vector{Tuple{Int,Int}}}

    # Restriction maps of the element E-vector (n = nel; its gather is
    # loc2glb read in E-order) and of each boundary's face E-vector
    # (n = faces on that boundary; empty for boundaries without faces).
    restriction::ElemRestriction
    face_restriction::Vector{ElemRestriction}

    # Periodic meshes only (empty otherwise): the geometric nodes before
    # periodic identification, for output. A node on a periodic boundary has
    # one DOF but two (or more) geometric copies; `nodes` holds the copy
    # with the lowest geometric id.
    geo_nodes::Matrix{Float64}        # (dim, ngeo)
    loc2geo::Matrix{Int}              # (Np, nel)
    geo2dof::Vector{Int}              # (ngeo)
end

Grid(dim, nnodes, nel, Np, n_bids) = Grid(
    dim, nnodes, nel,
    zeros(Float64, dim, nnodes),
    zeros(Int, Np, nel),
    ones(Int, nel),
    [Int[] for _ in 1:n_bids],
    [Tuple{Int,Int}[] for _ in 1:n_bids],
    ElemRestriction(),
    [ElemRestriction() for _ in 1:n_bids],
    zeros(Float64, dim, 0), zeros(Int, 0, 0), Int[],
)

is_periodic(g::Grid) = !isempty(g.geo2dof)
# Geometric (output) view of the grid: identical to the DOF view unless periodic.
geo_nodes(g::Grid) = is_periodic(g) ? g.geo_nodes : g.nodes
loc2geo(g::Grid)   = is_periodic(g) ? g.loc2geo   : g.loc2glb

# Compact show — the default would dump every internal array (nodes,
# loc2glb, bid, bdry_nodes, …), which is fine for inspection but unhelpful
# when a Grid is captured by a closure that lands inside the lowered IR
# Expr in verbose mode. ~10k of `[1, 2, 3, …]` per line obscures structure
# more than it helps.
Base.show(io::IO, g::Grid) =
    print(io, "Grid(", g.dim, "D, nnodes=", g.nnodes, ", nel=", g.nel,
          ", nbids=", length(g.bdry_nodes), ")")
