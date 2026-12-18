#==============================================================================
refel/lattice.jl

The order-N node lattice of each element kind: where every local node of a
reference element sits, as integers. It fixes the local node order of the
reference elements and gives the grid builder a purely topological way to
number shared nodes (see `vertex_weights` and grid/build.jl).
==============================================================================#

"""
    node_lattice(kind, N) -> Matrix{Int}   (dim, Np)

Integer lattice position of each local node, in local node order (r fastest):

    line / quad / hex   (a, b, c) ∈ 0:N per axis
    tri / tet           (i, j, k) ≥ 0 with i + j + k ≤ N

Tensor nodes sit at the LGL points of each axis; simplex nodes at the
warp & blend points of the same lattice (refel/simplex.jl).
"""
function node_lattice(kind::MeshKind, N::Int)
    dim = kind_dim(kind)
    pts = kind == MESH_TRI ? [(i, j) for j in 0:N for i in 0:N-j] :
          kind == MESH_TET ? [(i, j, k) for k in 0:N for j in 0:N-k for i in 0:N-j-k] :
          dim == 1         ? [(a,) for a in 0:N] :
          dim == 2         ? [(a, b) for b in 0:N for a in 0:N] :
                             [(a, b, c) for c in 0:N for b in 0:N for a in 0:N]
    return [p[d] for d in 1:dim, p in pts]
end

"""
    vertex_weights(kind, N) -> Matrix{Int}   (Nv, Np)

The lattice analogue of the vertex shape functions: `W[v, i]` is

    tensor   Π_d (vertex v on the -1 side of axis d ? N - a_d : a_d)
    simplex  the barycentric index of node i at vertex v (N - Σ lattice, then the lattice)

`W[v, i] > 0` exactly for the vertices of the smallest entity (vertex,
edge, face, element) whose closure holds node i. Within that entity the
weights pin the node down whatever way an element orients the entity, so
a shared node is the same `(global vertex, weight)` set from every
element that touches it — what the grid builder numbers nodes by.
"""
function vertex_weights(kind::MeshKind, N::Int)
    L = node_lattice(kind, N)
    V = ref_vertices(kind)
    dim, Np = size(L)
    Nv = size(V, 2)
    W = zeros(Int, Nv, Np)
    for i in 1:Np
        if is_simplex(kind)
            W[1, i] = N - sum(L[:, i])
            W[2:end, i] = L[:, i]
        else
            for v in 1:Nv
                W[v, i] = prod(V[d, v] < 0 ? N - L[d, i] : L[d, i] for d in 1:dim)
            end
        end
    end
    return W
end

"""
    face_node_ids(kind, N) -> Vector{Vector{Int}}

Local nodes on each local face (ascending): the nodes whose weight is zero
at every vertex off the face.
"""
function face_node_ids(kind::MeshKind, N::Int)
    W = vertex_weights(kind, N)
    return [[i for i in axes(W, 2) if all(v -> v in fv || W[v, i] == 0, axes(W, 1))]
            for fv in face_vertices(kind)]
end
