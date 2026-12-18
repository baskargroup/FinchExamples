#==============================================================================
mesh/kinds.jl

Topology of each element kind on its reference element: the vertex
coordinates, the vertices of each local face, and the vertex (linear or
multilinear) shape functions. The mesh builders, the Gmsh importer, the
reference elements and the grid builder all read this one table, so the
local face numbering cannot drift between them.

    line  [-1, 1]
    quad  [-1, 1]²   vertices counter-clockwise from (-1, -1)
    hex   [-1, 1]³   bottom face counter-clockwise, then the top (VTK order)
    tri   (-1, -1), (1, -1), (-1, 1)
    tet   (-1, -1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)

The vertex orders are also Gmsh's (and VTK's) for the same element types,
so imported connectivity needs no permutation.
==============================================================================#

kind_dim(k::MeshKind) = k == MESH_LINE ? 1 : (k == MESH_QUAD || k == MESH_TRI) ? 2 : 3
is_simplex(k::MeshKind) = k == MESH_TRI || k == MESH_TET

"""
    ref_vertices(kind) -> Matrix{Float64}   (dim, Nv)

Vertex coordinates of the reference element, in local vertex order.
"""
function ref_vertices(k::MeshKind)
    k == MESH_LINE && return [-1.0 1.0]
    k == MESH_QUAD && return [-1.0  1.0 1.0 -1.0;
                              -1.0 -1.0 1.0  1.0]
    k == MESH_TRI  && return [-1.0  1.0 -1.0;
                              -1.0 -1.0  1.0]
    k == MESH_HEX  && return [-1.0  1.0 1.0 -1.0 -1.0  1.0 1.0 -1.0;
                              -1.0 -1.0 1.0  1.0 -1.0 -1.0 1.0  1.0;
                              -1.0 -1.0 -1.0 -1.0 1.0 1.0 1.0 1.0]
    return [-1.0  1.0 -1.0 -1.0;          # MESH_TET
            -1.0 -1.0  1.0 -1.0;
            -1.0 -1.0 -1.0  1.0]
end

nvertices(k::MeshKind) = size(ref_vertices(k), 2)

"""
    face_vertices(kind) -> Vector{Vector{Int}}

Local vertices of each local face. The face numbering is the one the
reference elements use for their face quadrature:

    line  1: r = -1   2: r = +1
    quad  1: s = -1   2: r = +1   3: s = +1   4: r = -1
    hex   1: s = -1   2: r = +1   3: s = +1   4: r = -1   5: t = -1   6: t = +1
    tri   1: s = -1   2: r + s = 0               3: r = -1
    tet   1: t = -1   2: s = -1   3: r + s + t = -1   4: r = -1
"""
function face_vertices(k::MeshKind)
    k == MESH_LINE && return [[1], [2]]
    k == MESH_QUAD && return [[1, 2], [2, 3], [4, 3], [1, 4]]
    k == MESH_TRI  && return [[1, 2], [2, 3], [1, 3]]
    k == MESH_HEX  && return [[1, 2, 6, 5], [2, 3, 7, 6], [4, 3, 7, 8], [1, 4, 8, 5],
                              [1, 2, 3, 4], [5, 6, 7, 8]]
    return [[1, 2, 3], [1, 2, 4], [2, 3, 4], [1, 3, 4]]   # MESH_TET
end

"""
    vertex_shape(kind, ξ) -> (N, dN)

The vertex shape functions at the reference point `ξ`: `N[v]` and their
gradients `dN[d, v]`. Multilinear for line/quad/hex, barycentric for
tri/tet. The products are written in the order the reference elements
form them, so a grid node mapped here lands bit-for-bit where it did
before this table existed.
"""
function vertex_shape(k::MeshKind, ξ::AbstractVector{<:Real})
    if is_simplex(k)
        dim = kind_dim(k)
        λ1 = dim == 2 ? -(ξ[1] + ξ[2]) / 2 : -(1 + ξ[1] + ξ[2] + ξ[3]) / 2
        N  = [λ1; [(1 + ξ[d]) / 2 for d in 1:dim]]
        dN = zeros(dim, dim + 1)
        for d in 1:dim
            dN[d, 1] = -0.5
            dN[d, d + 1] = 0.5
        end
        return N, dN
    end
    V = ref_vertices(k)
    dim, Nv = size(V)
    scale = (0.5, 0.25, 0.125)[dim]
    N = zeros(Nv); dN = zeros(dim, Nv)
    for v in 1:Nv
        f = ntuple(d -> 1 + V[d, v] * ξ[d], dim)
        N[v] = foldl(*, f; init = scale)
        for d in 1:dim
            dN[d, v] = foldl(*, ntuple(m -> m == d ? V[m, v] : f[m], dim); init = scale)
        end
    end
    return N, dN
end
