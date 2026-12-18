#==============================================================================
mesh/simple.jl

Built-in uniform mesh generators on axis-aligned rectangular domains.

Line, quad and hex meshes are tensor-product grids; the tri and tet meshes
cut those cells into simplices.
==============================================================================#

"""
    build_line_mesh(; elsperdim, interval=(0.0,1.0))

1-D uniform mesh.
Boundaries: 1 = :xmin, 2 = :xmax.
"""
function build_line_mesh(; elsperdim::Int, interval::Tuple{<:Real,<:Real} = (0.0, 1.0))
    nel = elsperdim
    nx  = elsperdim + 1
    a, b = interval
    h = (b - a) / nel
    m = MeshData(1, nx, nel; nv_per_elem_max = 2)
    @inbounds for i in 1:nx
        m.nodes[1, i] = a + h * (i - 1)
    end
    @inbounds for e in 1:nel
        m.elements[1, e] = e
        m.elements[2, e] = e + 1
        m.nv_per_elem[e] = 2
        m.elem_kind[e]   = MESH_LINE
    end
    m.bdry_faces = [
        [BdryFace(1,    1, [1])],     # BID 1: left endpoint
        [BdryFace(nel,  2, [nx])],    # BID 2: right endpoint
    ]
    m.bdry_names = collect(BOX_BDRY_NAMES[1:2])
    m.bdry_tags  = collect(1:2)
    return m
end

"""
    build_quad_mesh(; elsperdim, interval=(0.0,1.0))

2-D uniform mesh of axis-aligned quadrilaterals on `[interval[1], interval[2]]^2`.
`elsperdim` may be an `Int` (same in both dirs) or a `Tuple{Int,Int}`.

Boundaries: 1 = :xmin, 2 = :xmax, 3 = :ymin, 4 = :ymax.
Element vertex order: counter-clockwise from bottom-left, matching `build_quad_refel`.
"""
function build_quad_mesh(; elsperdim, interval::Tuple{<:Real,<:Real} = (0.0, 1.0))
    nx, ny = _split_elsperdim(elsperdim, 2)
    a, b = interval
    hx = (b - a) / nx
    hy = (b - a) / ny
    nv  = (nx + 1) * (ny + 1)
    nel = nx * ny

    m = MeshData(2, nv, nel; nv_per_elem_max = 4)

    # Vertices on the regular grid.
    @inbounds for j in 0:ny, i in 0:nx
        vid = i + 1 + (nx + 1) * j
        m.nodes[1, vid] = a + hx * i
        m.nodes[2, vid] = a + hy * j
    end

    # Element connectivity (CCW from bottom-left).
    @inbounds for j in 0:ny-1, i in 0:nx-1
        eid = i + 1 + nx * j
        v00 = i + 1 + (nx + 1) * j
        v10 = i + 2 + (nx + 1) * j
        v11 = i + 2 + (nx + 1) * (j + 1)
        v01 = i + 1 + (nx + 1) * (j + 1)
        m.elements[1, eid] = v00
        m.elements[2, eid] = v10
        m.elements[3, eid] = v11
        m.elements[4, eid] = v01
        m.nv_per_elem[eid] = 4
        m.elem_kind[eid]   = MESH_QUAD
    end

    # Boundary faces (each face = 2 vertices in 2D; local_face index follows
    # local-vertex pair traversal — 1 = bottom, 2 = right, 3 = top, 4 = left).
    m.bdry_faces = [BdryFace[] for _ in 1:4]
    @inbounds for j in 0:ny-1, i in 0:nx-1
        eid = i + 1 + nx * j
        v00 = i + 1 + (nx + 1) * j
        v10 = i + 2 + (nx + 1) * j
        v11 = i + 2 + (nx + 1) * (j + 1)
        v01 = i + 1 + (nx + 1) * (j + 1)
        if i == 0
            push!(m.bdry_faces[1], BdryFace(eid, 4, [v00, v01]))   # x_min
        end
        if i == nx - 1
            push!(m.bdry_faces[2], BdryFace(eid, 2, [v10, v11]))   # x_max
        end
        if j == 0
            push!(m.bdry_faces[3], BdryFace(eid, 1, [v00, v10]))   # y_min
        end
        if j == ny - 1
            push!(m.bdry_faces[4], BdryFace(eid, 3, [v01, v11]))   # y_max
        end
    end
    m.bdry_names = collect(BOX_BDRY_NAMES[1:4])
    m.bdry_tags  = collect(1:4)
    return m
end

"""
    build_hex_mesh(; elsperdim, interval=(0.0,1.0))

3-D uniform hex mesh. Element vertex order matches `build_hex_refel`.

Boundaries: 1 = :xmin, 2 = :xmax, 3 = :ymin, 4 = :ymax, 5 = :zmin, 6 = :zmax.
"""
function build_hex_mesh(; elsperdim, interval::Tuple{<:Real,<:Real} = (0.0, 1.0))
    nx, ny, nz = _split_elsperdim(elsperdim, 3)
    a, b = interval
    hx = (b - a) / nx
    hy = (b - a) / ny
    hz = (b - a) / nz
    sx = nx + 1; sy = ny + 1; sz = nz + 1
    nv  = sx * sy * sz
    nel = nx * ny * nz

    m = MeshData(3, nv, nel; nv_per_elem_max = 8)

    @inline vid(i, j, k) = i + 1 + sx*j + sx*sy*k

    @inbounds for k in 0:nz, j in 0:ny, i in 0:nx
        v = vid(i, j, k)
        m.nodes[1, v] = a + hx * i
        m.nodes[2, v] = a + hy * j
        m.nodes[3, v] = a + hz * k
    end

    @inbounds for k in 0:nz-1, j in 0:ny-1, i in 0:nx-1
        eid = i + 1 + nx*j + nx*ny*k
        m.elements[1, eid] = vid(i,   j,   k  )
        m.elements[2, eid] = vid(i+1, j,   k  )
        m.elements[3, eid] = vid(i+1, j+1, k  )
        m.elements[4, eid] = vid(i,   j+1, k  )
        m.elements[5, eid] = vid(i,   j,   k+1)
        m.elements[6, eid] = vid(i+1, j,   k+1)
        m.elements[7, eid] = vid(i+1, j+1, k+1)
        m.elements[8, eid] = vid(i,   j+1, k+1)
        m.nv_per_elem[eid] = 8
        m.elem_kind[eid]   = MESH_HEX
    end

    # Boundary faces (each face = 4 vertices in 3D).
    m.bdry_faces = [BdryFace[] for _ in 1:6]
    @inbounds for k in 0:nz-1, j in 0:ny-1, i in 0:nx-1
        eid = i + 1 + nx*j + nx*ny*k
        v(s, t, u) = vid(i + s, j + t, k + u)
        if i == 0
            push!(m.bdry_faces[1], BdryFace(eid, 4, [v(0,0,0), v(0,1,0), v(0,1,1), v(0,0,1)]))
        end
        if i == nx - 1
            push!(m.bdry_faces[2], BdryFace(eid, 2, [v(1,0,0), v(1,1,0), v(1,1,1), v(1,0,1)]))
        end
        if j == 0
            push!(m.bdry_faces[3], BdryFace(eid, 1, [v(0,0,0), v(1,0,0), v(1,0,1), v(0,0,1)]))
        end
        if j == ny - 1
            push!(m.bdry_faces[4], BdryFace(eid, 3, [v(0,1,0), v(1,1,0), v(1,1,1), v(0,1,1)]))
        end
        if k == 0
            push!(m.bdry_faces[5], BdryFace(eid, 5, [v(0,0,0), v(1,0,0), v(1,1,0), v(0,1,0)]))
        end
        if k == nz - 1
            push!(m.bdry_faces[6], BdryFace(eid, 6, [v(0,0,1), v(1,0,1), v(1,1,1), v(0,1,1)]))
        end
    end
    m.bdry_names = collect(BOX_BDRY_NAMES[1:6])
    m.bdry_tags  = collect(1:6)
    return m
end

"""
    build_tri_mesh(; elsperdim, interval=(0.0,1.0))

2-D triangle mesh: the quad mesh with every cell cut along its diagonal from
the bottom-left corner. Boundaries as for quads.
"""
build_tri_mesh(; kw...) = _split_cells(build_quad_mesh(; kw...), MESH_TRI, ((1, 2, 3), (1, 3, 4)))

"""
    build_tet_mesh(; elsperdim, interval=(0.0,1.0))

3-D tetrahedral mesh: the hex mesh with every cell cut into six tets around
its diagonal from vertex 1 to vertex 7 (Kuhn's subdivision — conforming,
since every cell is cut the same way). Boundaries as for hexes.
"""
build_tet_mesh(; kw...) = _split_cells(build_hex_mesh(; kw...), MESH_TET,
    ((1, 2, 3, 7), (1, 2, 6, 7), (1, 4, 3, 7), (1, 4, 8, 7), (1, 5, 6, 7), (1, 5, 8, 7)))

# Cut every cell of a box mesh into simplices (`pieces`: the cell's local
# vertices for each). A piece's face is on a boundary when its vertices lie
# on one of the cell's boundary faces.
function _split_cells(p::MeshData, kind::MeshKind, pieces)
    nc, nv = length(pieces), length(first(pieces))
    m = MeshData(p.dim, p.nx, p.nel * nc; nv_per_elem_max = nv)
    m.nodes = p.nodes
    for e in 1:p.nel, (c, piece) in enumerate(pieces)
        m.elements[:, (e - 1) * nc + c] = p.elements[collect(piece), e]
    end
    fill!(m.elem_kind, kind)
    orient_elements!(m)
    fv = face_vertices(kind)
    m.bdry_faces = [BdryFace[] for _ in p.bdry_faces]
    for (bid, faces) in enumerate(p.bdry_faces), cf in faces, c in 1:nc
        e = (cf.element - 1) * nc + c
        for (lf, f) in enumerate(fv)
            verts = m.elements[f, e]
            all(in(cf.verts), verts) && push!(m.bdry_faces[bid], BdryFace(e, lf, verts))
        end
    end
    m.bdry_names, m.bdry_tags = copy(p.bdry_names), copy(p.bdry_tags)
    return m
end

# Accept a single integer or a tuple for `elsperdim`.
_split_elsperdim(n::Integer, dim::Int) = ntuple(_ -> Int(n), dim)
function _split_elsperdim(t::Tuple, dim::Int)
    length(t) == dim || error("elsperdim must have $dim entries; got $(length(t))")
    return ntuple(i -> Int(t[i]), dim)
end
