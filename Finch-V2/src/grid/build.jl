#==============================================================================
grid/build.jl

Build a CG-FEM Grid from a (MeshData + Refel) pair, for any element kind.

 1. Number the nodes by mesh entity. Each node of the order-N lattice
    belongs to one entity — a vertex, an edge, a face or the element
    interior (`vertex_weights`, refel/lattice.jl). A vertex node takes its
    mesh vertex, an interior node is new, and an edge or face node is
    found by its key: the entity's global vertex ids in ascending order
    with the node's lattice weight at each. Every element sharing the
    entity builds the same key, however it orients the entity, so shared
    nodes are found without comparing coordinates (deal.II, MFEM and
    DOLFINx number DOFs by entity too). Nodes are numbered in the order the
    element loop first meets them.
 2. Place every node with each element's vertex map and check that the
    elements sharing a node put it in the same place. On a conforming mesh
    they do; a mismatch means hanging nodes or wrongly connected elements.
 3. Check the Jacobian is positive at every quadrature point: an inverted
    or wrongly ordered element would integrate with the wrong sign.
 4. Boundary nodes: the local nodes on each boundary face (`face_node_ids`).
 5. Periodic meshes: merge the nodes matched across each periodic pair
    into one DOF. Only the DOF map (`loc2glb`) changes; geometry is still
    computed per element from the mesh vertices, so it stays correct.
==============================================================================#

"""
    build_grid(ctx, mesh, refel)

Returns a fully populated `Grid`. Sets `ctx.grid` and registers `refel`
in `ctx.refels`.
"""
function build_grid(ctx::FinchContext, mesh::MeshData, refel::Refel)
    @assert mesh.dim == refel.dim "mesh dim $(mesh.dim) != refel dim $(refel.dim)"
    all(==(refel.kind), mesh.elem_kind) ||
        error("build_grid: the mesh mixes element kinds; Finch takes one kind per mesh")
    dim, nel, Np = mesh.dim, mesh.nel, refel.Np
    nbids = length(mesh.bdry_faces)

    loc2glb, ngeo = _number_nodes(mesh, refel)
    geo = _place_nodes(mesh, refel, loc2glb, ngeo)
    _check_jacobians(mesh, refel)
    bdry_geo = _boundary_nodes(mesh, refel, loc2glb, ngeo)

    # Periodic identification — DOF map and boundary lists in DOF ids.
    if isempty(mesh.periodic)
        g = Grid(dim, ngeo, nel, Np, nbids)
        g.nodes, g.loc2glb, g.bdry_nodes = geo, loc2glb, bdry_geo
    else
        geo2dof = _periodic_dof_map(geo, bdry_geo, mesh)
        ndof = maximum(geo2dof)
        rep  = zeros(Int, ndof)                 # lowest geometric id per DOF
        for n in ngeo:-1:1; rep[geo2dof[n]] = n; end
        g = Grid(dim, ndof, nel, Np, nbids)
        g.nodes   = geo[:, rep]
        g.loc2glb = geo2dof[loc2glb]
        g.geo_nodes, g.loc2geo, g.geo2dof = geo, loc2glb, geo2dof
        g.bdry_nodes = [is_periodic_bid(mesh, b) ? Int[] : unique!(geo2dof[l])
                        for (b, l) in enumerate(bdry_geo)]
    end
    fill!(g.elem_refel, 1)

    # Per-BID list of (element, local_face) pairs — mesh.bdry_faces minus
    # the vertex ids. Periodic boundaries are interior now and get none.
    @inbounds for bid in 1:nbids
        is_periodic_bid(mesh, bid) && continue
        for face in mesh.bdry_faces[bid]
            push!(g.bdry_face_list[bid], (face.element, face.local_face))
        end
    end

    # MFEM-style restriction maps (gather is loc2glb itself; the CSR
    # scatter transposes are what kernels consume for race-free parallel
    # accumulation).
    _build_restriction_maps!(g)

    ctx.grid = g
    push!(ctx.refels, refel)
    return g
end

# Stage 1: global node of every local node, and the node count.
function _number_nodes(mesh::MeshData, refel::Refel)
    W = vertex_weights(refel.kind, refel.N)
    Nv, Np = size(W)
    support = [findall(>(0), W[:, i]) for i in 1:Np]
    vertex_node = zeros(Int, mesh.nx)
    shared = Dict{NTuple{8,Int},Int}()
    buf = Tuple{Int,Int}[]
    loc2glb = zeros(Int, Np, mesh.nel)
    n = 0
    @inbounds for e in 1:mesh.nel, i in 1:Np
        s = support[i]
        loc2glb[i, e] = if length(s) == 1
            v = mesh.elements[s[1], e]
            vertex_node[v] == 0 ? (vertex_node[v] = (n += 1)) : vertex_node[v]
        elseif length(s) == Nv
            n += 1
        else
            key = _entity_key(mesh.elements, e, s, W, i, buf)
            id = get(shared, key, 0)
            id == 0 ? (shared[key] = (n += 1)) : id
        end
    end
    return loc2glb, n
end

# Key of an edge or face node: the entity's global vertex ids, ascending,
# then the node's lattice weight at each; zero-padded (an entity has at
# most four vertices).
function _entity_key(elements, e, s, W, i, buf::Vector{Tuple{Int,Int}})
    empty!(buf)
    for v in s
        push!(buf, (elements[v, e], W[v, i]))
    end
    sort!(buf)
    k = length(buf)
    return ntuple(j -> j <= k ? buf[j][1] : (4 < j <= 4 + k ? buf[j - 4][2] : 0), Val(8))
end

# Stage 2: node coordinates from the elements' vertex maps; the elements
# sharing a node must agree on where it is.
function _place_nodes(mesh::MeshData, refel::Refel, loc2glb::Matrix{Int}, n::Int)
    dim, Np = refel.dim, refel.Np
    shape = [vertex_shape(refel.kind, refel.nodes[:, i])[1] for i in 1:Np]
    X = zeros(dim, n)
    placed = falses(n)
    worst, worst_e = 0.0, 0
    @inbounds for e in 1:mesh.nel, i in 1:Np
        g, Ni = loc2glb[i, e], shape[i]
        for d in 1:dim
            x = Ni[1] * mesh.nodes[d, mesh.elements[1, e]]
            for v in 2:length(Ni)
                x += Ni[v] * mesh.nodes[d, mesh.elements[v, e]]
            end
            if !placed[g]
                X[d, g] = x
            elseif abs(x - X[d, g]) > worst
                worst, worst_e = abs(x - X[d, g]), e
            end
        end
        placed[g] = true
    end
    extent = maximum(maximum(mesh.nodes; dims = 2) .- minimum(mesh.nodes; dims = 2))
    worst <= 1e-9 * extent || error("build_grid: the mesh is not conforming — element $worst_e " *
        "places a node it shares with a neighbour $worst away from where the neighbour " *
        "puts it (hanging nodes or mismatched faces are not supported)")
    return X
end

# Stage 3: a positive Jacobian determinant at every volume quadrature point.
function _check_jacobians(mesh::MeshData, refel::Refel)
    dim, Nv = refel.dim, refel.Nv
    J = zeros(dim, dim)
    @inbounds for e in 1:mesh.nel, q in 1:refel.Nq
        fill!(J, 0.0)
        for v in 1:Nv, k in 1:dim, d in 1:dim
            J[d, k] += mesh.nodes[d, mesh.elements[v, e]] * refel.vNgrad[k, q, v]
        end
        dJ = _det(J)
        dJ > 0 || error("build_grid: element $e has a non-positive Jacobian ($dJ) — it is " *
                        "inverted, degenerate, or its vertices are out of order")
    end
end

# Stage 4: per-BID boundary nodes (geometric ids), in face order.
function _boundary_nodes(mesh::MeshData, refel::Refel, loc2glb::Matrix{Int}, n::Int)
    on_face = face_node_ids(refel.kind, refel.N)
    out = [Int[] for _ in mesh.bdry_faces]
    seen = falses(n)
    for (bid, faces) in enumerate(mesh.bdry_faces)
        list = out[bid]
        for face in faces, i in on_face[face.local_face]
            g = loc2glb[i, face.element]
            seen[g] || (seen[g] = true; push!(list, g))
        end
        seen[list] .= false
    end
    return out
end

# CSR transpose of a gather map: for each global node n, the list of
# E-vector positions that read (and therefore accumulate into) n.
# `gmap[k]` is the 1-based global node of E-position k; returns
# (offsets, indices) with `offsets` 0-based counts (offsets[1] == 0) and
# `indices` 1-based E-positions, grouped by node in ascending k order.
function _csr_transpose(gmap::AbstractVector{Int}, nnodes::Int)
    counts = zeros(Int, nnodes)
    @inbounds for k in eachindex(gmap)
        counts[gmap[k]] += 1
    end
    offsets = zeros(Int, nnodes + 1)
    @inbounds for n in 1:nnodes
        offsets[n + 1] = offsets[n] + counts[n]
    end
    cursor  = copy(offsets)
    indices = zeros(Int, length(gmap))
    @inbounds for k in eachindex(gmap)
        n = gmap[k]
        cursor[n] += 1
        indices[cursor[n]] = k
    end
    return offsets, indices
end

# Populate the node-level restriction maps (see `ElemRestriction`). The
# E-vector order — (n, Np) column-major, k = (i-1)·n + e — matches the MLIR
# `tensor.collapse_shape` order of the reversed-shape tensors, so one set of
# maps serves both backends.
function _build_restriction_maps!(g::Grid)
    Np, nel = size(g.loc2glb)
    restriction(elems) = begin
        n = length(elems)
        gather = Vector{Int}(undef, Np * n)
        @inbounds for i in 1:Np, (k, e) in enumerate(elems)
            gather[(i - 1) * n + k] = g.loc2glb[i, e]
        end
        ElemRestriction(gather, _csr_transpose(gather, g.nnodes)...)
    end
    g.restriction = restriction(1:nel)
    for (bid, faces) in enumerate(g.bdry_face_list)
        g.face_restriction[bid] = restriction(Int[e for (e, _) in faces])
    end
    return g
end

# Rounded-coordinate hash key. Meshes we generate are deterministic, so
# rounding to a fixed-precision integer avoids hashing Float64s directly.
_coord_key(x, dim) = ntuple(d -> d <= dim ? round(Int64, x[d] * 1e10) : 0, 3)

# DOF id per geometric node. For each periodic pair, every node on side b is
# matched by hash to the node on side a at `x - shift`; matched nodes are
# merged with union-find, so corners and edges shared by several pairs close
# up transitively. DOFs are numbered in geometric order. O(boundary nodes).
function _periodic_dof_map(geo::Matrix{Float64}, bdry::Vector{Vector{Int}}, mesh::MeshData)
    dim, n = size(geo)
    parent = collect(1:n)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    names(p) = ":$(mesh.bdry_names[p.a]) / :$(mesh.bdry_names[p.b])"
    for p in mesh.periodic
        A, B = bdry[p.a], bdry[p.b]
        length(A) == length(B) || error("periodic $(names(p)): the two sides have " *
            "$(length(A)) and $(length(B)) nodes — the meshes on them must match")
        side_a = Dict{NTuple{3,Int64},Int}()
        sizehint!(side_a, length(A))
        for a in A; side_a[_coord_key(view(geo, :, a), dim)] = a; end
        for b in B
            x = ntuple(d -> geo[d, b] - p.shift[d], dim)
            a = _match_node(side_a, geo, x, dim)
            a == 0 && error("periodic $(names(p)): no node on :$(mesh.bdry_names[p.a]) " *
                            "matches $(geo[:, b]) shifted by $(p.shift)")
            ra, rb = root(a), root(b)
            ra == rb || (parent[max(ra, rb)] = min(ra, rb))
        end
    end
    dof = zeros(Int, n)
    k = 0
    for i in 1:n
        r = root(i)
        dof[i] = r == i ? (k += 1) : dof[r]     # r < i: already numbered
    end
    return dof
end

# Node at `x` in a key → id table, or 0. Falls back to the neighbouring keys
# when rounding put the shifted coordinate in the next bucket.
function _match_node(table, geo, x, dim)
    k = _coord_key(x, dim)
    a = get(table, k, 0)
    a != 0 && return a
    for off in Iterators.product(ntuple(d -> d <= dim ? (-1:1) : (0:0), 3)...)
        a = get(table, k .+ off, 0)
        a != 0 && all(d -> abs(geo[d, a] - x[d]) < 1e-9, 1:dim) && return a
    end
    return 0
end
