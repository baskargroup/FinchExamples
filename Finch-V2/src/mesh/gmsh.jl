#==============================================================================
mesh/gmsh.jl

Unstructured meshes through the Gmsh API (Gmsh.jl): any file Gmsh opens —
MSH 1, 2 or 4, ASCII or binary — or a `.geo` / CAD file, which Gmsh then
meshes with the settings it carries.

  elements     the top-dimensional elements, one kind per mesh (line, tri,
               quad, tet or hex). Higher-order Gmsh elements give their
               corner nodes only: the geometry is straight-sided.
  nodes        renumbered 1..n in tag order, keeping only the nodes the
               elements use. Gmsh tags are positive but need not be
               contiguous, and element tags run across all dimensions, so a
               tag is never used as an index.
  boundaries   one per physical group of dimension dim - 1, with the group's
               tag (what `ds(3)` and `boundary(u, 3, …)` mean) and its name
               made an identifier ("Bottom Wall" → :Bottom_Wall; an unnamed
               group is :tag3). Exterior faces in no group are `:untagged`.
  orientation  elements are reordered to a positive Jacobian where needed
               (Gmsh orients a surface mesh by its normal, so a planar mesh
               can come clockwise).
==============================================================================#

"""
    read_gmsh(path; refine = 0, verbose = false) -> (mesh::MeshData, info)

Read the mesh in `path` with the Gmsh API. A file without one (`.geo`,
CAD) is meshed first; `refine` then splits every element that many times
(`gmsh.model.mesh.refine`). `info` counts the elements reoriented
(`flipped`) and the exterior faces left out of every physical group
(`untagged`).
"""
function read_gmsh(path::AbstractString; refine::Integer = 0, verbose::Bool = false)
    isfile(path) || error("mesh: no such file: $path")
    owner = gmsh.isInitialized() == 0
    owner && gmsh.initialize(String[], false)
    try
        gmsh.option.setNumber("General.Terminal", verbose ? 1 : 0)
        gmsh.open(path)
        dim = Int(gmsh.model.getDimension())
        dim >= 1 || error("mesh: $path holds no geometry or mesh")
        # A .geo / CAD file is meshed here; a .msh without domain elements is
        # the missing-physical-group case, reported by _gmsh_mesh.
        isempty(gmsh.model.mesh.getElements(dim)[1]) && !endswith(lowercase(path), ".msh") &&
            gmsh.model.mesh.generate(dim)
        for _ in 1:refine
            gmsh.model.mesh.refine()
        end
        return _gmsh_mesh(path, dim)
    finally
        owner ? gmsh.finalize() : gmsh.model.remove()
    end
end

function _gmsh_mesh(path::AbstractString, dim::Int)
    types, etags, enodes = gmsh.model.mesh.getElements(dim)
    isempty(types) && error("mesh: $path has no $dim-D elements. Gmsh saves only the elements " *
        "of physical groups: add a Physical $(("Curve", "Surface", "Volume")[dim]) for the " *
        "domain, or save with Mesh.SaveAll = 1")
    length(types) == 1 || error("mesh: $path mixes element types " *
        "($(join((_gmsh_name(t) for t in types), ", "))); Finch takes one kind per mesh. " *
        "Gmsh can make it all quads (Mesh.RecombineAll = 1) or all hexes (Mesh.SubdivisionAlgorithm = 2)")
    kind = _gmsh_kind(path, types[1])
    conn = _corner_nodes(types[1], enodes[1])
    conn = conn[:, unique(i -> etags[1][i], eachindex(etags[1]))]   # an element listed twice (MSH2, two groups)

    ntags, coords, _ = gmsh.model.mesh.getNodes()
    X = reshape(coords, 3, :)
    at = _tag_index(ntags)
    used = sort!(unique(vec(conn)))
    newid = _tag_index(used)
    P = X[:, at.(used)]
    extent = maximum(maximum(P; dims = 2) .- minimum(P; dims = 2))
    flat = maximum(abs, P[dim+1:3, :] .- P[dim+1:3, 1]; init = 0.0)
    flat <= 1e-10 * extent || error("mesh: $path holds $dim-D elements only, spread over more " *
        "than $dim dimensions — most likely boundary elements whose domain was not saved. Gmsh " *
        "saves only the elements of physical groups: add a Physical " *
        "$(("Surface", "Volume")[min(dim, 2)]) for the domain, or save with Mesh.SaveAll = 1")

    m = MeshData(dim, length(used), size(conn, 2); nv_per_elem_max = size(conn, 1))
    m.nodes = P[1:dim, :]
    m.elements = newid.(conn)
    fill!(m.elem_kind, kind)
    flipped = orient_elements!(m)
    untagged = set_boundaries!(m, _gmsh_boundaries(dim, newid))
    untagged > 0 && @warn "mesh: $untagged exterior faces of $path are in no physical group; " *
                          "they form the boundary :untagged"
    return m, (flipped = flipped, untagged = untagged)
end

# The boundaries: one per physical group of dimension dim - 1, faces as
# lists of (renumbered) vertices.
function _gmsh_boundaries(dim::Int, newid)
    groups = Tuple{Int,Symbol,Vector{Vector{Int}}}[]
    for (d, tag) in gmsh.model.getPhysicalGroups(dim - 1)
        name = _boundary_name(gmsh.model.getPhysicalName(d, tag), tag)
        any(g -> g[2] == name, groups) && error("mesh: two physical groups are both named :$name " *
                                               "once made identifiers")
        faces = Vector{Int}[]
        for ent in gmsh.model.getEntitiesForPhysicalGroup(d, tag)
            types, _, fnodes = gmsh.model.mesh.getElements(d, ent)
            for (t, fn) in zip(types, fnodes), f in eachcol(_corner_nodes(t, fn))
                push!(faces, newid.(f))
            end
        end
        push!(groups, (Int(tag), name, faces))
    end
    return groups
end

# A physical name as an identifier, for `ds(name)`: each run of other
# characters becomes `_`, a leading digit gets one; unnamed is :tag<tag>.
function _boundary_name(raw::AbstractString, tag::Integer)
    s = strip(replace(raw, r"[^A-Za-z0-9_]+" => "_"), '_')
    isempty(s) && return Symbol("tag", tag)
    isdigit(s[1]) && (s = "_" * s)
    Base.isidentifier(s) || error("mesh: physical group $tag is named \"$raw\", which is a " *
                                  "Julia keyword; rename it")
    return Symbol(s)
end

function _gmsh_kind(path::AbstractString, t::Integer)
    name, edim, order, _, _, ncorner = gmsh.model.mesh.getElementProperties(t)
    kind = get(Dict((1, 2) => MESH_LINE, (2, 3) => MESH_TRI, (2, 4) => MESH_QUAD,
                    (3, 4) => MESH_TET, (3, 8) => MESH_HEX), (edim, ncorner), nothing)
    kind === nothing && error("mesh: $path has $name elements; Finch supports lines, " *
                              "triangles, quadrangles, tetrahedra and hexahedra")
    order > 1 && @warn "mesh: $path has order-$order $name elements; Finch uses their corner " *
                       "nodes (curved geometry is not supported yet)"
    return kind
end

_gmsh_name(t::Integer) = gmsh.model.mesh.getElementProperties(t)[1]

# Corner nodes (Gmsh lists them first) as a (corners, elements) matrix of tags.
function _corner_nodes(t::Integer, nodetags::AbstractVector)
    _, _, _, nnodes, _, ncorner = gmsh.model.mesh.getElementProperties(t)
    return reshape(nodetags, nnodes, :)[1:ncorner, :]
end

# tag → its position in `tags` (0 if absent): a dense table when the tags
# are dense enough, a Dict otherwise.
function _tag_index(tags::AbstractVector)
    isempty(tags) && return _ -> 0
    maxtag = Int(maximum(tags))
    if maxtag <= 4 * length(tags) + 64
        pos = zeros(Int, maxtag)
        pos[tags] = 1:length(tags)
        return t -> 0 < t <= maxtag ? pos[t] : 0
    end
    d = Dict{Int,Int}(Int(t) => i for (i, t) in enumerate(tags))
    return t -> get(d, Int(t), 0)
end
