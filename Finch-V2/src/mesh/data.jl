#==============================================================================
mesh/data.jl

Raw mesh data — vertices, element connectivity, boundary tags. The Grid
module turns this into the assembly-ready Grid (with high-order LGL
nodes inside each element).

Boundaries are stored in order (BIDs 1, 2, … internally), and each has a
name and an integer tag; either picks it out wherever a boundary is named
(`boundary(u, :xmin, …)`, `ds(xmin)`, `ds(1)`). Built-in box meshes tag
them 1, 2, … in this order:
  1-D:  :xmin, :xmax
  2-D:  :xmin, :xmax, :ymin, :ymax
  3-D:  :xmin, :xmax, :ymin, :ymax, :zmin, :zmax
An imported Gmsh mesh takes the physical group's tag and name.

Each BID stores the *vertex set* of its faces (not just the face id) so
the grid builder can match up high-order LGL nodes that fall on those
faces and tag them as boundary nodes.
==============================================================================#

"""
A single boundary face, identified by its vertex ids.
"""
struct BdryFace
    element::Int        # owning element
    local_face::Int     # local face index in the element
    verts::Vector{Int}  # mesh-vertex ids forming this face (size 1, 2, 4, or 3)
end

"""
Boundary `b` is identified with boundary `a`: a point `x` on `b` is the
point `x - shift` on `a`. The mesh itself is untouched; the grid builder
merges the matching DOFs (see `build_grid`).
"""
struct PeriodicPair
    a::Int
    b::Int
    shift::Vector{Float64}
end

mutable struct MeshData <: AbstractMeshData
    dim::Int
    nx::Int                              # number of mesh vertices
    nel::Int                             # number of mesh elements
    nodes::Matrix{Float64}               # (dim, nx)
    elements::Matrix{Int}                # (nv_per_elem_max, nel)
    nv_per_elem::Vector{Int}             # vertex count per element
    elem_kind::Vector{MeshKind}
    bdry_faces::Vector{Vector{BdryFace}} # per BID: list of faces on that boundary
    bdry_names::Vector{Symbol}           # per BID name (:xmin, …)
    bdry_tags::Vector{Int}               # per BID tag: integer boundary references mean these
    periodic::Vector{PeriodicPair}
end

MeshData(dim, nx, nel; nv_per_elem_max = 2) = MeshData(
    dim, nx, nel,
    zeros(Float64, dim, nx),
    zeros(Int, nv_per_elem_max, nel),
    fill(nv_per_elem_max, nel),
    fill(MESH_LINE, nel),
    Vector{Vector{BdryFace}}(),
    Symbol[],
    Int[],
    PeriodicPair[],
)

const BOX_BDRY_NAMES = (:xmin, :xmax, :ymin, :ymax, :zmin, :zmax)

# The BID of a boundary given by its tag or its name.
function bdry_id(m::MeshData, b::Integer)
    i = findfirst(==(b), m.bdry_tags)
    i === nothing && error("boundary $b: this mesh's boundary tags are " *
                           join(("$t (:$n)" for (t, n) in zip(m.bdry_tags, m.bdry_names)), ", "))
    return i
end
function bdry_id(m::MeshData, b::Symbol)
    i = findfirst(==(b), m.bdry_names)
    i === nothing && error("unknown boundary :$b — this mesh has " *
                           join((":$n" for n in m.bdry_names), ", "))
    return i
end

is_periodic_bid(m::MeshData, bid::Int) = any(p -> bid == p.a || bid == p.b, m.periodic)
