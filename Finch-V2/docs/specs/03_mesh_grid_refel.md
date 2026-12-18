# Modules: `mesh`, `refel`, `grid`

## `mesh` — raw geometry

Files: `src/mesh/data.jl` (MeshData), `src/mesh/kinds.jl` (element-kind
topology), `src/mesh/elements.jl` (orientation, boundary-face matching),
`src/mesh/simple.jl` (box meshes), `src/mesh/gmsh.jl` (Gmsh import).

```julia
struct BdryFace
    element::Int          # owning element id
    local_face::Int       # 1..nfaces inside that element (face_vertices numbering)
    verts::Vector{Int}    # mesh-vertex ids of the face
end

mutable struct MeshData
    dim::Int
    nx::Int                                 # mesh vertex count
    nel::Int                                # element count
    nodes::Matrix{Float64}                  # (dim, nx)
    elements::Matrix{Int}                   # (max_nv_per_elem, nel)
    nv_per_elem::Vector{Int}                # vertex count per element
    elem_kind::Vector{MeshKind}             # MESH_LINE / QUAD / TRI / HEX / TET
    bdry_faces::Vector{Vector{BdryFace}}    # per BID: list of faces
    bdry_names::Vector{Symbol}              # per BID: :xmin, :Airfoil, …
    bdry_tags::Vector{Int}                  # per BID: the integer that names it
    periodic::Vector{PeriodicPair}          # (a, b, shift): x on b ≡ x − shift on a
end
```

### Element kinds (`kinds.jl`)

One table — `ref_vertices(kind)`, `face_vertices(kind)`,
`vertex_shape(kind, ξ)` — serves the box meshes, the importer, the
reference elements and the grid builder, so the local face numbering
cannot drift between them.

| kind | reference element | local faces |
|---|---|---|
| line | [-1, 1] | 1: r = −1, 2: r = +1 |
| quad | [-1, 1]², vertices CCW from (−1, −1) | 1: s = −1, 2: r = +1, 3: s = +1, 4: r = −1 |
| hex | [-1, 1]³, bottom CCW then top (VTK order) | 1: s = −1, 2: r = +1, 3: s = +1, 4: r = −1, 5: t = −1, 6: t = +1 |
| tri | (−1,−1), (1,−1), (−1,1) | 1: s = −1, 2: r + s = 0, 3: r = −1 |
| tet | (−1,−1,−1), (1,−1,−1), (−1,1,−1), (−1,−1,1) | 1: t = −1, 2: s = −1, 3: r + s + t = −1, 4: r = −1 |

The vertex orders are Gmsh's (and VTK's) for the same element types, so
imported connectivity needs no permutation.

### Box meshes

```julia
mesh(MESH_LINE | MESH_QUAD | MESH_TRI | MESH_HEX | MESH_TET;
     elsperdim, interval = (0.0, 1.0), periodic = nothing)
```

Tensor grids of lines, quads and hexes; triangles cut each quad along its
diagonal from the bottom-left corner, tets cut each hex into six around
its 1–7 diagonal (Kuhn's subdivision, conforming because every cell is cut
the same way). Boundaries are tagged and named in order:

| dim | tags = names |
|---|---|
| 1 | 1 = :xmin, 2 = :xmax |
| 2 | 1 = :xmin, 2 = :xmax, 3 = :ymin, 4 = :ymax |
| 3 | … 5 = :zmin, 6 = :zmax |

### Gmsh import (`gmsh.jl`)

```julia
mesh("file.msh"; refine = 0)      # any MSH version, ASCII or binary
mesh("file.geo")                  # Gmsh meshes it with the settings it carries
```

Through the Gmsh API (Gmsh.jl, a hard dependency). The rules:

- **One element kind per mesh** (line, tri, quad, tet, hex); a mixed mesh
  is an error that suggests `Mesh.RecombineAll` / `Mesh.SubdivisionAlgorithm`.
  Higher-order Gmsh elements give their corner nodes only — the geometry
  is straight-sided (curved geometry, with its own order separate from the
  solution's as in deal.II / MFEM / DOLFINx, is a later step).
- **Nodes** are renumbered 1..n in tag order, keeping only those the
  elements use: Gmsh tags are positive but need not be contiguous, and
  element tags run across all dimensions, so a tag is never an index. A
  2-D mesh must lie in a plane z = const (z is dropped).
- **Boundaries**: one per physical group of dimension dim − 1. Its tag is
  the integer (`ds(3)`, `boundary(u, 3, …)`), its name the symbol — made an
  identifier, each run of other characters becoming `_` ("Bottom Wall" →
  `:Bottom_Wall`; an unnamed group is `:tag3`). Boundary elements are
  matched to element faces by vertex set (`set_boundaries!`). Exterior
  faces in no group form `:untagged` (tag −1, with a warning), so a bare
  `ds` still covers them; a group face between two elements (an interior
  boundary) or one that is no element face is an error.
- **Orientation**: elements with a negative Jacobian at their centre are
  reordered by the reference reflection r ↔ s (`orient_elements!`). Gmsh
  orients a surface mesh by its normal, so a planar mesh can arrive
  clockwise (the 2-D NACA test mesh has 111,104 of 129,580 quads that
  way); Gmsh's own `getJacobians` reports |det| for 2-D elements and
  cannot find them.
- `refine = k` splits every element k times (`gmsh.model.mesh.refine`) —
  convergence studies on one mesh file.
- Imported meshes cannot be periodic.

Integer boundary references always mean tags; `bdry_id(mesh, b)` resolves a
tag or a name to the BID (the position in `bdry_faces`), with an error
listing the valid ones.

### Periodic meshes

`mesh(kind; …, periodic = :x | (:x, :y) | :xmin => :xmax | …)` records
`PeriodicPair`s on a box mesh; an axis means its min/max pair. The shift
between the sides comes from their face planes, which must be opposite
and parallel. The mesh itself is not changed: periodicity is applied to
the DOF map when the grid is built (below), so every element keeps its
own vertex coordinates and its geometry stays correct. Periodic
boundaries are interior from then on — `boundary(…)` and `ds(…)` on them
are errors, and bare `ds` skips them.

This is the MFEM / Firedrake / legacy-FEniCS approach (topological
identification), not a constraint matrix: the system just has fewer
unknowns, and no solver, kernel or backend needs to know. Affine jumps,
rotations or non-matching meshes would need constraints instead.

## `refel` — reference element

Files: `src/refel/types.jl` (Refel, `build_refel(kind, N)`),
`src/refel/jacobi.jl` (LGL, Lagrange), `src/refel/lattice.jl` (node
lattice), `src/refel/line.jl`, `quad.jl`, `hex.jl`, `simplex.jl` (tri, tet).

```julia
mutable struct Refel
    dim::Int
    N::Int                              # solution polynomial order
    Np::Int                             # solution nodes per element
    Nq::Int                             # quad points per element
    nfaces::Int
    kind::MeshKind

    nodes::Matrix{Float64}              # (dim, Np)  reference coords
    qnodes::Matrix{Float64}             # (dim, Nq)
    qweights::Vector{Float64}
    Q::Matrix{Float64}                  # (Nq, Np)  shape values at qpts
    Qr, Qs, Qt::Matrix{Float64}         # (Nq, Np)  ∂φ/∂r, ∂φ/∂s, ∂φ/∂t
    Qhess::Array{Float64,4}             # (dim, dim, Nq, Np)  ∂²φ/∂r_k∂r_l

    # Vertex (linear / multilinear) basis at the same qpts — the geometric
    # map. Decoupled from the solution basis, so curved geometry can come
    # later as a data change: the kernels take Nv as a size.
    Nv::Int
    vN::Matrix{Float64}                 # (Nq, Nv)
    vNgrad::Array{Float64,3}            # (dim, Nq, Nv) ∂N_v/∂r_d

    # Face quadrature, one rule for every face.
    Nq_face::Int
    face_qweights::Vector{Float64}      # (Nq_face,) weights on the parameter face
    face_qnodes::Array{Float64,3}       # (dim, Nq_face, nfaces)
    face_Q, face_Qr, face_Qs, face_Qt   # (Nq_face, Np, nfaces)
    face_vN::Array{Float64,3}           # (Nq_face, Nv, nfaces)
    face_vNgrad::Array{Float64,4}       # (dim, Nq_face, Nv, nfaces)
    face_normal_ref::Matrix{Float64}    # (dim, nfaces) outward normal, length = face / parameter-face size
end
```

### Node lattice (`lattice.jl`)

`node_lattice(kind, N)` gives every local node an integer position, which
fixes the local node order (r fastest):

| kind | lattice | nodes at |
|---|---|---|
| line / quad / hex | (a, b, c) ∈ 0:N per axis | LGL points per axis |
| tri / tet | (i, j, k) ≥ 0, i + j + k ≤ N | warp & blend points |

`vertex_weights(kind, N)` is its analogue of the vertex shape functions
(tensor: Π_d (N − a_d or a_d); simplex: the barycentric index). `W[v, i] > 0`
exactly for the vertices of the smallest entity — vertex, edge, face or
element — holding node i, and within the entity the weights identify the
node whatever way an element orients it. The grid builder numbers nodes by
it; `face_node_ids` (the nodes on each local face) and the VTK sub-cells
come from the same lattice.

### Tensor elements (line, quad, hex)

Tensor-product Lagrange on LGL nodes with N + 1 Gauss–Legendre points per
axis. LGL nodes and Gauss quadrature come from `FastGaussQuadrature.jl`.

### Simplices (tri, tet — `simplex.jl`)

- **Nodes**: Warburton's warp & blend points (Hesthaven & Warburton,
  *Nodal Discontinuous Galerkin Methods*, §6.1, §10.2) with the
  interpolation-optimised α. Edge nodes are the exact LGL points (a shared
  edge has the same nodes as a quad's), and barycentric coordinates the
  lattice says are zero are set to exactly 0. Lebesgue constants match H&W
  (tri 2.11 / 2.66 / 3.12 / 3.70 / 4.27 at N = 3..7).
- **Basis**: Lagrange through the orthonormal Proriol–Koornwinder–Dubiner
  basis ψ and its Vandermonde matrix, φ = ψ V⁻¹. Second derivatives use
  D_l = V_l V⁻¹ at the nodes (exact, ∂φ/∂r_l has degree < N + 1).
- **Quadrature**: collapsed-coordinate Gauss–Jacobi (Stroud conical
  product), N + 1 points per direction — exact to degree 2N + 1, like the
  tensor rules. Faces use the same rule one dimension down.
- **Face measure**: every face shares one rule on its parameter face
  ([-1, 1] or the reference triangle); the slanted face is √2 (tri) or √3
  (tet) larger, and `face_normal_ref` carries that ratio as its length.
  The face metric takes |J⁻ᵀ n_ref| as the area factor and normalises the
  normal, so this costs nothing in the kernels.
- Off-face entries of `face_Q` are exactly zero (set, since the nodal basis
  comes from a matrix inverse); the face kernels rely on it.

## `grid` — physical mesh + connectivity

Files: `src/grid/types.jl`, `src/grid/build.jl`.

```julia
mutable struct Grid
    dim::Int
    nnodes::Int
    nel::Int
    nodes::Matrix{Float64}            # (dim, nnodes) DOF-node coords
    loc2glb::Matrix{Int}              # (Np, nel)   DOF map
    elem_refel::Vector{Int}           # one Refel index per element  (mixed-mesh hook)
    bdry_nodes::Vector{Vector{Int}}   # per-BID list of boundary node ids
    bdry_face_list::Vector{Vector{Tuple{Int,Int}}}
                                      # per-BID list of (element, local_face)
                                      # — what face-integration loops iterate
    # MFEM-style restriction maps (node-level; see _build_restriction_maps!):
    restriction::ElemRestriction                # elements: gather + CSR transpose
    face_restriction::Vector{ElemRestriction}   # per BID: its faces' elements
    # periodic only (empty otherwise) — the geometric view, for output:
    geo_nodes::Matrix{Float64}        # (dim, ngeo) every node, before identification
    loc2geo::Matrix{Int}              # (Np, nel)
    geo2dof::Vector{Int}              # (ngeo)
end
```

On a periodic grid `nnodes` counts DOFs: a seam node has one DOF but two
or more geometric copies, and `nodes` holds the copy with the lowest
geometric id (Dirichlet values and ICs are evaluated there). VTK output
builds its cells on `geo_nodes`/`loc2geo` and reads values through
`geo2dof`, so no cell wraps across the domain; `geo_nodes(g)` and
`loc2geo(g)` fall back to the DOF view on non-periodic grids, and the
export writes the three arrays only when they exist.

The restriction maps are what generated kernels consume for
gather/scatter — the volume *gather* map is loc2glb read in E-order, and
the scatter arrays are its CSR transpose enabling race-free parallel
accumulation. They carry no components; each program expands them for its
own (`DofMap`, fem/dofmap.jl). See `docs/specs/06_data_export.md`.

### Build algorithm (any element kind)

`build_grid(ctx, mesh, refel)`:

1. **Number the nodes by mesh entity.** A vertex node takes its mesh
   vertex; an interior node is new; an edge or face node is found by its
   key — the entity's global vertex ids in ascending order with the
   node's lattice weight at each (`vertex_weights`). Every element sharing
   the entity builds the same key, so no coordinates are compared (deal.II,
   MFEM and DOLFINx number DOFs by entity too). Nodes are numbered in the
   order the element loop first meets them; on the box meshes this is
   bit-for-bit the numbering of the coordinate hash it replaced, which
   could split a shared node at order ≥ 3 when rounding put two copies in
   different buckets.
2. **Place** every node with each element's vertex map and check that the
   elements sharing a node agree to 1e-9 of the domain size — otherwise
   the mesh is non-conforming (hanging nodes, mismatched faces): an error.
3. **Check the Jacobian** is positive at every quadrature point (an error
   names the element). The Julia target also checks at run time; the MLIR
   one does not, so this is the guard for both.
4. **Boundary nodes**: the local nodes on each boundary face
   (`face_node_ids`), in face order — topological, any face orientation.
5. **Periodic** (box meshes): for each pair, hash side a's nodes, look up
   each side-b node at `x − shift` (falling back to the neighbouring hash
   cells if rounding moved it), and merge matches with union-find, so
   corners and edges shared by several pairs close up transitively. DOFs
   are numbered in geometric order; boundary lists are mapped to DOFs and
   deduplicated (MLIR's Dirichlet scatter needs unique indices). Unequal
   node counts or an unmatched node are errors.

Physical gradients use `Jinv`, which holds J⁻ᵀ: ∂φ/∂x_d = Σ_k Jinv[d, k]
∂φ/∂r_k (`lower_fem_to_linalg.jl`). Until 2026-12-04 this read Jinv[k, d] —
right only for a symmetric J, which every axis-aligned box cell has, so the
triangles were the first elements to show it.

## Index width

Index data (connectivity, gather/scatter maps, boundary lists) is exported
and emitted as 32-bit: it holds node / DOF ids and element-vector
positions, which stay below 2³¹ until the element matrices alone would
need about a terabyte; the export errors if a value does not fit. IREE
indexes larger tensors itself: verified on 3.12 with Finch's flags, CPU and
CUDA, a 3.0e9-entry i32 tensor (12 GB, past 2³² bytes) and a 32 × 32 × 2.2M
f64 element-matrix-shaped tensor (2.25e9 entries) with an element-matvec
reduction, values exact at indices across 2³¹ (`tmp/i64/big.mlir`).
