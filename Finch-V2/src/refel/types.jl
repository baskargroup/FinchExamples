#==============================================================================
refel/types.jl

Reference element. Carries shape-function values and derivatives at
quadrature points so the assembly inner loop is just a few BLAS-style
multiplies.

Layout:
  - Solution basis: `Np` Lagrange functions on LGL nodes.
  - Quadrature:    `Nq` Gauss-Legendre points (tensor-product in 2/3-D for
                   quad/hex; specialised rules for tri/tet later).
  - Vertex basis:  `Nv` (bi/tri-)linear shape functions at the same Nq quad
                   points; used by `geometric_factors` to build the Jacobian
                   from the element's vertex coordinates. Decoupling vertex
                   geometry from the solution basis is what lets us mix
                   isoparametric (curved) and sub-parametric (linear)
                   elements later without rewriting the assembler.
==============================================================================#

mutable struct Refel <: AbstractRefel
    dim::Int
    N::Int                            # solution polynomial order
    Np::Int                           # solution nodes per element
    Nq::Int                           # quadrature points
    nfaces::Int
    kind::MeshKind

    # Solution basis
    nodes::Matrix{Float64}            # (dim, Np)  reference coords
    qnodes::Matrix{Float64}           # (dim, Nq)
    qweights::Vector{Float64}
    Q::Matrix{Float64}                # (Nq, Np)  shape values at qpts
    Qr::Matrix{Float64}               # (Nq, Np)  ∂φ/∂r at qpts
    Qs::Matrix{Float64}               # (Nq, Np)  ∂φ/∂s at qpts (empty in 1D)
    Qt::Matrix{Float64}               # (Nq, Np)  ∂φ/∂t at qpts (empty in 1D/2D)
    Qhess::Array{Float64,4}           # (dim, dim, Nq, Np)  ∂²φ/∂r_k∂r_l at qpts

    # Vertex basis (for geometric factors)
    Nv::Int                           # number of vertices  (2|3|4|8 ...)
    vN::Matrix{Float64}               # (Nq, Nv)  vertex shape values at qpts
    vNgrad::Array{Float64,3}          # (dim, Nq, Nv) vertex shape gradients

    # Face quadrature data — used by Neumann/Robin/Flux BC face integration
    # and (later) by DG flux loops. For tensor-product refels all faces
    # share the same number of face qpts: Nq_face = (N+1)^(dim-1) in 2D/3D,
    # or 1 in 1D.
    Nq_face::Int
    face_qweights::Vector{Float64}                   # (Nq_face,)  weights on the *reference* face
    face_qnodes::Array{Float64,3}                    # (dim, Nq_face, nfaces) ref coords of face qpts
    face_Q::Array{Float64,3}                         # (Nq_face, Np, nfaces) φ_i at face qpts
    face_Qr::Array{Float64,3}                        # (Nq_face, Np, nfaces) ∂φ/∂r at face qpts
    face_Qs::Array{Float64,3}                        # (Nq_face, Np, nfaces) ∂φ/∂s
    face_Qt::Array{Float64,3}                        # (Nq_face, Np, nfaces) ∂φ/∂t
    face_vN::Array{Float64,3}                        # (Nq_face, Nv, nfaces) vertex shapes at face qpts
    face_vNgrad::Array{Float64,4}                    # (dim, Nq_face, Nv, nfaces)
    face_normal_ref::Matrix{Float64}                 # (dim, nfaces) outward unit normal in ref coords
end

# Compact show — the default would dump every shape-function matrix (Q,
# Qr, Qs, Qt, vN, vNgrad, face_*), which is fine for inspection but
# unhelpful when a Refel is captured by a closure that lands inside the
# lowered IR Expr in verbose mode.
Base.show(io::IO, r::Refel) =
    print(io, "Refel(", r.kind, ", dim=", r.dim, ", N=", r.N,
          ", Np=", r.Np, ", Nq=", r.Nq,
          ", Nv=", r.Nv, ", nfaces=", r.nfaces,
          ", Nq_face=", r.Nq_face, ")")

"""
    build_refel(kind, N)

The order-N reference element of an element kind.
"""
build_refel(kind::MeshKind, N::Int) =
    kind == MESH_LINE ? build_line_refel(N) :
    kind == MESH_QUAD ? build_quad_refel(N) :
    kind == MESH_HEX  ? build_hex_refel(N)  :
    kind == MESH_TRI  ? build_tri_refel(N)  : build_tet_refel(N)
