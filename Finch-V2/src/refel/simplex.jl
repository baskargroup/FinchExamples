#==============================================================================
refel/simplex.jl

Triangle and tetrahedron reference elements of order N ≥ 1 (vertices and
faces in mesh/kinds.jl):

  nodes       Warburton's warp & blend points (Hesthaven & Warburton, Nodal
              Discontinuous Galerkin Methods, 2008, §6.1 and §10.2) on the
              lattice of refel/lattice.jl. Edge nodes are set to the exact LGL
              points, so a shared edge has the same nodes as a quad's edge.
  basis       Lagrange on those nodes through the orthonormal
              Proriol–Koornwinder–Dubiner (PKD) basis ψ: φ = ψ V⁻¹ with the
              Vandermonde matrix V[m, n] = ψ_n(node m).
  quadrature  collapsed-coordinate Gauss–Jacobi (Stroud conical product),
              N + 1 points per direction: exact to degree 2N + 1, as the
              N + 1 Gauss points per axis of quad/hex are.
  faces       the same rule one dimension down: Gauss–Legendre on triangle
              edges, the collapsed triangle rule on tet faces.

Face measure. Every face uses one rule, whose weights are those of the
parameter face ([-1, 1] or the reference triangle). The slanted face is
larger than its parameter face (√2 for the triangle, √3 for the tet), and
`face_normal_ref` carries that ratio as its length: the face metric
(`IRFaceMetric`) takes |J⁻ᵀ n_ref| as the area factor and normalises the
normal, so the longer n_ref scales the measure and leaves the normal unit.
==============================================================================#

build_tri_refel(N::Int) = _build_simplex_refel(MESH_TRI, N)
build_tet_refel(N::Int) = _build_simplex_refel(MESH_TET, N)

function _build_simplex_refel(kind::MeshKind, N::Int)
    @assert N >= 1
    dim = kind_dim(kind)
    nodes = _simplex_nodes(kind, N)
    Np = size(nodes, 2)
    V, Vd = _pkd_vandermonde(dim, N, nodes)
    Vinv = inv(V)
    D = [Vd[k] * Vinv for k in 1:dim]      # D[k][m, j] = ∂φ_j/∂r_k at node m

    # Volume quadrature and the basis there. Second derivatives come from
    # D: ∂φ_j/∂r_l has degree < N + 1, so it equals its own interpolant.
    qnodes, qweights = _simplex_quadrature(dim, N + 1)
    Nq = length(qweights)
    Ψ, Ψd = _pkd_vandermonde(dim, N, qnodes)
    Q  = Ψ * Vinv
    Qd = [Ψd[k] * Vinv for k in 1:dim]
    Qhess = zeros(dim, dim, Nq, Np)
    for k in 1:dim, l in k:dim
        H = (Qd[k] * D[l] .+ Qd[l] * D[k]) ./ 2
        Qhess[k, l, :, :] = H
        Qhess[l, k, :, :] = H
    end

    Nv = dim + 1
    vN = zeros(Nq, Nv); vNgrad = zeros(dim, Nq, Nv)
    for q in 1:Nq
        vN[q, :], vNgrad[:, q, :] = vertex_shape(kind, qnodes[:, q])
    end

    # Faces: one parameter rule mapped onto each face.
    fverts = face_vertices(kind)
    nfaces = length(fverts)
    Vref = ref_vertices(kind)
    fparam, face_qweights = dim == 2 ? _gauss_rule(N + 1) : _simplex_quadrature(2, N + 1)
    Nq_face = length(face_qweights)
    param_kind = dim == 2 ? MESH_LINE : MESH_TRI
    face_qnodes = zeros(dim, Nq_face, nfaces)
    for f in 1:nfaces, q in 1:Nq_face
        face_qnodes[:, q, f] = Vref[:, fverts[f]] * vertex_shape(param_kind, fparam[:, q])[1]
    end
    on_face = face_node_ids(kind, N)
    face_Q = zeros(Nq_face, Np, nfaces)
    face_Qd = [zeros(Nq_face, Np, nfaces) for _ in 1:3]
    face_vN = zeros(Nq_face, Nv, nfaces); face_vNgrad = zeros(dim, Nq_face, Nv, nfaces)
    for f in 1:nfaces
        Ψf, Ψfd = _pkd_vandermonde(dim, N, face_qnodes[:, :, f])
        face_Q[:, on_face[f], f] = (Ψf * Vinv)[:, on_face[f]]   # off-face values are exactly 0
        for k in 1:dim
            face_Qd[k][:, :, f] = Ψfd[k] * Vinv
        end
        for q in 1:Nq_face
            face_vN[q, :, f], face_vNgrad[:, q, :, f] = vertex_shape(kind, face_qnodes[:, q, f])
        end
    end
    face_normal_ref = dim == 2 ? [0.0 1.0 -1.0; -1.0 1.0 0.0] :
                                 [0.0  0.0 1.0 -1.0;
                                  0.0 -1.0 1.0  0.0;
                                 -1.0  0.0 1.0  0.0]

    return Refel(
        dim, N, Np, Nq, nfaces, kind,
        nodes, qnodes, qweights,
        Q, Qd[1], Qd[2], dim == 3 ? Qd[3] : zeros(0, 0),
        Qhess,
        Nv, vN, vNgrad,
        Nq_face, face_qweights, face_qnodes,
        face_Q, face_Qd[1], face_Qd[2], face_Qd[3],
        face_vN, face_vNgrad,
        face_normal_ref,
    )
end

_gauss_rule(n) = ((x, w) = gauss_quadrature(n); (reshape(x, 1, :), w))

# ---- quadrature -------------------------------------------------------------

# Collapsed-coordinate rule with n points per direction on the reference
# triangle (dim 2) or tetrahedron (dim 3): Gauss–Legendre in a, Gauss–Jacobi
# with the Duffy factor (1 - b)^(d-1) folded into the weight in b, c.
function _simplex_quadrature(dim::Int, n::Int)
    a, wa = gausslegendre(n)
    b, wb = gaussjacobi(n, 1.0, 0.0)
    if dim == 2
        X = [((1 + a[p]) * (1 - b[q]) / 2 - 1, b[q]) for q in 1:n for p in 1:n]
        w = [wa[p] * wb[q] / 2 for q in 1:n for p in 1:n]
    else
        c, wc = gaussjacobi(n, 2.0, 0.0)
        X = [((1 + a[p]) * (1 - b[q]) * (1 - c[s]) / 4 - 1, (1 + b[q]) * (1 - c[s]) / 2 - 1, c[s])
             for s in 1:n for q in 1:n for p in 1:n]
        w = [wa[p] * wb[q] * wc[s] / 8 for s in 1:n for q in 1:n for p in 1:n]
    end
    return [x[d] for d in 1:dim, x in X], w
end

# ---- orthonormal PKD basis --------------------------------------------------

# Vandermonde matrices of the PKD basis at the points X (dim, M):
# V[m, n] = ψ_n(X[:, m]) and Vd[k][m, n] = ∂ψ_n/∂r_k(X[:, m]).
function _pkd_vandermonde(dim::Int, N::Int, X::AbstractMatrix)
    modes = dim == 2 ? [(i, j) for i in 0:N for j in 0:N-i] :
                       [(i, j, k) for i in 0:N for j in 0:N-i for k in 0:N-i-j]
    M = size(X, 2)
    V = zeros(M, length(modes)); Vd = [zeros(M, length(modes)) for _ in 1:dim]
    for m in 1:M, (n, idx) in enumerate(modes)
        v, g = dim == 2 ? _pkd2(X[1, m], X[2, m], idx...) : _pkd3(X[1, m], X[2, m], X[3, m], idx...)
        V[m, n] = v
        for k in 1:dim
            Vd[k][m, n] = g[k]
        end
    end
    return V, Vd
end

# ψ_ij and its gradient at (r, s) (H&W `Simplex2DP`, `GradSimplex2DP`).
function _pkd2(r, s, i, j)
    a = abs(1 - s) < 1e-14 ? -1.0 : 2 * (1 + r) / (1 - s) - 1
    b = s
    fa, dfa = _jacobi(a, 0, 0, i), _djacobi(a, 0, 0, i)
    gb, dgb = _jacobi(b, 2i + 1, 0, j), _djacobi(b, 2i + 1, 0, j)
    hb = (1 - b) / 2
    pb = i > 0 ? hb^(i - 1) : 1.0
    dr = dfa * gb * pb
    ds = dfa * gb * (1 + a) / 2 * pb + fa * (dgb * hb^i - (i > 0 ? i / 2 * gb * pb : 0.0))
    scale = 2.0^(i + 0.5)
    return scale * fa * gb * hb^i, (scale * dr, scale * ds)
end

# ψ_ijk and its gradient at (r, s, t) (H&W `Simplex3DP`, `GradSimplex3DP`).
function _pkd3(r, s, t, i, j, k)
    a = abs(s + t) < 1e-14 ? -1.0 : 2 * (1 + r) / (-s - t) - 1
    b = abs(1 - t) < 1e-14 ? -1.0 : 2 * (1 + s) / (1 - t) - 1
    c = t
    fa, dfa = _jacobi(a, 0, 0, i), _djacobi(a, 0, 0, i)
    gb, dgb = _jacobi(b, 2i + 1, 0, j), _djacobi(b, 2i + 1, 0, j)
    hc, dhc = _jacobi(c, 2(i + j) + 2, 0, k), _djacobi(c, 2(i + j) + 2, 0, k)
    hb, hcc = (1 - b) / 2, (1 - c) / 2
    pb  = i > 0 ? hb^(i - 1) : 1.0
    pc  = i + j > 0 ? hcc^(i + j - 1) : 1.0
    dr = dfa * gb * hc * pb * pc
    tmp = (dgb * hb^i - (i > 0 ? i / 2 * gb * pb : 0.0)) * pc * fa * hc
    ds = (1 + a) / 2 * dr + tmp
    dt = (1 + a) / 2 * dr + (1 + b) / 2 * tmp +
         fa * gb * hb^i * (dhc * hcc^(i + j) - (i + j > 0 ? (i + j) / 2 * hc * pc : 0.0))
    scale = 2.0^(2i + j + 1.5)
    return scale * fa * gb * hb^i * hc * hcc^(i + j), (scale * dr, scale * ds, scale * dt)
end

# Orthonormal Jacobi polynomial P_n^(α,β)(x) (H&W `JacobiP`) and its derivative.
function _jacobi(x, α, β, n)
    γ0 = 2.0^(α + β + 1) / (α + β + 1) * _gammaint(α + 1) * _gammaint(β + 1) / _gammaint(α + β + 1)
    p0 = 1 / sqrt(γ0)
    n == 0 && return p0
    γ1 = (α + 1) * (β + 1) / (α + β + 3) * γ0
    p1 = ((α + β + 2) * x / 2 + (α - β) / 2) / sqrt(γ1)
    aold = 2 / (2 + α + β) * sqrt((α + 1) * (β + 1) / (α + β + 3))
    for m in 1:n-1
        h = 2m + α + β
        anew = 2 / (h + 2) * sqrt((m + 1) * (m + 1 + α + β) * (m + 1 + α) * (m + 1 + β) / (h + 1) / (h + 3))
        bnew = -(α^2 - β^2) / h / (h + 2)
        p0, p1 = p1, (-aold * p0 + (x - bnew) * p1) / anew
        aold = anew
    end
    return p1
end
_djacobi(x, α, β, n) = n == 0 ? 0.0 : sqrt(n * (n + α + β + 1)) * _jacobi(x, α + 1, β + 1, n - 1)
_gammaint(n::Integer) = prod(1.0:(n - 1))          # Γ(n) = (n - 1)! for integer n ≥ 1

# ---- warp & blend nodes -----------------------------------------------------

# Interpolation-optimised blending parameters (H&W Tables 6.1 and 10.1).
const _ALPHA_TRI = (0.0, 0.0, 1.4152, 0.1001, 0.2751, 0.9800, 1.0999, 1.2832, 1.3648,
                    1.4773, 1.4959, 1.5743, 1.5770, 1.6223, 1.6258)
const _ALPHA_TET = (0.0, 0.0, 0.0, 0.1002, 1.1332, 1.5608, 1.3413, 1.2577, 1.1603,
                    1.10153, 0.6080, 0.4523, 0.8856, 0.8717, 0.9655)

# Reference coordinates (dim, Np) of the nodes, in `node_lattice` order.
# Vertices stay put, edge nodes go to the exact LGL points, face and
# interior nodes take Warburton's warp & blend positions with the
# barycentric coordinates that the lattice says are zero set to exactly 0
# (so a face node is exactly on its face).
function _simplex_nodes(kind::MeshKind, N::Int)
    dim = kind_dim(kind)
    W = vertex_weights(kind, N)             # the barycentric lattice indices
    xg = lgl_nodes(N)
    nodes = zeros(dim, size(W, 2))
    for i in axes(W, 2)
        α = W[:, i]
        sup = findall(>(0), α)
        λ = if length(sup) == 1
            Float64.(α) ./ N
        elseif length(sup) == 2
            μ = zeros(dim + 1)
            μ[sup[2]] = (1 + xg[α[sup[2]] + 1]) / 2
            μ[sup[1]] = 1 - μ[sup[2]]
            μ
        else
            μ = _warp_blend(dim, N, Float64.(α) ./ N)
            μ[α .== 0] .= 0
            μ ./ sum(μ)
        end
        nodes[:, i] = 2 .* λ[2:end] .- 1
    end
    return nodes
end

# The LGL displacement of the equispaced points, interpolated and divided by
# 1 - r² (H&W `Warpfactor` / `evalwarp`); zero at the ends.
function _edge_warp(N::Int, r::Float64)
    abs(r) >= 1 - 1e-10 && return 0.0
    xe = range(-1.0, 1.0; length = N + 1)
    xg = lgl_nodes(N)
    w = sum((xg[i] - xe[i]) * prod((r - xe[j]) / (xe[i] - xe[j]) for j in 1:N+1 if j != i)
            for i in 1:N+1)
    return w / (1 - r^2)
end

# Warp of an equilateral triangle with barycentrics (L1, L2, L3) (H&W `evalshift`).
function _tri_shift(N::Int, α::Float64, L1, L2, L3)
    w1 = 4 * L2 * L3 * _edge_warp(N, L3 - L2) * (1 + (α * L1)^2)
    w2 = 4 * L1 * L3 * _edge_warp(N, L1 - L3) * (1 + (α * L2)^2)
    w3 = 4 * L1 * L2 * _edge_warp(N, L2 - L1) * (1 + (α * L3)^2)
    return (w1 + cospi(2/3) * w2 + cospi(4/3) * w3, sinpi(2/3) * w2 + sinpi(4/3) * w3)
end

# Equispaced barycentrics λ (vertex order of mesh/kinds.jl) → warped ones.
function _warp_blend(dim::Int, N::Int, λ::Vector{Float64})
    if dim == 2                             # H&W `Nodes2D` + `xytors`
        α = N < 16 ? _ALPHA_TRI[N] : 5 / 3
        L1, L2, L3 = λ[3], λ[1], λ[2]
        dx, dy = _tri_shift(N, α, L1, L2, L3)
        x = -L2 + L3 + dx
        y = (-L2 - L3 + 2L1) / sqrt(3) + dy
        return [(-3x - sqrt(3) * y + 2) / 6, (3x - sqrt(3) * y + 2) / 6, (sqrt(3) * y + 1) / 3]
    end
    α = N <= 15 ? _ALPHA_TET[N] : 1.0       # H&W `Nodes3D` + `xyztorst`
    L1, L2, L3, L4 = λ[4], λ[3], λ[1], λ[2]
    v = ([-1, -1/sqrt(3), -1/sqrt(6)], [1, -1/sqrt(3), -1/sqrt(6)],
         [0, 2/sqrt(3), -1/sqrt(6)], [0, 0, 3/sqrt(6)])
    t1 = (v[2] - v[1], v[2] - v[1], v[3] - v[2], v[3] - v[1])
    t2 = (v[3] - (v[1] + v[2]) / 2, v[4] - (v[1] + v[2]) / 2,
          v[4] - (v[2] + v[3]) / 2, v[4] - (v[1] + v[3]) / 2)
    tol = 1e-10
    shift = zeros(3)
    for (f, (La, Lb, Lc, Ld)) in enumerate(((L1, L2, L3, L4), (L2, L1, L3, L4),
                                             (L3, L1, L4, L2), (L4, L1, L3, L2)))
        w1, w2 = _tri_shift(N, α, Lb, Lc, Ld)
        blend = Lb * Lc * Ld
        denom = (Lb + La / 2) * (Lc + La / 2) * (Ld + La / 2)
        denom > tol && (blend *= (1 + (α * La)^2) / denom)
        e1, e2 = t1[f] / norm(t1[f]), t2[f] / norm(t2[f])
        shift .+= blend * w1 .* e1 .+ blend * w2 .* e2
        if La < tol && (Lb > tol) + (Lc > tol) + (Ld > tol) < 3
            shift .= w1 .* e1 .+ w2 .* e2
        end
    end
    X = L3 .* v[1] .+ L4 .* v[2] .+ L2 .* v[3] .+ L1 .* v[4] .+ shift
    r, s, t = hcat((v[2] - v[1]) / 2, (v[3] - v[1]) / 2, (v[4] - v[1]) / 2) \
              (X .- (v[2] .+ v[3] .+ v[4] .- v[1]) ./ 2)
    return [-(1 + r + s + t) / 2, (1 + r) / 2, (1 + s) / 2, (1 + t) / 2]
end
