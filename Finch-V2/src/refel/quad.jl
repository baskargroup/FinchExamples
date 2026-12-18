#==============================================================================
refel/quad.jl

2-D reference element on [-1,1]^2 — tensor-product LGL nodes and
tensor-product Gauss-Legendre quadrature. Vertex shape functions are
the four bilinear corners.

Lexicographic ordering (r fastest):  index i = a + (N+1)*(b-1) for
                                       (a, b) ∈ {1..N+1}^2.
==============================================================================#

"""
    build_quad_refel(N)

Build a 2-D quadrilateral reference element of order N (tensor-product
Lagrange on LGL nodes).
"""
function build_quad_refel(N::Int)
    @assert N >= 1
    n1d = N + 1
    Np  = n1d * n1d
    Nq  = n1d * n1d                    # tensor-product Gauss-Legendre

    rnodes = lgl_nodes(N)              # solution-node 1D coords
    qpts1d, qwts1d = gauss_quadrature(n1d)

    # Precompute 1D shape values & derivatives at 1D quad points.
    d2L1d = lagrange_d2_at(rnodes, qpts1d)
    L1d  = zeros(Float64, n1d, n1d)    # L1d[q,a]  = ℓ_a(qpt_q)
    dL1d = zeros(Float64, n1d, n1d)
    @inbounds for q in 1:n1d
        L, dL = lagrange_at(rnodes, qpts1d[q])
        for a in 1:n1d
            L1d[q, a]  = L[a]
            dL1d[q, a] = dL[a]
        end
    end

    Q  = zeros(Float64, Nq, Np)
    Qr = zeros(Float64, Nq, Np)
    Qs = zeros(Float64, Nq, Np)
    Qhess = zeros(Float64, 2, 2, Nq, Np)
    qweights = zeros(Float64, Nq)
    qnodes_mat = zeros(Float64, 2, Nq)

    @inbounds for qb in 1:n1d, qa in 1:n1d
        q = qa + n1d * (qb - 1)
        qweights[q]    = qwts1d[qa] * qwts1d[qb]
        qnodes_mat[1, q] = qpts1d[qa]
        qnodes_mat[2, q] = qpts1d[qb]
        for b in 1:n1d, a in 1:n1d
            i = a + n1d * (b - 1)
            Q[q, i]  =  L1d[qa, a] *  L1d[qb, b]
            Qr[q, i] = dL1d[qa, a] *  L1d[qb, b]
            Qs[q, i] =  L1d[qa, a] * dL1d[qb, b]
            Qhess[1, 1, q, i] = d2L1d[qa, a] * L1d[qb, b]
            Qhess[2, 2, q, i] = L1d[qa, a] * d2L1d[qb, b]
            Qhess[1, 2, q, i] = Qhess[2, 1, q, i] = dL1d[qa, a] * dL1d[qb, b]
        end
    end

    # Solution-node coords (lexicographic).
    nodes_mat = zeros(Float64, 2, Np)
    @inbounds for b in 1:n1d, a in 1:n1d
        i = a + n1d * (b - 1)
        nodes_mat[1, i] = rnodes[a]
        nodes_mat[2, i] = rnodes[b]
    end

    # Vertex basis: 4 corners at (±1, ±1).
    # Order: 1=(-1,-1) 2=(+1,-1) 3=(+1,+1) 4=(-1,+1)   (counter-clockwise)
    Nv = 4
    vert_signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    vN     = zeros(Float64, Nq, Nv)
    vNgrad = zeros(Float64, 2, Nq, Nv)
    @inbounds for q in 1:Nq
        r = qnodes_mat[1, q]; s = qnodes_mat[2, q]
        for v in 1:Nv
            (sr, ss) = vert_signs[v]
            vN[q, v] = 0.25 * (1 + sr*r) * (1 + ss*s)
            vNgrad[1, q, v] = 0.25 * sr * (1 + ss*s)
            vNgrad[2, q, v] = 0.25 * (1 + sr*r) * ss
        end
    end

    # ---- Face quadrature -------------------------------------------------
    # 4 faces. Each face is 1-D, parameterised by the *free* coord (the one
    # not fixed at ±1). Same n1d 1-D Gauss-Legendre rule on each face.
    #
    # Local face convention (matches `mesh/simple.jl::build_quad_mesh`):
    #   face 1 :  s = -1   (bottom)
    #   face 2 :  r = +1   (right)
    #   face 3 :  s = +1   (top)
    #   face 4 :  r = -1   (left)
    nfaces  = 4
    Nq_face = n1d
    face_qweights = collect(Float64, qwts1d)

    face_qnodes  = zeros(Float64, 2, Nq_face, nfaces)
    face_Q       = zeros(Float64, Nq_face, Np, nfaces)
    face_Qr      = zeros(Float64, Nq_face, Np, nfaces)
    face_Qs      = zeros(Float64, Nq_face, Np, nfaces)
    face_vN      = zeros(Float64, Nq_face, Nv, nfaces)
    face_vNgrad  = zeros(Float64, 2, Nq_face, Nv, nfaces)

    # (r_q, s_q) for each face qpt: fixed coord plus the 1-D rule on the free axis.
    @inbounds for q in 1:Nq_face
        ξ = qpts1d[q]
        # face 1: s=-1, r free
        face_qnodes[1, q, 1] =  ξ;  face_qnodes[2, q, 1] = -1.0
        # face 2: r=+1, s free
        face_qnodes[1, q, 2] = +1.0; face_qnodes[2, q, 2] =  ξ
        # face 3: s=+1, r free
        face_qnodes[1, q, 3] =  ξ;  face_qnodes[2, q, 3] = +1.0
        # face 4: r=-1, s free
        face_qnodes[1, q, 4] = -1.0; face_qnodes[2, q, 4] =  ξ
    end

    # Cardinal-property note: in the pinned direction (r=±1 for faces 2/4,
    # s=±1 for faces 1/3) the LGL coord is bit-exactly ±1.0 and one of
    # `rnodes[1]`, `rnodes[end]` is bit-exactly that value too. So
    # `Lr[a]` (or `Ls[b]`) returned by `lagrange_at` is **exactly** 1.0
    # at the endpoint LGL index and **exactly** 0.0 at every other index
    # — the 0 comes from `0.0 / nonzero` inside the Lagrange product and
    # IEEE-754 propagates it as an exact zero. Tensor product preserves
    # this: `face_Q[q, i, f] = Lr[a] * Ls[b]` is exactly 0 for any node
    # `i` not on face `f`. The face-mass / face-source kernels rely on
    # this — their `Np × Np` (or `Np`) loops contribute nothing for
    # off-face nodes because the product is bitwise zero, not just
    # small. Anything that breaks the cardinal property (non-LGL
    # solution nodes; a face qpt drifted off ±1) would silently leak
    # contributions to off-face DOFs and produce a wrong system.
    @inbounds for f in 1:nfaces, q in 1:Nq_face
        r = face_qnodes[1, q, f]; s = face_qnodes[2, q, f]
        Lr, dLr = lagrange_at(rnodes, r)
        Ls, dLs = lagrange_at(rnodes, s)
        for b in 1:n1d, a in 1:n1d
            i = a + n1d * (b - 1)
            face_Q[q, i, f]  = Lr[a]  * Ls[b]
            face_Qr[q, i, f] = dLr[a] * Ls[b]
            face_Qs[q, i, f] = Lr[a]  * dLs[b]
        end
        # Vertex bilinear basis at face qpt
        for v in 1:Nv
            (sr, ss) = vert_signs[v]
            face_vN[q, v, f]         = 0.25 * (1 + sr*r) * (1 + ss*s)
            face_vNgrad[1, q, v, f]  = 0.25 * sr * (1 + ss*s)
            face_vNgrad[2, q, v, f]  = 0.25 * (1 + sr*r) * ss
        end
    end

    face_normal_ref = zeros(Float64, 2, nfaces)
    face_normal_ref[:, 1] = [ 0.0, -1.0]   # s=-1
    face_normal_ref[:, 2] = [+1.0,  0.0]   # r=+1
    face_normal_ref[:, 3] = [ 0.0, +1.0]   # s=+1
    face_normal_ref[:, 4] = [-1.0,  0.0]   # r=-1

    return Refel(
        2, N, Np, Nq, nfaces, MESH_QUAD,
        nodes_mat, qnodes_mat, qweights,
        Q, Qr, Qs, zeros(Float64, 0, 0),     # Qt unused in 2D
        Qhess,
        Nv, vN, vNgrad,
        Nq_face, face_qweights, face_qnodes,
        face_Q, face_Qr, face_Qs,
        zeros(Float64, Nq_face, Np, nfaces),  # face_Qt unused in 2D
        face_vN, face_vNgrad,
        face_normal_ref,
    )
end
