#==============================================================================
refel/hex.jl

3-D reference element on [-1,1]^3 — tensor-product LGL nodes and
tensor-product Gauss-Legendre quadrature. Vertex shape functions are
the eight trilinear corners.

Lexicographic ordering (r fastest, then s, then t):
    index i = a + n1d*(b-1) + n1d^2 * (c-1)
==============================================================================#

"""
    build_hex_refel(N)

Build a 3-D hexahedral reference element of order N (tensor-product
Lagrange on LGL nodes).
"""
function build_hex_refel(N::Int)
    @assert N >= 1
    n1d = N + 1
    Np  = n1d * n1d * n1d
    Nq  = n1d * n1d * n1d

    rnodes = lgl_nodes(N)
    qpts1d, qwts1d = gauss_quadrature(n1d)

    d2L1d = lagrange_d2_at(rnodes, qpts1d)
    L1d  = zeros(Float64, n1d, n1d)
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
    Qt = zeros(Float64, Nq, Np)
    Qhess = zeros(Float64, 3, 3, Nq, Np)
    qweights = zeros(Float64, Nq)
    qnodes_mat = zeros(Float64, 3, Nq)

    @inbounds for qc in 1:n1d, qb in 1:n1d, qa in 1:n1d
        q = qa + n1d*(qb - 1) + n1d*n1d*(qc - 1)
        qweights[q] = qwts1d[qa] * qwts1d[qb] * qwts1d[qc]
        qnodes_mat[1, q] = qpts1d[qa]
        qnodes_mat[2, q] = qpts1d[qb]
        qnodes_mat[3, q] = qpts1d[qc]
        for c in 1:n1d, b in 1:n1d, a in 1:n1d
            i = a + n1d*(b - 1) + n1d*n1d*(c - 1)
            Q[q, i]  =  L1d[qa, a] *  L1d[qb, b] *  L1d[qc, c]
            Qr[q, i] = dL1d[qa, a] *  L1d[qb, b] *  L1d[qc, c]
            Qs[q, i] =  L1d[qa, a] * dL1d[qb, b] *  L1d[qc, c]
            Qt[q, i] =  L1d[qa, a] *  L1d[qb, b] * dL1d[qc, c]
            f = ((L1d[qa, a], dL1d[qa, a], d2L1d[qa, a]), (L1d[qb, b], dL1d[qb, b], d2L1d[qb, b]),
                 (L1d[qc, c], dL1d[qc, c], d2L1d[qc, c]))
            for k in 1:3, l in 1:3          # derivative orders per direction
                ord = [(m == k) + (m == l) for m in 1:3]
                Qhess[k, l, q, i] = f[1][ord[1] + 1] * f[2][ord[2] + 1] * f[3][ord[3] + 1]
            end
        end
    end

    nodes_mat = zeros(Float64, 3, Np)
    @inbounds for c in 1:n1d, b in 1:n1d, a in 1:n1d
        i = a + n1d*(b - 1) + n1d*n1d*(c - 1)
        nodes_mat[1, i] = rnodes[a]
        nodes_mat[2, i] = rnodes[b]
        nodes_mat[3, i] = rnodes[c]
    end

    # Vertex basis: 8 corners at (±1, ±1, ±1).
    # VTK hex ordering convention (counter-clockwise bottom, then top):
    #   1=(-,-,-) 2=(+,-,-) 3=(+,+,-) 4=(-,+,-) 5=(-,-,+) 6=(+,-,+) 7=(+,+,+) 8=(-,+,+)
    Nv = 8
    vert_signs = (
        (-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
        (-1,-1, 1), (1,-1, 1), (1,1, 1), (-1,1, 1),
    )
    vN     = zeros(Float64, Nq, Nv)
    vNgrad = zeros(Float64, 3, Nq, Nv)
    @inbounds for q in 1:Nq
        r = qnodes_mat[1, q]; s = qnodes_mat[2, q]; t = qnodes_mat[3, q]
        for v in 1:Nv
            (sr, ss, st) = vert_signs[v]
            f1 = 1 + sr*r;  f2 = 1 + ss*s;  f3 = 1 + st*t
            vN[q, v]         = 0.125 * f1 * f2 * f3
            vNgrad[1, q, v]  = 0.125 * sr * f2 * f3
            vNgrad[2, q, v]  = 0.125 * f1 * ss * f3
            vNgrad[3, q, v]  = 0.125 * f1 * f2 * st
        end
    end

    # ---- Face quadrature -------------------------------------------------
    # 6 faces. Each face is 2-D, parameterised by the two coordinates that
    # aren't pinned to ±1. Tensor-product Gauss-Legendre rule on each face.
    #
    # Local face convention (matches `mesh/simple.jl::build_hex_mesh`):
    #   face 1 :  s = -1   (y_min)
    #   face 2 :  r = +1   (x_max)
    #   face 3 :  s = +1   (y_max)
    #   face 4 :  r = -1   (x_min)
    #   face 5 :  t = -1   (z_min)
    #   face 6 :  t = +1   (z_max)
    nfaces  = 6
    Nq_face = n1d * n1d
    face_qweights = zeros(Float64, Nq_face)
    @inbounds for qb in 1:n1d, qa in 1:n1d
        face_qweights[qa + n1d*(qb - 1)] = qwts1d[qa] * qwts1d[qb]
    end

    face_qnodes  = zeros(Float64, 3, Nq_face, nfaces)
    face_Q       = zeros(Float64, Nq_face, Np, nfaces)
    face_Qr      = zeros(Float64, Nq_face, Np, nfaces)
    face_Qs      = zeros(Float64, Nq_face, Np, nfaces)
    face_Qt      = zeros(Float64, Nq_face, Np, nfaces)
    face_vN      = zeros(Float64, Nq_face, Nv, nfaces)
    face_vNgrad  = zeros(Float64, 3, Nq_face, Nv, nfaces)

    # (r_q, s_q, t_q) for each face qpt: fix one coord, vary the other two
    # in standard tensor-product order.
    @inbounds for qb in 1:n1d, qa in 1:n1d
        q = qa + n1d*(qb - 1)
        ξ1 = qpts1d[qa]; ξ2 = qpts1d[qb]
        # face 1: s=-1; free axes (r, t)
        face_qnodes[1, q, 1] = ξ1; face_qnodes[2, q, 1] = -1.0; face_qnodes[3, q, 1] = ξ2
        # face 2: r=+1; free axes (s, t)
        face_qnodes[1, q, 2] = +1.0; face_qnodes[2, q, 2] = ξ1; face_qnodes[3, q, 2] = ξ2
        # face 3: s=+1; free axes (r, t)
        face_qnodes[1, q, 3] = ξ1; face_qnodes[2, q, 3] = +1.0; face_qnodes[3, q, 3] = ξ2
        # face 4: r=-1; free axes (s, t)
        face_qnodes[1, q, 4] = -1.0; face_qnodes[2, q, 4] = ξ1; face_qnodes[3, q, 4] = ξ2
        # face 5: t=-1; free axes (r, s)
        face_qnodes[1, q, 5] = ξ1; face_qnodes[2, q, 5] = ξ2; face_qnodes[3, q, 5] = -1.0
        # face 6: t=+1; free axes (r, s)
        face_qnodes[1, q, 6] = ξ1; face_qnodes[2, q, 6] = ξ2; face_qnodes[3, q, 6] = +1.0
    end

    # Cardinal-property note: in the pinned direction (one of r/s/t fixed
    # at ±1.0 per face) the LGL endpoint coincides bit-exactly with the
    # face qpt. So the corresponding 1-D Lagrange evaluation returns
    # exactly `[1, 0, 0, …]` (or `[0, …, 0, 1]`), with zeros produced by
    # `0.0 / nonzero` inside the Lagrange product — bitwise exact, not
    # rounded. The tensor product
    #     face_Q[q, i, f] = Lr[a] * Ls[b] * Lt[c]
    # then evaluates to exactly 0.0 for every node `i` not on face `f`,
    # because one of the three factors is the exact 0. The face_mass /
    # face_source kernels rely on this: their Np × Np (or Np) inner
    # loops contribute zero from off-face nodes purely by IEEE
    # arithmetic — no explicit "is i on the face?" branch. Any future
    # change that breaks the cardinal property (non-LGL solution nodes,
    # face qpts drifted off literal ±1.0, or non-tensor element bases)
    # would silently leak contributions to off-face DOFs.
    @inbounds for f in 1:nfaces, q in 1:Nq_face
        r = face_qnodes[1, q, f]
        s = face_qnodes[2, q, f]
        t = face_qnodes[3, q, f]
        Lr, dLr = lagrange_at(rnodes, r)
        Ls, dLs = lagrange_at(rnodes, s)
        Lt, dLt = lagrange_at(rnodes, t)
        for c in 1:n1d, b in 1:n1d, a in 1:n1d
            i = a + n1d*(b - 1) + n1d*n1d*(c - 1)
            face_Q[q, i, f]  = Lr[a]  * Ls[b]  * Lt[c]
            face_Qr[q, i, f] = dLr[a] * Ls[b]  * Lt[c]
            face_Qs[q, i, f] = Lr[a]  * dLs[b] * Lt[c]
            face_Qt[q, i, f] = Lr[a]  * Ls[b]  * dLt[c]
        end
        for v in 1:Nv
            (sr, ss, st) = vert_signs[v]
            f1 = 1 + sr*r;  f2 = 1 + ss*s;  f3 = 1 + st*t
            face_vN[q, v, f]         = 0.125 * f1 * f2 * f3
            face_vNgrad[1, q, v, f]  = 0.125 * sr * f2 * f3
            face_vNgrad[2, q, v, f]  = 0.125 * f1 * ss * f3
            face_vNgrad[3, q, v, f]  = 0.125 * f1 * f2 * st
        end
    end

    face_normal_ref = zeros(Float64, 3, nfaces)
    face_normal_ref[:, 1] = [ 0.0, -1.0,  0.0]   # s=-1
    face_normal_ref[:, 2] = [+1.0,  0.0,  0.0]   # r=+1
    face_normal_ref[:, 3] = [ 0.0, +1.0,  0.0]   # s=+1
    face_normal_ref[:, 4] = [-1.0,  0.0,  0.0]   # r=-1
    face_normal_ref[:, 5] = [ 0.0,  0.0, -1.0]   # t=-1
    face_normal_ref[:, 6] = [ 0.0,  0.0, +1.0]   # t=+1

    return Refel(
        3, N, Np, Nq, nfaces, MESH_HEX,
        nodes_mat, qnodes_mat, qweights,
        Q, Qr, Qs, Qt,
        Qhess,
        Nv, vN, vNgrad,
        Nq_face, face_qweights, face_qnodes,
        face_Q, face_Qr, face_Qs, face_Qt,
        face_vN, face_vNgrad,
        face_normal_ref,
    )
end
