#==============================================================================
refel/line.jl

1-D reference element on [-1, 1]. LGL solution nodes, Gauss-Legendre
quadrature, linear vertex shape functions.
==============================================================================#

"""
    build_line_refel(N)

Build a 1-D reference element of order N. Uses N+1 LGL solution nodes and
N+1 Gauss-Legendre quadrature points.
"""
function build_line_refel(N::Int)
    @assert N >= 1
    Np = N + 1
    Nq = N + 1
    rnodes = lgl_nodes(N)                          # length Np, ∈ [-1,1]
    qpts, qwts = gauss_quadrature(Nq)

    # Solution basis
    Q  = zeros(Float64, Nq, Np)
    Qr = zeros(Float64, Nq, Np)
    Qhess = reshape(lagrange_d2_at(rnodes, qpts), 1, 1, Nq, Np)
    @inbounds for q in 1:Nq
        L, dL = lagrange_at(rnodes, qpts[q])
        for j in 1:Np
            Q[q, j]  = L[j]
            Qr[q, j] = dL[j]
        end
    end

    # Vertex basis: 2 linear shape functions at r = ±1.
    Nv = 2
    vN     = zeros(Float64, Nq, Nv)
    vNgrad = zeros(Float64, 1, Nq, Nv)
    @inbounds for q in 1:Nq
        r = qpts[q]
        vN[q, 1] = 0.5 * (1 - r);  vNgrad[1, q, 1] = -0.5
        vN[q, 2] = 0.5 * (1 + r);  vNgrad[1, q, 2] =  0.5
    end

    nodes_mat  = reshape(collect(Float64, rnodes), 1, Np)
    qnodes_mat = reshape(collect(Float64, qpts),   1, Nq)

    # ---- Face quadrature -------------------------------------------------
    # In 1-D a "face" is a single point. Each of the 2 faces has 1 qpt.
    #
    # Cardinal-property note: `rnodes` is LGL, so `rnodes[1] == -1.0` and
    # `rnodes[end] == +1.0` *bit-exactly*. The face qpt for face f sits at
    # the same ±1.0 literal. When `lagrange_at(rnodes, ±1.0)` then runs,
    # for every j not at that endpoint one factor in its product is
    # `(±1 − rnodes[endpoint_idx]) / nonzero == 0.0 / nonzero == 0.0`, so
    # IEEE-754 multiplication propagates an *exact* zero. Result:
    # `face_Q[1, :, f]` is `[1, 0, ..., 0]` for face 1 and `[0, ..., 0, 1]`
    # for face 2 — no rounding noise. Anything downstream that relies on
    # "off-face shape values are zero" (e.g., the face-mass assembly
    # kernel) depends on this property, so it has to survive any future
    # refel changes (in particular: non-LGL nodes would break it).
    nfaces  = 2
    Nq_face = 1
    face_qweights = [1.0]                            # ∫_{point} 1 dS = 1
    face_qnodes   = zeros(Float64, 1, Nq_face, nfaces)
    face_qnodes[1, 1, 1] = -1.0
    face_qnodes[1, 1, 2] = +1.0

    face_Q     = zeros(Float64, Nq_face, Np, nfaces)
    face_Qr    = zeros(Float64, Nq_face, Np, nfaces)
    face_vN    = zeros(Float64, Nq_face, Nv, nfaces)
    face_vNgrad = zeros(Float64, 1, Nq_face, Nv, nfaces)
    for f in 1:nfaces
        r = face_qnodes[1, 1, f]
        L, dL = lagrange_at(rnodes, r)
        for j in 1:Np
            face_Q[1, j, f]  = L[j]
            face_Qr[1, j, f] = dL[j]
        end
        face_vN[1, 1, f]      = 0.5 * (1 - r);  face_vNgrad[1, 1, 1, f] = -0.5
        face_vN[1, 2, f]      = 0.5 * (1 + r);  face_vNgrad[1, 1, 2, f] =  0.5
    end

    face_normal_ref = zeros(Float64, 1, nfaces)
    face_normal_ref[1, 1] = -1.0
    face_normal_ref[1, 2] = +1.0

    return Refel(
        1, N, Np, Nq, nfaces, MESH_LINE,
        nodes_mat, qnodes_mat, collect(Float64, qwts),
        Q, Qr,
        zeros(Float64, 0, 0), zeros(Float64, 0, 0),     # Qs, Qt unused in 1D
        Qhess,
        Nv, vN, vNgrad,
        Nq_face, face_qweights, face_qnodes,
        face_Q, face_Qr,
        zeros(Float64, Nq_face, Np, nfaces),             # face_Qs unused in 1D
        zeros(Float64, Nq_face, Np, nfaces),             # face_Qt unused in 1D
        face_vN, face_vNgrad,
        face_normal_ref,
    )
end
