#==============================================================================
refel/jacobi.jl

Lagrange basis on Lobatto-Gauss-Legendre nodes (the standard FEM choice
when you want a diagonal mass matrix at order N). LGL nodes and
Gauss-Legendre quadrature come from FastGaussQuadrature.jl.
==============================================================================#

using FastGaussQuadrature

"""
    lgl_nodes(N)  ->  Vector

Return the (N+1) Lobatto–Gauss–Legendre nodes on [-1, 1].
"""
function lgl_nodes(N::Int)
    @assert N >= 1
    pts, _w = gausslobatto(N + 1)
    return pts
end

"""
    gauss_quadrature(Nq)  ->  (nodes, weights)

Return Gauss–Legendre quadrature nodes/weights on [-1, 1].
"""
function gauss_quadrature(Nq::Int)
    return gausslegendre(Nq)
end

"""
    lagrange_at(nodes, x)  ->  (values, derivatives)

Evaluate the Lagrange basis defined on `nodes` at a single point `x`.
Returns two vectors of length `length(nodes)` giving ℓ_j(x) and ℓ'_j(x).

Cardinal-property guarantee: if `x` is *bitwise equal* to `nodes[k]` for
some k, then `L[k] == 1.0` and `L[j] == 0.0` for `j ≠ k`, both exactly
in IEEE-754. The zero comes from the product factor
`(x − nodes[k]) / (nodes[j] − nodes[k]) == 0.0 / nonzero == 0.0`,
which IEEE multiplication propagates through the remaining factors.
This bit-exactness is what lets the face quadrature in `quad.jl` /
`hex.jl` rely on `face_Q[q, i, f] == 0` for off-face nodes without an
explicit "is i on the face?" branch — see the cardinal-property notes
in those files.
"""
# Second derivatives of the Lagrange basis on `nodes` at the points `xs`:
# `[q, a] = ℓ_a''(xs[q]) = Σ_b ℓ_b'(xs[q]) · ℓ_a'(nodes[b])` — exact, since
# ℓ_a' has degree below the node count and so equals its interpolant.
function lagrange_d2_at(nodes::AbstractVector{<:Real}, xs::AbstractVector{<:Real})
    n = length(nodes)
    Dn = zeros(Float64, n, n)                 # Dn[b, a] = ℓ_a'(nodes[b])
    for b in 1:n
        Dn[b, :] = lagrange_at(nodes, nodes[b])[2]
    end
    return Float64[sum(lagrange_at(nodes, x)[2][b] * Dn[b, a] for b in 1:n)
                   for x in xs, a in 1:n]
end

function lagrange_at(nodes::AbstractVector{<:Real}, x::Real)
    n = length(nodes)
    L  = zeros(Float64, n)
    dL = zeros(Float64, n)
    @inbounds for j in 1:n
        # Compute ℓ_j(x) = ∏_{m≠j} (x - x_m) / (x_j - x_m).
        prod = 1.0
        for m in 1:n
            m == j && continue
            prod *= (x - nodes[m]) / (nodes[j] - nodes[m])
        end
        L[j] = prod
        # Derivative: ℓ_j'(x) = ℓ_j(x) * Σ_{m≠j} 1/(x - x_m), with the
        # canonical removable-singularity replacement when x ≈ x_m.
        dsum = 0.0
        for m in 1:n
            m == j && continue
            denom = (x - nodes[m])
            if abs(denom) < 1e-14
                # x is at node m; use the explicit derivative formula:
                # ℓ_j'(x_m) = (1/(x_j - x_m)) * ∏_{k≠j,m} (x_m - x_k)/(x_j - x_k)
                num = 1.0
                for k in 1:n
                    (k == j || k == m) && continue
                    num *= (nodes[m] - nodes[k]) / (nodes[j] - nodes[k])
                end
                dL[j] = num / (nodes[j] - nodes[m])
                @goto next_j
            end
            dsum += 1.0 / denom
        end
        dL[j] = L[j] * dsum
        @label next_j
    end
    return L, dL
end
