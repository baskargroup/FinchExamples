#==============================================================================
fem/runtime.jl

Runtime helpers called from code emitted by the Julia backend. Almost all
FEM kernel math is emitted inline; these are the exceptions:

  * `__finch_make_sparse`                — called by the operator-verb
                                            lowering to assemble the
                                            global sparse matrix from
                                            element triplets
  * `__finch_prepare_solve_matrix!`      — symmetric Dirichlet elimination
                                            (DIAG_KEEP) plus sign
                                            canonicalisation, for matrices
                                            that get solved
  * `__finch_apply_dirichlet_to_rhs!`    — the matching RHS lifting
  * `__finch_push_element_triplets!`     — element-tensor → COO triplet
                                            expansion used by the sparse
                                            reference path
  * `__finch_bicgstabl`                  — BiCGSTAB(ℓ), the MLIR backend's
                                            algorithm (Krylov.jl has none)

The other methods of `IRFactorise` / `IRLinearSolve` lower to direct calls
(`lu`, `cholesky`, `LinearSolve.solve`).
==============================================================================#

using SparseArrays
using LinearAlgebra: mul!, dot, diag, norm
using Base.Threads

# NaN instead of DomainError, matching MLIR's math ops, so a Newton line
# search can reject a trial iterate that leaves the function's domain.
__finch_log(x)     = x < 0 ? NaN : log(x)
__finch_sqrt(x)    = x < 0 ? NaN : sqrt(x)
__finch_pow(x, p)  = x < 0 && !isinteger(p) ? NaN : x^p

# Next Newton backtracking step: minimiser of the quadratic through
# φ(0) = ‖R‖², φ'(0) = −2φ(0) and φ(λ), clamped to [0.1λ, 0.5λ]; halving when
# the model is unusable. Same rule as the MLIR backend's line search.
function __finch_next_lambda(lam, phi, phi0)
    den = phi - phi0 + 2 * phi0 * lam
    lq  = clamp(phi0 * lam^2 / den, 0.1 * lam, 0.5 * lam)
    return den > 0 && isfinite(lq) ? lq : 0.5 * lam
end

# Solver outcome errors, shared by every emitted kernel.
function __finch_linear_failure(handle, info, method, tol, max_iter, t)
    error("linear solve for :$handle did not converge at t = $t: " *
          "$(info.iters) $method iterations, relative residual " *
          "$(info.relres) (tol $tol, max_iter $max_iter)")
end

# BiCGSTAB(ℓ) (Sleijpen & Fokkema 1993) for A x = b from x₀ = 0, right-
# preconditioned by the diagonal of A (`jacobi`; zero entries count as 1). The
# same algorithm as the MLIR backend's `_mlir_emit_bicgstabl!`, step for step:
# a cycle is ℓ BiCG steps building R_j = Âʲ r and U_j = Âʲ u (Â = A·M⁻¹), then
# the minimal-residual polynomial of degree ℓ by modified Gram–Schmidt on the
# R_j (Sleijpen & Fokkema's Algorithm 3.1); x takes the M⁻¹ image of each
# update. One BiCG step is
# one iteration (two products, as for BiCGSTAB); the residual is tested after
# every cycle, ‖r‖ < tol·‖b‖, and a non-finite one ends the solve as a failure.
function __finch_bicgstabl(A, b::Vector{Float64}; ell::Int, tol::Float64,
                           max_iter::Int, jacobi::Bool)
    n    = length(b)
    dinv = jacobi ? [iszero(d) ? 1.0 : 1 / d for d in diag(A)] : ones(n)
    op(v) = A * (dinv .* v)
    R = [zeros(n) for _ in 0:ell]; U = [zeros(n) for _ in 0:ell]
    R[1] .= b
    rt = copy(b); x = zeros(n)          # fixed shadow residual
    rr0 = dot(b, b)
    ρ0, α, ω = 1.0, 0.0, 1.0
    k, rr = 0, rr0
    while !(rr < tol^2 * rr0 || rr == 0) && !isnan(rr) && k <= max_iter
        ρ0 = -ω * ρ0
        for j in 1:ell                      # BiCG part
            ρ1 = dot(R[j], rt); β = α * ρ1 / ρ0; ρ0 = ρ1
            for i in 1:j; U[i] .= R[i] .- β .* U[i]; end
            U[j+1] = op(U[j])
            α = ρ0 / dot(U[j+1], rt)
            for i in 1:j; R[i] .-= α .* U[i+1]; end
            R[j+1] = op(R[j])
            x .+= α .* (dinv .* U[1])
        end
        τ = zeros(ell, ell); σ = zeros(ell); γp = zeros(ell)          # MR part
        for j in 1:ell
            for i in 1:j-1
                τ[i, j] = dot(R[j+1], R[i+1]) / σ[i]
                R[j+1] .-= τ[i, j] .* R[i+1]
            end
            σ[j] = dot(R[j+1], R[j+1]); γp[j] = dot(R[1], R[j+1]) / σ[j]
        end
        γ = zeros(ell); γ[ell] = γp[ell]
        for j in ell-1:-1:1; γ[j] = γp[j] - sum(τ[j, i] * γ[i] for i in j+1:ell); end
        γpp = [γ[j+1] + sum((τ[j, i] * γ[i+1] for i in j+1:ell-1); init = 0.0) for j in 1:ell-1]
        ω = γ[ell]
        w = γ[1] .* R[1]
        for j in 1:ell-1; w .+= γpp[j] .* R[j+1]; end
        x .+= dinv .* w
        for j in 1:ell
            R[1] .-= γp[j] .* R[j+1]
            U[1] .-= γ[j] .* U[j+1]
        end
        k += ell
        rr = dot(R[1], R[1])
    end
    ok = rr < tol^2 * rr0 || rr == 0
    return x, (ok = ok, iters = ok ? min(k, max_iter) : max(k, max_iter + 1),
               relres = ok ? 0.0 : norm(b .- A * x) / max(sqrt(rr0), floatmin(Float64)))
end

function __finch_newton_failure(status, iters, r0, r, kfail, rtol, atol, t)
    why = status === :max_iter  ? "hit max_iter" :
          status === :diverged  ? "the residual became non-finite (diverged; " *
                                  "enable the line search or reduce damping)" :
          status === :nonfinite ? "the residual is non-finite at the initial " *
                                  "guess — supply one inside the nonlinearity's " *
                                  "domain with initial(u, …)" :
          "line search found no decrease (non-descent direction, or every " *
          "trial step left the domain of the nonlinearity)"
    error("Newton did not converge at t = $t: $why after $iters iterations, " *
          "‖R‖ $r0 → $r (rtol $rtol, atol $atol); $kfail inner linear " *
          "solve(s) did not converge")
end

# Build the global sparse matrix from COO triplets.
function __finch_make_sparse(rows::Vector{Int}, cols::Vector{Int}, vals::Vector{Float64},
                             m::Int, n::Int)
    return sparse(rows, cols, vals, m, n)
end

# Block-form assembly helpers.
#
# `Ke_all` has Julia shape `(nel, D·Np, D·Np)` — the block element
# stiffness matrix, with each per-group contribution already summed
# into its (test_component, trial_component) sub-block by
# `IRInsertBlock` in the element loop. Its (ii, jj) axes carry
# component-major DOF ordering: `ii = (tc-1)·Np + i` for the
# `tc`-th component's `i`-th local DOF, same for `jj`. Global DOF
# for row `(tc, i, e)` under component-major layout is
# `(tc-1)·nnodes + loc2glb[i, e]` — matches the strong-Dirichlet /
# per-BC addressing used elsewhere in the codebase. The component-expanded
# volume gather map (`gather_map_vol`, (D·Np, nel), 1-based) is produced by
# the program's :geometry phase (fem/dofmap.jl).

# `push_element_triplets!` iterates `(e, ii, jj)` and pushes one
# triplet per non-implicitly-zero slot, addressing rows/cols through the
# precomputed `gather_map_vol`. SparseArrays sums duplicates.
function __finch_push_element_triplets!(rows::Vector{Int}, cols::Vector{Int},
                                        vals::Vector{Float64},
                                        Ke_all::Array{Float64,3},
                                        gather_map_vol::AbstractMatrix{<:Integer},
                                        D::Int, Np::Int, nnodes::Int, nel::Int)
    @inbounds for e in 1:nel
        for jj in 1:(D * Np)
            col = Int(gather_map_vol[jj, e])
            for ii in 1:(D * Np)
                v = Ke_all[e, ii, jj]
                if v != 0.0
                    push!(rows, Int(gather_map_vol[ii, e]))
                    push!(cols, col)
                    push!(vals, v)
                end
            end
        end
    end
    return nothing
end

# Push face K contributions from a `ds` bilinear term. `Ke_face` is
# (n_faces, D·Np, D·Np) — the same block form as `Ke_all` — and `face_gm` is
# the NODE-level per-bid face gather map (flat, 1-based, E-order
# k = (i-1)·n_faces + f; see grid/build.jl). Components are expanded here, so
# the map stays scalar: DOF for component c of node n is c·nnodes + n.
function __finch_push_face_triplets!(rows::Vector{Int}, cols::Vector{Int},
                                     vals::Vector{Float64},
                                     Ke_face::Array{Float64,3},
                                     face_gm::AbstractVector{<:Integer},
                                     D::Int, Np::Int, nnodes::Int)
    n_faces = length(face_gm) ÷ Np
    @inbounds for face_idx in 1:n_faces
        for cj in 0:(D - 1), j in 1:Np
            jj  = cj * Np + j
            col = cj * nnodes + Int(face_gm[(j - 1) * n_faces + face_idx])
            for ci in 0:(D - 1), i in 1:Np
                v = Ke_face[face_idx, ci * Np + i, jj]
                if v != 0.0
                    push!(rows, ci * nnodes + Int(face_gm[(i - 1) * n_faces + face_idx]))
                    push!(cols, col)
                    push!(vals, v)
                end
            end
        end
    end
    return nothing
end

# Fold `be_all` (nel, D·Np) into the global b_solve vector via the CSR
# scatter transpose — one independent accumulation per output DOF, no
# write conflicts. `offsets` / `indices` are the node-level maps from
# grid/build.jl; the component expansion is a block shift (the E-linear
# index of be_all[e, (c-1)·Np + i] is (c-1)·Np·nel + (i-1)·nel + e).
function __finch_add_element_to_b!(b_solve::Vector{Float64},
                                    be_all::Array{Float64,2},
                                    offsets::AbstractVector{<:Integer},
                                    indices::AbstractVector{<:Integer},
                                    D::Int, Np::Int, nnodes::Int, nel::Int)
    be_lin = vec(be_all)
    L = Np * nel
    @inbounds for c in 0:D-1
        base_e   = c * L
        base_dof = c * nnodes
        for n in 1:nnodes
            acc = 0.0
            for p in (offsets[n] + 1):offsets[n + 1]
                acc += be_lin[base_e + Int(indices[p])]
            end
            b_solve[base_dof + n] += acc
        end
    end
    return nothing
end

# Fold per-bid face b contributions (Neumann / Robin — single component)
# via the per-bid CSR face scatter maps.
# Fold a `ds` source tensor (n_faces, D·Np) into b. Components are expanded
# from the scalar node-level face gather map, same convention as the K side.
function __finch_add_face_to_b!(b_solve::Vector{Float64},
                                 be_face::Array{Float64,2},
                                 face_gm::AbstractVector{<:Integer},
                                 D::Int, Np::Int, nnodes::Int)
    n_faces = length(face_gm) ÷ Np
    @inbounds for face_idx in 1:n_faces
        for c in 0:(D - 1), i in 1:Np
            node = Int(face_gm[(i - 1) * n_faces + face_idx])
            b_solve[c * nnodes + node] += be_face[face_idx, c * Np + i]
        end
    end
    return nothing
end

# Flat global DOF list for a handle's Dirichlet BCs — (bid, component)
# pairs — sorted and de-duplicated (corner nodes belong to more than one bid).
function __finch_dirichlet_dofs(bcs, grid_bdry_nodes, nnodes::Int)
    dofs = Int[]
    for (bid, c) in bcs, n in grid_bdry_nodes[bid]
        push!(dofs, (c - 1) * nnodes + n)
    end
    return sort!(unique!(dofs))
end

# Strong Dirichlet on a *solve* matrix, done the way established FEM codes do
# it: symmetric elimination (zero the row AND the column) retaining the
# operator's own diagonal entry — MFEM's `DIAG_KEEP`, deal.II's
# `apply_boundary_values`, PETSc's `MatZeroRowsColumns` with a caller-supplied
# diagonal. The previous row-only elimination with a hardcoded 1 broke two
# things at once.
#
# Symmetry: zeroing the row but not the column left A non-symmetric, so `:cg`
# was never formally justified on any Dirichlet problem.
#
# Definiteness: forms written with a negated operator term
# (`-grad(u)*grad(v) - f*v`, the convention across most of the examples)
# assemble a NEGATIVE-definite matrix. Writing +1 into the Dirichlet diagonal
# makes it genuinely indefinite, which destroys the Jacobi preconditioner
# (Krylov's `cg!` rejects a non-SPD M) and erases the only reliable read on the
# operator's sign. Keeping the assembled entry preserves definiteness exactly:
# the eliminated matrix is block-diagonal — a principal submatrix of A, which
# inherits definiteness, plus the kept diagonal.
#
# With the diagonal uniformly signed, the sign itself is then canonicalised.
# For a definite operator `d_ii = <e_i, A e_i>`, so every diagonal entry shares
# the operator's sign — reading it off is exact, not a heuristic, whenever the
# caller's `:cg` promise holds. And negating both sides of a linear system is an
# identity, so even a wrong read cannot change the answer; it only decides
# whether Krylov's SPD convention is met. A mixed-sign diagonal means the
# operator is indefinite (caller's responsibility) and is left alone.
#
# Returns what the solver callable needs: the deleted columns (they carry the
# coupling between interior rows and prescribed values, which moves to the RHS),
# the kept diagonal, and whether the matrix was negated.
function __finch_prepare_solve_matrix!(A::SparseMatrixCSC{Float64,Int},
                                       bc_dofs::Vector{Int})
    n = size(A, 1)
    isbc = falses(n)
    @inbounds for i in bc_dofs
        isbc[i] = true
    end

    d = zeros(Float64, n)
    @inbounds for j in 1:n
        for k in A.colptr[j]:(A.colptr[j+1] - 1)
            A.rowval[k] == j && (d[j] = A.nzval[k])
        end
    end

    # Operator sign, read off the INTERIOR diagonal (the eliminated DOFs do not
    # describe the operator).
    s = 0.0
    mixed = false
    @inbounds for i in 1:n
        (isbc[i] || d[i] == 0.0) && continue
        si = d[i] > 0.0 ? 1.0 : -1.0
        if s == 0.0
            s = si
        elseif si != s
            mixed = true
            break
        end
    end
    mixed && (s = 0.0)

    # A zero diagonal means the operator has no contribution at that DOF. Fall
    # back to a unit carrying the operator's own sign so the diagonal stays
    # uniformly signed.
    fallback  = s == 0.0 ? 1.0 : s
    diag_keep = Float64[d[i] == 0.0 ? fallback : d[i] for i in bc_dofs]

    lift = A[:, bc_dofs]

    @inbounds for j in 1:n
        cj = isbc[j]
        for k in A.colptr[j]:(A.colptr[j+1] - 1)
            (cj || isbc[A.rowval[k]]) && (A.nzval[k] = 0.0)
        end
    end
    @inbounds for (k, i) in enumerate(bc_dofs)
        A[i, i] = diag_keep[k]
    end

    negated = s < 0.0
    if negated
        A.nzval    .= .-A.nzval
        lift.nzval .= .-lift.nzval
        diag_keep  .= .-diag_keep
    end
    return (dofs = bc_dofs, lift = lift, diag = diag_keep, negated = negated)
end

# RHS side of the same elimination: canonicalise the sign, lift the prescribed
# values out of the deleted columns, then write the eliminated rows. `g` holds
# the Dirichlet values in `bcinfo.dofs` order.
function __finch_apply_dirichlet_to_rhs!(b::Vector{Float64}, bcinfo,
                                         g::Vector{Float64})
    bcinfo.negated && (b .= .-b)
    isempty(bcinfo.dofs) && return b
    mul!(b, bcinfo.lift, g, -1.0, 1.0)          # b -= lift * g
    @inbounds for (k, i) in enumerate(bcinfo.dofs)
        b[i] = bcinfo.diag[k] * g[k]
    end
    return b
end

