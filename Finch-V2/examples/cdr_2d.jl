#==============================================================================
examples/cdr_2d.jl

2-D steady-state Convection-Diffusion-Reaction (CDR) on the unit square.

Strong form (Ω = (0, 1)²):

    -∇·(α(x,y) ∇u) + b(x,y)·∇u + γ(x,y)·u = f(x,y)
    u = 0   on ∂Ω

Variable coefficients (all spatially varying; each is its own unique
"coefficient set" from the IR builder's perspective):

    α(x, y) = 1 + 0.5·sin(πx)·cos(πy)         — smoothly varying diffusion
    b(x, y) = (cos(2πy), -sin(2πx))            — divergence-free swirl
    γ(x, y) = exp(-2·((x-0.5)² + (y-0.5)²))    — Gaussian reaction bump
    f(x, y) = -∇·(α∇u) + b·∇u + γ·u            — derived from u_exact

Manufactured solution: u_exact(x, y) = sin(πx)·sin(πy).

What this example demonstrates

  The weak form, written in textbook physics form
  `α·∇u·∇v + (b·∇u)·v + γ·u·v - f·v`, becomes per measure one pointwise
  integrand — the coefficients f0 (of v) and f1 (of ∇v) — and its
  Jacobian the derivatives of those in u's slots (docs/specs/02_sym.md).
  Nothing is split into monomials: the element matrix is ONE kernel
  contracting the Jacobian's pointwise coefficients with the basis, and
  each coefficient that is not a constant or a single slot is one scalar
  function evaluated into one quadrature-point buffer — fixed ones (α, b,
  γ, f here: they read only x, y) once, in the geometry phase.

  Run with `verbose = true` to see the integrands and the IR.

==============================================================================#

using Finch
using LinearAlgebra

const OUT_DIR = joinpath(@__DIR__, "..", "output", "cdr_2d")
mkpath(OUT_DIR)

# Advection makes the operator non-symmetric, so BiCGSTAB, not CG.
ctx = init_finch("cdr_2d"; verbose = true, linear = :bicgstab)

domain(2)
mesh(MESH_QUAD; elsperdim = 32)
function_space(order = 3)

u = variable("u")
test_symbol("v")

# Homogeneous Dirichlet on the whole boundary (u_exact = sin(πx)·sin(πy)
# vanishes on ∂Ω, so the BC is consistent with the manufactured solution).
for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

# ---- coefficient declarations --------------------------------------------
#
# Each declaration becomes one distinct entry in the coef-set index that
# Axis-A uses for buffer deduplication. `f` chains to `alpha` by calling
# the named helper `alpha_f` — the trace inlines the call automatically.

alpha_f(x, y, z, t) = 1 + 0.5 * sin(pi*x) * cos(pi*y)
coefficient("alpha", alpha_f)

coefficient("b", [
    (x, y, z, t) -> cos(2*pi*y),    # b₁: x-component of the swirl
    (x, y, z, t) -> -sin(2*pi*x),   # b₂: y-component
])

coefficient("gamma", (x, y, z, t) -> exp(-2 * ((x - 0.5)^2 + (y - 0.5)^2)))

# Analytic source: f = -∇·(α∇u_exact) + b·∇u_exact + γ·u_exact.
# Derived by hand from u_exact = sin(πx)·sin(πy); see the file header
# for the symbolic steps. The `alpha_f` call here is the chained-
# coefficient path — no need to re-spell α inline.
coefficient("f", (x, y, z, t) ->
                 2 * alpha_f(x, y, z, t) * pi^2 * sin(pi*x) * sin(pi*y) -
                 0.25 * pi^2 * sin(2*pi*y) * cos(2*pi*x) +
                 pi * cos(2*pi*y) * cos(pi*x) * sin(pi*y) -
                 pi * sin(2*pi*x) * sin(pi*x) * cos(pi*y) +
                 exp(-2*((x-0.5)^2 + (y-0.5)^2)) * sin(pi*x) * sin(pi*y))

# ---- weak form -----------------------------------------------------------
#
# Finch's sums-to-zero convention: the user expression is the integrand
# of the weak residual `R(u, v) = 0`. After IBP on the diffusion term
# and applying the Dirichlet `v = 0` on ∂Ω, the residual is
#
#   R(u, v) = ∫α·∇u·∇v + ∫(b·∇u)·v + ∫γ·u·v - ∫f·v
#
# Each + or - at the top level of the string here corresponds to one
# additive piece of the residual. Axis B canonicalises the sum
# (collapsing any redundancy); Axis A fuses the resulting Terms.

weak_form(u, "alpha*grad(u)*grad(v) + dot(b, grad(u))*v + gamma*u*v - f*v")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
# ---- validation vs. manufactured solution -------------------------------

u_exact(x, y) = sin(pi*x) * sin(pi*y)

let g = ctx.grid
    err_linf   = 0.0
    err_l2_sq  = 0.0
    nnodes     = g.nnodes
    for n in 1:nnodes
        x = g.nodes[1, n]
        y = g.nodes[2, n]
        diff = u.values[1, n] - u_exact(x, y)
        err_linf  = max(err_linf, abs(diff))
        err_l2_sq += diff^2
    end
    err_l2 = sqrt(err_l2_sq / nnodes)

    println()
    println("=== CDR 2-D manufactured-solution test ===")
    println("  mesh:       32 × 32 quad,  order = 3 ⇒ $(nnodes) DOFs")
    println("  L∞ error:   ", round(err_linf, sigdigits = 4))
    println("  L²₂ error:  ", round(err_l2,   sigdigits = 4))

    @assert err_linf < 1e-3 "Manufactured-solution accuracy regressed beyond 1e-3"
end

# ---- VTK export ----------------------------------------------------------
#
# `u(x, y)` is a smooth bump matching sin(πx)·sin(πy) up to the
# discretisation error reported above. Open in ParaView to view.

output_values(u, joinpath(OUT_DIR, "cdr_2d"); format = OUT_VTK)

# ---- pointwise-form report ------------------------------------------------

let weak = ctx.problem.weak_forms[:u],
    I    = only(weak.integrals),
    J    = Finch.jacobian_entries(I, :u),
    K    = Finch._Kernels(ctx, :report, :u),
    plan = Finch._QptPlan()
    foreach(en -> Finch._qpt_value!(K, plan, en.coef, 0), J)
    foreach(en -> Finch._qpt_value!(K, plan, en.coef, 0), Finch.residual_entries(Finch.at_zero(I, :u)))
    println()
    println("=== Pointwise-form report ===")
    println("  Jacobian terms (test basis, trial basis): ", length(J))
    println("  Scalar functions / quadrature buffers:    ", length(plan.bufs),
            "  (α, b₁, b₂, γ for the operator; f for the right-hand side)")
    println("  Slots read directly:                      ", length(plan.direct))
end
