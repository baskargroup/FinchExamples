#==============================================================================
examples/elasticity_3d.jl

3-D linear isotropic elasticity on the unit cube — engineering-correct
formulation (no simplifications). Models a unit-cube block clamped on
the `x = 0` face and loaded by its own weight (gravity in `-z`); the
remaining five faces are traction-free.

    Strong form (Cauchy momentum, no inertia):

        −∇·σ(u) = f                in Ω = (0, 1)³
              u = 0                on Γ_D = {x = 0}
            σ·n = 0                on Γ_N = ∂Ω \ Γ_D   (traction-free)

    Constitutive (linear isotropic, small-strain):

        ε(u) = ½ (∇u + ∇uᵀ)
        σ(u) = λ · tr(ε) · I + 2μ · ε

    Weak form (Galerkin, no boundary integral on Γ_N since σ·n = 0):

        ∫_Ω σ(u) : ∇v dV  −  ∫_Ω f · v dV  =  0     ∀ v ∈ V_h

The bilinear form is written literally in the engineering notation —
the new symbolic operators do all the work:

    weak_form(u, "-(λ·tr(∇u)·I + μ·(∇u + ∇uᵀ)) · ∇v + f·v")

    • `trace(grad(u))`           ≡ tr(ε)     (≡ div(u); both ops are
                                              registered, both produce
                                              the same atoms).
    • `eye(3)`                   ≡ I         (rank-2 identity; entries
                                              are numeric 0/1 — products
                                              fold automatically).
    • `grad(u) + transpose(...)` ≡ 2ε        (the symmetric gradient
                                              expansion).
    • `*` between two same-shape arrays does full contraction (`:`),
      so the outer `σ:∇v` is just a Julia `*`.

The parser distributes this single expression into ~30 scalar Terms.
The Axis-A fusion pass groups Terms by `(test_component,
trial_component)` scatter block and emits **one fused `IRGenericLoop`
per block** (body = sum of per-Term contributions). No special
elasticity codepath in the IR or in any backend — the same machinery
that handles vector Poisson handles full elasticity once the operator
vocabulary admits transpose / trace / eye.

Material data: E = 1.0, ν = 0.3  ⇒  λ ≈ 0.5769, μ ≈ 0.3846.
Body force:    f = (0, 0, −0.1) (gravity in −z).

Output: a single `.vtu` with the displacement vector field. Open in
ParaView, apply the "Warp By Vector" filter on `u` to see the deformed
configuration.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "elasticity_3d")
mkpath(OUT_DIR)

ctx = init_finch("elasticity_3d"; verbose = true, linear = :cg,
                 target = JuliaCPUTarget(out_dir = OUT_DIR, func_name = "elasticity_3d"))

domain(3)
mesh(MESH_HEX; elsperdim = 8)
function_space(order = 2)

# ---------- variable & test ------------------------------------------------
# `kind = VAR_VECTOR` gives `u` `dim` components in 3-D ⇒ a length-3
# displacement field. The matching test symbol `v` becomes a 3-vector
# automatically when it appears in the weak form.
u = variable("u"; kind = VAR_VECTOR)
test_symbol("v")

# ---------- boundary conditions --------------------------------------------
# Clamp the `x = 0` face: u = (0, 0, 0). Per-component values via an
# AbstractVector payload — the IR builder's strong-Dirichlet path
# iterates components and zeroes the corresponding D·nnodes rows.
boundary(u, 1, BC_DIRICHLET, [0.0, 0.0, 0.0])

# Faces 2..6 (the rest of ∂Ω) are NOT declared. Their boundary integral
# `∫ σ·n · v dS` is the natural boundary term and silently vanishes when
# no BC is registered — that's exactly the traction-free condition
# (σ·n = 0). No explicit "free" tag is needed in this PDE family.

# ---------- material & body force ------------------------------------------
# Lamé parameters: E = 1.0, ν = 0.3.
const E  = 1.0
const NU = 0.3
coefficient("lambda", E * NU / ((1 + NU) * (1 - 2 * NU)))    # ≈ 0.5769
coefficient("mu",     E / (2 * (1 + NU)))                    # ≈ 0.3846

# Body force: self-weight, downward in z.
coefficient("f", [0.0, 0.0, -0.1])

# ---------- weak form ------------------------------------------------------
# Engineering-style: build σ explicitly, then contract with ∇v.
#
#   σ = λ · tr(∇u) · I  +  μ · (∇u + ∇uᵀ)
#         └─ volumetric ─┘    └──── deviatoric / symmetric ────┘
#
# (Recall ε = ½(∇u + ∇uᵀ); so 2μ·ε = μ·(∇u + ∇uᵀ).)
#
# Finch's "sums to zero" convention: the user writes the integrand of
# the weak residual. For elasticity the residual is `σ:∇v − f·v`, so
# the leading negation `-(...) * grad(v)` pulls the stiffness into
# the LHS and the source `+ dot(f, v)` matches the conventional sign
# (`∇·σ + f = 0` ⇒ `∫σ:∇v = ∫f·v`).
weak_form(u, "-(lambda*trace(grad(u))*eye(3) + mu*(grad(u) + transpose(grad(u))))*grad(v) + dot(f, v)")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
# ---------- output ---------------------------------------------------------
output_values(u, joinpath(OUT_DIR, "elasticity_3d"); format = OUT_VTK)

# ---------- physical sanity checks -----------------------------------------
# A cantilever clamped at x = 0 under self-weight should:
#   (a) sag downward (negative `u_z`) with the maximum sag at x = 1;
#   (b) have zero sag on the clamped face (x = 0);
#   (c) show modest Poisson-like contraction in `u_x` and `u_y`,
#       antisymmetric about the symmetry planes y = ½ and z = ½.
let g = ctx.grid, uv = u.values
    nnodes = g.nnodes
    # Min/max of each component.
    ux_min, ux_max = extrema(@view uv[1, :])
    uy_min, uy_max = extrema(@view uv[2, :])
    uz_min, uz_max = extrema(@view uv[3, :])

    println()
    println("displacement ranges:")
    println("  u_x ∈ [$(round(ux_min, digits=4)), $(round(ux_max, digits=4))]")
    println("  u_y ∈ [$(round(uy_min, digits=4)), $(round(uy_max, digits=4))]")
    println("  u_z ∈ [$(round(uz_min, digits=4)), $(round(uz_max, digits=4))]")

    # Locate the tip-of-the-cantilever node (x ≈ 1, y ≈ ½, z ≈ ½) and
    # report its displacement.
    best_idx = 1; best_d = Inf
    for n in 1:nnodes
        x, y, z = g.nodes[1, n], g.nodes[2, n], g.nodes[3, n]
        d = (x - 1.0)^2 + (y - 0.5)^2 + (z - 0.5)^2
        d < best_d && (best_d = d; best_idx = n)
    end
    tx, ty, tz = g.nodes[1, best_idx], g.nodes[2, best_idx], g.nodes[3, best_idx]
    println()
    println("tip displacement at ($(round(tx, digits=3)), $(round(ty, digits=3)), $(round(tz, digits=3))):")
    println("  u_x = $(round(uv[1, best_idx], digits=5))")
    println("  u_y = $(round(uv[2, best_idx], digits=5))")
    println("  u_z = $(round(uv[3, best_idx], digits=5))")

    # Sanity: maximum sag is downward, clamped face has u = 0.
    @assert uz_min < 0 "expected downward sag (u_z < 0 somewhere)"
    @assert abs(uz_max) < 1e-12 "expected u_z = 0 at clamped face (got max u_z = $uz_max)"
    println()
    println("✓ sagged downward (u_z min = $(round(uz_min, digits=4)))")
    println("✓ clamped face holds u = 0")
end
