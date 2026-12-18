#==============================================================================
examples/mlir_elasticity_3d.jl

3-D linear isotropic elasticity on the unit cube via the MLIR target —
matrix-free path, vector variable u = (u₁, u₂, u₃), D = 3. Real-world
cantilever scenario mirroring `examples/elasticity_3d.jl`: a unit-cube
block clamped on the `x = 0` face and loaded by its own weight
(gravity in −z); the remaining five faces are traction-free.

    Strong form (Cauchy momentum, no inertia):

        −∇·σ(u) = f                in Ω = (0, 1)³
              u = 0                on Γ_D = {x = 0}
            σ·n = 0                on Γ_N = ∂Ω \ Γ_D   (traction-free)

    Constitutive (linear isotropic, small-strain):

        ε(u) = ½ (∇u + ∇uᵀ)
        σ(u) = λ · tr(ε) · I + 2μ · ε

    Weak form (Galerkin, no boundary integral on Γ_N since σ·n = 0):

        ∫_Ω σ(u) : ∇v dV  −  ∫_Ω f · v dV  =  0     ∀ v ∈ V_h

Only the clamped face has a declared BC; the other five faces are
natural traction-free (no BC declared → no face integral needed).

Material: E = 1.0, ν = 0.3  ⇒  λ ≈ 0.5769, μ ≈ 0.3846.
Body force: f = (0, 0, −0.1) — gravity in −z.

Expected physical behaviour (cantilever under gravity):
  • Beam sags downward: u_z < 0 everywhere except the clamped face,
    with maximum sag at the free end (x = 1).
  • Zero displacement on the clamped face (x = 0).
  • Modest Poisson contraction / expansion in u_x, u_y.

Run:
    julia --project=. examples/mlir_elasticity_3d.jl
    bash output/mlir_elasticity_3d/build.sh
    bash output/mlir_elasticity_3d/run.sh
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_elasticity_3d")
mkpath(OUT_DIR)

# The matrix-free MLIR path uses preconditioned CG by default; the
# elasticity operator is SPD so CG is the right choice.
ctx = init_finch("mlir_elasticity_3d"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR,
                                     func_name = "elasticity"))

domain(3)
mesh(MESH_HEX; elsperdim = 6)
function_space(order = 2)

# 3-component displacement field.
u = variable("u"; kind = VAR_VECTOR)
test_symbol("v")

# Clamp the `x = 0` face — u = (0, 0, 0). Vector Dirichlet payload;
# the MLIR path evaluates each component's `bc_value_dirichlet_1_<c>`
# helper (constant 0.0) on every boundary node.
boundary(u, 1, BC_DIRICHLET, [0.0, 0.0, 0.0])
# Faces 2..6 are natural traction-free — no BC declared, no face
# integral emitted. The MLIR assembler skips them entirely.

# Lamé parameters — E = 1.0, ν = 0.3.
const E  = 1.0
const NU = 0.3
coefficient("lambda", E * NU / ((1 + NU) * (1 - 2 * NU)))    # ≈ 0.5769
coefficient("mu",     E / (2 * (1 + NU)))                    # ≈ 0.3846

# Body force: self-weight, downward in z.
coefficient("f", [0.0, 0.0, -0.1])

# Engineering-style weak form — same source as the Julia reference at
# `examples/elasticity_3d.jl`. Finch "sums to zero" convention: the
# leading `-(...)*grad(v)` pulls the stiffness into the LHS and
# `+ dot(f, v)` gives `∫σ:∇v = ∫f·v`.
weak_form(u, "-(lambda*trace(grad(u))*eye(3) + mu*(grad(u) + transpose(grad(u))))*grad(v) + dot(f, v)")

paths = solve(u)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh")
println("  bash $OUT_DIR/run.sh")
