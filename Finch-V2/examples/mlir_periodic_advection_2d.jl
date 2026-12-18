#==============================================================================
examples/mlir_periodic_advection_2d.jl

A Gaussian blob carried through a DOUBLY PERIODIC box by a uniform
diagonal flow — it leaves through the right edge, re-enters on the left,
and ends straddling the top/bottom seam:

    u_t + b·∇u = κ Δu      on Ω = (0, 1)², periodic in x and y
    b = (1, 0.5),  κ = 0.001,  t ∈ [0, 0.5]

    u(x, 0) = exp(−|x − x₀|² / 2σ₀²),   x₀ = (0.75, 0.75),  σ₀ = 0.1

measured through the nearest periodic image. The exact solution is the
same Gaussian, translated by b·t and spread to σ² = σ₀² + 2κt:

    u = (σ₀²/σ²) · exp(−|x − x₀ − b·t|² / 2σ²)

(the other images are below 1e-8). At t = 0.5 the centre is at
(1.25, 1.0) ≡ (0.25, 0.0). With no boundary there is no flux out, so the
total mass ∫u = 2πσ₀² is conserved — to 3e-10 relative over the 500 steps
(the Krylov tolerance), a direct check that nothing leaks at the seams.
This is the setting of the conservative-interface (CDI) benchmarks, which
carry a phase field around a periodic box and compare it with its
starting shape.

Backward Euler is first order: at dt = 0.001 the peak loses ~2.7% to
numerical diffusion, and the error vs the exact solution halves with dt.

    julia --project=. examples/mlir_periodic_advection_2d.jl
    bash output/mlir_periodic_advection_2d/build.sh
    bash output/mlir_periodic_advection_2d/run.sh
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_periodic_advection_2d")
mkpath(OUT_DIR)

const B  = (1.0, 0.5)       # flow
const K  = 0.001            # diffusivity
const S0 = 0.1              # initial width
const X0 = (0.75, 0.75)     # initial centre

# Offset to the nearest periodic image (written with ifelse so the IC traces).
wrap(d) = ifelse(d > 0.5, d - 1, ifelse(d < -0.5, d + 1, d))

# Advection makes the operator non-symmetric, so BiCGSTAB.
ctx = init_finch("mlir_periodic_advection_2d"; verbose = true, linear = :bicgstab,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "padv"))

domain(2)
mesh(MESH_QUAD; elsperdim = 32, periodic = (:x, :y))
function_space(order = 2)

u = variable("u")
test_symbol("v")

initial(u, (x, y, z, t) -> exp(-(wrap(x - X0[1])^2 + wrap(y - X0[2])^2) / (2 * S0^2)))
coefficient("b", collect(B))
coefficient("k", K)

time_interval(0.5)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.001, snapshot_every = 25)

weak_form(u, "Dt(u)*v + k*grad(u)*grad(v) + dot(b, grad(u))*v")

paths = solve(u)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh")
println("  bash $OUT_DIR/run.sh     # 500 steps; the blob crosses both seams")
