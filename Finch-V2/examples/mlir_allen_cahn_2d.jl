#==============================================================================
examples/mlir_allen_cahn_2d.jl

Allen–Cahn phase-field dynamics on the MLIR path — a stiff cubic
reaction handled by backward Euler + Newton:

    u_t = ε²·Δu + u − u³     on Ω = (0, 1)²,  no-flux banks (symmetric)
    u(x, 0) = tanh((0.25 − r) / 0.05)         (a circular interface)

Weak form (sums-to-zero): Dt(u)*v + ε²∇u∇v + u³v − uv. The u³ term's
Jacobian block is 3u_q²·δ·v — a state-dependent MASS-like block, the
complement of Burgers' gradient blocks. J is symmetric → CG callable.
Note there are NO Dirichlet BCs at all (pure natural BCs) — exercises
the empty-Dirichlet path of the Newton machinery.

Physics: mean-curvature flow. The sharp-interface limit gives the
interface normal velocity V = ε²·κ, so a circle of radius R₀ obeys
dR²/dt = −2ε² and vanishes at  T_c = R₀²/(2ε²).  TIMESCALE MATTERS:
with R₀ = 0.25 and ε² = 0.0025, T_c = 12.5 — the run below covers the
FULL collapse (shrink → accelerate → vanish around t ≈ 12.5). With a
smaller ε² the motion slows as 1/ε² (ε² = 0.001 ⇒ T_c ≈ 31; a run to
t = 0.25 moves the interface by ~0.001 — invisible). The interface
width is ≈ √2·ε (~7 cells here); u stays in [−1, 1] and the
Ginzburg–Landau energy decreases monotonically.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_allen_cahn_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_allen_cahn_2d"; verbose = true, linear = :cg,
                 nonlinear = nonlinear_solver(rtol = 1e-11, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "allencahn"))

domain(2)
mesh(MESH_QUAD; elsperdim = 100)
function_space(order = 1)

u = variable("u")
test_symbol("v")


initial(u, (x, y, z, t) -> tanh((0.25 - sqrt((x-0.5)^2 + (y-0.5)^2)) / 0.05))

coefficient("eps2", 0.0025)

time_interval(14.0)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.02, snapshot_every = 10)

weak_form(u, "Dt(u)*v + eps2*grad(u)*grad(v) + u*u*u*v - u*v")

paths = solve(u)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh")
println("  bash $OUT_DIR/run.sh     # 700 steps — full circle collapse at t ≈ 12.5")
