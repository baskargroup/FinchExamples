#==============================================================================
examples/mlir_heat_1d.jl

1-D heat equation on the MLIR path with FORWARD (explicit) Euler — the
only example of the explicit stepper on the MLIR target.

    ∂u/∂t − α·∂²u/∂x² = 0    on Ω = (0, 1),  α = 0.1
    u = 0                     at both ends
    u(x, 0) = sin(π x)

Exact solution:  u(x, t) = exp(−α·π²·t) · sin(π x).

Explicit Euler needs no operator solve — the step is one mass-matvec plus
a stiffness-matvec, so the emitted program has no Krylov loop at all. That
makes it the cheapest possible MLIR time-stepping kernel, and a useful
contrast with `mlir_heat_2d.jl` (backward Euler, CG inside the step).

Stability: forward Euler on this discretisation needs dt ≲ h²/(2α). With
64 elements at order 1, h = 1/64, so dt must stay under ~1.2e-4; we use
2e-5 with a healthy margin and march 500 steps to t = 0.01.

Run:
    julia --project=. examples/mlir_heat_1d.jl
    bash output/mlir_heat_1d/build.sh
    bash output/mlir_heat_1d/run.sh
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_heat_1d")
mkpath(OUT_DIR)

const ALPHA  = 0.1
const DT     = 2e-5
const NSTEPS = 500
const T_END  = DT * NSTEPS          # 0.01

ctx = init_finch("mlir_heat_1d"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "heat"))

domain(1)
mesh(MESH_LINE; elsperdim = 64)
function_space(order = 1)

u = variable("u")
test_symbol("v")

boundary(u, 1, BC_DIRICHLET, 0.0)
boundary(u, 2, BC_DIRICHLET, 0.0)

initial(u, (x, y, z, t) -> sin(pi * x))

time_interval(T_END)
time_stepper(STEP_EULER_EXPLICIT; dt = DT, store_trajectory = true,
             snapshot_every = 50)

weak_form(u, "Dt(u)*v + 0.1*grad(u)*grad(v)")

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
println()
println("Expected after run.sh — decay factor exp(-alpha*pi^2*T) = ",
        exp(-ALPHA * pi^2 * T_END))
println("  u_step$(NSTEPS) should match that times sin(pi x) to ~1e-4.")
