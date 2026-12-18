#==============================================================================
examples/mlir_cahn_hilliard_2d.jl

Cahn–Hilliard spinodal decomposition, solved as ONE coupled system: the
concentration c and the chemical potential μ in a monolithic group, on the
MLIR target.

    c_t = ∇·(M ∇μ)
    μ   = c³ − c − κ Δc                on Ω = (0, 1)², periodic in x and y

A mixture near c = 0 separates into c ≈ ±1 domains that then coarsen. Unlike
Allen–Cahn (mlir_phase_separation_2d) the mean of c is conserved exactly, and
the free energy

    F = ∫ ¼(c² − 1)² + ½κ|∇c|² dx

decreases; both are monitors in results/monitors.csv.

`monolithic(c, mu)`: every step is one Newton solve over (c, μ) together,
with the full Jacobian, coupling blocks included. c's equation carries Dt and
is advanced by BDF2; μ's has no time derivative, so it holds at the new level
(an algebraic equation). Solved one after the other, μ from the last c, the
fourth-order term κΔ²c would be explicit and dt ∝ h⁴; solved together, dt is
set by accuracy.

Linear solver: BiCGSTAB(ℓ) (`linear = :bicgstabl`, ℓ = 4) with Jacobi, matrix-
free. A resolved interface needs κ/h² > 1 (here 4), and then the κ·Δc coupling
dominates μ's rows: the Jacobi-preconditioned Jacobian has eigenvalues near
the imaginary axis, where plain BiCGSTAB breaks down (ω → 0). BiCGSTAB(4)
converges in about 110–150 iterations per Newton step.

  c(x, 0) — a small multi-mode perturbation of the mixed state, every mode
  1-periodic and near the fastest-growing wavenumber 1/√(2κ) ≈ 22 (the
  unstable band is k < 1/√κ ≈ 32).

    julia --project=. examples/mlir_cahn_hilliard_2d.jl
    bash output/mlir_cahn_hilliard_2d/build.sh
    bash output/mlir_cahn_hilliard_2d/run.sh     # results/monitors.csv: mass, energy
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_cahn_hilliard_2d")
mkpath(OUT_DIR)

const NEL   = 64              # elements per side, linear elements
const KAPPA = 1e-3            # κ: interface width √(2κ) ≈ 0.045, about 3 cells
const MOB   = 1.0             # mobility M

ctx = init_finch("mlir_cahn_hilliard_2d"; verbose = true, linear = :bicgstabl,
                 nonlinear = nonlinear_solver(rtol = 1e-9, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "cahnhilliard"))

domain(2)
mesh(MESH_QUAD; elsperdim = NEL, periodic = (:x, :y))
function_space(order = 1)

c  = variable("c")
mu = variable("mu")
test_symbol("v")

initial(c, (x, y, z, t) ->
    0.05 * (sin(6pi*x)*sin(4pi*y + 1) + sin(4pi*x + 2)*sin(6pi*y) + sin(8pi*x + 1)*sin(2pi*y + 3) +
            sin(2pi*x)*sin(8pi*y + 2) + sin(6pi*x + 3)*sin(6pi*y + 1)))
coefficient("mob", MOB)
coefficient("kappa", KAPPA)

time_interval(0.1)
time_stepper(STEP_BDF2; Nsteps = 500, store_trajectory = true, snapshot_every = 10)

weak_form(c,  "Dt(c)*v + mob*dot(grad(mu), grad(v))")
weak_form(mu, "mu*v - (c*c*c - c)*v - kappa*dot(grad(c), grad(v))")

step_schedule(monolithic(c, mu),
              monitor("mass", "c"),
              monitor("energy", "0.25*(c*c - 1)^2 + 0.5*kappa*dot(grad(c), grad(c))"))
paths = solve()

println("\n=== emitted ===")
foreach(p -> println("  ", p), paths)
println("\nNext:  bash $OUT_DIR/build.sh && bash $OUT_DIR/run.sh")
