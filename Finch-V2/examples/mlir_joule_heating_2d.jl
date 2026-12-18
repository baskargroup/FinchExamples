#==============================================================================
examples/mlir_joule_heating_2d.jl

A resistive strip heated by its own current, coupled both ways and iterated
to convergence every step with `segregated`:

    −∇·(σ ∇φ) = 0                     φ = 1 on the left electrode, 0 on the right
    T_t − ∇·(k ∇T) = σ |∇φ|²          T = 0 at both electrodes (heat sinks)

    σ(x, T) = σ₀(x) / (1 + α T)       a metal: it conducts worse as it heats

Two insulating slots (σ₀ = 10⁻⁴) cut into the strip from top and bottom
leave a narrow neck at x = ½. The current crowds through it, so the neck
heats fastest; there the conductivity drops, which pushes the current to the
neck's edges and lowers the total power at the fixed voltage.

Each Crank–Nicolson step runs `segregated(phi, T; max_iter, tol)`: φ with σ at
the latest T, then T heated by the latest φ, repeated until neither changes
by more than `tol` relative (L² norm) over a pass. The pass count is a column
of results/monitors.csv (`passes_phi_T`). `step_schedule(phi, T)` instead
would solve each once per step, so T would heat with a σ one solve behind.
φ has no time derivative: it is solved at each step's time, and the source
in T's Crank–Nicolson step reads it at both ends of the step.

Monitors: power ∫σ|∇φ|² (falls as the neck heats), heat ∫T; Tpeak is the
running maximum of T (an update).

    julia --project=. examples/mlir_joule_heating_2d.jl
    bash output/mlir_joule_heating_2d/build.sh
    bash output/mlir_joule_heating_2d/run.sh    # results/monitors.csv
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_joule_heating_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_joule_heating_2d"; verbose = true,
                 linear = linear_solver(method = :cg, tol = 1e-10, max_iter = 20000),
                 nonlinear = nonlinear_solver(rtol = 1e-10, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "joule"))

domain(2)
mesh(MESH_QUAD; elsperdim = 64)
function_space(order = 2)

phi   = variable("phi")
T     = variable("T")
Tpeak = variable("Tpeak")
test_symbol("v")

boundary(phi, :xmin, BC_DIRICHLET, 1.0); boundary(phi, :xmax, BC_DIRICHLET, 0.0)
boundary(T, :xmin, BC_DIRICHLET, 0.0);   boundary(T, :xmax, BC_DIRICHLET, 0.0)

# Insulating slots: |x − ½| < 0.04 outside the neck |y − ½| < 0.15.
coefficient("sig0", (x, y, z, t) -> ifelse(abs(x - 0.5) < 0.04, ifelse(abs(y - 0.5) < 0.15, 1.0, 1e-4), 1.0))
coefficient("alpha", 1.0)
coefficient("k", 0.05)

time_interval(1.0)
time_stepper(STEP_CRANK_NICOLSON; Nsteps = 50, store_trajectory = true, snapshot_every = 5)

const SIGMA = "sig0*pow(1 + alpha*T, -1)"
weak_form(phi, "$SIGMA*dot(grad(phi), grad(v))")
weak_form(T, "Dt(T)*v + k*dot(grad(T), grad(v)) - $SIGMA*dot(grad(phi), grad(phi))*v")

step_schedule(segregated(phi, T; max_iter = 25, tol = 1e-8),
              update(Tpeak => "max(T, Tpeak)"),
              monitor("power", "$SIGMA*dot(grad(phi), grad(phi))"),
              monitor("heat", "T"))
paths = solve()

println("\n=== emitted ===")
foreach(p -> println("  ", p), paths)
println("\nNext:  bash $OUT_DIR/build.sh && bash $OUT_DIR/run.sh")
