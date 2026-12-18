#==============================================================================
examples/mlir_orbiting_source_2d.jl

Showcase: a heated plate with an ORBITING laser source on the MLIR
path — every scheduling feature of the traits-driven planner in one
problem.

    ∂u/∂t − ∇·( κ(x, y, t) ∇u ) = f(x, y, t)     on Ω = (0, 1)²

  κ — a low-conductivity circular inclusion in the plate centre,
      globally pulsing in time (`ifelse` branching + t-dependence):
        κ = ifelse((x−½)² + (y−½)² < 0.04, 0.05, 0.5) · (1 + ½·sin(2πt))
  f — a Gaussian "laser" orbiting the inclusion once per unit time:
        f = 20·exp(−((x−cx)² + (y−cy)²)/0.01),
        cx = ½ + 0.3·cos(2πt),  cy = ½ + 0.3·sin(2πt)

  BCs — one of each kind, mixing constant and time-dependent (payloads
  in Finch's residual convention — see the sign NOTE below):
    x = 0 (BID 1): Dirichlet, PULSING hot wall  u = ¼·(1 − cos(2πt))
    x = 1 (BID 2): Dirichlet, constant          u = 0
    y = 0 (BID 3): Neumann, pulsed heat influx (Gaussian in x, 2 pulses/unit t)
    y = 1 (BID 4): Robin, convective heat absorption (constant)

What the planner does with this (see docs/specs/04_fem_ir.md):
  @geometry      [once]     detJ, grad_phys, quadrature coords hoisted
  @assemble      [once]     M_op (mass is time-independent) + b_const
                            (the constant Robin face source)
  @assemble_step [per_step] A_op = M + dt·K reassembled at t_eval
                            (κ depends on t) + b_t (t-dep volume source
                            and the t-dep Neumann face flux)
  @step          [per_step] matvec + axpby + CG solve
Dirichlet: BID 2 ships a precomputed values slot; BID 1 is evaluated
INSIDE the solver callable at the live t (no per-step slot at all).

The driver writes 40 snapshots; run.sh converts them to VTU — open
results/*.pvd in ParaView and watch the hot spot orbit the insulating
inclusion while the walls pulse.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_orbiting_source_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_orbiting_source_2d"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "orbit"))

domain(2)
mesh(MESH_QUAD; elsperdim = 32)
function_space(order = 2)

u = variable("u")
test_symbol("v")

boundary(u, 1, BC_DIRICHLET, (x, y, z, t) -> 0.25 * (1 - cos(2pi*t)))
boundary(u, 2, BC_DIRICHLET, 0.0)
# NOTE the signs: Finch's residual convention for the heat form
# `Dt(u)*v + kappa*grad(u)*grad(v)` means Neumann/Robin payloads carry
# a −κ factor (see the note in examples/heat_2d_mixed_bc.jl): heat
# INflow needs a negative Neumann payload, and a stabilising Robin
# absorption term needs a negative alpha.
# Bids 3 (pulsed inflow) and 4 (absorbing) are weak-form terms below.

initial(u, 0.0)

coefficient("kappa",
    (x, y, z, t) -> ifelse((x - 0.5)^2 + (y - 0.5)^2 < 0.04, 0.05, 0.5) *
                    (1 + 0.5*sin(2pi*t)))
coefficient("f",
    (x, y, z, t) -> 20 * exp(-((x - 0.5 - 0.3*cos(2pi*t))^2 +
                               (y - 0.5 - 0.3*sin(2pi*t))^2) / 0.01))

time_interval(1.0)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.005, snapshot_every = 5)

coefficient("h3",
    (x, y, z, t) -> -1.5 * exp(-(x - 0.5)^2 / 0.02) * (0.5 + 0.5*cos(4pi*t)))

# `∂u/∂n = h` on bid 3 contributes `+h*v*ds(3)`; the absorbing Robin on
# bid 4 (α = -2, β = 1, γ = 0) contributes the bilinear `-(α/β)*u*v*ds(4)`
# = `+2*u*v*ds(4)`. The bid-3 payload depends on t, which puts that surface
# source on the per-step schedule automatically.
weak_form(u, "Dt(u)*v + kappa*grad(u)*grad(v) - f*v" *
             " + h3*v*ds(3) + 2.0*u*v*ds(4)")

paths = solve(u)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh   # iree-compile → vmfb, then cmake --build")
println("  bash $OUT_DIR/run.sh     # driver: 200 steps, 40 snapshots → VTU")
println("  paraview $OUT_DIR/results/*.pvd")
