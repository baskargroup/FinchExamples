#==============================================================================
examples/mlir_phase_separation_2d.jl

Allen–Cahn PHASE SEPARATION (spinodal decomposition) on the MLIR path —
a nearly-uniform mixture destabilizes into ±1 domains that coarsen, in
a plate made of TWO SUBSTANCES with different interface properties:

    u_t = ε²(x)·Δu + u − u³      on Ω = (0, 1)², PERIODIC in x and y

    ε²(x) = 0.001   for x < 0.5   (substance A: fine domains,
                                    slow coarsening)
            0.002   for x ≥ 0.5   (substance B: thicker interfaces,
                                    2× faster coarsening — V = ε²·κ)

  u(x, 0) — a small deterministic multi-mode perturbation around the
  mixed state u = 0 (pseudo-random spinodal seeds; kept closed-form so
  the symbolic tracer handles it and both backends match bit-for-bit).
  Every mode is 1-periodic, as a periodic domain requires:

      u₀ = 0.05·[sin(2π·5x)sin(2π·3y) + sin(2π·3x + 1)sin(2π·6y + 2)
                 + sin(2π·8x + 3)sin(2π·2y + 1) + sin(2πx + 2)sin(2π·3y)]

Periodic in both directions: the classic setting for spinodal
decomposition — no walls, so domains coarsen without boundary effects
and wrap across the edges of the plate (watch a domain leave through one
side and re-enter at the other). The substance contrast now meets twice,
at x = 0.5 and across the x seam.

Dynamics: the mixed state u = 0 is UNSTABLE (linearizing gives
u_t = ε²Δu + u — long modes grow like e^t), so the perturbation
saturates into u = ±1 domains by t ≈ 4; the labyrinthine pattern then
coarsens by mean-curvature flow (V = ε²·κ). Watch the right half
(substance B) coarsen visibly faster than the left — the same
separation physics at two different material scales, with the
interface pinned to the material boundary contrast at x = 0.5.

Machinery on display: cubic nonlinearity via Symbolics-linearized
Newton (in-kernel), `ifelse` discontinuous coefficient inside a
NONLINEAR problem, multi-mode traced IC, a fully periodic mesh.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_phase_separation_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_phase_separation_2d"; verbose = true, linear = :cg,
                 nonlinear = nonlinear_solver(rtol = 1e-10, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "phasesep"))

domain(2)
mesh(MESH_QUAD; elsperdim = 100, periodic = (:x, :y))
function_space(order = 1)

u = variable("u")
test_symbol("v")


initial(u, (x, y, z, t) ->
    0.05 * (sin(10pi*x)*sin(6pi*y) +
            sin(6pi*x + 1)*sin(12pi*y + 2) +
            sin(16pi*x + 3)*sin(4pi*y + 1) +
            sin(2pi*x + 2)*sin(6pi*y)))

# Substance A (left): fine, slow.  Substance B (right): coarse, fast.
coefficient("eps2", (x, y, z, t) -> ifelse(x < 0.5, 0.001, 0.002))

time_interval(25.0)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.05, snapshot_every = 10)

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
println("  bash $OUT_DIR/run.sh     # 500 steps: separation by t≈5, then coarsening")
