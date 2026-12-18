#==============================================================================
examples/heat_2d.jl

2-D heat equation on the unit square with homogeneous Dirichlet BCs.
Demonstrates streaming trajectory output: each snapshot is flushed
directly to disk during the time loop, so memory usage stays O(n_nodes)
regardless of the step count.

    ∂u/∂t  =  κ · (∂²u/∂x² + ∂²u/∂y²)        on  Ω = (0, 1)²,  t ∈ (0, T]
    u  =  0                                  on  ∂Ω
    u(x, y, 0)  =  exp(−80 · ((x − 0.3)² + (y − 0.3)²))
                   + exp(−80 · ((x − 0.7)² + (y − 0.7)²))

Two Gaussian heat spots — one at (0.3, 0.3), another at (0.7, 0.7) —
both decay through diffusion. The .pvd series opens in ParaView as an
animation.

  Open `heat_2d.pvd` in ParaView and hit "Play" to scrub through the
  snapshots produced by this example.

`time_stepper(...; store_trajectory = true)` enables streaming output:
the kernel opens a `paraview_collection` at the start, flushes a `.vtu`
after each step, and closes the `.pvd` at the end. Use `snapshot_every =
k` to thin the snapshots (defaults to 1 = every step).

For the "source appears here, then disappears, then appears there"
scenario, we'd additionally need POLICY_TIME_DEP_RHS (re-assemble the
source vector inside the time loop) — that's a follow-up phase.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "heat_2d")
mkpath(OUT_DIR)

ctx = init_finch("heat_2d"; verbose = true)

domain(2)
mesh(MESH_QUAD; elsperdim = 32)
function_space(order = 2)

u = variable("u")
test_symbol("v")

# Dirichlet u = 0 on all four sides.
for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

# Two-bump Gaussian initial condition.
initial(u,
    (x, y, z, t) -> exp(-80 * ((x - 0.3)^2 + (y - 0.3)^2)) +
                    exp(-80 * ((x - 0.7)^2 + (y - 0.7)^2)))

# Time-stepping: Backward Euler, 100 steps to t = 0.1.
# Streaming trajectory: every step is flushed directly to disk as
# `heat_2d_00001.vtu` ... `heat_2d_00101.vtu` plus a `heat_2d.pvd` index.
# To thin the output, e.g. snapshot every 10 steps, pass `snapshot_every = 10`.
time_interval(0.1)
time_stepper(STEP_EULER_IMPLICIT;
             dt = 0.001,
             store_trajectory = true,
             trajectory_basename = joinpath(OUT_DIR, "heat_2d"))

# Heat equation with a constant diffusivity κ = 0.2.
weak_form(u, "Dt(u)*v + 0.2*grad(u)*grad(v)")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
println("streamed $(length(u.trajectory_times)) snapshots to $(u.trajectory_pvd)")
println("times = ", u.trajectory_times[1:min(5, end)], " ... ", u.trajectory_times[end])

# ---- physics checks -------------------------------------------------------
# These run every time the example does, and every time `test/examples.jl`
# does. They are what turns this from a picture into a regression.
function check(cond, msg)
    cond || error("PHYSICS CHECK FAILED: " * msg)
    println("  ok  " * msg)
end
println()
println("=== physics checks ===")

let vals = u.values[1, :], peak0 = 1.0   # IC peak: two Gaussians of height 1
    check(all(isfinite, vals), "solution is finite")
    check(maximum(vals) < peak0,
          "peak decayed below the initial value ($(round(maximum(vals); digits=5)) < $peak0)")
    check(maximum(vals) > 0.0, "some heat remains (not decayed to nothing)")
    # Homogeneous Dirichlet + no source ⇒ discrete maximum principle: the
    # solution can never exceed its initial bound, nor go below 0.
    check(minimum(vals) > -1e-8,
          "no spurious undershoot below 0 (min = $(round(minimum(vals); sigdigits=3)))")
end
