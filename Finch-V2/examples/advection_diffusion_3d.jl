#==============================================================================
examples/advection_diffusion_3d.jl

3-D advection-diffusion of a tracer Gaussian on the unit cube. No
Dirichlet boundaries — all six faces use `BC_SYMMETRIC`, the natural
boundary condition (∂u/∂n = 0) for the diffusive part. The convection
term doesn't contribute a boundary integral, so material advects toward
the outflow faces and the only thing stopping it from "leaving" is that
finite-element domains are closed: matter piles up near the outflow
corner instead of disappearing. There is no Dirichlet "wall" pinning
the solution to zero anywhere.

    PDE (strong, Finch's sums-to-zero convention applied below):

        ∂u/∂t  −  D · Δu  +  b⃗ · ∇u  =  0      on  Ω = (0, 1)³
        ∂u/∂n  =  0                              on  ∂Ω  (BC_SYMMETRIC)
        u(x, y, z, 0)  =  exp(−80 · ‖(x − 0.25, y − 0.25, z − 0.25)‖²)

    Weak form:

        Dt(u)·v  +  D · ∇u · ∇v  +  (b⃗ · ∇u) · v  =  0

The constant velocity `b⃗ = (0.8, 0.6, 0.4)` carries the blob toward the
(+x, +y, +z) corner. Diffusion `D = 0.01` smears it out as it travels.

This example exercises **two** capabilities the legacy (test_op, trial_op)
switch couldn't write: the constant *vector* coefficient `b⃗` declared via
`coefficient("b", [0.8, 0.6, 0.4])`, and the mixed `(test = :value,
trial = :grad)` convection term `dot(b, grad(u))*v`. The symbolic
flow expands the dot product at parse time into three scalar product
terms `b_k · ∂u/∂x_k · v`. The Axis-A fusion pass then fuses every
spatial Term (the 3 diffusion + 3 convection terms) into ONE
`IRGenericLoop` per element targeting the `:K` block, with the body
being a sum of per-Term contributions. The mass term (`Dt(u)·v`)
becomes its own fused block targeting `:M`.

Output: a streaming `.pvd` series of `.vtu` frames. Open in ParaView
and press Play to watch the blob drift toward the upper-right-back
corner while spreading by diffusion.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "advection_diffusion_3d")
mkpath(OUT_DIR)

ctx = init_finch("advection_diffusion_3d"; verbose = true)

domain(3)
mesh(MESH_HEX; elsperdim = 16)
function_space(order = 2)

u = variable("u")
test_symbol("v")

# ---------- boundaries -----------------------------------------------------
# All six faces use BC_SYMMETRIC — the *natural* BC for the diffusive
# bilinear form. Concretely:
#   * No row replacement on K (unlike BC_DIRICHLET).
#   * No face source added to b (unlike BC_NEUMANN with a non-zero h).
#   * The boundary integral from integration-by-parts on the diffusion
#     term vanishes because we want ∂u/∂n = 0.
# Net effect: the boundary is "transparent" to diffusion and the
# convection term doesn't see it as a wall either.

# ---------- coefficients ---------------------------------------------------
# Vector velocity field (constant).
coefficient("b", [0.8, 0.6, 0.4])
# Scalar diffusion.
coefficient("D", 0.01)

# ---------- initial condition ----------------------------------------------
# Gaussian blob centred at (0.25, 0.25, 0.25), σ ≈ 0.11.
initial(u, (x, y, z, t) -> exp(-80 * ((x - 0.25)^2 + (y - 0.25)^2 + (z - 0.25)^2)))

# ---------- time stepping --------------------------------------------------
# Backward Euler, dt = 0.005, T = 0.6 → 120 steps.
time_interval(0.6)
time_stepper(STEP_EULER_IMPLICIT;
             dt                  = 0.005,
             store_trajectory    = true,
             trajectory_basename = joinpath(OUT_DIR, "advection_diffusion_3d"),
             snapshot_every      = 1)

# ---------- weak form ------------------------------------------------------
# Dt(u)·v  +  D · ∇u · ∇v  +  (b⃗ · ∇u) · v  =  0
#
# After the parser's symbolic expansion this becomes 7 Terms per element:
#   1: Dt(u)·v              (mass, target=:M)
#   2..4: D · ∂_k u · ∂_k v   for k = 1, 2, 3 (stiffness, target=:K)
#   5..7: b_k · ∂_k u · v     for k = 1, 2, 3 (convection, target=:K)
# Axis-A fuses the 6 spatial Terms into ONE `IRGenericLoop` (target=:K)
# and the 1 temporal Term into another (target=:M). Per-coef-set
# deduplication assigns one `_cq_<id>` buffer to `{D}` and one to
# each of `{b_1}, {b_2}, {b_3}`.
weak_form(u, "Dt(u)*v + D*grad(u)*grad(v) + dot(b, grad(u))*v")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
println()
println("streamed $(length(u.trajectory_times)) snapshots to $(u.trajectory_pvd)")
println("times = ", u.trajectory_times[1:min(5, end)], " … ", u.trajectory_times[end])
println("peak final-state tracer = $(maximum(u.values))")
println("min  final-state tracer = $(minimum(u.values))")

# Position of the peak (rough centre-of-mass diagnostic).
let g = ctx.grid
    val, idx = findmax(@view u.values[1, :])
    println("peak located near (",
            round(g.nodes[1, idx], digits = 3), ", ",
            round(g.nodes[2, idx], digits = 3), ", ",
            round(g.nodes[3, idx], digits = 3), ")  (started near (0.25, 0.25, 0.25))")
end

# ---- physics checks -------------------------------------------------------
# These run every time the example does, and every time `test/examples.jl`
# does. They are what turns this from a picture into a regression.
function check(cond, msg)
    cond || error("PHYSICS CHECK FAILED: " * msg)
    println("  ok  " * msg)
end
println()
println("=== physics checks ===")

let vals = u.values[1, :], g = ctx.grid
    check(all(isfinite, vals), "solution is finite")
    check(maximum(vals) < 1.0,
          "plume peak diffused below the initial 1.0 ($(round(maximum(vals); digits=5)))")
    # Closed box (all faces BC_SYMMETRIC) and no source ⇒ the tracer can
    # only spread, never exceed its initial bound or go meaningfully negative.
    check(minimum(vals) > -0.05,
          "no large undershoot (min = $(round(minimum(vals); sigdigits=3)))")
    # The peak must have been ADVECTED away from where it started.
    _, idx = findmax(@view u.values[1, :])
    moved = hypot(g.nodes[1, idx] - 0.25, g.nodes[2, idx] - 0.25,
                  g.nodes[3, idx] - 0.25)
    check(moved > 0.02,
          "plume centre advected away from its release point (moved $(round(moved; digits=3)))")
end
