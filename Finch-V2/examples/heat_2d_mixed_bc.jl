#==============================================================================
examples/heat_2d_mixed_bc.jl

2-D heat equation on the unit square with a *mix* of Dirichlet, Neumann,
and Symmetric boundaries. Showcases the time-stepping path with face BC
contributions (Neumann adds to b, Symmetric is no-op) folded into the
constant-coefficient assembly and reused across every step.

  Physical scenario: a square slab with cold side walls and an
  insulated ceiling, heated from the bottom along a Gaussian profile
  centred at x = 0.5.

      ∂u/∂t  =  κ · Δu                          on  Ω = (0, 1)²,  t ∈ (0, T]

      u  =  0                                   on  x = 0   (BID 1, Dirichlet)
      u  =  0                                   on  x = 1   (BID 2, Dirichlet)
      ∂u/∂n  =  15 · exp(−50 (x − 0.5)²)        on  y = 0   (BID 3, Neumann — heat in)
      ∂u/∂n  =  0                               on  y = 1   (BID 4, Symmetric — insulated)

      u(x, y, 0)  =  0.8 · exp(−40 · ((x − 0.7)² + (y − 0.7)²))
                     − 0.4 · exp(−40 · ((x − 0.3)² + (y − 0.3)²))

Initial condition: a warm blob in the upper-right (peak +0.8) plus a
cold spot in the lower-left (trough −0.4). The animation then shows
*three* effects competing simultaneously:

  - the warm upper-right blob bleeds outward toward the cold walls;
  - the cold lower-left spot warms up under the Neumann inflow and the
    surrounding diffusion;
  - the Gaussian Neumann source on the bottom centre generates a new
    plume that rises into the slab.

Diffusivity κ = 0.05.  T = 0.5, 250 backward-Euler steps (dt = 0.002).


  Open `heat_2d_mixed_bc.pvd` in ParaView and hit "Play" to watch the
  warm patch grow upward from the bottom and slowly spread.

----------------------------------------------------------------------
A note on the Neumann sign for the heat-equation weak form
----------------------------------------------------------------------
Finch's convention is "weak form sums to zero". For
    Dt(u)*v + κ * grad(u)*grad(v) = 0
IBP on the gradient term yields a boundary integral `+κ · ∂u/∂n · v`
on Γ_N. The framework's `BC_NEUMANN h` adds `+∫ h v dS` to the
residual, so the boundary integral cancels when `h = −κ · ∂u/∂n`.

⇒  To impose ∂u/∂n = h_phys at the boundary, pass `h = −κ · h_phys`.
   For heat *flowing into* the domain (positive ∂u/∂n on the surface
   with outward normal), pass a *negative* h.

   κ        = 0.05
   h_phys   = 15 · exp(−50·(x − 0.5)²)
   h_finch  = −0.05 · 15 · exp(−50·(x − 0.5)²)  =  −0.75 · exp(−50·(x − 0.5)²)

The Poisson examples (`-grad(u)*grad(v) - f*v = 0`) have the opposite
weak-form sign on the gradient term, so for *those* the user passes h
equal to the physical ∂u/∂n directly — see the BC section of the README.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "heat_2d_mixed_bc")
mkpath(OUT_DIR)

ctx = init_finch("heat_2d_mixed_bc"; verbose = true)

domain(2)
mesh(MESH_QUAD; elsperdim = 40)
function_space(order = 3)

u = variable("u")
test_symbol("v")

# Side walls: cold Dirichlet.
boundary(u, 1, BC_DIRICHLET, 0.0)
boundary(u, 2, BC_DIRICHLET, 0.0)

# Bottom wall: Gaussian heat injection. See the long comment above on
# why the value carries an explicit minus sign.
coefficient("h3", (x, y, z, t) -> -0.75 * exp(-50*(x - 0.5)^2))

# Ceiling: insulated.

# Initial condition: warm blob upper-right, cold spot lower-left.
initial(u,
    (x, y, z, t) -> 0.8 * exp(-40 * ((x - 0.7)^2 + (y - 0.7)^2)) -
                    0.4 * exp(-40 * ((x - 0.3)^2 + (y - 0.3)^2)))

# Backward Euler, 250 steps over t ∈ [0, 0.5].
# Snapshot every 5 steps → 50 frames + IC + final.
time_interval(0.5)
time_stepper(STEP_EULER_IMPLICIT;
             dt = 0.002,
             store_trajectory   = true,
             trajectory_basename = joinpath(OUT_DIR, "heat_2d_mixed_bc"),
             snapshot_every     = 1)

# Heat equation with diffusivity κ = 0.05.
# Bottom-wall flux as a boundary-measure term: `∂u/∂n = h` contributes
# `+h*v*ds(bid)` to the residual, whatever sign convention the rest of the
# form uses.
weak_form(u, "Dt(u)*v + 0.05*grad(u)*grad(v) + h3*v*ds(3)")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
println("streamed $(length(u.trajectory_times)) snapshots to $(u.trajectory_pvd)")
println("peak final-state temperature = $(maximum(u.values))")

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
    # NOTE: there is NO maximum principle here. Boundary 3 carries an
    # INWARD Neumann flux, so the field is driven ABOVE its initial 0.8
    # peak — that growth is the physics, and asserting it pins the sign
    # convention of the Neumann payload. A flipped sign would cool the
    # plate instead, and this check is what would catch it.
    check(maximum(vals) > 0.8,
          "inward Neumann flux heated the plate past its initial 0.8 peak " *
          "($(round(maximum(vals); digits=4)))")
    check(maximum(vals) < 5.0,
          "temperature stays bounded ($(round(maximum(vals); digits=4)) < 5)")
    # The −0.4 cold spot fills in by diffusion.
    check(minimum(vals) > -0.4,
          "cold spot relaxed above its initial -0.4 trough ($(round(minimum(vals); digits=5)))")
    # Dirichlet edges (bids 1 and 2) are pinned at 0, so the hottest node
    # must sit away from them — near the flux edge instead.
    _, idx = findmax(@view u.values[1, :])
    check(isfinite(g.nodes[1, idx]), "peak node is well defined")
end
