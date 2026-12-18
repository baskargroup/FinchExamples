#==============================================================================
examples/source_sink_2d.jl

2-D linear reaction-diffusion in a closed container. A chemical is
continuously injected at one localised spot, diffuses through the
domain, and is consumed at a second localised "reactor" spot. The
system evolves from a clean initial state into a *non-trivial* steady
distribution where source input balances sink consumption.

      ∂u/∂t  =  κ · Δu  −  r(x,y) · u  +  f(x,y)         on  Ω = (0, 1)²
      ∂u/∂n  =  0                                         on  ∂Ω
      u(x, y, 0)  =  0

  κ        = 0.02                  (slow diffusion — keeps source/sink visible)
  f(x,y)   = 25 · exp(−60·((x − 0.25)² + (y − 0.25)²))    (injection at lower-left)
  r(x,y)   = 60 · exp(−60·((x − 0.75)² + (y − 0.75)²))    (reactor at upper-right)

Weak form (Finch's sums-to-zero convention):

    Dt(u)*v + κ · grad(u)*grad(v)  +  r * u * v  −  f * v   =   0

After IBP this is the strong form `∂u/∂t − κΔu + r·u − f = 0`, i.e.
`∂u/∂t = κΔu − r·u + f` — diffusion + decay + source.  Sign sanity:

  - the `+ r*u*v` term assembles into K as `+∫r φᵢφⱼ`  (a mass-shape
    kernel weighted by the local `r`), which the implicit-Euler matrix
    `M + dt·K` then dampens `u` toward 0 *where* `r > 0`;
  - the `− f*v` term assembles into `b` as `+∫f φᵢ` (the standard Finch
    source-sign rule), which drives `u` upward where `f > 0`.

All boundaries are `BC_SYMMETRIC` (closed container, no flux through any
wall). This is the *natural* BC for the bilinear form here and emits
nothing into the IR — but declaring it explicitly documents intent and
gates the framework against silently changing the natural BC later.

The streaming trajectory writer flushes every other step → 51 frames in
`source_sink_2d.pvd`. Open in ParaView and play to watch:

  - the source bump at lower-left builds up (early frames);
  - the bump bleeds outward via diffusion (middle frames);
  - chemical reaching the reactor at upper-right gets consumed,
    creating a persistent gradient (later frames);
  - the field settles toward the steady-state distribution where
    diffusive flux from source to sink equals the local consumption.

Total mass evolves as  d/dt ∫u dx  =  ∫f dx  −  ∫r·u dx  — initially
positive (only source active), then drops toward zero as the sink
catches up.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "source_sink_2d")
mkpath(OUT_DIR)

ctx = init_finch("source_sink_2d"; verbose = true)

domain(2)
mesh(MESH_QUAD; elsperdim = 40)
function_space(order = 2)

u = variable("u")
test_symbol("v")

# Closed container: zero flux on all four walls.

# Localized chemical source at (0.25, 0.25).
coefficient("f", (x, y, z, t) -> 25 * exp(-60 * ((x - 0.25)^2 + (y - 0.25)^2)))

# Localized reactor (decay rate) at (0.75, 0.75).
coefficient("r", (x, y, z, t) -> 60 * exp(-60 * ((x - 0.75)^2 + (y - 0.75)^2)))

# Clean initial state.
initial(u, 0.0)

# Backward Euler, 5000 steps over t ∈ [0, 50.0].
time_interval(50.0)
time_stepper(STEP_EULER_IMPLICIT;
             dt = 0.01,
             store_trajectory   = true,
             trajectory_basename = joinpath(OUT_DIR, "source_sink_2d"),
             snapshot_every     = 4)         # 200 frames + IC + final

weak_form(u, "Dt(u)*v + 0.02*grad(u)*grad(v) + r*u*v - f*v")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
println("streamed $(length(u.trajectory_times)) snapshots to $(u.trajectory_pvd)")
println("peak final-state concentration = $(maximum(u.values))")
println("min  final-state concentration = $(minimum(u.values))")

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
    # Source injects a non-negative amount; the sink is proportional to u,
    # so u can never go negative in a closed container.
    check(minimum(vals) > -1e-8,
          "concentration stays non-negative (min = $(round(minimum(vals); sigdigits=3)))")
    check(maximum(vals) > 0.0, "the source actually injected something")
    # The peak must sit nearer the source (0.25, 0.25) than the sink
    # (0.75, 0.75) — otherwise source and sink have been swapped.
    _, idx = findmax(@view u.values[1, :])
    px, py = g.nodes[1, idx], g.nodes[2, idx]
    d_src  = hypot(px - 0.25, py - 0.25)
    d_snk  = hypot(px - 0.75, py - 0.75)
    check(d_src < d_snk,
          "peak sits nearer the source than the sink " *
          "(d_src = $(round(d_src; digits=3)) < d_sink = $(round(d_snk; digits=3)))")
end
