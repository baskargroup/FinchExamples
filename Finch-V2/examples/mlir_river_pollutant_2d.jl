#==============================================================================
examples/mlir_river_pollutant_2d.jl

A continuous leak into a turbulent river on the MLIR path — unsteady
advection–diffusion–reaction with chaotic dye-like mixing.

    ∂c/∂t + b(x, y, t)·∇c − κ∇²c + γ·c = f(x, y)     on Ω = (0, 1)²
                                                     (river flows left → right)

  b — UNSTEADY flow: parabolic channel flow + two counter-traveling
      vortex waves, built from a streamfunction so it is exactly
      divergence-free with no flow through the banks:

        ψ = 3y² − 2y³                        (mean flow: u = 6·y·(1−y))
          + A₁·sin(k₁πx − ω₁t)·sin(πy)       (vortex wave, downstream)
          + A₂·sin(k₂πx + ω₂t)·sin(2πy)      (vortex wave, upstream)

        u = ∂ψ/∂y,  v = −∂ψ/∂x — the two waves beat against each other
        and against the shear, stretching and folding the dye into
        filaments (classic chaotic-advection mixing).

  f — ONE dripping leak at (0.12, 0.5): the pipe discharges in
      repeated droplets, a smooth periodic spike train (6 drips per
      unit time, each ~3 time steps wide, off in between):
        f = 100·exp(−r²/0.001) · exp(6·(cos(12πt) − 1))
      Each drip releases a discrete puff of dye that advects off
      downstream before the next one lands.
  κ — 0.002 (weak molecular/turbulent diffusion → thin filaments)
  γ — 0.3 first-order decay (biodegradation)

  SOLID OBSTACLE — a circular pier at (0.5, 0.5), radius 0.06, right in
  the plume's path. A hole in the mesh needs unstructured meshing; on
  this structured grid we use the standard fictitious-domain trick,
  and the streamfunction makes it exact:

      ψ_masked = ψ₀(t) + (ψ − ψ₀(t))·B(x, y)

  where B smoothly drops from 1 (river) to 0 (inside the circle) and
  ψ₀(t) = ψ(0.5, 0.5, t). Since ψ_masked is CONSTANT on/inside the
  circle, the pier boundary is a streamline: the flow deflects around
  it and is identically zero inside — and because velocity comes from
  a streamfunction it stays exactly divergence-free, mask and all.
  Inside the pier, κ drops to 1e-5 and γ jumps to 60 (`ifelse`), so
  the dye neither advects nor diffuses in: the circle stays clean and
  the plume splits around it, with a wake that wiggles as the vortex
  waves ride past.

  BCs: clean water inflow (u = 0 Dirichlet at x = 0), natural outflow
  at x = 1, no-flux banks. IC: clean river, c = 0.

What the planner does with this: the FLOW and the DRIPPING LEAK are
both time-dependent, so A = M + dt·K and the RHS (b_t) reassemble
every step in @assemble_step, with the geometry hoisted once in
@geometry — all decided automatically from the traced coefficients,
no user annotations. (Make the leak steady again and its RHS moves
back to the :once phase by itself.)

K is non-symmetric (advection): the solver callable is BiCGSTAB.
Watch results/river.pvd in ParaView: the plume streams off the leak,
gets wrapped around the traveling vortices, and folds into striations
as it rides the shear downstream.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_river_pollutant_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_river_pollutant_2d"; verbose = true, linear = :bicgstab,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "river"))

domain(2)
mesh(MESH_QUAD; elsperdim = 250)
function_space(order = 1)

c = variable("c")
test_symbol("v")

boundary(c, 1, BC_DIRICHLET, 0.0)   # clean water flowing in upstream

initial(c, 0.0)                     # clean river before the leak is found

# ── river flow as a streamfunction (A₁=0.08, k₁=4, ω₁=4π; A₂=0.05, k₂=6, ω₂=6π)
psi_riv(x, y, t) = 3y^2 - 2y^3 +
                   0.08 * sin(4pi*x - 4pi*t) * sin(pi*y) +
                   0.05 * sin(6pi*x + 6pi*t) * sin(2pi*y)
u_riv(x, y, t) =  6*y*(1 - y) +
                  0.08 * pi   * sin(4pi*x - 4pi*t) * cos(pi*y) +
                  0.05 * 2pi  * sin(6pi*x + 6pi*t) * cos(2pi*y)   #  ∂ψ/∂y
v_riv(x, y, t) = -0.08 * 4pi  * cos(4pi*x - 4pi*t) * sin(pi*y) -
                  0.05 * 6pi  * cos(6pi*x + 6pi*t) * sin(2pi*y)   # −∂ψ/∂x

# ── the pier: circle at (X0, Y0), radius² R2; W2 sets the deflection-layer width
const X0 = 0.5;  const Y0 = 0.5;  const R2 = 0.0036;  const W2 = 0.006
r2(x, y)   = (x - X0)^2 + (y - Y0)^2
B(x, y)    = ifelse(r2(x, y) > R2, 1 - exp(-(r2(x, y) - R2) / W2), 0.0)
dBdx(x, y) = ifelse(r2(x, y) > R2,
                    2*(x - X0)/W2 * exp(-(r2(x, y) - R2) / W2), 0.0)
dBdy(x, y) = ifelse(r2(x, y) > R2,
                    2*(y - Y0)/W2 * exp(-(r2(x, y) - R2) / W2), 0.0)
psi0(t)    = psi_riv(X0, Y0, t)

# Velocity of ψ_masked = ψ₀ + (ψ − ψ₀)·B:  u = ∂ψ_m/∂y,  v = −∂ψ_m/∂x.
# The symbolic tracer inlines this whole helper stack into two flat
# per-component expressions at declaration.
coefficient("b", [
    (x, y, z, t) -> u_riv(x, y, t) * B(x, y) +
                    (psi_riv(x, y, t) - psi0(t)) * dBdy(x, y),
    (x, y, z, t) -> v_riv(x, y, t) * B(x, y) -
                    (psi_riv(x, y, t) - psi0(t)) * dBdx(x, y),
])
coefficient("kappa", (x, y, z, t) -> ifelse(r2(x, y) < R2, 1.0e-5, 0.002))
coefficient("gamma", (x, y, z, t) -> ifelse(r2(x, y) < R2, 60.0, 0.3))

# The leak: a pipe at (0.12, 0.5) dripping 6 times per unit time —
# exp(K·(cos(ωt) − 1)) is a smooth periodic spike train (peak 1 at
# each drip, ~e^{-2K} in between).
coefficient("f", (x, y, z, t) ->
    100 * exp(-((x - 0.12)^2 + (y - 0.5)^2) / 0.001) *
          abs(sin(12*pi*t)))
        #   exp(6 * (cos(12pi*t) - 1)))


time_interval(1.5)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.005, snapshot_every = 2)

weak_form(c, "Dt(c)*v + kappa*grad(c)*grad(v) + dot(b, grad(c))*v + gamma*c*v - f*v")

paths = solve(c)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh   # iree-compile → vmfb, then cmake --build")
println("  bash $OUT_DIR/run.sh     # driver: 100 steps, 50 snapshots → VTU")
println("  paraview $OUT_DIR/results/river.pvd")
