#==============================================================================
examples/mlir_porous_plume_3d.jl

A gas plume spreading through a HETEROGENEOUS POROUS BLOCK — degenerate
nonlinear diffusion in 3-D, channelled by a lattice of high-permeability
tubes.

    ∂u/∂t = ∇·( [ k_min + K(y,z)·u² ] ∇u )     on Ω = (0,1)³
    ∂u/∂n = 0                                   on every face (sealed block)

The diffusivity depends on the SOLUTION (`u²`), which is what makes this a
porous-medium problem rather than heat conduction: where `u → 0` the medium
barely conducts, so the plume advances as a SHARP FRONT with finite speed
instead of the instantly-infinite tail of linear diffusion. `k_min` is a
small floor that keeps the Jacobian non-singular in the un-invaded region.

`K(y,z)` is a checkerboard of high-permeability tubes running along x, so
the plume fingers down the open channels and is held back in the tight rock
between them. Open `results/*.pvd` in ParaView and threshold at u ≈ 0.05 to
see the fingers.

Why this example exists — it is complementary to `mlir_allen_cahn_3d`:

  • Allen–Cahn is nonlinear in the REACTION term (`u³·v`), so Newton sees
    only a mass-shaped Jacobian block.
  • Here the nonlinearity is in the DIFFUSION term (`u²·∇u·∇v`), so
    Symbolics produces BOTH block types — `κ(u)∇δ·∇v` (diffusion-shaped)
    and `2u∇u·δ·∇v` (convection-shaped) — in 3-D, each multiplied by a
    spatially varying coefficient.

Sealed faces mean the total mass is conserved exactly by the Galerkin
discretisation (test against v ≡ 1), which the run checks.

Run:
    julia --project=. examples/mlir_porous_plume_3d.jl
    bash output/mlir_porous_plume_3d/build.sh
    bash output/mlir_porous_plume_3d/run.sh
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_porous_plume_3d")
mkpath(OUT_DIR)

const KMIN   = 0.0005      # conductivity floor in the un-invaded rock
const KHI    = 0.40        # permeability inside a channel
const KLO    = 0.004       # permeability in the tight rock between channels
const DT     = 0.005
const NSTEPS = 200
const T_END  = DT * NSTEPS          # 1.0

# perm·u²∇u·∇v gives a non-symmetric Newton Jacobian — BiCGSTAB, not CG.
ctx = init_finch("mlir_porous_plume_3d"; verbose = true, linear = :bicgstab,
                 nonlinear = nonlinear_solver(rtol = 1e-9, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "plume"))

domain(3)
mesh(MESH_HEX; elsperdim = 24)
function_space(order = 1)

u = variable("u")
test_symbol("v")

# Sealed block: no flux anywhere, so nothing leaves and mass is conserved.

# Injected slug near the x = 0.15 face.
initial(u, (x, y, z, t) -> 2.0 * exp(-60 * ((x - 0.15)^2 + (y - 0.5)^2 + (z - 0.5)^2)))

time_interval(T_END)
time_stepper(STEP_EULER_IMPLICIT; dt = DT, store_trajectory = true,
             snapshot_every = 20)

# Checkerboard of high-permeability tubes running along x.
coefficient("kmin", KMIN)
coefficient("perm", (x, y, z, t) ->
    ifelse(sin(4*pi*y) * sin(4*pi*z) > 0.0, KHI, KLO))

weak_form(u, "Dt(u)*v + kmin*grad(u)*grad(v) + perm*u*u*grad(u)*grad(v)")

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
println("After run.sh, expect (all asserted in test/mlir_goldens.jl):")
println("  • total mass conserved to machine precision — sealed faces, and the")
println("    Galerkin discretisation is conservative when v = 1 is in the space")
println("  • ~3.5x more tracer downstream inside the channels than in the")
println("    tight rock — the fingering this example is built to show")
println("  • peak decaying monotonically, 1.97 -> ~0.54")
println()
println("Expect a small NEGATIVE undershoot (~5% of the local peak) just ahead")
println("of the front, relaxing to ~2% by the end. That is standard Galerkin")
println("behaviour at a degenerate front — the scheme has no limiter — not a")
println("solver failure. It is bounded and shrinking, which is what gets checked.")
