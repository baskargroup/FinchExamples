#==============================================================================
examples/mlir_allen_cahn_3d.jl

3-D Allen–Cahn: a spherical droplet of one phase shrinking by mean-curvature
flow. This is the only NONLINEAR 3-D example — Newton against hex geometry,
a combination nothing else exercises.

    ∂u/∂t = ε²·Δu + u − u³      on Ω = (0, 1)³,  no-flux on all six faces

`u = +1` inside the droplet, `−1` outside, with a tanh interface of width
≈ ε√2. The sharp-interface limit of Allen–Cahn is motion by mean curvature;
for a sphere of radius R that gives

    dR/dt = −2ε²/R      ⇒      R(t)² = R₀² − 4ε²·t

so the droplet shrinks and eventually vanishes. That closed form is what
this example checks against — no manufactured forcing needed.

What it stresses that nothing else does:
  • Newton (in-kernel `scf.while`) driving 3-D hex geometry — the dim-3
    det/inverse branch inside a nonlinear solve;
  • a stiff cubic reaction over hundreds of steps in 3-D;
  • no Dirichlet BC anywhere — every face is BC_SYMMETRIC (pure no-flux),
    so the operator has no strong rows at all.

Run:
    julia --project=. examples/mlir_allen_cahn_3d.jl
    bash output/mlir_allen_cahn_3d/build.sh
    bash output/mlir_allen_cahn_3d/run.sh

Then open `results/*.pvd` in ParaView and threshold at u = 0 to watch the
sphere shrink.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_allen_cahn_3d")
mkpath(OUT_DIR)

const EPS2   = 0.002                 # ε²  (interface width ≈ ε√2 ≈ 0.063)
const R0     = 0.30                  # initial droplet radius
const DT     = 0.01
const NSTEPS = 300
const T_END  = DT * NSTEPS           # 3.0

ctx = init_finch("mlir_allen_cahn_3d"; verbose = true, linear = :cg,
                 nonlinear = nonlinear_solver(rtol = 1e-9, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "ac3d"))

domain(3)
mesh(MESH_HEX; elsperdim = 16)
function_space(order = 1)

u = variable("u")
test_symbol("v")

# Pure no-flux: no Dirichlet rows anywhere in the operator.

# tanh droplet centred in the cube — a diffuse interface, not a jump, so
# the initial condition is already close to the Allen–Cahn travelling profile.
initial(u, (x, y, z, t) -> tanh((R0 - sqrt((x-0.5)^2 + (y-0.5)^2 + (z-0.5)^2))
                                / (sqrt(2) * sqrt(EPS2))))

time_interval(T_END)
time_stepper(STEP_EULER_IMPLICIT; dt = DT, store_trajectory = true,
             snapshot_every = 30)

coefficient("eps2", EPS2)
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
println("  bash $OUT_DIR/run.sh")
println()
r_end = sqrt(max(R0^2 - 4 * EPS2 * T_END, 0.0))
println("Sharp-interface prediction:  R(0) = $R0  →  R($T_END) = ",
        round(r_end; digits = 4))
println("  (checked from the u > 0 volume in the run output)")
