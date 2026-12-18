#==============================================================================
examples/mlir_rf_ablation_2d.jl

Radio-frequency tissue ablation — a staggered multiphysics schedule with
four fields on one mesh:

  φ    electric potential (quasi-static, solved every step)
           −∇·(σ(T) ∇φ) = s(x)                    walls grounded, φ = 0
  T    temperature [K], Pennes bioheat equation
           ρc T_t − ∇·(k∇T) + w (T − 310) = σ(T) |∇φ|²      walls at 310 K
  Ω    Arrhenius tissue damage, Ω_t = A exp(−Ea / (R T))   (update)
  Tmax peak temperature reached so far                       (update)

    σ(T) = σ₀ (1 + α (T − 310))   — tissue conducts better as it heats

A current-controlled electrode at the centre of a 4 cm slab injects I₀ per
metre of depth (2-D) through a Gaussian source s(x). Joule heating σ|∇φ|²
is concentrated around it; as the tissue warms σ rises, so for a fixed
current the heating falls (|J|²/σ) — the impedance feedback real
generators see. Where Ω ≥ 1 (63 % cell death) the tissue is ablated.

Each step runs the schedule in order: φ with σ at the current T, then T
heated by the new φ (σ(T)|∇φ|² is affine in T, so one linear solve, with
the operator re-assembled each step — no Newton), then
the two pointwise updates. Monitors record the power and the lesion area.
Expected after 60 s: peak ≈ 66 °C, lesion ≈ 35 mm², power 328 → 278 W/m.

    julia --project=. examples/mlir_rf_ablation_2d.jl
    bash output/mlir_rf_ablation_2d/build.sh
    bash output/mlir_rf_ablation_2d/run.sh    # results/monitors.csv
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_rf_ablation_2d")
mkpath(OUT_DIR)

const L   = 0.04          # slab side [m]
const A_E = 1.0e-3        # electrode radius [m]
const I0  = 15.0          # electrode current per unit depth [A/m]

ctx = init_finch("mlir_rf_ablation_2d"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "rfa"))

domain(2)
mesh(MESH_QUAD; elsperdim = 48, interval = (0.0, L))
function_space(order = 2)

phi   = variable("phi")
T     = variable("T")
Omega = variable("Omega")
Tmax  = variable("Tmax")
test_symbol("v")

for b in (:xmin, :xmax, :ymin, :ymax)
    boundary(phi, b, BC_DIRICHLET, 0.0)
    boundary(T,   b, BC_DIRICHLET, 310.0)
end
initial(T, 310.0); initial(Omega, 0.0); initial(Tmax, 310.0)

coefficient("s", (x, y, z, t) ->
    I0 / (pi * A_E^2) * exp(-((x - L/2)^2 + (y - L/2)^2) / A_E^2))
coefficient("sig0", 0.33)     # S/m
coefficient("alpha", 0.015)   # 1/K
coefficient("k", 0.5)         # W/(m K)
coefficient("rhoc", 3.6e6)    # J/(m³ K)
coefficient("wb", 2.7e4)      # perfusion, W/(m³ K)

time_interval(60.0)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.5, store_trajectory = true, snapshot_every = 10)

weak_form(phi, "sig0*(1 + alpha*(T - 310))*grad(phi)*grad(v) - s*v")
weak_form(T,   "rhoc*Dt(T)*v + k*grad(T)*grad(v) + wb*(T - 310)*v" *
               " - sig0*(1 + alpha*(T - 310))*dot(grad(phi), grad(phi))*v")

step_schedule(phi, T,
              update(Omega => "Omega + dt*7.39e39*exp(-2.577e5/(8.314*T))"),
              update(Tmax  => "ifelse(T > Tmax, T, Tmax)"),
              monitor("power", "sig0*(1 + alpha*(T - 310))*dot(grad(phi), grad(phi))"),
              monitor("lesion_area", "ifelse(Omega > 1, 1, 0)"))
paths = solve()

println("\n=== emitted ===")
foreach(p -> println("  ", p), paths)
println("\nNext:  bash $OUT_DIR/build.sh && bash $OUT_DIR/run.sh")
