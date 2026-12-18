#==============================================================================
examples/mlir_thermoelastic_plate_2d.jl

A plate heated by a laser that sweeps along its top edge, expanding against
roller supports and a stiffening spring foundation — a vector unknown in a
staggered schedule (nondimensional units):

  T  temperature, solved each step (backward Euler + Newton)
         T_t − ∇·(k(T) ∇T) = 0,        k(T) = k₀ (1 + βT)
         −k ∂T/∂n = ε T⁴ − q(x, t)     on every edge (radiation; the laser
                                       flux q is a Gaussian on the top edge)
  u  displacement (plane strain, quasi-static, Newton every step)
         −∇·σ = 0,   σ = s(T) (λ tr(ε) I + 2μ ε) − a (T) I,   s(T) = 1/(1 + γT)
         rollers: u₁ = 0 on x = 0, u₂ = 0 on y = 0
         x = 1: a spring foundation that stiffens with compression and
                softens with temperature, σn·e₁ = −s(T)(k_w u₁ + k₃ u₁³)
  Tpeak, umax   running maxima of T and |u_c|                  (updates)

The schedule order is T, then u at the new T, then the updates. Monitors
record the heat content ∫T, the dilatation ∫∇·u and ∫|u|². Each solve has its
own linear solver: T's Newton Jacobian is non-symmetric (k depends on T), so
it takes the default BiCGSTAB; u's is symmetric positive definite (elasticity
plus a stiffening spring), so `with(u; linear = :cg)` gives it CG.

What it exercises at once: a vector unknown solved by Newton with Dirichlet
conditions on single components (`boundary(u[1], …)`), nonlinear `ds` terms
(radiation in T; the cubic spring in u), another field read inside a `ds`
term (s(T) in the spring), rank-2 tensor operators, and vector fields in
`update` (tuple and per-component forms) and `monitor` (indexed gradients).

    julia --project=. examples/mlir_thermoelastic_plate_2d.jl
    bash output/mlir_thermoelastic_plate_2d/build.sh
    bash output/mlir_thermoelastic_plate_2d/run.sh    # results/monitors.csv
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_thermoelastic_plate_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_thermoelastic_plate_2d"; verbose = true, linear = :bicgstab,
                 nonlinear = nonlinear_solver(rtol = 1e-10, max_iter = 25),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "tep"))

domain(2)
mesh(MESH_QUAD; elsperdim = 24)
function_space(order = 2)

T     = variable("T")
u     = variable("u"; kind = VAR_VECTOR)
Tpeak = variable("Tpeak")
umax  = variable("umax"; kind = VAR_VECTOR)
test_symbol("v")

boundary(u[1], :xmin, BC_DIRICHLET, 0.0)      # rollers
boundary(u[2], :ymin, BC_DIRICHLET, 0.0)

# Laser: Gaussian flux on the top edge, sweeping x = 0.2 → 0.8 over t ∈ [0, 1].
coefficient("q", (x, y, z, t) -> 4.0 * exp(-(x - 0.2 - 0.6t)^2 / (2 * 0.06^2)))
coefficient("k0", 0.05); coefficient("beta", 2.0); coefficient("eps", 0.5)
coefficient("lambda", 1.0); coefficient("mu", 0.7); coefficient("gam", 0.5)
coefficient("a", 0.05)                         # (3λ + 2μ)·α
coefficient("kw", 0.5); coefficient("k3", 5.0e4)

time_interval(1.0)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.02, store_trajectory = true, snapshot_every = 5)

weak_form(T, "Dt(T)*v + k0*(1 + beta*T)*grad(T)*grad(v) + eps*pow(T, 4)*v*ds - q*v*ds(ymax)")
weak_form(u, "pow(1 + gam*T, -1)*(lambda*trace(grad(u))*eye(2) + mu*(grad(u) + transpose(grad(u))))*grad(v)" *
             " - a*T*trace(grad(v))" *
             " + pow(1 + gam*T, -1)*(kw*u[1] + k3*pow(u[1], 3))*v[1]*ds(xmax)")

step_schedule(T, with(u; linear = :cg),
              update(Tpeak => "ifelse(T > Tpeak, T, Tpeak)"),
              update(umax => ("ifelse(abs(u[1]) > umax[1], abs(u[1]), umax[1])", "umax[2]")),
              update(umax[2] => "ifelse(abs(u[2]) > umax[2], abs(u[2]), umax[2])"),
              monitor("heat", "T"),
              monitor("dilatation", "grad(u)[1,1] + grad(u)[2,2]"),
              monitor("disp2", "dot(u, u)"))
paths = solve()

println("\n=== emitted ===")
foreach(p -> println("  ", p), paths)
println("\nNext:  bash $OUT_DIR/build.sh && bash $OUT_DIR/run.sh")
