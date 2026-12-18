#==============================================================================
examples/mlir_burgers_1d.jl

Viscous Burgers on the MLIR path — nonlinear TIME STEPPING, the deepest
kernel nesting in the framework:

    u_t + u·u_x = ν·u_xx     on (0, 1),  u(0) = u(1) = 0
    u(x, 0) = sin(πx),  ν = 0.05

Per step, backward Euler + Newton solves
    F(w) = M(w − u_n) + dt·S(w) = 0,   J_F = M + dt·(ν·K + J_advection)

with J nonsymmetric (advection) → the δ-solve is the BiCGSTAB callable.
The @step kernel therefore contains: Newton scf.while { per-iteration
state interp + J/R assembly → func.call BiCGSTAB (its own scf.while) }.
The driver runs only the time loop and sees one converged u per step.

The linearization of `u*grad(u)*v` (Symbolics product rule) yields both
Jacobian slots: ∂u_q·δ·v and u_q·∂δ·v.

Physics: the sine profile steepens into a viscous front near x = 0.5,
then decays — max|u| drops from 1.0 to ≈0.7465 at t = 0.5 (matches the
Julia backend to ~12 digits).
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_burgers_1d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_burgers_1d"; verbose = true, linear = :bicgstab,
                 nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 12),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "burgers"))

domain(1)
mesh(MESH_LINE; elsperdim = 64)
function_space(order = 2)

u = variable("u")
test_symbol("v")

boundary(u, 1, BC_DIRICHLET, 0.0)
boundary(u, 2, BC_DIRICHLET, 0.0)

initial(u, (x, y, z, t) -> sin(pi*x))

coefficient("nu", 0.05)

time_interval(0.5)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.01, snapshot_every = 5)

weak_form(u, "Dt(u)*v + nu*grad(u)*grad(v) + u*grad(u)*v")

paths = solve(u)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh")
println("  bash $OUT_DIR/run.sh     # 50 steps, Newton + BiCGSTAB per step")
