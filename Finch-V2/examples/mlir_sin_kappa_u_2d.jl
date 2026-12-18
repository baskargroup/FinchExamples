#==============================================================================
examples/mlir_sin_kappa_u_2d.jl

Nonlinear Poisson on the MLIR path with a coefficient inside the
nonlinear factor — exercises `sin(k·u)` where the parser leaves `k` as
a coef placeholder inside `trial_expr` and `sym/linearize.jl` traces it
as a Symbolics variable so the Newton derivatives carry k correctly.

    −Δu + sin(k·u) = f      on Ω = (0, 1)²,  u = 0 on ∂Ω,  k = 0.5

Manufactured solution u* = sin(πx)·sin(πy) →
    f = 2π² · u* + sin(k · u*).

The residual/Jacobian helpers emitted by the backend now take
(u, ux, uy, uz, _c_1) with `_c_1` bound to k evaluated at each qpt.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_sin_kappa_u_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_sin_kappa_u_2d"; verbose = true, linear = :cg,
                 nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "sinku"))

domain(2)
mesh(MESH_QUAD; elsperdim = 16)
function_space(order = 2)

u = variable("u")
test_symbol("v")

for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

coefficient("k", 0.5)
coefficient("f", (x, y, z, t) -> begin
    s = sin(pi*x) * sin(pi*y)
    2*pi^2 * s + sin(0.5 * s)
end)

weak_form(u, "grad(u)*grad(v) + sin(k*u)*v - f*v")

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
