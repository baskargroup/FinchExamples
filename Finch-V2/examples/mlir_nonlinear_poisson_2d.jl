#==============================================================================
examples/mlir_nonlinear_poisson_2d.jl

Nonlinear Poisson on the MLIR path — the canonical static Newton test:

    −∇·((1 + u²)∇u) = f      on Ω = (0, 1)²,  u = 0 on ∂Ω

Manufactured solution u* = sin(πx)·sin(πy), so
    f = (1 + u*²)·2π²·u* − 2u*·π²·(cos²(πx)sin²(πy) + sin²(πx)cos²(πy)).

The weak form is written with the nonlinearity in the FORM itself
(`u*u*grad(u)*grad(v)`); `sym/linearize.jl` differentiates it with
Symbolics.jl at IR-build time. The resulting Jacobian has BOTH block
types: κ(u)·∇δ·∇v (diffusion-like) and 2u_q·∇u_q·δ·v (convection-like)
— good coverage of the product rule.

The WHOLE Newton loop resides in the emitted kernel (nested scf.while;
the driver only sees the converged solution): @geometry, then
@assemble = { guess ← 0 + Dirichlet; while ‖R‖ > tol: assemble J(u_k),
R(u_k); δ ← J⁻¹(−R) via the homogeneous BiCGSTAB callable; line search }.

Expected: maxerr vs u* = 4.05e-7 at 24×24 order 2 — identical to the
Julia backend to ~13 digits.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_nonlinear_poisson_2d")
mkpath(OUT_DIR)

# The Newton Jacobian of κ(u)∇u·∇v has a κ'(u)δ ∇u·∇v part, which is not
# symmetric even though the operator looks self-adjoint — so BiCGSTAB.
ctx = init_finch("mlir_nonlinear_poisson_2d"; verbose = true, linear = :bicgstab,
                 nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20),
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "nlpoisson"))

domain(2)
mesh(MESH_QUAD; elsperdim = 24)
function_space(order = 2)

u = variable("u")
test_symbol("v")

for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

coefficient("f", (x, y, z, t) -> begin
    s = sin(pi*x)*sin(pi*y)
    g2 = pi^2 * (cos(pi*x)^2*sin(pi*y)^2 + sin(pi*x)^2*cos(pi*y)^2)
    (1 + s^2) * 2*pi^2 * s - 2*s*g2
end)

weak_form(u, "grad(u)*grad(v) + u*u*grad(u)*grad(v) - f*v")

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
