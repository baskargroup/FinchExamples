#==============================================================================
examples/mlir_poisson_2d.jl

2-D Poisson via the MLIR target — the canonical "hello world" of the
MLIR/IREE path.

    -Δu = f   on Ω = (0, 1)²
    u  = 0   on ∂Ω
    u_exact(x, y) = sin(πx) · sin(πy),  f = -2π² · sin(πx) · sin(πy)

The emitted `.mlir` assembles the block element tensors via batched
linalg.generic kernels, scatters the global RHS with
iree_linalg_ext.scatter, and solves matrix-free (Jacobi-preconditioned
CG) inside the kernel. The C++/IREE driver loads the mesh export, runs
the module on the local-task device (all cores), and hands the solution
to `finch_export` for VTU output.

Run:
    julia --project=. examples/mlir_poisson_2d.jl
    bash output/mlir_poisson_2d/build.sh
    bash output/mlir_poisson_2d/run.sh

`build.sh` invokes `iree-compile` on the emitted `.mlir` then compiles
the driver via CMake. Expected max error ≈ 2e-6 vs the exact solution.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_poisson_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_poisson_2d"; verbose = true,
                 target = MLIRTarget(out_dir = OUT_DIR,
                                     func_name = "poisson"))

domain(2)
mesh(MESH_QUAD; elsperdim = 16)   # finer mesh: 16×16 quads, order 2 ⇒ 33×33 nodes = 1089 DOFs
function_space(order = 2)

u = variable("u")
test_symbol("v")
for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

coefficient("f", (x, y, z, t) -> -2 * pi^2 * sin(pi*x) * sin(pi*y))

weak_form(u, "-grad(u)*grad(v) - f*v")

paths = solve(u)

println()
println("=== MLIRTarget emitted files ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh   # iree-compile → vmfb, then cmake --build")
println("  bash $OUT_DIR/run.sh     # driver invocation + finch_export → VTU")
