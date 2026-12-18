#==============================================================================
examples/mlir_heat_2d.jl

2-D heat equation via the matrix-free MLIR path with backward Euler.

    ∂u/∂t − α·∇²u = 0    on Ω = (0, 1)²,  α = 0.1
    u = 0                 on ∂Ω
    u(x, y, 0) = sin(π x)·sin(π y)

Exact solution:  u(x, y, t) = exp(-2·α·π²·t) · sin(π x)·sin(π y).

Compared to `mlir_heat_1d.jl` this exercises the same kernel-split
time-stepping path (@init_solution / @assemble / @step + driver time
loop + snapshot export) at 2D, on a symmetric problem where CG + Jacobi
handles the implicit-Euler system `A = M + dt·K`.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_heat_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_heat_2d"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "heat"))

domain(2)
mesh(MESH_QUAD; elsperdim = 32)
function_space(order = 2)

u = variable("u")
test_symbol("v")

for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

initial(u, (x, y, z, t) -> sin(pi*x)*sin(pi*y))

time_interval(0.0, 0.02)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.002)

weak_form(u, "Dt(u)*v + 0.1*grad(u)*grad(v)")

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
