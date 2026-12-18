#==============================================================================
examples/mlir_heat_2d_checkerboard.jl

2-D heat equation with a *discontinuous* checkerboard conductivity via
the matrix-free MLIR path — exercises `ifelse` branching in both a
spatial coefficient and the initial condition.

    ∂u/∂t − ∇·(κ ∇u) = 0    on Ω = (0, 1)²
    u = 0                    on ∂Ω

Conductivity: 12×12 checkerboard of high/low tiles,

    κ(x, y) = 1.0    where sin(12πx)·sin(12πy) > 0
              0.05   elsewhere            (20× contrast)

Initial condition: a square blob of height 1 centred on the domain,

    u₀(x, y) = 1  where |x − 0.5| < 0.15 and |y − 0.5| < 0.15,  else 0

Both are declared as plain Julia functions with `ifelse` — the symbolic
trace turns the branches into `arith.cmpf` + `arith.select` in the
emitted MLIR. The blob then diffuses anisotropically: it bleeds fast
through the κ = 1 tiles and stalls on the κ = 0.05 tiles, so the
checkerboard pattern is visible in every snapshot.

Order-1 elements on a 96×96 mesh: tile edges at multiples of 1/12 align
with element boundaries (96/12 = 8), so no quadrature point straddles a
κ jump. Small by design — scale elsperdim up for performance runs (mind
that Jacobi-PCG iteration counts grow with dt/h² and the κ contrast;
raise max_iter / loosen tol accordingly).
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_heat_2d_checkerboard")
mkpath(OUT_DIR)

ctx = init_finch("mlir_heat_2d_checkerboard"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "heat"))

domain(2)
mesh(MESH_QUAD; elsperdim = 96)
function_space(order = 1)

u = variable("u")
test_symbol("v")

for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

# Checkerboard conductivity: tile parity from the sign of
# sin(12πx)·sin(12πy) (changes sign every 0.25 in each direction).
coefficient("kappa",
    (x, y, z, t) -> ifelse(sin(12*pi*x) * sin(12*pi*y) > 0.0, 1.0, 0.05))

# Square blob initial condition.
initial(u,
    (x, y, z, t) -> ifelse((abs(x - 0.5) < 0.15) & (abs(y - 0.5) < 0.15),
                           1.0, 0.0))

time_interval(0.0, 0.02)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)

weak_form(u, "Dt(u)*v + kappa*grad(u)*grad(v)")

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
