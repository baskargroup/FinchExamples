#==============================================================================
examples/mlir_cuda_poisson_2d.jl

The MLIR target aimed at a GPU. Identical to `mlir_poisson_2d.jl` except
for one keyword:

    MLIRTarget(..., device = :cuda)

The emitted `.mlir` is byte-for-byte the same as the CPU project's. What
changes is the surrounding build: `build.sh` compiles for the NVPTX
backend (`--iree-hal-target-device=cuda --iree-cuda-target=sm_XX`),
`CMakeLists.txt` builds IREE's CUDA HAL, and the C++ driver opens the
`cuda` device instead of `local-task`.

`cuda_arch` is auto-detected from `nvidia-smi`; pass it explicitly to
cross-compile for a machine you are not sitting at:

    MLIRTarget(..., device = :cuda, cuda_arch = "sm_80")

Solves -Δu = 2π² sin(πx) sin(πy) on (0,1)² with u = 0 on the boundary,
so the answer is u* = sin(πx) sin(πy) and `run.sh` output can be checked
against the CPU project's `results/u_step0.bin` — they agree to roughly
machine precision.
==============================================================================#

using Finch

# Emission runs `nvidia-smi` to pick the target architecture, so skip
# cleanly where there is no NVIDIA GPU rather than failing the run.
if !success(pipeline(`nvidia-smi -L`; stdout = devnull, stderr = devnull))
    println("No NVIDIA GPU detected — skipping CUDA emission.")
    println("On a GPU machine this emits output/mlir_cuda_poisson_2d/.")
    exit(0)
end

const OUT_DIR = joinpath(@__DIR__, "..", "output", "mlir_cuda_poisson_2d")
mkpath(OUT_DIR)

ctx = init_finch("mlir_cuda_poisson_2d"; verbose = true, linear = :cg,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "poisson",
                                     device = :cuda))

domain(2)
mesh(MESH_QUAD; elsperdim = 32)
function_space(order = 2)

u = variable("u")
test_symbol("v")

for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

coefficient("f", (x, y, z, t) -> 2 * pi^2 * sin(pi*x) * sin(pi*y))

weak_form(u, "grad(u)*grad(v) - f*v")

paths = solve(u)

println()
println("=== MLIRTarget emitted files (device = :cuda) ===")
for p in paths
    println("  $p")
end
println()
println("Next steps:")
println("  bash $OUT_DIR/build.sh")
println("  bash $OUT_DIR/run.sh")
