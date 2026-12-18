#==============================================================================
codegen/target.jl

Code targets. Each has a `generate(target, ctx, prog::IRProgram)` method
(codegen/julia_target.jl, codegen/mlir_target.jl).
==============================================================================#

# AbstractCodeTarget declared in state/types.jl.

# JuliaCPUTarget — emits a standalone Julia project (see
# docs/specs/07_output.md); `bash run.sh` runs it, `Finch.run_emitted_julia!`
# includes its `main.jl` into a fresh module and fills `var.values`.
#
#   <out_dir>/
#     manifest.json       — top-level project meta
#     data/               — mesh + grid + refel inputs
#     src/<name>.jl       — phase functions + solver callables
#     src/preamble.jl     — named coef / BC / IC / state-coef defs
#     helpers/loader.jl   — data/ loader
#     main.jl             — driver: load → run the program schedule → dump
#     build.sh / run.sh   — uniform wrappers
#     results/            — solution dump
mutable struct JuliaCPUTarget <: AbstractCodeTarget
    out_dir::String
    func_name::String
end
JuliaCPUTarget(; out_dir::AbstractString  = mktempdir(),
                  func_name::AbstractString = "assemble") =
    JuliaCPUTarget(String(out_dir), String(func_name))


# MLIRTarget — emits a `.mlir` module + a C++ IREE-runtime driver.
# `iree-compile` lowers the module to a `.vmfb` for `llvm-cpu` (`local-task`
# HAL) or CUDA; the driver loads it, uploads the `data/` binaries, runs the
# program schedule (Krylov / Newton loops are inside the kernels) and writes
# `results/`; `run.sh` then calls `finch_export` for VTU.
#
#   <out_dir>/
#     manifest.json         — top-level project meta
#     data/                 — mesh + grid + refel inputs (shared format)
#     src/<name>.mlir       — the kernels (one func per program phase)
#     helpers/main.cpp      — generated IREE-runtime driver
#     helpers/finch_loader.{hpp,cpp}, json.hpp — data/ loader
#     CMakeLists.txt, build.sh, run.sh
#     results/              — populated by the driver
#
# `iree_root`  — path to the IREE source checkout (supplies runtime
#                headers, and the sources for the fallback build when no
#                prebuilt runtime cache exists).
# `iree_tools` — path to the prebuilt `iree-compile` binary directory
#                (also holds the runtime shared libraries needed at
#                build.sh invocation time).
#                Both default to `codegen/iree_config.jl` — configure the
#                toolchain there (or via FINCH_IREE_ROOT / FINCH_IREE_TOOLS)
#                rather than per example.
# `device`     — `:cpu` (llvm-cpu executables dispatched by the
#                `local-task` HAL) or `:cuda` (NVPTX executables
#                dispatched by the `cuda` HAL). The choice changes the
#                `iree-compile` target flags, the HAL driver the C++
#                driver opens, and whether the CUDA HAL is built into
#                the runtime; everything else — the emitted `.mlir`,
#                the data format, the schedule — is identical.
# `cuda_arch`  — NVPTX target for `--iree-cuda-target`, e.g. "sm_61".
#                Empty means "detect the local GPU at emit time"; set it
#                explicitly when building for a different machine. Anything
#                newer than IREE can target compiles for sm_80
#                (`_mlir_usable_cuda_arch`). The default comes from
#                FINCH_CUDA_ARCH — see `codegen/iree_config.jl`.
# `cpu_workers` — worker threads of the `:cpu` driver; it also sizes the CPU
#                distribution tile. Defaults to the CPUs this process may run
#                on (`nproc`, so a Slurm allocation, not the whole machine).
mutable struct MLIRTarget <: AbstractCodeTarget
    out_dir::String
    func_name::String
    iree_root::String
    iree_tools::String
    device::Symbol
    cuda_arch::String
    cpu_workers::Int
end
function MLIRTarget(; out_dir::AbstractString = mktempdir(),
                      func_name::AbstractString = "assemble",
                      iree_root::AbstractString = default_iree_root(),
                      iree_tools::AbstractString = default_iree_tools(),
                      device::Symbol = :cpu,
                      cuda_arch::AbstractString = default_cuda_arch(),
                      cpu_workers::Integer = available_cpus())
    device in (:cpu, :cuda) ||
        error("MLIRTarget: device must be :cpu or :cuda, got $(repr(device))")
    cpu_workers >= 1 || error("MLIRTarget: cpu_workers must be ≥ 1, got $cpu_workers")
    return MLIRTarget(String(out_dir), String(func_name),
                      String(iree_root), String(iree_tools),
                      device, String(cuda_arch), Int(cpu_workers))
end

# The CPUs this process may run on, as `nproc` reports them (`Sys.CPU_THREADS`
# counts the whole machine).
available_cpus() = Int(ccall(:uv_available_parallelism, Cuint, ()))

# The linear methods a target solves with, and the one `:default` stands for
# (resolved when an entry is built, so the IR always names a method). Julia
# assembles a sparse matrix: direct LU. MLIR is matrix-free, Krylov only, and
# `:default` must still be robust: CG converges only on SPD operators (an
# advection term gave a 6e2 relative error under a CG default), BiCGSTAB on
# both; ask for :cg when the operator is SPD.
linear_methods(::AbstractCodeTarget) = (:lu, :cholesky, :cg, :gmres, :bicgstab, :bicgstabl)
default_linear_method(::AbstractCodeTarget) = :lu
linear_methods(::MLIRTarget) = (:cg, :bicgstab, :bicgstabl)
default_linear_method(::MLIRTarget) = :bicgstab

"""
    generate(target, ctx, prog::IRProgram)

Lower `prog` for `target`. The Julia target returns the preamble and
function `Expr`s (written to disk by `_emit_julia_project`); the MLIR target
writes its project to `target.out_dir` and returns the paths written.
"""
function generate end

# ── The one-line comment above each generated function ──────────────────────

const SCALAR_FN_LEGEND = "Parameters: u__2 = component 2, u__x = du/dx, u__xy = d2u/dxdy, " *
                         "u__t = Dt(u), u__o1 = old(u), __h = hK, __dt = dt."

function scalar_fn_doc(f::ScalarFn)
    s = replace(string(something(f.body, 0.0)), r"\s+" => " ")
    return "$(f.name) = $(length(s) <= 100 ? s : first(s, 100) * " …")"
end

const _PHASE_DOC = Dict(PHASE_INIT_SOLUTION => "initial value at every node",
                        PHASE_GEOMETRY      => "restriction maps, geometry and fixed values",
                        PHASE_ASSEMBLE      => "fixed operators",
                        PHASE_STEP          => "one time step")

# Without a step phase, :assemble is the whole solve or evaluation.
phase_doc(prog::IRProgram, ph::IRPhase, name::AbstractString) =
    "$name: $(prog.info.about): " *
    (ph.name === PHASE_ASSEMBLE && program_phase(prog, PHASE_STEP) === nothing ?
     "the whole computation" : _PHASE_DOC[ph.name])
