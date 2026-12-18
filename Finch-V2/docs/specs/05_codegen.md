# Module: `codegen`

Files: `src/codegen/target.jl`, `src/codegen/julia_target.jl`,
`src/codegen/mlir_target.jl`, `src/codegen/schedule_julia.jl`,
`src/codegen/schedule_mlir.jl`, plus the C++ loader under
`src/codegen/helpers/cpp/`.

Two targets ship. The MATLAB and standalone C++ targets were deleted
deliberately — do not reintroduce them.

Backends consume an `IRProgram` after `lower_fem_to_linalg`: no
`IRSpecial` reaches them, only structural nodes, tensor primitives
(`IRGenericLoop`, `IRGather`, `IRInsertBlock`, `IRFnCall`), two
dim-specialised FEM-math nodes (`IRDetInvPerQpt`, `IRFaceMetric`), vector
ops and the operator / Newton verbs. See `docs/specs/04_fem_ir.md` for
the vocabulary and `docs/specs/09_primitive_lowering.md` for the lowering.

## Type hierarchy

```julia
abstract type AbstractCodeTarget end

mutable struct JuliaCPUTarget <: AbstractCodeTarget
    out_dir::String
    func_name::String
end

mutable struct MLIRTarget <: AbstractCodeTarget
    out_dir::String
    func_name::String
    iree_root::String      # IREE source checkout (CMake vendors its runtime)
    iree_tools::String     # prebuilt iree-compile directory
    device::Symbol         # :cpu (llvm-cpu / local-task) | :cuda (NVPTX / cuda HAL)
    cuda_arch::String      # "sm_61"; empty means detect via nvidia-smi
    cpu_workers::Int       # :cpu driver workers; default nproc
end
```

## API

```julia
generate(target::AbstractCodeTarget, ctx, prog::IRProgram)
```

`prog` is lowered (post-`lower_fem_to_linalg`). Step schedules go through
`generate_schedule` (`schedule_julia.jl` / `schedule_mlir.jl`), which
emits one module or kernel set per program. Returns:

- **JuliaCPUTarget** — `Vector{String}` of paths written. `solve()` then
  `include`s the emitted `main.jl` into a fresh module so `var.values`
  is populated for REPL / test ergonomics; the code that runs IS the
  emitted code, so there is only one Julia code path.
- **MLIRTarget** — `Vector{String}` of paths: `src/<f>.mlir`,
  `helpers/main.cpp` + loaders, `CMakeLists.txt`, `build.sh`, `run.sh`,
  and a `data/` directory of mesh/grid/refel binaries.

Driven by `solve(u)`:

- **Every target emits a uniform project layout.** For Julia
  the emitted project is also `include`d in-process so `var.values`
  gets populated for REPL ergonomics; for MLIR the user
  runs `bash run.sh` to build + execute + export.
- See `docs/specs/07_output.md` for the dump format and shared
  exporter.

## Julia-CPU target (pure project-emit)

`solve()` for `JuliaCPUTarget` only emits files. There is no
in-process kernel run. The emitted project uses Finch's environment
directly (no per-project `Project.toml`); `bash run.sh` builds and
runs through `julia --project=$FINCH_PROJECT`.

For REPL / test ergonomics, call `Finch.run_emitted_julia!(ctx.target, u)`
after `solve(u)` — it `include`s the emitted `main.jl` into a fresh
`Module` and reads `results/` back into `u.values`. The helper is a
**no-op for non-Julia targets**, so test code can safely call it
regardless of which target is active.

```
<out_dir>/
   manifest.json            — top-level project meta (see 07_output)
   data/                    — mesh / grid / refel inputs (existing format)
   src/<name>.jl            — phase functions + `solve_<h>` callables
   src/preamble.jl          — the program's scalar functions
   helpers/loader.jl        — thin wrapper around Finch.load_finch_data
   main.jl                  — load data, run the phases (time loop for
                              stepping), dump results
   build.sh                 — sets FINCH_PROJECT and continues
   run.sh                   — build.sh && julia --project=$FINCH_PROJECT main.jl && finch_export
   results/                 — written at run time; dump format
```

Runtime helpers that generated code calls (`__finch_make_sparse`,
`__finch_prepare_solve_matrix!`, the trajectory writer, …) live in the
`Finch` package, not in copied files.

1. Each phase body is lowered node by node to a Julia `Expr` and wrapped
   in a function; the module is written to `src/<name>.jl` via
   `Base.show`.
2. `main.jl` sequences the phases by schedule (`:once` before the time
   loop, `:per_step` inside it) and owns `t`, `u_curr` and output.
   Trajectory runs write per-step `.bin` files and append
   `results/manifest.json` (`src/output/results_dump.jl`);
   `Finch.finch_export` produces `.pvd` + `.vtu` afterwards.
3. An `IRSpecial` reaching the backend is a typed error — a lowering bug.

Coefficient, BC and IC functions are traced symbolically at declaration
(`src/sym/func_trace.jl`), so the preamble holds plain expressions over
`x, y, z, t` — closures are fine as long as they trace.

## MLIR target

`generate(::MLIRTarget, ctx, prog)` emits the same uniform project
layout, with `src/<f>.mlir` in place of target source and a C++
IREE-runtime driver under `helpers/`:

```
<out_dir>/
   manifest.json  data/*.bin       — shared export format (06_data_export)
   src/<f>.mlir                    — one func.func per IRProgram phase
   helpers/main.cpp                — driver: loads data, runs the schedule
   helpers/finch_loader.{hpp,cpp}  — shared disk loader
   CMakeLists.txt  build.sh  run.sh  results/
```

`build.sh` runs `iree-compile` (target flags chosen by
`target.device`) then CMake; `run.sh` runs the driver and calls
`finch_export` to produce VTU. The full design — batched
`linalg.generic` form, the phase/slot contract, the driver's buffer
lifetime rules, device targeting, and the IREE landmine list — is in
`docs/specs/14_mlir_batched_linalg.md`. **Read that before editing
`mlir_target.jl`.**

## How to add a new code target

For a target that fits the "out-of-process compile + run" model
(MLIR, Dendrite, …):

1. Create `src/codegen/<target>_target.jl` with a concrete
   `AbstractCodeTarget` subtype.
2. Implement `generate(target::YourTarget, ctx, prog::IRProgram)`. **Emit
   under the uniform project layout**:
   ```
   <out_dir>/
     manifest.json    — top-level project meta
     data/            — input binaries (shared format)
     src/             — per-problem source (your IR walk emits this)
     helpers/         — static support code, copied from
                        `src/codegen/helpers/<target>/`
                        (loaders, indexers, BC helpers, trajectory writer,
                        etc. — anything that doesn't depend on the user's
                        weak form)
     main.<lang>      — entry: load → solve → dump results/
     <build-system>   — your build files
     build.sh         — uniform shell: invoke your build
     run.sh           — uniform shell: build.sh && execute && finch_export
     results/         — populated at run time
   ```
   See `docs/specs/07_output.md` for the dump format and exporter.
3. Walk each phase body with one dispatch case per node type. The IR
   contains **no** `IRSpecial` nodes.
   - **Structural** (`IRAlloc`, `IRReturn`, `IRComment`) — allocations,
     returns.
   - **Tensor primitives** (`IRGenericLoop`, `IRGather`,
     `IRInsertBlock`) — nested loops / indirect indexing (or one batched
     `linalg.generic` each).
   - **Vector ops and verbs** (`IRVecAxpby`, `IRVecSum`,
     `IRAssembleOperator`, `IRAssembleRHS`, `IRMatVecOperator`,
     `IRSolveOperator`, `IRNonlinearSolve`) — assembly and solver
     kernels. See docs/specs/15_operator_verbs.md and 16_nonlinear.md.
   - **`IRFnCall`** — pure **value-producing** node; treat it exactly
     like `IRCall`. The backend's value-rendering function (Julia `_lj`,
     MLIR `_mlir_compile_body`) emits the call from `node.fn` and
     `node.args`; there is no statement-level emit path.
   - **Preamble** — the program's scalar functions
     (`prog.info.functions`: name, parameters, body), emitted from the
     program, not by walking the IR.
   - **Small FEM-math primitives** (`IRDetInvPerQpt`, `IRFaceMetric`) —
     dim-specialised closed-form blocks, the only nodes that embed FEM
     math per backend.
4. Put your **static helper templates** in
   `src/codegen/helpers/<target>/` and `cp` them into the emitted
   project's `helpers/` directory. The rubric (per the MLIR + Julia
   examples above):
   - **Per-problem code → your `<target>_target.jl`**
     (lives in `src/codegen/`, generates `src/` content based on
     `ctx` and the IR shape): assembler body, per-coef bodies,
     per-BC value functions, `main.<lang>`, build files.
   - **Static support code → `helpers/<target>/*` template files**
     (copied verbatim, no per-problem variation): disk-format
     loader, target-native indexers, strong-Dirichlet apply
     routines, trajectory dump writer, vendored third-party
     headers.
   When new infrastructure code grows, it goes in `helpers/`, not
   into ever-larger string interpolations in `<target>_target.jl`.
5. Emit a thin wrapper (`CMakeLists.txt`, `Makefile`, build script, …)
   so the user can compile and run the generated artefacts out of
   the box. The build file lists `helpers/*.cpp` (etc.) explicitly
   so the compiler picks them up. Always emit `build.sh` + `run.sh`
   even when redundant — uniformity across targets matters more
   than minimalism.
6. **Always dump solutions in the shared format** (`results/u_step<k>.bin`
   + `results/manifest.json`). Never link a VTK library — the shared
   `Finch.finch_export` reads the dump and writes VTU/PVD.

## Comments in the generated code

Every generated function has a one-line comment above it, for whoever edits the
output: a scalar function shows its formula, a kernel its program and phase
(`phase_doc`, codegen/target.jl), a solver callable its operator. The C++ driver
and `main.jl` helpers carry theirs in the templates.

