# Finch v2 — Architectural Overview

This document is the top of a tree of per-module specifications.
Each module's spec lives in `docs/specs/NN_<module>.md`.

## What Finch is

A Julia DSL + code generator for solving PDEs by FEM. The user writes a
weak form in Julia syntax; Finch traces it symbolically, lowers it
through a typed IR, and emits a complete standalone solver project for
the selected target.

Two targets ship:

- **`JuliaCPUTarget`** — emits a Julia project; the semantic reference
  implementation.
- **`MLIRTarget`** — emits an MLIR module plus a C++ IREE-runtime
  driver, compiled by `iree-compile` for **CPU** (`llvm-cpu`) or
  **CUDA** (NVPTX). Same `.mlir` either way; see `14_mlir_batched_linalg.md`.

Solvers are matrix-free throughout: operators are opaque handles
(a form's Jacobian) over batched element tensors plus restriction maps,
with CG / BiCGSTAB emitted into the kernel. No sparse assembly exists
anywhere in the pipeline.

## v2 Principles (vs. v1)

| Concern | v1 (legacy) | v2 (this tree) |
|---|---|---|
| Julia version | "1" (works ≤ 1.7) | 1.10 LTS minimum, 1.12 happy path |
| Symbolic engine | SymEngine (C++ wrapper) | Symbolics.jl (pure Julia) |
| State | one mutable global `finch_state` | explicit `FinchContext` passed in |
| Constants | string constants (`"CG"`, `"Dirichlet"`) | `@enum`s only — no string fallback |
| API verbs | camelCase (`weakForm`, `testSymbol`) | snake_case (`weak_form`, `test_symbol`) |
| Codegen dispatch | `if language == "Julia"` chains | `CodeTarget` abstract type |
| GPU | hand-forked 1900-line CUDA emitter | one MLIR module, retargeted to NVPTX via IREE |
| Linear solve | `IterativeSolvers` direct calls | matrix-free CG / BiCGSTAB emitted into the kernel |
| AD | `Zygote.jl` only | Symbolics differentiation of the traced weak form |
| Time stepping | hand-rolled | schemes as form rewrites; one linear / Newton program per step |
| eval/Meta.parse | several round-trips | none — `RuntimeGeneratedFunctions`/`build_function` |
| Optional deps | runtime `Pkg.add` | weak deps + package extensions |
| FEM/FVM IR | duplicated 5200 LoC | unified, parametric on `Discretization` |
| Tests | broken | green; four layers (suite / examples / MLIR goldens / showcases) |

## Top-level layout

```
Finch-V2/
  Project.toml                  # deps + extensions
  src/
    Finch.jl                    # module + public API re-export
    constants/                  # @enums (BCKind, Stepper, Discretization, ...)
    state/                      # FinchContext, FinchConfig, FinchProblem
    sym/                        # the form language: slots, pointwise integrands (Symbolics)
    mesh/                       # MeshData, element kinds, box meshes, Gmsh import
    grid/                       # Grid: nodes, elements, boundary, partitioning
    refel/                      # reference element nodes/derivs/quadrature
    fem/                        # IR builders for FEM (CG/DG)
    ir/                         # typed IR + IRProgram (phase contract)
    codegen/                    # CodeTarget hierarchy: julia / mlir
    solvers/                    # LinearSolve facade, NonlinearSolve glue
    output/                     # vtk/csv/raw/hdf5 writers
    util/                       # logging, timers, small helpers
  ext/                          # weak-dep extensions (CUDA, MPI, PETSc, …)
  examples/                     # runnable user-facing examples
  test/
  docs/
    specs/                      # one .md per module
```

## What works today

- CG-FEM on 1-D line / 2-D quad / 3-D hex meshes at arbitrary order.
- Scalar and vector unknowns; `dot` / `inner` expanded per component
  through one code path.
- Dirichlet / Neumann / Robin / symmetric BCs, including
  time-dependent payloads.
- Weak forms as pointwise integrands (f0/f1 per measure), any expression
  linear in the test function; the Jacobian by symbolic differentiation.
- Forward and backward Euler as rewrites of the form, or the step written
  by hand with `old(u)`; streaming trajectory output.
- Nonlinear PDEs via Newton / quasi-Newton, with the iteration living
  inside the emitted kernel (`16_nonlinear.md`).
- Several variables on one mesh: an equation reads the others as known
  fields, and `step_schedule` orders the solves, node-wise updates and
  integral monitors of one step (`17_schedules.md`).
- Named boundaries (`:xmin` …) and periodic meshes.
- Line, quad, hex, triangle and tet elements of any order; unstructured
  meshes from Gmsh files (`mesh("file.msh")`), boundaries from physical
  groups (`03_mesh_grid_refel.md`).
- Coefficients / BC payloads / ICs as `Number` or `(x,y,z,t) -> Real`,
  traced once at declaration; `ifelse` for branching; exact
  time-dependence from free-variable analysis.

Still stubbed, each raising a typed error that names the gate: curved
(high-order geometry) elements, mixed element kinds, DG surface fluxes,
finite volume, tensor variables,
Nitsche BCs, MPI, the Dendrite target. Vector nonlinear
unknowns, Robin on nonlinear problems, quasi-Newton on MLIR and
monolithic multi-variable groups are gated follow-ups. See `99_roadmap.md`.

## Reading order for new contributors

1. This file.
2. `01_state.md` — what a `FinchContext` carries.
3. `02_sym.md` — the form language: how a weak form becomes pointwise integrands.
4. `03_mesh_grid_refel.md` — geometry plumbing.
5. `04_fem_ir.md` — how a form becomes an `IRProgram`.
6. `05_codegen.md` — how an `IRProgram` becomes target source.
7. `06_solvers.md` — steppers, Krylov, per-object scheduling.
8. `07_output.md` — how solved values are written (VTK/CSV/...).
9. `09_primitive_lowering.md` — FEM-to-linalg lowering (design record).
10. `10_canonicalization_cse.md` — term canonicalisation and fusion (design record, superseded).
11. `13_tensor_ir.md` — tensor-level IR semantics (design record).
12. `15_operator_verbs.md` — the verb ISA both backends consume.
13. `14_mlir_batched_linalg.md` — the MLIR backend and IREE constraints.
    **Read this before touching `mlir_target.jl`.**
14. `16_nonlinear.md` — Newton / quasi-Newton.
15. `17_schedules.md` — several variables, step schedules, updates, monitors.
16. `99_roadmap.md` — current state, what's stubbed, what's next.
