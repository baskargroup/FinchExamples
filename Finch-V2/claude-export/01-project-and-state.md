# 01 — Project and current state

## What Finch V2 is

A from-scratch rewrite of the Finch FEM framework (Julia). The user —
David (david.paralab@proton.me), a PhD student presenting weekly progress
— is building a **declarative PDE → generated-code** pipeline: you write
a weak form + coefficients + BCs as ordinary Julia, and Finch emits a
complete runnable solver for a chosen backend.

Two backends matter (all others are retired — MATLAB and the standalone
C++ target were deleted deliberately):

- **JuliaTarget** — emits a pure-Julia project (`main.jl` + kernels);
  runnable in-process via `Finch.run_emitted_julia!(ctx.target, u)`.
  Serves as the semantic reference implementation.
- **MLIRTarget** — emits a `.mlir` module (batched `linalg.generic`
  kernels), compiled by `iree-compile` to a `.vmfb`, driven by a
  generated C++ program using the IREE runtime. `device = :cpu` uses
  the `local-task` HAL over `llvm-cpu` executables; `device = :cuda`
  uses the `cuda` HAL over NVPTX. **The emitted `.mlir` is the same for
  both** — only the compile flags, the HAL driver the driver opens, and
  whether IREE's CUDA HAL is built differ. This is the
  performance/portability path and the main research focus.

Solvers are **matrix-free**: operators are opaque handles
(a form's Jacobian from batched element tensors + restriction maps);
CG / BiCGSTAB with optional Jacobi preconditioning are emitted directly
into the MLIR module. There is no sparse-matrix assembly anywhere
(IREE has no sparse support; see `docs/specs/14`).

## Environment

- Repo: `/home/budvin/research/Finch-V2`, branch `mlir-batched-linalg`
  (this is the working branch; `master` is behind).
- Julia project at repo root (`Project.toml`; `Manifest.toml` is
  untracked, that's intentional).
- IREE is installed by `setup_iree()` into `.iree/` (gitignored): the pinned
  compiler wheel, a shallow source checkout with the runtime's submodules (the
  generated CMake `add_subdirectory`s it to vendor the runtime), and the
  runtime cache. See `03`.
  Machine: i7-7700HQ, 4 physical cores + HT, ~16 GB RAM, and a **GTX
  1050 (Pascal, sm_61, 4 GB)** — CUDA 12.9 toolkit installed.
  Note the GPU's f64 rate is 1:32 of f32 (measured roofline ≈62
  GFLOP/s), so CUDA is currently *slower* than this CPU for f64 FEM;
  the target exists for portability and for real datacenter GPUs.
- Example artifacts go to `output/<example>/` (gitignored); agent
  scratch goes to `<repo>/tmp/` (never system `/tmp`).

## Current state (2026-09)

Everything below is DONE and verified:

- **Value funnel**: coefficients / BC payloads / ICs are a `Number` or a
  plain Julia function `(x, y, z, t) -> Real`, traced symbolically
  (Symbolics.jl) once at declaration. Branching via `ifelse`. Chained
  helper functions are inlined by the trace. Time-dependence is exact:
  "is `t` among the free variables".
- **Phase-structured IR**: the IR root is an `IRProgram` (driver
  contract) with validated phases `init_solution / geometry / assemble /
  step`, each scheduled `:once` or `:per_step`.
- **Pointwise forms** (Phase 2, 2026-11): weak forms are f0/f1 per measure
  over typed slots; the Jacobian by differentiation; time schemes are form
  rewrites (`old(u)` writes the step by hand); what a value reads decides
  where it is computed. See `docs/specs/02_sym.md`, `04_fem_ir.md`.
- **Full time dependence on BOTH backends**, including Dirichlet values;
  every step is computed at its new level t_{n+1}.
- **MLIR five-kernel split** + schedule-driven generated C++ driver.
- **Named boundaries and periodic meshes**: `:xmin` … usable wherever a bid
  is; `mesh(…; periodic = :x)` identifies DOFs in the grid builder only
  (geometry stays per element), so kernels and both backends are unchanged.
  See `docs/specs/03_mesh_grid_refel.md`.
- **Nonlinear PDEs**: Newton + quasi-Newton via Symbolics-driven
  linearization; the whole Newton loop resides IN-PROGRAM on both
  backends (nested `scf.while` on MLIR); static + backward-Euler
  composition; coefficients inside nonlinear factors (`sin(k·u)`);
  `pow(a, p)`; relative stopping test, Armijo line search, IC as the static
  guess; solver failure is an error (Julia) or exit 2/3 (MLIR driver).
  See `docs/specs/16_nonlinear.md`. Forward Euler also works on nonlinear
  problems (no Newton, one mass solve per step).
- **Several variables, staggered** (2026-10-14): a weak form reads other
  scalar variables as known fields; `step_schedule(vars..., update(f =>
  "expr"), monitor(name, "expr"))` + `solve()` orders one step. One
  `IRProgram` per entry; one module per entry on Julia, one MLIR module
  with per-entry prefixes. Monolithic groups (`coupled`) are next. See
  `docs/specs/17_schedules.md`.
- **CUDA device target** (`MLIRTarget(device = :cuda)`): arch
  auto-detected from `nvidia-smi`, CUDA HAL built only for `:cuda`
  projects, readback via `transfer_d2h`. Verified end-to-end against
  CPU to ~1e-15 on static, time-stepping and time-dependent problems.
- **Driver buffer discipline**: mesh inputs uploaded once and replayed
  by pointer, the per-step time scalar rewritten in place, an unbounded
  caching allocator installed, and every buffer view released. This
  fixed a real leak (the driver never released its own reference) and
  removed megabytes of per-step re-uploads.
- **GPU-viable Krylov reductions**: f64 reduction-to-scalar is split
  into a parallel form on CUDA, and solver scalars (ρ/α/β/ω) stay in
  rank-0 tensors so only the loop condition crosses to the host.

Test surface: suite at **413/413**, **33 examples**, plus three opt-in
runners (`test/examples.jl`, `test/mlir_goldens.jl`,
`test/showcases.jl`). See `05-verification-playbook.md`.

## Git snapshot at export time

Recent commits (newest first):

```
a34bb54 mlir: split f64 Krylov reductions on GPU, keep solver scalars on device
cd956ae mlir: CUDA device target; hoist driver buffers and fix their leak
9cc6e08 mlir: size the IREE distribution tile from DOF count and worker threads
0a8409f examples: 3-D porous plume showcase; split showcase checks out of goldens
0e59c9c examples: fill feature gaps, make showcases self-checking, add an index
af6dffe tests: manufactured-solution table, coverage for dark paths, opt-in runners
b1579d5 operators: fix dead coefficient guards on grad/div/lap/Dt/scheduled ops
59a3041 build_ir: one qpt-helper mechanism for coefficients and Newton prefactors
6610e36 linearize: coefs inside nonlinear factors (sin(κ*u), …)
ef09868 linearize: collapse state_factors into state_coef
2f4219a parser: single-pass classifier, trial_expr is Symbol|Expr
```

Untracked, deliberately NOT committed — leave them alone:

- `MLIR-codegen-bug/` — user's own investigation dir.
- `progress-*.html`, `last-with-format.html` — weekly-meeting decks
  (the user keeps presentation artifacts out of git).
- `notes.txt`, `Manifest.toml`.
- `claude-export/` — this directory.

Some examples carry the user's own edits (the river example in
particular, which they committed and re-tuned themselves). Don't
rewrite an example without being asked.

## The example inventory

33 programs in `examples/`, all exercised by `test/examples.jl`.
`examples/README.md` is the annotated index — keep it in sync when
adding or removing one. Nineteen carry the `mlir_` prefix (emit-only;
you then run `build.sh` + `run.sh`); the rest target Julia and solve
in-process.

MLIR landmarks:

| Example | What it exercises |
|---|---|
| `mlir_poisson_2d` | static, CG, manufactured solution |
| `mlir_cuda_poisson_2d` | the same with `device = :cuda`; skips itself without a GPU |
| `mlir_elasticity_3d` | 3-D vector unknown, tensor operators |
| `mlir_thermoelastic_plate_2d` | vector Newton in a schedule: per-component Dirichlet, nonlinear `ds` terms, a field in a `ds` term, vector updates/monitors |
| `mlir_heat_1d` | forward Euler |
| `mlir_heat_2d`, `mlir_heat_2d_checkerboard` | backward Euler; `ifelse` discontinuous κ |
| `mlir_nonlinear_poisson_2d` | static Newton, both Jacobian block types |
| `mlir_sin_kappa_u_2d` | coefficient inside the nonlinear factor |
| `mlir_burgers_1d` | BE + Newton + BiCGSTAB (deepest kernel nesting) |
| `mlir_allen_cahn_2d`, `mlir_allen_cahn_3d` | stiff cubic reaction, no Dirichlet |
| `mlir_orbiting_source_2d` | everything t-dep at once |
| `mlir_river_pollutant_2d` | advection, unsteady flow, fictitious-domain obstacle — the user's favourite |
| `mlir_phase_separation_2d`, `mlir_porous_plume_3d` | heavy showcases (checked by `test/showcases.jl`, not the goldens) |

Julia-target examples cover the same physics plus a few that have no
MLIR counterpart yet — `quasi_newton_2d` (quasi-Newton is gated on
MLIR), `nonlinear_preview`.
