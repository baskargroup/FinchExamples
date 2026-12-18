# Roadmap

Current state summary at the top; near-term plan next; per-iteration
change log below (audit trail only — the *current state* block is what
matters for planning).

## Current state (2026-10)

Two backends, one weak-form DSL, one IR contract.

**`JuliaCPUTarget`** — emits a Julia project; `solve()` includes it
in-process so `var.values` is populated. The semantic reference
implementation: every MLIR result is checked against it.

**`MLIRTarget`** — emits an MLIR module plus a C++ IREE-runtime driver.
`device = :cpu` compiles for `llvm-cpu` and runs on the `local-task`
HAL; `device = :cuda` compiles for NVPTX and runs on the `cuda` HAL.
The emitted `.mlir` is identical for both.

Both are **matrix-free**: operators are opaque handles
(`A = α·M + β·K`) over batched element tensors plus precomputed
restriction maps, with CG / BiCGSTAB emitted into the kernel. No
sparse-matrix path exists anywhere (IREE has no sparse support).

Shipped and verified:

- CG-FEM, 1-D line / 2-D quad / 3-D hex, arbitrary order.
- Scalar and vector unknowns; all four BC kinds, with time-dependent
  payloads (Dirichlet values evaluated inside the solver callable at
  the live `t`), Dirichlet on single components (`boundary(u[2], …)`).
  Natural conditions are `ds` terms, linear or nonlinear, and may read
  other fields. Named boundaries (`:xmin` …) and periodic meshes
  (`mesh(…; periodic = :x)`), the latter as a DOF-map identification
  that no kernel or backend needs to know about.
- Forward / backward Euler as declarative recipes (forward Euler also
  on nonlinear problems); streaming trajectory output on the Julia path.
- Several variables per problem as a staggered `step_schedule`:
  equations read the other variables (scalar or vector) as known fields;
  node-wise `update`s and integral `monitor`s run between solves. One
  module and one driver on MLIR (`17_schedules.md`).
- Nonlinear PDEs (Newton / quasi-Newton) linearized by Symbolics, with
  the whole iteration inside the kernel — nested `scf.while` on MLIR.
  Scalar and vector unknowns, volume and `ds` terms.
- Phase-structured `IRProgram` (`init_solution / geometry / assemble /
  assemble_step / step`) with a traits-driven planner deciding what is
  `:once` versus `:per_step`.

Verification: `test/runtests.jl` (404 assertions) plus three opt-in
runners — `test/examples.jl` (every example), `test/mlir_goldens.jl`
(compiles and runs the canonical MLIR set, checks recorded numbers,
and compares Julia↔MLIR and CPU↔CUDA node-by-node), and
`test/showcases.jl` (physics invariants on the heavy examples).

## The IR contract — operator verbs

The unified IR shape both backends consume, from
`docs/specs/15_operator_verbs.md`. A small verb vocabulary covers
both steady-state and time-stepping:

    IRAssembleOperator(handle, OperatorShape)   # produces opaque handle
    IRAssembleRHS(b_out, RhsShape)              # produces b vector
    IRMatVecOperator(y_out, handle, x_in)       # y = A·x
    IRSolveOperator(x_out, handle, b_in)        # A x = b

`OperatorShape` describes the operator algebraically as `A = α_M·M +
β_K·K` with Dirichlet BCs baked in. Static Poisson has `α=0, β=1`;
implicit Euler LHS has `α=1, β=dt`; RHS mass has `α=1, β=0`.
Method / preconditioner / tolerance / max-iter live in an inline
`LinearConfig`, the settings of the operator's schedule entry.

Steppers (ImplicitEuler, ExplicitEuler) compose the verbs — no
backend knowledge required. New steppers land as new `emit_step_body`
implementations.

## MLIR backend

Design and constraints live in `docs/specs/14_mlir_batched_linalg.md`
(batched `linalg.generic` form, phase/slot plumbing, device targeting,
driver buffer lifetime, GPU reduction splitting, and the IREE landmine
list). Read it before editing `mlir_target.jl`.

## Near-term

Ordered by likely need, not committed:

1. **Nonlinear follow-ups** — the full list with evidence is the gap audit in
   `16_nonlinear.md`. Done 2026-10-13: relative stopping test, solver
   outcomes reported on both backends (errors / exit codes), zero-RHS and
   BiCGSTAB fixes, initial guess, line search, `pow`, Taylor test. Done 2026-10-14:
   staggered multi-variable schedules, forward Euler on nonlinear problems.
   Done 2026-10-27: nonlinear `ds` terms (state and fields interpolated at
   face quadrature points), fields in `ds` terms, nonlinear vector unknowns,
   vector fields in schedules (`update(w => (…))`, `update(w[c] => …)`,
   indexed monitors), Dirichlet on single components.
   Done 2026-11-10: `monolithic` groups (equal orders, one Newton, block
   Jacobians) and `segregated` iteration in schedules (`17_schedules.md`);
   solver settings per schedule entry (`with(u; linear, nonlinear)`,
   `monolithic(…; linear, nonlinear)`, 06_solvers.md).
   Next, in priority order: shared (block) preconditioners — the monolithic Cahn–Hilliard example shows the
   limit of Jacobi Krylov; nonlinear mass (done 2026-11-02, except under
   `STEP_RK`); continuation;
   quasi-Newton on MLIR; a constant/nonlinear Jacobian split;
   Eisenstat–Walker inner tolerances.

2. **More steppers — done 2026-11-02.** Crank–Nicolson, the θ-scheme and BDF2
   are form rewrites, explicit Runge–Kutta a stage scheme (06_solvers.md), and
   the drivers keep past levels as rings. Implicit RK is not done.

3. **Chebyshev preconditioner.** Slots into the same
   `_mlir_emit_precondition_apply!(r, D, Nb) → z` shape as Jacobi;
   needs an eigenvalue bound (Gershgorin or a power-method warm-up).

4. **BLAS-1 fusion in the Krylov loops.** The remaining structural perf
   lever: emit multi-result `linalg.generic` ourselves so axpy chains
   share a pass over the vectors. IREE's own aggressive fusion is
   unusable (see `14`).

5. **`scf.for` → `scf.forall`** once the upstream IREE stream crash is
   fixed; the walker state is already wired, so the flip is small.

6. **SUPG / stabilization** for advection-dominated problems. The
   Galerkin undershoot near sharp features (~1–3% of peak) is currently
   accepted and disclosed.

7. **Unstructured meshes.** Obstacles are modelled today by
   streamfunction masking plus `ifelse` coefficients (fictitious
   domain, as in the river example); real mesh import is future work.

9. **Assembly memory at scale.** Peak GPU memory is O(nel·(D·Np)²): the dense
   per-element operator `Ke_all` is stored for the whole mesh (48.9 GiB at
   100³ order-2 hexes, D = 3). Measured peaks match the model to ~1%
   (×1.16 overhead), and ELS ≈ 96 is today's ceiling on an 80 GB card for 3-D
   order-2 elasticity. Two fixes: store `Jinv` instead of the expanded
   `grad_phys` (Np/dim = 9× smaller, ~14.5 GiB saved at that size), and
   true matrix-free element action (recompute per matvec, ideally
   sum-factorised), which removes `Ke_all` entirely. Deferred by decision.

10. **Rank-2 · vector contraction** is missing from the form language
    (`A*n`, `dot(A,n)`, `inner(A,n)` all rejected), which blocks vector
    Nitsche (`σ(u)·n`) and traction written from a stress. With nonlinear
    `ds` terms in place it is the remaining piece finite-strain elasticity
    needs on boundaries (together with `det`/`inv`/`log` of 2×2 and 3×3
    tensors for hyperelastic energies, item 13).

11. **CDI-style multiphysics — landed 2026-10-14.** The conservative
    diffuse-interface model runs as `examples/mlir_cdi_periodic_2d.jl`
    (a slotted disk in solid-body rotation; forward Euler on the nonlinear
    form, mass monitor) and needs neither V1's `phio` copy nor its
    post-step hook. CDI across a periodic seam is covered by the goldens
    twin (a drop carried through x-periodic boundaries). The post-step
    API is the schedule's `update(f => "expr")` / `monitor(name, "expr")`:
    form-language expressions, so both backends lower them. Possible
    extensions: updates with `grad` (needs an L2 projection), reductions
    other than ∫ (max, min), and monitors on boundaries. Periodic
    generalisations, when needed:
    a user map instead of a translation (rotations, mapped grids), an
    affine jump (needs a lifting term), and a `nullspace = :constant`
    option for fully periodic static problems.

12. **Housekeeping and verification debt** (small, independent):
    - **CPU worker count — done 2026-11-09.** `MLIRTarget(cpu_workers = …)`,
      default the CPUs the process may run on (`nproc`; `Sys.CPU_THREADS`
      reports the whole node). It sets the driver's workers and the CPU
      distribution tile.
    - **Device twin at order 3.** The CPU↔CUDA twin runs order 2 (Np = 9).
      `ELS = 16, ORD = 3` gives the same Nb = 2401 and covers Np = 16, which
      matters for the CUDA miscompile class. Nearly free.
    - **Unproven simplifications.** Landmines 1 and 2 (BiCGSTAB's
      per-iter_arg materialisation and `r_hat` copy; the solver callable's
      local Dirichlet value tensors) pass isolated probes on 3.12, but the
      original failures were context-dependent. Removal needs a real
      emitter change plus goldens, the device twin and an order-3 CUDA
      end-to-end run. (Rank-0 barriers are NOT candidates: landmines 12
      and 24.)
    - **Dead stubs.** Done (2026-10-30): `solve_nonlinear`, `integrate()`,
      the placeholder targets, unimplemented enum values and the
      `AbstractSymBackend` interface were removed.
    - **MLIR linear-failure message.** It reports only "reached max_iter";
      the relative residual was dropped because reading it on the device
      after the Krylov loop broke `mlir_heat_1d` (landmine 24). Restoring
      it needs a host-side value, e.g. the last ratio the loop condition
      already computes.

13. **Form-language and solver gaps** — known, not scheduled. Each is a
    feature a general FEM solver is expected to have:
    - **Mixed spaces / per-variable order.** One `function_space(order)`
      serves every variable; Taylor–Hood (P2/P1) Stokes or mixed Poisson
      need a refel and a DOF map per variable, and block operators whose
      row and column spaces differ.
    - **Element volume symbol** (`vol`) beside `hK`, for GLS stabilisation and
      residual-based error indicators (pairs with item 6).
    - **Small-tensor algebra**: `det`, `inv`, `log` of 2×2 / 3×3 tensors and
      rank-2·vector contraction (item 10) — hyperelasticity, plasticity.
    - **Nonlinear mass** `c(u)·Dt(u)` works with the level schemes, through
      Newton. `STEP_RK` rejects it: its mass must not read u.
    - **Time integration**: adaptive `dt` with error control, and continuation
      / load stepping for hard nonlinear static problems.
    - **Second derivatives on a boundary**: `lap(...)` in a `ds` term is refused.
    - **Reductions beyond ∫ over the domain**: `max` / `min` monitors and
      monitors over a boundary (fluxes, forces on a surface).
    - **Quasi-Newton on MLIR** (`jacobian_every > 1` is Julia-only).
    - **Meshes**: `MESH_TRI` / `MESH_TET` (declared, gated) and imported
      unstructured meshes (item 7).
    - **Restart / checkpoint**: start a run from saved field snapshots.

8. **First-class indexing maps on `IRGenericLoop`** — done 2026-10-30:
   explicit inputs (`IRInput`, read as `IRArg(k)`), checked loop space.

## Retired in the operator-verb iter (2026-08-07 → 2026-08-10)

Legacy IR nodes deleted along with their expansion machinery:

- `IRSolve` + `SolveShape` — replaced by IRAssembleOperator +
  IRSolveOperator composition.
- `IRAllocTriplets`, `IRWriteTriplets`, `IRAssembleSparse`
- `IRAllocScatterBuf`, `IRWriteScatterSlice`, `IRAssembleScatter`
- `IRApplyDirichletRowsMat`, `IRApplyDirichletRhs`
- `IRFactorise`, `IRLinearSolve`, `IRMatVec`, `IRMatrixAxpby`
- IRSpecial ops `:setup_step_system`, `:step_implicit_euler`,
  `:step_explicit_euler`, `:apply_strong_dirichlet`,
  `:make_sparse_K_uniform`, `:make_sparse_M_uniform`, `:scatter_block`
- Helpers `_BCValueRef`, `_emit_global_buffers!`, `_emit_mass_buffers!`,
  `_total_K_triplet_size_expr`, `_lower_solve_julia`,
  `_compute_solve_shape`, `_expand_apply_strong_dirichlet!`,
  `_expand_setup_step_system!`, `_expand_step_*_euler!`,
  `_expand_make_sparse!`, `_resolve_bc_entry`, `matrix_free=false`
  branch in `_emit_face_bcs!`

## Per-iteration audit trail

Historical entries below. Refer to git log for exact commits.

**Read these as history, not as plans.** In particular the MATLAB and
standalone C++ targets appear throughout — including as "pending" work
items — because they existed at the time. Both were later deleted
deliberately and are not coming back; the current target list is at the
top of this file. Anything below that contradicts the "Current state"
block is superseded by it.

## iter 1 (DONE)
**Goal: 1D CG-FEM Poisson runs end-to-end through the new architecture.**

Implemented:
- `Project.toml` with all deps and weakdeps; reproducible env.
- `state` module: `FinchContext`, `FinchConfig`, `FinchProblem`,
  `init_finch`.
- `constants` module: `BCKind`, `DiscretizationKind`, `StepperKind`,
  `VariableKind`, `FunctionSpaceKind` enums + parse helpers. (The
  legacy `SolverKind` enum was retired in iter 2f when the linear-
  solver algorithm became a `Symbol` on `FinchConfig.solver`.)
- `sym` module: Symbolics-backed backend; minimal weak-form parser
  (linear, scalar, time-independent) covering Poisson terms.
- `mesh` module: `MeshData`, `build_line_mesh`.
- `refel` module: `build_line_refel(N)` with LGL/GL.
- `grid` module: 1D CG grid builder.
- `fem` module: hardcoded Poisson assembler; full IR scaffolding in place.
- `ir` module: typed nodes + Expr lowering.
- `codegen` module: `JuliaCPUTarget`, RuntimeGeneratedFunctions path.
- `solvers/linear`: `LinearSolve.jl` facade.
- `output`: CSV writer + VTK writer (1-D unstructured `.vtu` via
  `WriteVTK.jl`); `output_values(vars, path; format=...)` API.
- `util/log.jl`: single-toggle verbose step logger
  (`init_finch(...; verbose=true)`, `set_verbose(on)`).
- `examples/poisson1d.jl`: runs verbose and dumps a `.vtu`.
- `examples/poisson2d_quad.jl`: 2-D Poisson on a 16×16 quad mesh,
  order 3, max error ~6e-9 against analytical solution.
- `examples/poisson3d_hex.jl`: 3-D Poisson on a 6×6×6 hex mesh,
  order 2, max error ~2e-4 against analytical solution.
- `test/runtests.jl`: 28 tests pass (1D + 2D + 3D Poisson, 2D
  Helmholtz, parser, refel sanity, VTK smoke).

Stubbed (modules exist, signatures present, body errors `not implemented`):
- DG/FV discretizations
- 2D / 3D mesh generators (`build_quad_mesh`, etc.)
- C++ / Dendrite / GPU code targets
- MPI parallelism
- Nonlinear / time-stepping solvers
- AD / DI integration

## iter 2a (DONE)
- 2D quadrilateral CG (tensor-product LGL); 2D Poisson + Helmholtz
- Dim-agnostic assembler with `compute_geo_factors!` per element/qpt
- Mass + stiffness + source term shapes for arbitrary linear scalar weak forms
- 2D `VTK_QUAD` sub-tessellation in WriteVTK output

## iter 2b (DONE)
- 3D hex CG (tensor-product LGL); 3D Poisson
- 3D `VTK_HEXAHEDRON` sub-tessellation

## iter 2c (DONE — partial)
- Operator registry (`fem/operators.jl`) with `linear::Bool` flag.
  Linear differential ops registered: `value`, `grad`, `lap`/`laplacian`,
  `div`, `curl`, `Dt`. Nonlinear math: `sin`, `cos`, `tan`, `exp`, `log`,
  `sqrt`, `abs`, `sinh`, `cosh`, `tanh`. DG/FV stubs: `jump`, `ave`,
  `upwind`. `:value` and `:grad` implemented end-to-end; the rest raise
  typed iteration-pointer errors at solve.
- Auto-distribute parser pre-pass — `(c1+c2)*grad(u)*grad(v)` and other
  natural nested forms parse cleanly.
- Linearity-flag-driven nonlinearity capture: `sin(u)*v` and other
  nonlinear-in-trial shapes produce `Term.nonlinear=true` with
  `trial_expr` captured for iter 7.
- **Vector variables** (`kind = VAR_VECTOR`) end-to-end: vector Poisson
  2-D solves with both components correctly recovered.
- **Vector coefficients** via `Vector{T}` value forms (`Vector{Number}`,
  `Vector{String}`, `Vector{Function}`).
- **`dot` / `inner`** as parser-transparent contractions (the SymArr DSL's
  rank-aware `sym_mul` handles them uniformly).
- **Uniform per-component expansion** — the parser produces one `Term`
  per scalar sub-product after expansion, with explicit
  `(test_component, trial_component)` indices. The IR builder routes
  each Term to its global block via `:scatter_block`. No hybrid path —
  scalar and vector PDEs go through the same code.
- Real IR-based assembler (replaces closure shortcut). Same Julia
  numerics; same Term semantics.
- Multi-backend codegen: `JuliaCPUTarget` (numerical solve),
  `MatlabTarget` (`.m` emission, scalar vars), `CppTarget` (`.cpp` + `.h`
  via Eigen, scalar vars). MATLAB / C++ targets reject vector vars
  with a typed "scheduled" error pending the per-component rewrite.
- Coefficient `body_expr` retained per-component for non-Julia translation.
- Three-level IR pretty-printer (L1 WeakForm, L2 IRPart, L3 lowered
  output) under `verbose=true`. L1 dump shows component indices on each
  Term; L2 shows component-aware `:scatter_block` ops.

Still pending in iter 2c (carry-overs not yet addressed by later iters):
- Tensor variables (`VAR_TENSOR` / `VAR_SYM_TENSOR`) — registered but
  `variable(...)` errors today.
- Anisotropic diffusion via **tensor-valued coefficients** (full rank-2
  coefficient stored as one entity, not D² scalars). Cross-component
  scatter via `(test_component, trial_component)` blocks already works
  end-to-end; the gap is the coefficient-side rank-2 storage + evaluator.
- ~~Triangles + tets + GMSH import.~~ Done 2026-12-04 (`03_mesh_grid_refel.md`):
  warp & blend simplex refels, entity-based node numbering, `mesh("file.msh")`.
- `lap(u)` assembly (needs second-derivative basis matrices).
- MATLAB / C++ vector-var emission **and BC emission** (the per-component
  scatter pattern is already in the IR; the MATLAB/C++ targets currently
  ignore BC IRSpecials and emit raw assembly, so users apply BCs in
  their external driver. Bringing MATLAB/C++ to parity with the Julia
  BC lowering is part of this iter's codegen catch-up).
- Periodic BCs (separate machinery: DOF identification, not face
  integration).
- Slip / free-slip BCs (local-frame transformation; specialised).
- **IR-level kernel-grouping CSE**: group `Term`s by kernel signature
  `(coef_names, coef_components, scale, test_op, trial_op)`; emit one
  shared `Ke`/`be` compute per group + one `:scatter_block` per Term.
  Pure-performance optimisation; doesn't change semantics. Designed in
  (TODO block in `build_ir.jl`); add when profiling motivates it.

Shipped in subsequent iters (no longer pending):
- Advection / mixed `(test=:value, trial=:grad)` terms (iter 2g).
- `div(u)`, `transpose(A)`, `trace(A)`, `eye(D)` operators + vector
  variables flowing through full assembly (iter 2g + 2h). Linear
  elasticity is now a working example (`examples/elasticity_3d.jl`).
- Per-component vector Dirichlet (`BC_DIRICHLET, [v1, v2, v3]`) —
  worked since iter 2c, validated end-to-end by the elasticity demo.

## iter 2d (DONE) — four-level IR + disk-export codegen

**Goal: backends consume a uniform L3 primitive IR; non-Julia targets
build atop a disk-export mesh / refel format with thin per-language
loaders. New steppers and new backends scale as N+M instead of N×M.**

What landed:

- **Four IR levels** (L1 / L2 / L3 / L4).
- **`lower_to_primitives` pass** (L2→L3) — tree-walks the IR, expanding
  every stepper IRSpecial into its primitive sequence via the recipe's
  `expand_to_primitives` method.
- **L3 linear-algebra primitives**: `IRVecZero`, `IRVecCopy`,
  `IRVecScale`, `IRVecAxpby`, `IRMatVec`, `IRMatrixAxpby`, `IRFactorise`,
  `IRLinearSolve`, `IRApplyDirichletRowsMat`, `IRApplyDirichletRhs`,
  `IRAdvanceTime`.
- **Recipe API** — each `AbstractStepperRecipe` carries *both*
  `emit_step_body(::Recipe, ctx, weak)` (L2) AND
  `expand_to_primitives(::Recipe, info, state)` (L2→L3).
- **Julia + C++ backend refactor** — consume the primitive IR; lowerings
  replaced with primitive-by-primitive emission.
- **Disk export format** — versioned `manifest.json` + raw binary
  arrays; see `docs/specs/06_data_export.md`. `nlohmann/json.hpp`
  vendored alongside the C++ loader.

## iter 2e (DONE) — fully primitive IR (L3 → L3.5)

**Goal: backends see a uniform, FEM-domain-free primitive vocabulary.
No more hand-written per-backend FEM kernels.**

What landed:

- **`lower_fem_to_linalg` pass** (L3 → L3.5) — eliminates every Class-A
  FEM IRSpecial. After this pass, no `IRSpecial` node is left in the
  IR fed to backends.
- **L3.5 portable primitives**: `IREinsum` (+ `IREinsumTerm`),
  `IRGather`, `IRScatter`, `IRSparseAccumCOO`, `IRSparseFromCOO`,
  `IRPushTriplet`, `IRCoefEval`. Plus three small dim-specialised
  FEM-math primitives — `IRDetInvPerQpt`, `IRFaceMetric`,
  `IRFaceListIterate` — which carry the irreducible per-backend math
  (~30 LOC × 3 dim cases each).
- **Control-flow primitives**: `IRForeach`, `IRIf`.
- **`IRExtern`** — backend-pluggable escape hatch for trajectory I/O,
  final-solution scatter, MPI, etc. Stable opcode names.
- **Verbose mode shows all five levels**: L1, L2, L3, L3.5, L4.
- **Runtime helpers retired**: `__finch_geo_factors!`,
  `__finch_phys_grad!`, `__finch_eval_coefs!`, `__finch_accum_*!`,
  `__finch_scatter_block!`, `__finch_face_*!`,
  `__finch_apply_strong_dirichlet!`, `__finch_init_solution` all
  deleted. `src/fem/runtime.jl` shrank from ~575 to ~75 lines (only
  sparse-construction + Dirichlet elimination + factorise remain).
- **Per-backend FEM kernel templates retired**: `_cpp_emit_geo_factors!`,
  `_cpp_emit_phys_grad!`, `_cpp_emit_eval_coefs!`,
  `_cpp_emit_accum_*!`, `_cpp_emit_scatter_block!`,
  `_cpp_emit_make_sparse!`, `_cpp_emit_apply_*!`,
  `_cpp_emit_init_solution!` and the Julia twins all deleted.

What's deferred:

- MATLAB target rewrite to consume L3.5 — pending; the current MATLAB
  path stays on the legacy WeakForm-walking emitter for now.
- Adaptive / multi-step steppers (CN, RK4, BDF2) — each is one new
  recipe + `expand_to_primitives` method.
- CUDA / MLIR / Reactant targets — natural follow-ups; `IRScatter` has
  `atomic::Bool`, `IREinsum` matches `linalg.generic`, so most of the
  machinery is already in place.

## iter 2f (DONE) — unified solve path: bake the linear solve into the IR for static too

**Goal: every kernel — static or time-stepping — returns the solution
vector. The C++ function signature and the Julia `_solve_dispatch`
collapse to one path; backend authors only know one "kernel shape".**

What landed:

- **Static IR builder rewrite.** `_build_fem_ir_static` tail now emits:
  ```
  IRAlloc        :u_curr   ← Float64[D·nnodes]
  IRFactorise    :K_factor ← K          (alg from ctx.config.solver)
  IRLinearSolve  :u_curr   ← K_factor \ b_global
  IRReturn       [:u_curr]
  ```
  No more `IRReturn([:K, :b_global])` and no external `LinearSolve.solve`
  call in the Julia dispatcher.
- **Algorithm choice baked into IR primitives.** `IRFactorise` and
  `IRLinearSolve` now carry `alg::Symbol`. Recognised:
  `:default | :lu | :cholesky | :cg | :gmres | :bicgstab`. Backends
  dispatch:
  - Julia: `lu` / `cholesky` for direct; `LinearSolve.jl` +
    `KrylovJL_CG/GMRES/BICGSTAB` for iterative.
  - C++:   `Eigen::SparseLU` / `SimplicialLDLT` / `ConjugateGradient` /
    `BiCGSTAB`; auto-emits the required `#include`.
- **User-facing API.** `init_finch(name; solver = :gmres)` for the
  context-wide default; `solve(var; solver = :cg)` for a per-call
  override (rolled back after the call). Default `:default` ≡ direct LU.
- **`IRPart.outputs = [:u_curr]`** uniformly. The static `[:K, :b]`
  shape is gone.
- **Backend simplifications.**
  - C++: `em.is_time` flag, `_ir_returns_time_solution`, and the dual
    `(SparseMatrix K_out, VectorXd b_out)` signature deleted. One
    signature now: `void <name>(..., Eigen::VectorXd& u_out)`. `main.cpp`
    collapsed to one block.
  - Julia: `_solve_dispatch(::JuliaCPUTarget)` lost the static
    `K, b = kernel(...); u = solve_linear(K, b)` branch — one path now.
  - `solve_linear` stays as a public utility for users who hand-build
    `(K, b)` outside the IR; not called by the pipeline.

## iter 2g (DONE) — v1-style symbolic flow, no per-PDE classification

**Goal: the assembler accepts any combination of registered operators
(`grad·grad`, mixed `value·grad` advection, `α u v + β ∇u·∇v`, custom
user ops, …) through one polynomial-expansion + IREinsum pipeline.
There is no `(test_op, trial_op)` switch.**

What landed:

- **`BasisAtom` representation** (`src/sym/types.jl`): every basis-function
  factor carries `kind`, `var`, `component`, `deriv::Vector{Int}`,
  `is_time_deriv::Bool`, and a diagnostic `op_tag`. The IR builder
  reads `deriv` directly to pick reference-basis arrays — no per-op
  kernel templates anywhere.
- **`Term` rewrite**: dropped the `(test_op, trial_op, has_trial,
  test_component, trial_component)` fields. New shape is
  `(coef_names, coef_components, scale, atoms::Vector{BasisAtom},
  nonlinear, trial_expr)`. Synthetic-property `Base.getproperty`
  overlays keep `term.has_trial` / `term.test_op` / `term.trial_op`
  working for downstream callers.
- **v1-style operator registry** (`src/fem/operators.jl`): each
  operator is a Julia function
  `(args::Vector{SymArr}, ctx::OpCtx) -> SymArr` registered via
  `register_op!(:name, handler; nonlinear=…)`. Built-ins at iter 2g
  ship time: `:value`, `:grad`, `:div`, `:lap`, `:Dt`, `:dot`, `:inner`,
  `:sin`/`:cos`/…/`:tanh`, plus scheduled stubs (`:curl`, `:sym_grad`,
  `:transpose`, `:jump`, `:ave`, `:upwind`) that mint placeholder atoms
  rejected by the IR builder with iter-pointer errors.
  (Iter 2h subsequently shipped real `:transpose`, `:trace`, and `:eye`
  handlers and removed the `:sym_grad` stub entirely — see iter 2h
  below.)
- **Polynomial symbolic expansion**: `grad(u)·grad(v)` in 2-D
  expands at parse time to `D₁u·D₁v + D₂u·D₂v`. Each summand is one
  `Term` with two `BasisAtom`s.
- **`build_ir.jl::_emit_term!` rewrite**: ~30 lines that read the test
  + trial atoms and emit one `IREinsum` per term. The legacy
  `:accum_mass / :accum_stiff / :accum_source` IRSpecials are gone
  (along with their `lower_fem_to_linalg` expansions). Iter 2i.1
  superseded `_emit_term!` itself with `_emit_group_block!` (fused
  kernel block per scatter target).
- **User-extensible operators**: one Julia function via `register_op!`.
  No backend changes, no IR additions, no per-PDE kernel templates.

Demonstrated:
- Helmholtz (`-∇u·∇v - r u v - f v`) — mixed `:grad·:grad` + `:value·:value`
  + source in one weak form, solves to 6.5e-9.
- Advection-style mixed `(test_op = :value, trial_op = :grad)` terms —
  the old switch errored on these; new path handles them natively.
- User-defined `partial_x` operator → atoms with `deriv = [1]` →
  produces the same `grad_phys[1, …, …]` einsum as the built-in `grad`
  would in 1-D.

What's deferred:

- `:curl` — handler mints placeholder atoms today; IR builder emits
  typed EM-iter pointer (needs Levi-Civita expansion in the handler).
- Second-order Refel basis arrays for `:lap` — needs new Refel data.
- Kernel-grouping CSE pass — fuse multiple einsums with shared shape
  into one with an extra reduce axis (purely a perf optimisation).

## iter 2h (DONE) — rank-2 tensor algebra + principled atom validation

Engineering-correct 3-D linear elasticity falls out from three small
additions plus one cleanup of the IR builder's atom validation logic.

What landed:

- **`:transpose` operator** (`src/fem/operators.jl::_op_transpose_handler`)
  for rank-2 SymArr. Pure re-indexing — atoms are inherited from the
  input. Returns a new `sym_matrix` with `(i, j) → (j, i)` swapped.
- **`:trace` operator** for square rank-2 SymArr. Returns a scalar
  SymArr summing the diagonal entries.
- **`:eye(N)`** identity tensor (`eye()` defaults to `ctx.dim`).
  Entries are pure numeric `0`/`1` — `_mul_e` folds `0·x → 0` and
  `1·x → x`, so products involving `eye(D)` collapse automatically at
  parse time.
- **`_validate_atom_supported` refactor** in
  `src/fem/build_ir.jl`: replaces the per-op-tag rejection list with
  a principled two-axis dispatch:
  1. **Structural** — `length(atom.deriv)` decides the basis lookup
     (0 → `Q`; 1 → `grad_phys`; ≥ 2 → Hessian, scheduled).
  2. **Semantic** — `op_tag` consulted only for ops whose deriv-shape
     looks valid but assembly genuinely doesn't fit volume quadrature
     (DG `:jump`/`:ave`, FV `:upwind`, `:curl`).
  Atoms produced by `:div`, `:transpose`, `:trace`, `:eye`, and any
  user-registered linear differential operator flow through the same
  einsum compilation path — the IR builder no longer needs to know
  which math-notation operator produced a given atom.

What this unlocks:

- **3-D linear isotropic elasticity** written in textbook engineering
  notation: `σ = λ·tr(ε)·I + 2μ·ε`, `ε = ½(∇u + ∇uᵀ)`, weak form
  `σ:∇v − f·v = 0`. See `examples/elasticity_3d.jl` (clamped cantilever
  under gravity) and the manufactured-solution test in `test/runtests.jl`.
- **Anisotropic / general continuum mechanics composition**: any
  PDE that builds a stress / strain / deformation tensor algebraically
  can now be written with the same operator vocabulary (Cauchy stress
  for Stokes, finite-strain `½(FᵀF − I)`, deviatoric `dev(σ) =
  σ − ⅓·tr(σ)·I`, etc.).
- **Vector Dirichlet BCs** end-to-end (`boundary(u, bid, BC_DIRICHLET,
  [0, 0, 0])`) work without further plumbing — the existing per-component
  Dirichlet path handles vector payloads. Traction-free natural BCs
  (`σ·n = 0`) are obtained by simply not declaring a BC for the
  corresponding bid.

What's deliberately **not** added:

- No `:sym_grad` operator. `sym_grad(u) = ½(∇u + ∇uᵀ)` is straightforward
  to compose from `grad` + `transpose`; introducing a dedicated handler
  would duplicate machinery without buying anything.
- No `:cross` / `:curl` / Levi-Civita synthesis. Independent EM-iter
  workstream.
- No Hessian / `hessian_phys` basis lookup. Independent iter (plates,
  Kirchhoff, biharmonic).

What's still deferred for elasticity:

- ~~MLIR CUDA miscompiles boundary (`ds`) integrals at 2-D order 3~~ —
  **FIXED, and it was never a face-integral bug.** CG's `pAp` was the one of
  its three rank-0 dots without `util.optimization_barrier`; IREE's CUDA path
  fused it into its producer and raced, so the same binary gave different
  answers run to run. It looked face-related only because the failing case
  happened to have two Dirichlet sides while every control had four. The flat
  (non-split) dot was also removed: `iree_linalg_ext.split_reduction` is now
  emitted unconditionally, so there is one reduction path at every length
  rather than a size-dependent branch — that branch is why the bug hid, since
  the goldens run Nb = 2401 (split) and the failing case was Nb = 625 (flat).
  Both the `ds` twin and a dedicated CG/CUDA determinism check now guard it.
- **BiCGSTAB's and Newton's rank-0 dots are still unbarriered.** `rho`,
  `rhat_v`, `ts`, `tt` and `rn_new` carry no `util.optimization_barrier`, while
  CG's three now do. Sweeping orders, mesh sizes and BC layouts did not trigger
  a failure there, so they were left alone — but CG's identical omission
  produced nondeterministic GPU answers for months under a green suite, so
  treat this as UNPROVEN rather than safe. The cheap check is determinism:
  run the same compiled binary twice and compare.
- **3-D face BCs on MLIR — DONE.** `_mlir_face_metric_prelude!` emits the
  dim-1/2/3 face metric, so `ds` terms run on both backends in every
  dimension. Guarded by the `3-D scalar` row of the `ds` twin and the
  `ds_neumann_3d` MMS case.
- **Traction BCs on vector variables — DONE.** The face tensors now carry the
  same `D·Np` block form as the volume tensors (`Ke_face_bid_<b>` is
  `(n_faces, D·Np, D·Np)`, `be_face_bid_<b>` is `(n_faces, D·Np)`), with
  `IRInsertBlock` placing each (test, trial) component sub-block. The face
  gather/scatter maps are component-expanded to match. Guarded by the `2-D
  vector` twin row and the `traction` testset.
- **Face basis gradients — DONE, and Nitsche with them.** `IRFaceMetric` grew
  an optional third output: `grad_phys_face_bid_<b>[face_idx, d, i, q] =
  Σ_k Jinv[k,d] · face_Q*_k[q,i,lf]`. It rides along inside the face metric
  because the inverse face Jacobian is already formed there for the normal —
  a separate pass would mean a second cofactor expansion per face qpt in both
  backends. It is emitted only for boundaries whose terms actually
  differentiate the trial/test function (`_face_grad_bids`), since it is the
  largest face buffer we build. `grad(u)` and `grad(v)` under `ds` now
  assemble on Julia, MLIR-CPU and MLIR-CUDA; weak (Nitsche) Dirichlet is
  verified to machine precision in 2-D and 3-D, and the assembled operator is
  symmetric (Cholesky accepts it, which is what pins the *test*-function
  gradient). Still open on top of this: slip (`u·n = 0`) on non-axis-aligned
  boundaries, which is a formulation, not a missing primitive.
- **Nonlinear surface terms** — the Newton state buffers are volume-quadrature
  only (`<name>_q[e, q]`); face counterparts would make radiative/Butler-Volmer
  boundary conditions fall out of the existing linearizer.

## iter 2h.1 (DONE) — temporal/spatial routing axis + time-derivative-order forward compat

Naming cleanup + a small data-structure generalisation that prepares
the path for higher-order time steppers without committing to any of
them today.

What landed:

- **Renamed routing predicates** in `src/sym/types.jl`:
  `is_mass_term`  → `is_temporal_term`  (any term with a `Dt` factor)
  `is_stiff_term` → `is_spatial_term`   (linear, no `Dt`)
  The "mass / stiffness" terminology conflated two different things —
  the **role** in the time-stepper (which the predicate actually
  classifies) and the **bilinear-form shape** (Gram-shape `∫ φᵢφⱼ` vs
  derivative-shape `∫ ∇φᵢ·∇φⱼ`). For a reaction-diffusion problem
  `Dt(u)·v − D·∇u·∇v + r·u·v`, the reaction term `r·u·v` is Gram-shape
  (textbook "mass") but routes to `:K` because it has no `Dt`. The new
  names track the actual sorting axis.
- **`BasisAtom.is_time_deriv::Bool` → `time_deriv_order::Int`** in
  `src/sym/types.jl`. The Dt handler in `src/fem/operators.jl` now
  *increments* the order on each application, so `Dt(Dt(u))` naturally
  produces order-2 atoms. No separate `Dtt` operator needed.
- **Validator gate** in `src/fem/build_ir.jl::build_fem_ir`: surfaces
  a typed iter-pointer error when any atom carries
  `time_deriv_order ≥ 2`, with a clear pointer to the future
  wave-equation / Newmark stepper iter. Without this gate stacked
  `Dt(...)` would silently route to `:M` and produce wrong results.
- **`dt_order(t::Term)`** accessor exposing the max time-derivative
  order across a term's atoms. The IR-builder routing reads it
  directly today (`> 0` → `:M`); a future iter would add `== 2` →
  `:M_acc` for second-order time without touching the parser.

Why this is "if needed" architecture rather than speculative work:

The change is a one-line field-type swap plus mechanical update of ~10
callsites. It's small enough to do now and removes a known refactor
hazard later — when the wave-equation iter lands, the parser layer
will not need a data-structure migration, only an additional
matrix-target case in `_routing_target_for_term` and a new stepper
recipe.

The renamed predicates are also the **right names if/when an IMEX
scheme is added**: an IMEX stepper wants `is_spatial_term` to split
further into `is_diffusion_term` / `is_reaction_term`. Naming the
current sort by *role* (temporal vs. spatial) rather than by
*bilinear-form shape* (mass vs. stiffness) makes that future split
obvious — it's an additional axis, not a rename.

## iter 2i.1 (DONE) — IR-level CSE + per-scatter-block kernel fusion

The big optimisation pass. See `docs/specs/10_canonicalization_cse.md`
for the full design.

What landed:

- **Axis B — algebraic canonicalisation**. `parse_weak_form` sums all
  signed summands into one scalar Expr then hands it to the abstract
  `AbstractSymBackend::canonicalize_scalar`. The `SymbolicsBackend`
  implementation calls `Symbolics.simplify`, which collapses
  cancellation (`u·v − u·v → 0`), like-term collection on identical
  products (`grad(u)·grad(v) + grad(u)·grad(v) → 2·grad(u)·grad(v)`),
  and numeric folding (`2·0.5·grad·grad → grad·grad`). Backend swap is
  one method dispatch — SymEngine.jl can drop in.

- **Atom-content dedup at parse time**. `ParseEnv` keys placeholders
  by `(kind, var, component, deriv, time_deriv_order, op_tag)` so two
  occurrences of `v` produce the same Symbol — without this Symbolics
  can't recognise duplicates.

- **Axis A — per-scatter-block kernel fusion**. ALL linear Terms
  targeting the same `(target, test_component, trial_component)` block
  fuse into ONE shared (q, i, j) loop nest. Per-Term contributions
  accumulate into a local `__acc` scalar; one `Ke ← 0` fill, one
  scatter per block. `wdetJ_q = qweights[q]·detJ[q]` hoisted to
  per-q scope.

- **Global coefficient-set deduplication**. One `_cq_<id>[Nq]` scratch
  buffer per unique `(coef_names, coef_components)` tuple across the
  whole weak form. Filled once per element via one `:eval_coefs` per
  set (no scale folding — scale applied per Term at the use site). For
  3-D elasticity with 30 Terms, the 5 unique coef sets get 5 buffers
  reused across all 9 (test_comp, trial_comp) scatter blocks.

- **`:compute_xq` IRSpecial hoisted out of `:eval_coefs`**. The
  physical-qpt coords are now computed once per element via a separate
  IRSpecial, so multiple `:eval_coefs` calls (one per unique coef set)
  don't redundantly recompute `_xq`.

- **`IRScalarDecl` IR primitive**. Scalar local declaration with type
  metadata. Used by the fused kernel block for `__wdetJ_q` and
  `__acc`. Julia lowers to `local name = init`; C++ lowers to
  `double name = init;`. Avoids the trap where `IRAssign` in C++ is
  an undeclared-variable error.

- **Algebraic peephole in `_emit_term_contribution!`**. Drops the
  `_cq_<id>[q] * …` multiplication when the coef set is empty (`cq[q]
  ≡ 1.0`); replaces `* -1.0` with unary `-` and `* 1.0` with identity.
  Produces tight kernel bodies on the typical paths.

What this buys (concrete numbers on 3-D advection-diffusion with
7 weak-form Terms in a single weak form):

| Per element | Before iter 2i.1 | After iter 2i.1 |
|---|---|---|
| Kernel-block emit count | 7 (one per Term) | 2 (one per target: :K + :M) — plus 1 :b for source |
| Ke fills | 7 | 3 |
| `qweights[q]·detJ[q]` evals | 7 × Nq | 3 × Nq |
| `_xq` evals | 7 × Nq | 1 × Nq |
| scatter calls | 7 | 3 |
| Unique `_cq_<id>` buffers | n/a (cq overwritten per Term) | 6 (one per unique coef set; shared across groups) |

Why **per-scatter-block** and not **per-target** fusion (single big Ke
across all (test_comp, trial_comp) blocks): for PDEs with **sparse**
inter-component coupling — e.g. vector reaction-diffusion where each
component decouples — a single `Ke[D, D, Np, Np]` buffer wastes
`(D² − K_live)/D²` of its memory and computation. The
per-(test_comp, trial_comp) granularity is the natural sparsity-
aware grouping: K_live blocks → K_live Ke buffers, each `Np × Np`.

Future-feature hooks intact:

- **Wave equation** (`Dt(Dt(u))`): the order-2 gate in
  `_validate_atom_supported` still fires; routing extends with `:M_acc`.
- **Nonlinear (iter 7)**: `_BlockSignature.singleton_idx = term_idx`
  forces nonlinear Terms into singleton groups so the iter-7 gate
  fires unchanged.
- **Multi-physics coupled systems**: signature already discriminates
  by `(target, test_comp, trial_comp)`; coupled systems just produce
  more block-groups.
- **CUDA / MLIR / Reactant backends**: the fused (q, i, j) loop nest
  emits standard `IRLoop` + `IRAssign` + `IRRef` + `IRCall` +
  `IRScalarDecl` primitives. No backend-specific handling.
- **IMEX / operator-splitting**: add a discriminator to the
  `routing_target` (e.g. `:K_implicit`, `:K_explicit`); the signature
  picks it up automatically.

Known follow-ups (not blocking):

- **Vector-coefficient advection** still uses one `_cq_<id>` per
  component of `b` (3 buffers for 3-D `dot(b, grad(u))*v`). A future
  "tensor coefficient" feature can collapse those into one
  `cq[q, k]` + an inner reduce axis.

- **`be` always scattered** by `_expand_scatter_block!` even for K/M
  groups (where `be ≡ 0`). Cleanup: split into `:scatter_K_block` /
  `:scatter_M_block` / `:scatter_b_block` IRSpecials, each scattering
  only its target. Cost is small (Np pointless `b_global +=` per K
  block) so deferred.

- **Per-target ULTRA-fusion** with a single `Ke[D, D, Np, Np]` could
  be a per-PDE heuristic gate: when coupling is **dense** (e.g.
  elasticity with 9/9 blocks live), one super-fused kernel saves
  another 9× in loop overhead. The hybrid logic (sparsity detect at
  IR build time) is the natural place to introduce this when a
  motivating PDE appears.

## iter 2i.2 (DONE) — IRGenericLoop unifies tensor-iteration ops

Modelled on MLIR's `linalg.generic`, this collapses two previously
distinct IR shapes — single-product einsum (`IREinsum`) and the
hand-rolled multi-term kernel block (`IRLoop` + `IRAssign` + `IRAccum`)
— into ONE structured primitive. Backend-agnostic by construction,
algebraically inspectable for downstream passes.

What landed:

- **New IR node `IRGenericLoop`** in `src/ir/types.jl` with shape:

      out[out_axes] (= | +=) Σ_{reduce_axes} body

  where `body` is an **arbitrary expression** built from `IRRef`,
  `IRCall`, `IRLit`, `IRSym`. The body uses axis symbols declared in
  `axis_ranges`; the lowering substitutes the current loop variable
  when emitting the inner-most expression. Reduce axes are inferred
  as `keys(axis_ranges) \ out_axes`.

  ```julia
  struct IRGenericLoop <: IRNode
      out::Symbol
      out_axes::Vector{Symbol}
      axis_ranges::Dict{Symbol,Any}
      body::Any
      op::Symbol                 # :assign | :accumulate
  end
  ```

- **`IREinsum` and `IREinsumTerm` retired.** Every call site replaced
  with `IRGenericLoop` whose body is the corresponding expression:
  - Per-product cases (geo_factors, phys_grad, compute_xq, face mass,
    face source): `body = IRCall(:*, IRRef(input_1, axes), …)`.
  - Multi-term kernel block (`_emit_group_block!`):
    `body = wdetJ_q · Σ_t (scale_t · cq_t · basis_test_t · basis_trial_t)`.

- **Loop-order knob in the lowering** (defaulted to parallel-outer,
  reduction-inner). LLVM / GCC hoist loop-invariant subexpressions
  out automatically — no need for manual `__wdetJ_q` hoisting in the
  IR builder (the compiler does it). `IRScalarDecl` stays around for
  future ad-hoc locals but isn't used by the kernel block any more.

- **Both backends (Julia + C++) lower identically** to the einsum-
  style loop nest, just with the body Expr emitted in the innermost
  scope. The Julia and C++ lowerings now share their loop-nest
  scaffold across both per-product and multi-term cases — they used
  to have a separate codepath for each.

What this unlocks (none implemented yet, all hooks in place):

- **MLIR backend**: each `IRGenericLoop` maps directly to
  `linalg.generic`. `out_axes` → parallel iterators, reduce axes →
  reduction iterators, `axis_ranges` → iteration-space bounds, `body`
  → linalg's inner region. The MLIR lowering becomes a per-node
  translation, not a pattern-match over imperative loops.
- **CUDA / Reactant**: bodies are straight-line Exprs — easy to
  trace into XLA HLO (`dot_general` + `reduce` + elementwise) or
  emit as fused GPU kernels via tensor-aware compilers.
- **Tile / vectorize / fusion passes**: standard `linalg.generic`
  passes on the structured form. No `linear-loop-to-tensor` lifting
  needed because the structure is already there.
- **Within-block CSE / factor collection**: bodies are Exprs over
  IRRef/IRCall/IRLit — SymbolicUtils rewriting passes operate
  directly. Today's `_emit_term_contribution!` peephole (scale ±1,
  empty-coef skip) stays at body-construction time; further
  algebraic rewrites can compose post-hoc.
- **Cross-IRGenericLoop fusion**: two IRGenericLoops writing to
  different outputs with the same `axis_ranges` can fuse into one
  loop nest with multiple `out`s (multi-physics coupled systems).
  Detection is structural: compare `axis_ranges` and overlap of
  input IRRefs across nodes.

What's deliberately deferred:

- **Per-summand inner reduce axes**. The matched-axes `Σ_k` pattern
  (e.g. 3-D Poisson `grad·grad`) becomes 3 separate terms inside the
  body sum. Identical machine code (LLVM unrolls regardless); a
  later peephole pass can reconstruct the `k` axis if motivated.
- **Loop-order auto-selection**. Backends pick a fixed order (CPU
  parallel-outer); GPU lowering will choose differently. Tile-and-
  fuse passes are future work.
- **Multi-output IRGenericLoop**. We keep one `out` per node for
  now; cross-node fusion can be a separate pass.

Verified: 340+ existing tests pass with identical physics; per-element
generated code on CPU is essentially the same (the loop bodies match
the hand-rolled forms after LLVM/GCC loop-invariant code motion).

## iter 2j (DONE) — unify pure-tensor iteration under `IRGenericLoop`

Refactor pass driven by the audit in the "What IRLoop should stay vs
fold" analysis (see the `IRLoop` audit notes earlier in this iter
series). The goal: every pure-tensor iteration in the IR — including
per-qpt coefficient evaluation — goes through `IRGenericLoop`, so
optimisation passes (Axis-A fusion today; future GPU offload / MLIR
lowering / vectorisation) see one uniform primitive.

**Tier 1 — vertex coord fetch → `IRGather`**:
- `build_ir.jl::_build_element_loop` no longer emits a nested
  `IRLoop(:v) / IRLoop(:d)` pair for `vc[d, v] = mesh_nodes[d, mesh_elements[v, e]]`.
  It now emits **one `IRGather`**, identical in shape to the face-setup
  gather used by `:apply_neumann` / `:apply_robin`. Backends pick up
  vector loads / coalesced reads uniformly across volume + face paths.

**Tier 2 — `IRCoefEval` is now a pure value-producing node**:
- After a follow-up cleanup, `IRCoefEval` is exclusively a value: like
  `IRCall` or `IRRef`, it yields the result of a function call and
  nothing else. The `out` field and `info[:mode]` were both removed.
  The surrounding IR (`IRAssign`, `IRAccum`, `IRGenericLoop`, `IRCall`)
  owns what to do with the value.
- Backend dispatch trimmed to **one path**: `_lj` (Julia) and
  `_cpp_value` (C++) render the call expression. The statement-level
  `_lower_coef_eval_julia` / `_cpp_lower_coef_eval!` and their dispatch
  cases are deleted; if an `IRCoefEval` ever reaches the statement
  walker, the unhandled-node `error` trips. That's the invariant
  signal.
- `:eval_coefs` lowering: was `IRLoop(:q)` + `IRAssign(init)` + N×
  `IRCoefEval(:multiply_into)`. Now **one `IRGenericLoop`** whose body
  is `IRCall(:*, IRLit(final_scale), IRCoefEval(c_1), ..., IRCoefEval(c_k))`
  — a pure scalar product over non-constant coefs scaled by a folded
  literal. Degenerate cases (no coefs / one coef / scale=1) drop
  unneeded wrappers.
- `:apply_neumann` h-eval: was `IRLoop(:q)` + `IRCoefEval(:assign)`.
  Now `IRGenericLoop` whose body is the single expression-form
  `IRCoefEval`.
- `:apply_robin` α/β/γ evals: were one `IRLoop(:q)` with three
  statement-level `IRCoefEval`s. Now three separate `IRGenericLoop`s
  writing `_alpha_face`, `_beta_face`, `_gamma_face` independently
  — easier for downstream fusion to see the data flow. The two
  subsequent `-α/β` / `γ/β` ratio computations also become
  `IRGenericLoop`s (pure scalar, no `IRCoefEval`s).

**What stays on plain `IRLoop` / `IRForeach`** (rather than
`IRGenericLoop`):
- `:init_solution` and `:apply_strong_dirichlet` RHS write — both
  write to a **linearised destination address** (`u_curr[(c-1)*nnodes + n]`,
  `b_global[(c-1)*nnodes + n]`) inside an `IRForeach` or per-component
  `IRLoop(:c)`. `IRGenericLoop`'s flat output indexing
  (`out[out_axes...]`) doesn't support affine destination addresses, and
  the strong-Dirichlet container is runtime-sparse anyway. After the
  value-only-`IRCoefEval` cleanup the IR shape is
  `IRLoop { IRAssign(<linear_addr_ref>, IRCoefEval(...)) }` — a clean
  composition of existing primitives, no special statement-form
  `IRCoefEval` needed.
- Element loop `for e in 1:nel` and time-step loop `for ti in 1:Nsteps`
  — fundamentally statement-list (side effects, solver calls,
  trajectory I/O, advance_time).
- `IRForeach` over `grid_bdry_nodes[bid]` — genuinely sparse runtime
  container; the MLIR analogue is `sparse_tensor.foreach`, not
  `linalg.generic`.

**Backend preamble simplification**:
- The C++ backend's per-coefficient and per-BC helper functions are
  now generated **directly from `ctx.problem.{coefficients, bcs, initial}`** —
  no IR-walk-time registry. The `_BCHelperRegistry` and metadata-keyed
  storage are gone. Both the call sites and the preamble compute the
  same deterministic function names from the user's declarations, so
  the IR can be rearranged or fused freely without affecting which
  helpers exist or what they're called.
- Julia continues embedding the user's callables directly into the
  generated `Expr` (no preamble); its `_lj(IRCoefEval)` value path
  matches the same lookup discipline (resolve by `node.coef` /
  `node.info` against `ctx.problem`, no IR walking).

**Why this matters for future plans**:
- Axis-A fusion currently operates on `IRGenericLoop`s only; the new
  shape lets it see coefficient evaluations on the same footing as the
  kernel-block accumulation. A future pass could inline a `_cq_<id>`
  buffer into a kernel-block body when the buffer has exactly one
  consumer.
- GPU / CUDA / MLIR lowering: `IRGenericLoop` ↔ `linalg.generic` is a
  direct mapping. `IRLoop` + statement-level `IRCoefEval` would have
  required falling back to `scf.for` + opaque-call, which is much less
  optimisable. After this iter, the only `IRLoop`s in the IR are the
  ones that genuinely need statement-list semantics.
- MATLAB (planned, vectorised): `IRGenericLoop` lowers to
  `cq(:) = scale .* coef_1(xq_x, xq_y, xq_z, t) .* ...` directly;
  the previous `IRLoop` + `IRCoefEval` form blocked vectorisation.

Verified: all 340 tests pass; per-example numerics identical
(cdr_2d L∞ = 1.279e-8; elasticity_3d clamped-face / sag values match;
emitted C++ compiles and runs).
ok lets do option 1, streaming exporter. no need for mmap for now. can we parallelize the for loop for the conversion as well? if thats straightforward, do it as well
## iter 2l (IN PROGRESS) — tensor-mode IR

Memref IR with mutated buffers blocks CUDA / MLIR / parallel-CPU
backends: aliasing is structural, scratch allocation is baked-in,
atomic policy is implicit, sparse accumulation is push-based.

The fix: **tensor-mode IR**. Element-local ops produce fresh SSA
values; bufferization at each backend decides physical storage;
parallelism correctness is structural; sparse accumulation writes
to preallocated slots (no atomic counters).

The hybrid: **tensor-mode element-local, memref-mode at the scatter
boundary into globals.** Stays memref: `IRFactorise`,
`IRApplyDirichletRowsMat`, trajectory I/O `IRExtern`s.

**Full specification** of the new IR + bufferization model + phase
plan is in `docs/specs/13_tensor_ir.md` — that document is the
source of truth; this roadmap entry just summarises status.

### Phase 1 — schema foundations (this iter sub-phase)

* `IRGenericLoop` rewritten: `out::Symbol` → `name::Symbol` (SSA
  output); `init::Any` separates init-value from op kind.
* `IRAlloc` gains `scope::Symbol` (`:kernel` default; `:iteration`
  for parallel-aware scratch).
* `IRLoop` gains `iter_args` / `yields` (empty default; carrier
  for SSA values flowing through iterations).
* `IRFill` removed (folded into `IRGenericLoop.init`).
* `IRAccum` removed (folded into `IRGenericLoop` :accumulate).
* `IRSparseAccumCOO` replaced by `IRWriteTriplets` (preallocated
  slot writes — no push, no atomic counter).
* `IRSparseFromCOO` renamed `IRAssembleSparse` for symmetry.
* `IRAllocTriplets` added (preallocates COO buffers up front).
* `IRPushTriplet` removed (was unused after iter 2k Phase 7).
* IR builders (`build_ir.jl`, `lower_fem_to_linalg.jl`) rewritten
  to produce the new shape.
* Julia + C++ codegens get bufferization passes — small
  (~150 lines each) and produce identical generated code to today's
  hand-rolled memref emission, just driven structurally by the
  schema.

### Phases 2 / 3 / 4 — described in 13_tensor_ir.md

Element-local SSA chain (Phase 2), parallel-loop support (Phase 3),
CUDA + MLIR backends (Phase 4). Each phase leaves the codebase
tested and working.

## iter 2k Phase 8 (DONE) — extract static C++ helpers to `helpers/` template dir

C++ codegen used to inline ~115 lines of *static* helper code (column-
major indexers, strong-Dirichlet apply routines, and the streaming
trajectory writer) into every emitted `<name>.cpp` via Julia string
interpolation. Maintainability suffered: bug fixes in the helpers
landed inside a triple-quoted Julia string, the emitted assembler was
larger than necessary, and unit-testing the C++ helpers was painful.

This phase splits along the **per-problem vs static** axis (see the
table in `docs/specs/05_codegen.md`):

* `src/codegen/loaders/` → renamed to **`src/codegen/helpers/`** to
  reflect that it carries non-loader code too.
* `src/codegen/helpers/cpp/`:
  - `finch_loader.h` → `finch_loader.hpp` (consistent `.hpp` extension)
  - `finch_loader.cpp` (unchanged)
  - `json.hpp` (unchanged)
  - **NEW** `finch_helpers.hpp` — `cm2d`/`cm2i`/`cm3d`/`cm4d`
    indexers as `inline` functions in `namespace finch`, plus
    declarations for `finch::apply_dirichlet_rows`,
    `finch::apply_dirichlet_rhs`, and the four
    `finch::*_trajectory_writer` / `finch::*_frame` functions.
  - **NEW** `finch_helpers.cpp` — implementations of the Dirichlet
    apply routines and the streaming trajectory writer (struct +
    four functions). Pulls in `<Eigen/Sparse>`, `<filesystem>`,
    `<fstream>`, `nlohmann/json` — heavy includes stay out of the
    header.

Naming changes (per user direction):

* `__finch_TrajectoryDumpWriter` → `finch::TrajectoryDumpWriter`
  (drop reserved-identifier double-underscore prefix, use the
  `finch::` namespace consistently).
* `__finch_init_trajectory_writer` → `finch::init_trajectory_writer`
  (and the same for `capture_ic_frame`, `maybe_write_step_frame`,
  `finalize_trajectory_writer`).
* `finch_apply_dirichlet_rows` → `finch::apply_dirichlet_rows`.
* `finch_apply_dirichlet_rhs` → `finch::apply_dirichlet_rhs`
  (and converted from a templated function to a plain function
  taking `BCNodeValueFn = double(*)(int, int, const finch::Grid*)`
  so the implementation can live in `.cpp`).

Emitted project layout:

```
<out_dir>/
├── data/                      (existing)
├── src/                       — IR-walked .cpp + .hpp (per-problem)
├── helpers/                   — NEW location for static support code
│   ├── finch_loader.{hpp,cpp}
│   ├── finch_helpers.{hpp,cpp}     ← NEW
│   └── json.hpp
├── main.cpp
├── CMakeLists.txt             — adds helpers/finch_helpers.cpp
├── build.sh / run.sh
└── results/
```

For symmetry, **Julia's `io/` directory also renamed to `helpers/`**.
Julia's "helpers" mostly live in the `Finch` package itself (no
files to copy), so the renamed directory currently contains just
`loader.jl`; future Julia helper code that doesn't fit in the
package proper lands here.

`_CPP_LOADER_DIR` constant renamed to `_CPP_HELPERS_DIR` in
`cpp_target.jl`. The `cp(...)` loop now copies five files
(`finch_loader.{hpp,cpp}`, `finch_helpers.{hpp,cpp}`, `json.hpp`)
instead of three.

`_cpp_emit_trajectory_helpers` and the inline indexer / Dirichlet
helper blocks are **removed** from `_cpp_emit_source`. The emitted
`<name>.cpp` now starts with `#include "finch_helpers.hpp"` and
references everything through the `finch::` namespace.

CMakeLists.txt growth: one extra source line
(`helpers/finch_helpers.cpp`) and the `target_include_directories`
update from `src io` → `src helpers`.

Verified: **394 tests pass** (1m45s). End-to-end for both targets:
- C++ static Poisson 2-D: builds, runs, dumps results/u_step0.bin,
  finch_export produces `poisson_2d.vtu`.
- C++ trajectory 1-D heat: builds, runs, kernel streams 6 frames via
  `finch::TrajectoryDumpWriter`, finch_export produces `.pvd` + 6
  `.vtu` files.
- Julia static + trajectory: emit + run via `run_emitted_julia!`
  unchanged; `helpers/loader.jl` resolves through include.

## iter 2k Phase 7 (DONE) — dead-code sweep, drop `RuntimeGeneratedFunctions` dep

The pure-emit refactor (Phase 5) made the captured-closure machinery
obsolete but left the code in place. This phase deletes it.

**Removed exports / API surface**:
- `read_results_dump` — replaced by the streaming pair
  `read_results_manifest` + `load_snapshot_values`. `finch_export`
  already streamed internally; no caller used the eager reader.
- `set_verbose` — declared in `state/init.jl` + exported but never
  used. Verbose mode is set at `init_finch(...; verbose = true)`.

**Removed internal helpers** (`src/codegen/julia_target.jl`):
- `_bc_value_callable`
- `_dirichlet_value_fn`
- `_ic_value_fn`
- `_compile_bc_scalar_callable`

All four built `(n, c) -> Float64` or `(x, y, z, t) -> Float64`
captured closures for the in-process Julia path. Iter 2k Phase 5
made `solve()` pure-emit and routed every BC / IC value through
named functions emitted to `src/preamble.jl` instead. The closures
have had no callers since.

**Removed closure-substitution machinery** (`src/api.jl`):
- `_substitute_for_julia` — built an Expr embedding captured
  callables for chained string coefs. The result was wrapped in
  `@RuntimeGeneratedFunction` and stored in `Coefficient.expr`.
- The `@RuntimeGeneratedFunction` call in `_compile_xyzt_expression` —
  the LAST `@RuntimeGeneratedFunction` in the codebase.
- `_compile_xyzt_expression` simplified to return just the
  text-substituted body (the AST that codegen actually consumes).

**Coefficient struct change**: `Coefficient.expr::Vector{Any}` is
now a **passive store of raw user payloads**, populated only for
`Function`-valued components and `nothing` otherwise. The field
exists for declaration-time introspection; nothing in the codegen /
emit / run pipeline reads it. Constants live in `c.constant_value`;
strings live in `c.body_expr` (post-chain-substitution AST).

**Removed files**:
- `src/util/callable.jl` — the `UserCallable{F}` struct existed to
  give user-supplied `Function` values a concrete type at captured-
  closure sites. With no captured-closure sites, no need for it.

**Removed runtime dependency**:
- `RuntimeGeneratedFunctions` dropped from `Project.toml`
  `[deps]` and `[compat]`, and `using RuntimeGeneratedFunctions` /
  `RuntimeGeneratedFunctions.init(@__MODULE__)` lines deleted from
  `Finch.jl` and `codegen/julia_target.jl`.

**Test updates**:
- `Coefficient chaining` test now verifies the substituted AST
  (`c.body_expr[1]`) rather than calling `c.expr[1]` as a runtime
  callable. A local `eval_chain` helper in the test materialises a
  one-shot callable via `Core.eval` so the chain semantics still
  get exercised end-to-end.
- `vector variable / coefficient construction` test verifies
  `c.body_expr[k]` AST shape (`:(sin(x))`, `:(cos(y))`) instead of
  calling `c.expr[k]`.

**Kept** (per user direction): roadmap-stub exports — `OUT_RAW`,
`OUT_HDF5`, `OUT_CUSTOM`, all unused `STEP_*` / `BC_*` / `DISC_*` /
`SPACE_*` / `NODES_*` / `VAR_*` / `MESH_*` enum values, and
`JuliaGPUTarget` / `DendriteTarget` / `ReactantTarget` /
`CustomTarget` target structs. These are intentional placeholders
scheduled for later iters.

Verified: **388 tests pass** (2m08s).

## iter 2k Phase 6 (DONE) — streaming `finch_export` (one snapshot at a time)

`finch_export` no longer holds the full time series in memory. The
flow is now:

```
finch_export(dir)
 ├─ read_results_manifest(results_dir)   ← JSON only, no bins
 ├─ load_finch_data(data_dir)            ← grid built once
 └─ write_vtk_series(basename, grid, snap_iter)
       where snap_iter is a Julia generator:
           for s in snap_metas:
               load_snapshot_values(results_dir, s)  ← one .bin
               build per-snapshot Variable
               yield (t, vars)
```

Peak resident memory is **`~1 × per-snapshot-bytes`** instead of
`~num_snapshots × per-snapshot-bytes` — independent of trajectory
length. New public readers `read_results_manifest` and
`load_snapshot_values` (in `src/output/results_dump.jl`) compose
naturally with any consumer that wants to walk snapshots without
loading them all.

`_populate_var_from_results!` (in `julia_target.jl`, the
`run_emitted_julia!` helper) was similarly slimmed: it now reads the
JSON manifest for `trajectory_times` and loads ONLY the last
snapshot's `.bin` for `var.values`.

**No parallelism, no locks.** An earlier draft threaded the per-frame
work with `Threads.@threads` + a `ReentrantLock` around the `.pvd`
collection. Benchmarks showed thread setup + lock contention
dwarfed per-frame work for typical FEM trajectory sizes (the
sequential streaming path was ~70× faster than 4-thread parallel for
21 frames on a 41-node 1D problem). The complexity wasn't paying for
itself. If a future workload genuinely needs parallel emission, it
can be added on top — the streaming layer is intentionally simple.

## iter 2k Phase 5 (DONE) — solve() is pure emit; helpers cleaned up

Final cleanup that aligns Julia and C++ targets perfectly:

* **`solve()` for `JuliaCPUTarget` no longer runs anything**. It emits
  the project and returns the file path list — same contract as
  every other target. Tests / examples that want `var.values`
  populated call `Finch.run_emitted_julia!(ctx.target, vars...)`
  explicitly afterwards (no-op for non-Julia targets).
* **Julia codegen moved out of `api.jl` into `codegen/julia_target.jl`**.
  `api.jl` only carries the solve dispatch now; `_emit_julia_project`,
  `_julia_main_args_list`, `_julia_main_dump_block`,
  `_julia_time_stepping_dict`, `_finch_project_dir_for_emit`,
  `_JULIA_MAIN_ARG_BINDINGS`, `run_emitted_julia!`, and the supporting
  result-read helpers all live with the target's other code.
* **No per-project `Project.toml`**. The emitted Julia project uses
  Finch's environment directly. `build.sh` and `run.sh` set
  `FINCH_PROJECT=<embedded_path>` (env-overridable) and invoke
  `julia --project=$FINCH_PROJECT`. One less file, no version skew
  between project and Finch.
* **C++ trajectory writer implemented**. Same dump format as the
  Julia path:
  - `__finch_TrajectoryDumpWriter` struct + four inline helpers
    (`__finch_init_trajectory_writer`, `__finch_capture_ic_frame`,
    `__finch_maybe_write_step_frame`,
    `__finch_finalize_trajectory_writer`) are emitted at the top of
    the assembler when `ctx.config.store_trajectory == true`.
  - Per-step `<var>_step<k>.bin` files + `manifest.json` go to
    `results_dir`, which is now a kernel signature param
    (`void <name>(…, Eigen::VectorXd& u_out, const std::string& results_dir)`).
  - `main.cpp` passes `results_dir`; if the kernel already wrote a
    manifest (trajectory mode), `main.cpp` skips the final-state
    dump.
  - Verified end-to-end: 1D heat with `dt=0.01, T=0.05` →
    6 `u_step*.bin` files + 6 `.vtu` frames via `finch_export`.
* **C++ source file ordering fix**. The inline `cm2d` / `cm2i` /
  `cm3d` / `cm4d` helpers are now emitted BEFORE the BC / IC value
  helpers (those bodies reference `cm2d(grid->nodes, …)` to recover
  coordinates).
* **Examples + tests bulk-updated**. Every `solve(u)` in
  `runtests.jl` (25) and `examples/*.jl` (19) is followed by
  `Finch.run_emitted_julia!(ctx.target, u)` so numerics-checking
  patterns work unchanged. The helper is a no-op on non-Julia
  targets, so tests that explicitly use `CppTarget` / `MatlabTarget`
  aren't affected.

## iter 2k Phase 4 (DONE) — pure-emit Julia + trajectory dump migration

The user-facing contract is finally **uniform across all backends**:

* `solve()` for **every** target only emits files. There is no
  in-process kernel path. `JuliaCPUTarget` requires `out_dir`.
* Both backends produce the same on-disk shape (Phase 2 + 3b).
* The trajectory writer dumps `<var>_step<k>.bin` + manifest, NOT
  WriteVTK output; `finch_export` produces the `.pvd` / `.vtu`
  series after the run.
* For test / REPL ergonomics, `solve()` for Julia *runs the emitted
  project* via `Base.include` into a fresh `Module` immediately
  after emit, then reads `results/` back into `var.values`. The
  code that runs IS the emitted code — there is only one Julia code
  path. For C++, `solve()` emits only; the user runs `bash run.sh`
  to build + execute + export. `Finch.run_project!(dir, vars...)`
  is a small helper test code can use to wrap the
  build-+-run-+-read-results cycle on either target.
* `TrajectoryWriter` (`src/output/vtk.jl`) was replaced by
  `TrajectoryDumpWriter` (`src/output/results_dump.jl`). Same
  method names (`__finch_init_trajectory_writer`,
  `__finch_capture_ic_frame!`, `__finch_maybe_write_step_frame!`,
  `__finch_finalize_trajectory_writer!`) so neither the IR builder
  nor the Julia lowering changed; only the runtime helpers did.

## iter 2k Phases 1-3b (DONE) — uniform per-target codegen workflow

Every emitted project (C++ today; Julia / CUDA / MLIR / MATLAB in
future) ships the SAME outer file layout, and a SHARED solution-dump
format read by ONE Julia-side exporter (`Finch.finch_export`) that
produces VTU / PVD. No backend depends on a VTK library; backends only
know how to dump `Float64` binaries + a JSON manifest.

### Project layout (every target)

```
output/<problem>/
├── manifest.json               # NEW: top-level project meta
├── data/                       # mesh + grid + refel inputs (existing)
│   ├── manifest.json
│   └── *.bin
├── src/                        # solver source (per target language)
├── io/                         # data/ loaders (per target language)
├── main.<lang>                 # entry point (per target)
├── <build-system-file>         # CMakeLists.txt / Project.toml / Makefile / …
├── build.sh                    # uniform: target's build, no-op if interpreted
├── run.sh                      # uniform: build.sh && execute && finch_export
└── results/                    # populated at runtime; dump format
    ├── manifest.json
    └── u_step<k>.bin           # one .bin per (variable, step)
```

### Top-level `output/<problem>/manifest.json` schema

```jsonc
{
  "format_version": "1.0",
  "problem": "poisson_2d",
  "target": "cpp",                          // cpp / julia / cuda / matlab / mlir
  "dim": 2,
  "components": 1,
  "variables": [
    { "name": "u", "components": 1, "kind": "scalar" }   // future: "vector" / "tensor"
  ],
  "time_stepping": null,                    // or { dt, T, n_steps, store_trajectory }
  "paths": {
    "data":     "data/",
    "results":  "results/",
    "src":      "src/",
    "helpers":  "helpers/",
    "main":     "main.cpp",                 // per target
    "build":    "build.sh",
    "run":      "run.sh"
  },
  "exporter": {
    "tool":    "finch_export",
    "default_format": "vtu"
  }
}
```

### Solution dump format (`results/manifest.json`)

```jsonc
{
  "format_version": "1.0",
  "variables": [
    { "name": "u", "components": 1, "dofs": 289, "layout": "component_major" }
  ],
  "snapshots": [
    { "step": 0, "t": 0.0,  "files": { "u": "u_step0.bin" } },
    { "step": 1, "t": 0.01, "files": { "u": "u_step1.bin" } }
    // …
  ]
}
```

Static problems write **one** snapshot with `step = 0, t = 0.0`.
Time-stepping with `store_trajectory = true` writes one snapshot per
recorded step. Multiphysics adds more entries to `variables` and to
each snapshot's `files`. The binary layout is `Float64`, native
endian, `dofs × components` total — read as a flat vector with
`(component_idx - 1) * nnodes + node_idx`-style addressing
(component-major).

### `Finch.finch_export(project_dir; format = :vtu)`

Single shared exporter, lives in `Finch.jl`. Reads the top-level
manifest, the `data/` manifest, and the `results/` manifest;
reconstructs the FEM mesh via the existing `vtk.jl` sub-cell
tessellation; writes:

* `results/<problem>.vtu` for static problems (one snapshot).
* `results/<problem>.pvd` + `results/<problem>_step<k>.vtu` for
  time series.

Future formats (`:vtkhdf`, `:xdmf`, …) drop in as additional format
branches.

### Per-target responsibilities

| Target | `src/` | `io/` loader | `main` | Build | Run |
|---|---|---|---|---|---|
| Julia | `<name>.jl` (kernel as actual source — no more `RuntimeGeneratedFunction`) | `loader.jl` reading `data/` binaries | `main.jl` | `Project.toml` + `build.sh = julia -e 'using Pkg; Pkg.instantiate()'` | `run.sh = build.sh && julia --project=. main.jl && julia --project=<finch> -e 'using Finch; finch_export(...)'` |
| C++ | `<name>.cpp` + `<name>.h` | `finch_loader.{h,cpp}` + `json.hpp` | `main.cpp` | `CMakeLists.txt` + `build.sh = cmake -B build && cmake --build build` | `run.sh = build.sh && ./build/<name> && julia -e 'using Finch; finch_export(...)'` |
| CUDA (future) | `<name>.cu` + `<name>.h` | C++ loader (shared with CppTarget) | `main.cu` | CMake with nvcc | same shape as C++ |
| MATLAB (future) | `<name>.m` | `loader.m` | `main.m` | no-op | `matlab -batch main && finch_export` |
| MLIR (future) | `<name>.mlir` + `lower.sh` | C++ stub | `main.cpp` | CMake + MLIR lowering pipeline | same shape as C++ |

### Plan (phases — track status here)

* **Phase 1 — Foundation** (DONE): dump format
  (`src/output/results_dump.jl`) + `Finch.finch_export(dir; format)` +
  top-level manifest helpers (`write_top_manifest`, `read_results_dump`).
* **Phase 2 — C++ refactor** (DONE): emitted files moved to `src/` +
  `io/`; `main.cpp` writes `results/u_step0.bin` + JSON manifest
  (no more `u_final.bin`); `build.sh` + `run.sh` + top-level
  `manifest.json` emitted; CMake updated; `cpp_poisson_2d.jl`
  end-to-end verified (`bash run.sh` builds → runs → exports VTU,
  L∞ = 3.35e-5 against manufactured solution).
* **Phase 3a — Julia project skeleton + static dump** (DONE):
  After in-process `solve()` returns, write `results/u_step0.bin` +
  `results/manifest.json` and emit `manifest.json` + `build.sh` +
  `run.sh` + a `Project.toml` at the project root. (Source files
  themselves are filled in by Phase 3b below.)

* **Phase 3b — Full standalone Julia source emit** (DONE):
  - `_lj_coef_eval_value` (src/codegen/julia_target.jl) now lowers
    every `IRCoefEval` to `Expr(:call, Symbol(...), args...)` using
    deterministic names matching the C++ side
    (`coef_<usercoef>_<comp>`, `bc_value_dirichlet_<i>`,
    `bc_face_value_<i>_<field>`, `ic_value_<varname>`). The named
    functions take `grid_nodes` instead of capturing it.
  - `generate(::JuliaCPUTarget, ctx, ir)` returns
    `(rgf, preamble_exprs, asm_expr)`. The in-process path
    `Core.eval`s the preamble Exprs into the Finch module (each solve
    redefines its problem's names; serial solves are fine) and uses
    `Base.invokelatest` so Julia 1.12's stricter world-age semantics
    see the freshly-defined methods.
  - The same Exprs are written to disk:
    - `src/preamble.jl` — named coef / BC / IC defs from
      `ctx.problem.{coefficients, bcs, initial}.body_expr`/values
      (string → parsed AST, number → literal, vector → per-component
      indexed return). Function-valued payloads keep the captured
      callable inline (works in-process; surfaced as an emit caveat
      to revisit).
    - `src/<name>.jl` — the lowered assembler `Expr` written verbatim
      via `Base.show`, with an `import Finch:` line for the runtime
      helpers (`__finch_make_sparse`, `__finch_apply_dirichlet_*`,
      `__finch_*_trajectory_writer!` series).
    - `io/loader.jl` — thin wrapper around `Finch.load_finch_data`.
    - `main.jl` — includes preamble + assembler + loader, materialises
      kernel args from the loaded `mesh`/`grid`/`refel`, calls the
      assembler via `Base.invokelatest`, dumps to `results/`.
    - `Project.toml` — single dep on Finch.
    - `build.sh` / `run.sh` — standard build + run + `finch_export`
      pipeline; `run.sh` emits identical shape to the C++ one.
  - IR change: added `:grid_nodes` to `ir.inputs` (kernel arg
    carrying FEM-node coords; the bc/ic value defs read
    `grid_nodes[d, n]` to recover the physical point). Wired through
    `_julia_kernel_args` and `_JULIA_MAIN_ARG_BINDINGS`.
  - Existing bug fix: `_substitute_for_text` (api.jl) unwraps
    `c.body_expr` (a `Vector{Any}`) to component 1 in scalar
    contexts. Previously returned the wrapper Vector causing
    `MethodError: -(::Expr)` on chained coefs once the bodies became
    visible to backends.

* **Phase 4 — pure-emit + trajectory dump migration** (DONE):
  - `JuliaCPUTarget` now requires (and defaults to `mktempdir()`)
    `out_dir`. No `Union{Nothing, String}`; no in-process branch.
  - `generate(::JuliaCPUTarget)` returns `(preamble_exprs, asm_expr)`
    — no RGF, no `Core.eval` into Finch's module.
  - `_solve_dispatch(::JuliaCPUTarget)` is just emit-then-include:
    `_emit_julia_project` → `_run_emitted_julia!`. The latter
    `Base.include`s `main.jl` into a fresh `Module(:FinchEmittedRun)`
    (we inject `include` and `eval` since fresh modules don't get
    them automatically), then reads `results/` into `var.values`.
  - `TrajectoryWriter` (`src/output/vtk.jl`) replaced by a
    dump-format writer with the **same method names** (`__finch_init_trajectory_writer`,
    `__finch_capture_ic_frame!`, `__finch_maybe_write_step_frame!`,
    `__finch_finalize_trajectory_writer!`) — IR builder + Julia
    lowering didn't change. The writer takes a `results_dir` kernel
    arg (`:results_dir` added to `ir.inputs`); each frame writes
    `<var>_step<k>.bin` and appends `results/manifest.json`.
  - Pre-existing bug fix in `write_vtk_series`: was calling
    `vtk_save(collection)` per frame, finalising the .pvd before all
    frames were added. Now saves each .vtu individually and the .pvd
    once at the end.
  - `IRApplyDirichletRhs` (Julia lowering) switched from captured
    `_bc_value_callable` closure to a named `bc_value_dirichlet_<i>`
    symbol that matches the preamble. `__finch_apply_dirichlet_to_rhs!`
    runtime gained a `grid_nodes` arg so the named function (which
    takes `(n, c, grid_nodes)`) can be invoked without capturing.
  - Function-valued coefficient / BC payloads emit a TODO `error`
    stub in `src/preamble.jl` (Julia closures don't survive
    serialisation). Existing function-valued test reworked to verify
    only the declaration-time capture; documentation in
    `docs/specs/05_codegen.md` calls out the limitation.
  - Trajectory tests rewritten to assert `manifest.json` + per-step
    `<var>_step<k>.bin` files and to call `finch_export` to confirm
    the exporter produces VTU/PVD.
  - All **386 tests pass**. End-to-end verified for both targets:
    Julia + C++ emit the same project shape; `bash run.sh` builds,
    runs, dumps, exports VTU. Trajectory round-trips through
    `finch_export` to `.pvd`/`.vtu` series.

### Decisions locked in (per user, 2026-05-29)

1. Dump-format + shared exporter (not per-target VTK linking).
2. No in-memory Julia target after this iter — every target emits.
3. Top-level `manifest.json` per project, with metadata useful for the
   exporter and downstream tooling.
4. `run.sh` invokes the exporter.
5. Existing `IRExtern` trajectory ops in `julia_target.jl` are
   retired; trajectory snapshots come from per-step dumps + exporter.
6. Manifest schema as drafted above; future multiphysics extends it
   in place (more `variables` entries; more files per snapshot).
7. No backward compatibility constraints — schemas + filenames can be
   reshaped freely.

## iter 2m (PHASES 1–4 DONE — element + face path batched, walker rewrite complete, first-class body_bindings and uniform out_axes / axis_ranges landed; Julia native generic-loop emit landed) — MLIR batched-`linalg.generic` refactor

Full design + IREE constraints in `14_mlir_batched_linalg.md`. Only the
plan lives here. Prereq: MLIR target end-to-end (2l) — done. Trigger:
outer-loop parallelism is now the bottleneck vs intra-`linalg.generic`
tiling.

**Motivation.** IREE 3.11 crashes on `scf.forall` at input scope (root
cause traced to `AffinityAnalysis` / `Explorer::walkTransitiveUses` —
see `iree-bug-analysis.md`). Every workaround (dispatch-region wrap,
workgroup-mapping attribute, split-reduction-mapping wrap,
preprocessing conversion to `pcf.loop`) is rejected somewhere in the
pipeline. The only supported input shape for outer-loop workgroup
parallelism in IREE is a chain of function-scope `linalg.generic` ops;
IREE tiles them into `scf.forall` with `#iree_codegen.workgroup_mapping`
at codegen (verified in `tmp/forall-tests/10_plain_linalg_at_func_scope.mlir`).

**Structural changes.**

1. **Retire `IRLoop(:e)`.** All element-scoped `IRGenericLoop` nodes
   become batched over `e` (element) as an outer parallel iterator
   axis. All element-local intermediates (`vertex_coords`, `_J_local`,
   `Jinv`, `grad_phys`, `_xq`, `_cq_*`, `Ke`, `be`, `_be_indices`)
   become full-mesh tensors (`tensor<Nel × …>`).

2. **First-class indexing maps on `IRGenericLoop`.** Move from the
   current "body is an `IRCall` tree, walker infers indexing_maps at
   emit time" shape to explicit `inputs :: Vector{IRRef}`,
   `input_maps :: Vector{Vector{Symbol}}`, `output_map ::
   Vector{Symbol}` fields. Emit becomes a straight one-to-one
   translation; body-scanning machinery
   (`_collect_refs!` / `_is_index_iter_axis` / `_ref_key` /
   `_infer_body_elt_type` / loopvar-vs-captured split) goes away.

3. **Re-express `IRDetInvPerQpt` and `IRFaceMetric` as
   `linalg.generic` in the emit.** These are the only per-element ops
   today that don't map cleanly to `linalg.generic` — they emit
   dim-specialised closed-form MLIR (`arith.select` etc.). Once
   they're linalg.generic-shaped, the whole element chain is one
   uniform vocabulary and the walker's dispatch simplifies.

4. **No component-splitting of structured tensors.** Measured:
   splitting a `tensor<Nel × 2 × 2 × Nq>` Jacobian into four
   `tensor<Nel × Nq>` components produced 4 dispatches vs 2 for the
   single-tensor form (`tmp/forall-tests/fuse_3_component_split.mlir`).
   Keep structured tensors as-is; use constant-projecting affine
   maps on the consumer side when needed (verified equivalent to the
   `tensor.extract` form; neither fuses, both are 2 dispatches).

5. **K COO buffers and b scatter buffers stay as-is.** The
   `IRAllocTriplets` / `IRWriteTriplets` / `IRAssembleSparse` and
   `IRAllocScatterBuf` / `IRWriteScatterSlice` / `IRAssembleScatter`
   families already work with the batched form — per-iteration slot
   writes just take the extra `e` axis as an outer iteration.

**Fusion expectations (measured, `fuse_{1..4}` tests).** The chain
won't fully fuse. Some dispatch boundaries are structural (Jacobian →
detJ / Jinv, be → global-b) because producer and consumer have
mismatched iteration spaces. Intermediate materialisation cost is fine
at research sizes (74 KB J, 166 KB Ke on 2D 16×16 order-2; ~70 MB / 68
MB on 3D 32³ order-2); becomes painful only at 3D 64³ order-3+ (Ke
alone would be 3.3 GB), which is deferred to the matrix-free path.

**Julia backend impact.** Emits an outer `for e in 1:nel` around the
same nested `for i, j, q` body it uses today. No functional change.
Regenerate all Julia tests; expected to pass unchanged.

**MLIR backend impact — the reason for the refactor.** Emit becomes:
per phase, one `linalg.generic` at function scope with `e` as outer
parallel axis; IREE forms one big dispatch region (or a handful when
fusion breaks), tiles into workgroup-mapped `scf.forall` at codegen,
gets outer-loop parallelism for free.

**Deferred within this iter (unblocked by the above but not required):**

- Time-stepping loop inside the vmfb. IR side already carries the
  ops; the MLIR walker just needs handlers.
- Matrix-free CG on `Ke_all` — the natural next step once the batched
  form is in place. Required if global sparse K becomes a bottleneck
  (IREE has no sparse-tensor support — verified in the design doc).
- Per-workgroup private-b + merge for parallel scatter. Only needed if
  profiling shows the sequential `iree_linalg_ext.scatter` dominates.

### iter 2m Phase 1 — what actually landed (2026-07-30)

**Element path fully batched at the IR level.** `IRLoop(:e)` retired.
Every element-scope `IRGenericLoop` / `IRGather` / `IRDetInvPerQpt` /
`IRWriteTriplets` / `IRWriteScatterSlice` produced by build_ir.jl and
lower_fem_to_linalg.jl carries `:e` as an outer parallel axis
(`out_axes` starts with `:e`, or `outer_axis === :e`). Element-local
intermediate names (per `is_element_local_intermediate`) carry `:e` as
first index in every downstream `IRRef`. Foundation commits:

- `feat(ir): add optional outer_axis/outer_range fields to
  IRWriteTriplets and IRWriteScatterSlice` (6333d82)
- `feat(ir): element-local / face-local intermediate classification +
  face vertex_coords rename` (af3cfb4)
- `feat(ir): add outer_axis / outer_range fields to IRDetInvPerQpt`
  (2916086)

IR builder / lowering:

- `feat(build_ir): delete IRLoop(:e) wrapper; splice element ops into
  kernel scope` (a7d0426)
- `feat(build_ir): batch element IRGather over :e` (335ba49)
- `feat(lowering): batch _expand_geo_factors! / phys_grad / compute_xq
  / eval_coefs over :e` (ff3fcb1)
- `feat(lowering): batch _emit_group_block! Ke/be and
  _build_term_contribution refs over :e` (764bbec)
- `feat(lowering): batch _expand_scatter_block! ke_rows/cols/be_indices
  + IRWriteTriplets/Slice outer_axis=:e` (9ccd2cd)

Codegen (both backends grouping-based, mirror strategy):

- `feat(julia-codegen): re-materialise outer for-e loop for
  batched-element ops` (80d4269) — `_lower_block` scans for a maximal
  run of `:e`-batched ops and wraps in one `for e in 1:nel; …; end`,
  with `:e` stripped from `out_axes` / `axis_ranges` / `outer_axis` and
  from element-local IRRefs inside. Preserves per-element cache
  locality and — critically for large meshes — avoids materialising
  `Nel × …` scratch tensors.
- `feat(mlir-codegen): bridge — synthesise IRLoop(:e) around batched
  kernel-scope ops` (affcb15) — same grouping pattern, delegates to
  the existing `_mlir_emit_element_loop` scaffold with `:e` stripped.
  Bridge is transient — Phase 2m.3 rewrites the walker to emit
  function-scope `linalg.generic` directly and this goes away.

Verified state: 333/333 Julia tests pass, all four MLIR example L∞
errors match previous values exactly (Poisson 2.07e-6, CDR 1.89e-7,
Neumann 1.12e-6, Robin 8.93e-7).

### iter 2m Phase 2 — what actually landed (2026-08-01)

**Face path fully batched at the IR level.** `IRFaceListIterate` no
longer appears in expander output — the Neumann / Robin bodies are
spliced at kernel scope with `:face_idx` as an outer parallel axis on
every op (mirror of Phase 1 for `:e`). Face-local intermediate names
(per `is_face_local_intermediate`) carry `:face_idx` as first index in
every downstream `IRRef`. Captured `:e_face` / `:lf` symbols stay in
the body — the codegens' outer-face wrapper binds them.

Simpler than the original design contemplated: no virtual per-bid
`_bdry_face_e_bid_<N>` / `_bdry_face_lf_bid_<N>` tensors were needed —
`(e_face, lf)` continue to resolve as captured symbols from the
re-materialised outer wrapper, exactly as `:e` does for the element
path. `IRBdryFaceCount(bid)` in each op's axis-range / outer-range
carries the bid so the grouping pass isolates per-bid runs.

Commits:

- `feat(ir): add outer_axis / outer_range fields to IRFaceMetric` (34f6a79)
- `feat(lowering): batch face path over :face_idx; retire IRFaceListIterate` (ed3ec3c)
- `feat(julia-codegen): grouping pass for :face_idx-batched runs` (3f4e2f7)
- `feat(mlir-codegen): extend walker bridge for :face_idx-batched runs` (6347ae7)

Verified state: 333/333 Julia tests pass, all four MLIR example L∞
errors match Phase 1 baseline exactly — Poisson 2.071e-6, CDR 1.889e-7,
Neumann 1.119e-6, Robin 8.93e-7.

### iter 2m Phase 3 — MLIR walker rewrite (DONE — 2026-08-01)

Deleted the `IRLoop(:e)` / `IRFaceListIterate` walker bridge
(`_mlir_walk_kernel_body` grouping+synth, all `_mlir_is_e_batched` /
`_mlir_face_batched_bid` / `_mlir_strip_*` families,
`_mlir_emit_element_loop` / `_mlir_emit_face_list_loop` scaffolds,
`_mlir_walk_element_body` dispatch). Every batched op emits directly
at function scope:

* `IRGenericLoop` and `IRGather` — pass through the existing
  `_mlir_emit_generic_loop` / `_mlir_emit_gather`; `:e` and
  `:face_idx` enter as plain iter axes. For face-batched form, a new
  helper `_mlir_bind_face_captures!` extracts `(e_face, lf)` from
  `bdry_face_list_<bid>[face_idx]` inside the payload, binds them in
  `em.loop_bindings`, and unbinds after the emit — captured refs like
  `IRRef(:mesh_elements, :v, :e_face)` and `IRRef(:face_Q, :q, :i, :lf)`
  resolve as tensor.extracts.
* `IRDetInvPerQpt` — gains `%e = linalg.index 0` outer axis; detJ
  becomes `tensor<Nq × nel × f64>`, Jinv becomes
  `tensor<Nq × dim × dim × nel × f64>`; J extract adds `%e`.
* `IRFaceMetric` — same pattern with `:face_idx` outer; detJ_s
  `tensor<Nq_face × n_faces>`, normal_phys
  `tensor<Nq_face × dim × n_faces>`; per-face `lf` looked up from
  `bdry_face_list_<bid>[face_idx]` inside each payload.
* `IRWriteTriplets` — broadcast `_ke_rows[e, i]` / `_ke_cols[e, j]` to
  3-D `[outer × Np × Np]`, collapse all three tensors to flat
  `[outer·Np·Np]`, and ONE `tensor.insert_slice` per group at
  `group_offset` = `base_slot[outer=1]` (via new helper
  `_mlir_group_offset`).
* `IRWriteScatterSlice` — collapse batched `[outer × Ni]` to
  `[outer·Ni]`, ONE `tensor.insert_slice` per group. Scatter buffer
  SSA names rebound directly in `em.scatter_bufs`; no scf.for
  `iter_args` threading.

Result: `grep -c "scf.for " output/mlir_*/src/*.mlir` returns 0 for
all four MLIR examples. IREE-compile succeeds (verified via
`build.sh` end-to-end). L∞ errors match Phase 2 baseline exactly:
Poisson 2.071e-6, CDR 1.889e-7, Neumann 1.119e-6, Robin 8.926e-7.
Julia test suite still 333/333.

### iter 2m Phase 4 — schema polish + face-capture hack retired (DONE — 2026-08-03)

Three sub-phases, three commits. Two "hacks" the earlier phases parked
now retired first-class; Julia backend uses generic-loop constructs
natively.

**4a — uniform `out_axes` / `axis_ranges` on batch-capable ops
(6060d88).** Every op that could take an outer batch axis
(`IRWriteTriplets`, `IRWriteScatterSlice`, `IRDetInvPerQpt`,
`IRFaceMetric`) had a bolt-on `outer_axis::Union{Symbol,Nothing}` +
`outer_range::Any` pair. Replaced by `out_axes::Vector{Symbol}` +
`axis_ranges::Dict{Symbol,Any}` — same field names `IRGenericLoop`
already uses. Empty vector = unbatched; today always singleton, but
the vector form matches the surrounding IR schema exactly. Also added
a `body_bindings::Vector{Pair{Symbol,Any}}` field on
`IRGenericLoop` / `IRWriteTriplets` / `IRWriteScatterSlice` (field-only
here; 4b populates it).

**4b — face-capture hack retired via first-class body_bindings
(0450c46).** Every face-batched op that references `:e_face` or `:lf`
in its body now declares those bindings on the IR node:

    body_bindings = [
        :e_face => IRRef(:bdry_face_list_<bid>, :face_idx, IRLit(1)),
        :lf     => IRRef(:bdry_face_list_<bid>, :face_idx, IRLit(2)),
    ]

MLIR walker gained one uniform helper pair
(`_mlir_bind_body_bindings!` / `_mlir_unbind_body_bindings!`)
evaluating the list at every linalg.generic payload top. Deleted:
`_mlir_face_batched_bid` (6 methods), `_mlir_bind_face_captures!`,
`_mlir_unbind_face_captures!` — no more "is this face-batched?"
per-op detection. The mechanism generalises to any per-iteration
scalar derivation the IR wants to declare.

**4c — Julia backend native generic-loop emit (see below for commit).**
Retired the `_lower_block` grouping / hoist-for-e-loop bridge. Every
batched op emits directly as a native Julia nested-for over its full
iter space, materialising full-mesh scratch (`nel × …`, `n_faces × …`)
inline. Full-mesh cost accepted per user direction ("don't worry about
memory for now"). Removes the whole strip/unstrip family
(`_strip_e_axis`, `_strip_face_axis`, `_strip_e_from_body`,
`_strip_face_from_body`, `_is_e_batched`, `_face_batched_bid`,
`_lower_e_batched_run`, `_lower_face_batched_run`, and the
`_ELEMENT_LOCAL_INTERMEDIATES` / `_FACE_LOCAL_INTERMEDIATES` sets in
`build_ir.jl`). Julia backend now consumes the batched IR schema
directly with the same conceptual shape MLIR uses.

Deferred (still): first-class `inputs` / `input_maps` / `output_map`
fields on `IRGenericLoop`. Would delete the MLIR walker's body-ref-
scanning machinery (`_collect_refs!` / `_is_index_iter_axis` /
`_infer_body_elt_type`). Independent maintainability improvement;
doesn't unblock anything concrete.

## iter 3 (partial — Phase 1 + Phase 2 done)
- Time-dependent assembler. **DONE**:
  - `AbstractStepperRecipe` hierarchy + `emit_step_body` composable trait
    (`solvers/stepper_recipes.jl`).
  - Concrete recipes: `ExplicitEulerRecipe` (Forward Euler),
    `ImplicitEulerRecipe` (Backward Euler).
  - `CachingPolicy` enum (`POLICY_STATIC`, `POLICY_CONSTANT_LIN`,
    `POLICY_TIME_DEP_RHS`, `POLICY_TIME_DEP_FULL`, `POLICY_NONLINEAR`)
    drives which assembly work is hoisted out of the time loop.
    Phase 2 ships `POLICY_CONSTANT_LIN` (linear, time-independent coefs);
    the others raise a typed "scheduled" error.
  - IR additions: `M_rows/cols/vals` COO buffers; `:scatter_block`
    with `target ∈ {:K, :M}`; `:make_sparse_M_uniform`;
    `:setup_step_system`; `:init_solution`; `:step_implicit_euler` /
    `:step_explicit_euler`; `:scatter_solution_to_var`.
  - Public API: `time_interval(t0, t1)`, `time_stepper(stepper; dt=, Nsteps=)`,
    `initial(var, value)`.
  - Coefficient time-dependence detected at declaration time.
- **Also DONE since the iter 3 first cut**:
  - **Streaming trajectory output**: `time_stepper(...; store_trajectory=true)`
    opens a `paraview_collection` at the top of the time loop, flushes
    one `.vtu` per snapshot directly to disk, and closes the `.pvd`
    index after the loop. Memory cost stays O(n_nodes) regardless of
    step count. Snapshot stride is controlled by `snapshot_every`;
    `trajectory_basename` defaults to `ctx.name`. The resulting `.pvd`
    path and snapshot times land on `Variable.trajectory_pvd` and
    `Variable.trajectory_times`. The trajectory IRSpecials are wrapped
    as `IRExtern` by `lower_fem_to_linalg`; backends dispatch on the
    opcode (Julia: full impl via WriteVTK; C++: `// TODO` for now).
  - **C++ backend lowering for the time-stepping IRSpecials.** Static
    + time-stepping problems both build and run end-to-end via the
    same primitive vocabulary; the C++ time-loop kernel is identical
    in shape to the Julia one. Trajectory I/O `IRExtern` opcodes still
    emit `// TODO` comments on the C++ side.
- **Still pending in iter 3**:
  - `POLICY_TIME_DEP_RHS` (time-dependent source f(t)): re-assemble
    only the source vector inside the loop body.
  - `POLICY_TIME_DEP_FULL` (time-dependent stiffness K(t) or BC values):
    full re-assembly each step.
  - CFL-based dt selection (`time_stepper(...; cfl=...)`).
  - Multi-stage / multi-step steppers: Crank-Nicolson, RK4, LSRK4, BDF2.
    Each is one new recipe struct + one new `emit_step_body` method
    + one expander in `ir/lower_primitives.jl`.

## iter 4 — DG (not started)
Surface flux loop in the IR; 1-D advection-diffusion DG.

## iter 5 — FV (not started)
Cell-centred schemes; 2-D advection FV.

## iter 6 — GPU (DONE, 2026-09, by a different route)
Originally planned as a KernelAbstractions target. Superseded: the MLIR
backend retargets the *same* module to NVPTX through IREE, so GPU
support is `MLIRTarget(device = :cuda)` rather than a separate emitter.
See `14_mlir_batched_linalg.md`.

## iter 7 — Nonlinear (DONE, 2026-09)
Newton / quasi-Newton via Symbolics linearization, iteration inside the
kernel. `16_nonlinear.md`. Follow-ups listed under "Near-term".

## Multi-variable step schedules (staggered DONE, 2026-10-14)
`step_schedule(vars..., update(...), monitor(...))` + `solve()`: one
program per entry, sequenced by the driver; fields reach state-coefficient
helpers as `QArg(:field, …)`. `17_schedules.md`. Monolithic groups next
(Near-term 1).

## iter 8 — MPI (not started)
MPI extension; Metis partitioning; weak-scaling test.

## iter 9 — Dendrite target (not started)
The C++ and MATLAB targets that used to sit here were deleted
deliberately; do not reintroduce them.

## iter 10 — polish (not started)
Aqua.jl, JET.jl, Documenter.jl docs site, 0.2.0 release.
