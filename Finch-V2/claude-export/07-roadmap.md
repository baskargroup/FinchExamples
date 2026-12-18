# 07 — Roadmap and open threads

Cross-check with `docs/specs/99_roadmap.md` in the repo (the historical
iteration plan); this file is the forward view as of the export.

## Landed since the original export

- **Nonlinear PDEs** ("iter 7") — Newton + quasi-Newton, 2026-09.
- **GPU** ("iter 6") — not as a KernelAbstractions target as planned,
  but as `MLIRTarget(device = :cuda)`: the same `.mlir`, retargeted to
  NVPTX through IREE. See `03` for the device-targeting mechanics and
  `docs/specs/14`.

- **Refactor phases 0–1** (typed foundations), 2026-10-30 — see `06`, Era
  10. The phase plan (Phase 2 form compiler, Phase 3 algorithm IR,
  Phase 4 time integration/coupling/plan runtimes, Phase 5 performance)
  lives in the user's untracked notes.
- **Refactor phase 2** (form compiler), 2026-11-02, reviewed 2026-11-05 — see
  `06`, Era 11.
- **`i64` loop counters, comments on generated functions, `setup_iree()`**,
  2026-11-06 — see `06`, Era 12.
- **Time-level fixes**, 2026-11-09 — see `06`, Era 13: schemes rewrite only
  forms with `Dt` and keep `old(...)` at the start of the step; `STEP_RK`
  rejects a mass reading a variable; `time_stepper` returns `(dt, Nsteps)`; a
  schedule entry's own `old(u)` is the start of the step.
- **Coupled systems**, 2026-11-10 — see `06`, Era 14: `monolithic` (equal
  orders) and `segregated` entries of `step_schedule`; θ-schemes move every
  variable's new level; examples `cahn_hilliard_2d` (Julia + LU then, now
  `mlir_cahn_hilliard_2d`), `mlir_joule_heating_2d`.
- **Solver settings per entry**, 2026-11-10 — see `06`, Era 15:
  `with(u; linear, nonlinear)`, `monolithic(…; linear, nonlinear)`, defaults
  in `init_finch(…; linear, nonlinear)`. Follow-up: overlapping groups allowed,
  every schedule Newton starts from its field (latest value).
- **BiCGSTAB(ℓ)**, 2026-11-12 — see `06`, Era 16: `linear = :bicgstabl`
  (`ell = 4`), the same algorithm on both backends; Cahn–Hilliard runs on
  MLIR (`examples/mlir_cahn_hilliard_2d.jl`). The block-preconditioner
  analysis before it (2026-11-11, `tmp/block_jacobi/`) found the Krylov
  method, not the preconditioner, was what stopped monolithic groups.

## Next (2026-11-10)

1. Small fixes, `monolithic`, `segregated`, per-entry solver settings — done
   (see "Landed").
2. Q2 pressure with CG (`with(dp; linear = :cg)` in the double shear layer) —
   confirmed on CUDA: 500/500 steps, 99–170 CG iterations a solve.
3. BiCGSTAB(ℓ) — done 2026-11-12 (see "Landed"). Point-block Jacobi was
   measured instead of built: it does not rescue BiCGSTAB on Cahn–Hilliard
   (fails like scalar Jacobi), cuts GMRES iterations about 1.6×, keeps stiff
   at-node kinetics at 22 iterations where Jacobi grows to 1863, and does
   little for elasticity (~5%) or equal-order Stokes. Recommended next, not
   agreed: a typed preconditioner (setup + apply per backend) with point-block
   Jacobi; Julia BiCGSTAB/GMRES right-preconditioned (one stopping rule with
   MLIR). Then Phase 3: FGMRES on MLIR, field-split and Schur preconditioners
   (Schur approximations as forms), null space, Chebyshev.
4. Plan runtimes, `solve(u)` through the schedule path, then matrix-free.

Detail is in the user's untracked notes (`possible-refactors.md` §4.6.1 and §6
"Next", `docs/specs/18_solve_api.md` §5.5, §13, A14).

## Open bugs

- **Dead `init_solution` kernels:** every `:step` entry of a schedule emits one
  that no driver calls, since the schedule has its own `:init` entries. Harmless
  but it costs compile time; `u_curr` plumbing goes through that phase, so
  removing it needs care.
- **BiCGSTAB stagnates on the Q2 pressure Poisson system** (double shear layer,
  2026-11-09 diagnosis, `tmp/q2/`). The system is fine: symmetric, singular
  only by constants, consistent right-hand side, and CG with Jacobi solves it in
  148 iterations on every round-off perturbation tried.
  - **Failure:** BiCGSTAB with Jacobi stagnates (ω ≈ 0). Julia (Krylov.jl,
    left Jacobi) fails at step 32: residual flat at 0.19, then α = 0, and 3 of
    40 perturbed copies fail. MLIR (right Jacobi) took 81–332 iterations a
    solve, then hit 20000 at step 410 on CUDA (now exit 2, no longer a hang);
    the same algorithm on the CPU passed all 500 steps.
  - **Why Q2:** the symmetric part of A·D⁻¹ is indefinite (137 negative
    eigenvalues, λmin −0.027 against λmax 1.58) because the Q2 diagonal is not
    uniform, so ⟨t, s⟩ can vanish. On uniform Q1 the diagonal is constant and
    ω > 0.
  - **Remedies:** CG for the pressure equation (`with(dp; linear = :cg)`,
    confirmed on CUDA). `:bicgstabl` is the same algorithm on both backends
    and ends a solve at once on a non-finite residual; it converged on the
    saved failing system (`tmp/q2/out/j_q2/fail.jls`), as right-preconditioned
    BiCGSTAB also did there, so that test does not separate them. Not done: a
    stagnation check in the MLIR BiCGSTAB.
- **Unfiled upstream:** the IREE VM reproducer in `my-stuff/` (landmine 26).

## Nonlinear follow-ups

Full list with evidence: the gap audit in `docs/specs/16_nonlinear.md`.
Done 2026-10-13: silent failures (relative stopping test, outcomes reported
on both backends, zero-RHS/BiCGSTAB fixes), initial guess + line search,
`pow`, Jacobian Taylor test. Done 2026-10-14: staggered multi-variable
schedules, forward Euler on nonlinear problems. Done 2026-10-27: nonlinear
`ds` terms, fields in `ds` terms, nonlinear vector unknowns, vector fields
in schedules (tuple and per-component `update`), per-component Dirichlet.
Next: monolithic groups (see "Next" above) → continuation → quasi-Newton on
MLIR → constant/nonlinear J split → Eisenstat–Walker. Nonlinear mass landed
2026-11-02 (not under `STEP_RK`).

Also deferred by decision: assembly memory is O(nel·(D·Np)²) (`Ke_all`), see
`99_roadmap.md` near-term item 9. The rank-2 · vector contraction and
`det`/`inv`/`log` of small tensors (near-term 10, 13) are what finite strain
still needs. Other known gaps a general FEM solver has (mixed spaces, `h`,
`grad` of coefficients, adaptive `dt`, boundary monitors, restart): near-term
13. Taylor-hook scope gaps: gap 22.

## CDI-style multiphysics — landed 2026-10-14

`examples/mlir_cdi_periodic_2d.jl` (slotted disk in solid-body rotation,
forward Euler nonlinear, mass monitor; the goldens twin covers CDI across an
x-periodic seam) and `examples/mlir_rf_ablation_2d.jl` (four-field staggered
schedule). The post-step API is `update` / `monitor` in the form language
(`docs/specs/17_schedules.md`). Open: updates with `grad` (L2 projection),
max/min reductions, boundary monitors; FV/DG only if needed. Details:
`99_roadmap.md` near-term 11.

## Housekeeping and verification debt

See `99_roadmap.md` near-term 12: an order-3 device twin, the unproven landmine 1/2 simplifications (rank-0 barriers are
not candidates), and the
MLIR linear-failure message lacking a residual.

## Smaller queued items

- **More steppers as data**: BDF2 / Crank–Nicolson / RK are
  `OperatorReq` lists + verb lists + `step_time_shift`; `stages()` and
  `history_depth()` hooks already exist on the recipe API but nothing
  uses >1 yet (multi-step history threading in the drivers will need a
  small extension: driver-owned u history ring).
- **`scf.for` → `scf.forall` flip** once the upstream IREE stream bug
  is fixed (memory: walker state already wired; the flip is small).
- **SUPG / stabilization** for advection-dominated problems — the
  Galerkin undershoot near sharp features (~1-3% of peak) is currently
  accepted and disclosed; the user knows.
- **Unstructured meshes / real holes in the domain**: currently
  obstacles are modeled by streamfunction masking + κ/γ `ifelse`
  (fictitious domain; see the river example). A "mixed-element mesh
  2-D" commit (88b4fba on master's history) predates V2's current
  branch work; true mesh import is future work.
- **Perf work at scale**: on CPU the checkerboard-at-2000² analysis
  concluded iterations × bandwidth dominate. The remaining structural
  lever on both devices is **BLAS-1 fusion in the Krylov loops** —
  emitting multi-result `linalg.generic` ourselves so axpy chains share
  one pass over the vectors, since IREE's own aggressive fusion is
  unusable (it materialises full-length `memref.alloca`s; see `03`).
  Chebyshev preconditioning slots into the existing
  `(r, D, Nb) → z` shape. Don't optimize without re-measuring.
- **Schedule linear solves (found in the 2026-11-10 audit, not done):** a
  static or quasi-static linear entry re-assembles its operator on every call
  even when it is constant (Julia also refactorises), e.g. a Navier–Stokes
  pressure Poisson each step; a time-stepping entry already assembles a
  constant operator once. Krylov solves start from zero, so a repeated entry or
  a later segregated pass gains nothing from the previous answer (Newton now
  starts from the field). Measure before changing either.
- **Per-member stopping tests for groups (2026-11-11, agreed, not designed
  yet):** a group's Newton and Krylov tests take one norm over all members, so
  members of very different size mix (17_schedules "Block scaling": large rows
  dominate the residual tests; a large unknown dominates Newton's step test,
  which form scaling cannot fix). Plan: converge only when every member's
  block passes on its own — Newton ‖R_m‖ ≤ max(atol, rtol·‖R₀,m‖) and
  ‖δ_m‖ ≤ stol·‖u_m‖ (block reductions, cheap); Krylov the same on the
  residual blocks (one dot product per member per iteration, a larger change
  to the MLIR solvers). No automatic row equilibration: it changes the
  operator the user chose a solver for, and breaks CG's symmetry.
- **Crank–Nicolson with algebraic members (2026-11-11, options, not agreed):**
  documented in 17_schedules; two possible changes if it matters: decide the
  "no `Dt` → new level" rule per row instead of per form (vector variables
  would then behave like groups; still a proxy, since whether a DOF is
  algebraic depends on the assembled mass, e.g. `Dt(u)*v*ds` + Laplace), and
  take multipliers (a member its own form does not read) at the new level
  under CN (output then approximates p at t_{n+½}). BDF2 avoids both today.
- **GPU reality check**: this laptop's GTX 1050 is f64-poor (1:32,
  ~62 GFLOP/s measured), so CUDA is currently 4–7× *slower* than the
  CPU here for f64 FEM even after the fixes. The port is for
  portability and for datacenter GPUs (f64 1:2); the user plans to
  test there. Don't chase local CUDA speedups as if they were the
  goal.
- **User's code-review list**: an ongoing stream of small
  consistency/cleanliness refactors the user proposes (phase-name
  registry, operator naming, the parser's `trial_expr` heterogeneity,
  `state_factors` collapse — all landed). EXPECT MORE. The pattern is
  always: user describes the smell and asks for analysis first, then
  approves, then full verification before commit.

## Docs state

Refreshed 2026-09 alongside the CUDA work: the top-level `README.md`,
`00_overview.md`, `05_codegen.md` (retired-target sections removed),
`99_roadmap.md` (current-state block and iteration tail), and
`14_mlir_batched_linalg.md` (device targeting, buffer lifetime, GPU
reductions). `99_roadmap.md`'s per-iteration audit trail is history —
it still mentions the MATLAB and C++ targets, and says so at the top of
that section.

Standing rule: **update the spec in the same commit as the code.**

## Things intentionally NOT done (don't "fix" them)

- Progress decks and `MLIR-codegen-bug/` stay untracked.
- No sparse-matrix path (IREE has none; matrix-free is the design).
- No backward-compat shims anywhere.
- The MLIR driver hardcodes u-threading (`u_bv ← u_next` after @step) —
  it mirrors the Julia driver's `u_curr = u_next` and is documented as
  the contract, not a hack.
- `_mlir_emit_dirichlet_sets!` reads the emitter-global
  `em.solve_shape` — a documented "temporary shim" fine while all
  Dirichlet-carrying handles share one BC list; heterogeneous per-handle
  BC lists would be the trigger to clean it up.
