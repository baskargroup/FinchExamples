# 06 — Project history and lessons learned

~120 commits on `mlir-batched-linalg`, condensed into eras.
Understanding this arc explains WHY the code looks the way it does.

## Era 1 — foundations (8dac048 … 62a5d77)

1-D Poisson → general weak-form parsing (full symbolic expansion at
parse time), vector variables, Neumann/Robin, time stepping +
trajectory writer, symbolic simplification and bilinear-term grouping,
einsum→generic-loop IR, uniform codegen path, `.bin`→`.vtu` export.
The five-level IR pipeline (L2 human-readable → L3 stepper-expanded →
L3.5 portable primitives) dates from here; see `docs/specs/04`.

## Era 2 — "iter 2m": batching for MLIR (6d15b13 … 8081765)

The pivotal decision: IREE cannot handle per-element `scf.for` kernels
or dynamic sparse patterns, so ALL element/face work became **batched
`linalg.generic` over `:e` / `:face_idx`** as first-class IR
(`out_axes`, `body_bindings`, `IRIterOffset`), phased in four steps
(element path, face path, function-scope emission, schema polish).
`AssemblyShape` metadata became the single source of truth. Lesson that
survives: batch axes are IR-level facts, not codegen tricks — never
reintroduce unbatched fallbacks (762f099 removed the last ones).

## Era 3 — matrix-free solvers in MLIR (21be86c … 2e1b91a)

`IRSolve` + gather-map matvec + CG (homogeneous then general Dirichlet)
+ Jacobi precond + BiCGSTAB + 3-D + vector problems. Sparse-matrix
chains retired from steady state. Poisson/Neumann/Robin/CDR/elasticity
all matched Julia baselines. Lesson: build numerically verifiable
increments — every solver feature landed against a manufactured
solution.

## Era 4 — operator verbs + kernel split (aac06d6 … 82041e0)

The 4-verb schema (`IRAssembleOperator/RHS`, `IRMatVecOperator`,
`IRSolveOperator`) replaced `IRSolve` and the `:step_*` IRSpecials.
Three-function MLIR kernel split (@init/@assemble/@step) with
cross-function handle plumbing. Massive dead-code retirement waves.
Lesson: verbs = the stable ISA between steppers and backends.

## Era 5 — single value funnel (52a0ecd, f842a2f)

Coefficients/BCs/ICs unified to `Number | (x,y,z,t)->Real`, traced with
Symbolics at declaration; string parser and per-backend special cases
deleted; `ifelse` branching → `arith.select`; exact t-dependence became
knowable from free variables. Checkerboard example. (This enabled everything in era 7.)

## Era 6 — parallel assembly plumbing (ab8ec51 … b9fe3f9)

Precomputed MFEM-style restriction maps (gather + CSR-transpose
scatter) → race-free parallel scatter-add replacing serialized
`iree_linalg_ext.scatter`; per-BC Dirichlet scatters with
`unique_indices(true)`; integer index tensors; uniform (x,y,z,t) helper
signatures. Motivated by a perf analysis of checkerboard at 2000²
(iteration count × memory bandwidth dominated; serial scatters were the
structural blocker).

## Era 7 — the phase-structured rebuild (9dcf943 … adc0ca6)

- `9dcf943` IRProgram: IR root = driver contract; time loop/t/threading
  moved to drivers; `IRLoop(:ti)`, `IRAdvanceTime`, trajectory externs,
  MATLAB target retired; solver callables extracted.
- `45ba853` analyze→plan→emit: `ProblemTraits` (exact per-object facts)
  replaced the `CachingPolicy` enum; declarative recipes; per-object
  schedules; b_const/b_t split; geometry hoisting; t-dep everything on
  the Julia backend; `step_time_shift` fixed t_{n+1} evaluation.
- `0b31e9c` MLIR generalization: five-kernel split via one generic
  emitter; plan-driven slot expansion; schedule-driven C++ driver;
  t-dep Dirichlet inside the solver callable.
- `3bddd78` orbiting-source showcase + the constant-Robin-under-
  per-step-operator phase split (found by building the showcase).
- `6594da3`/`eb0cf11` river example + two IREE runtime bugs fixed
  (aliased iter_args; arg-as-scatter-update).
- `f35bfb3` user's own commit (river tweaks; example now theirs).
- `adc0ca6` canonical phase-name registry + `M_op` → `M_matvec_op`.
- (2026-08-31, review round 2) geometry-construct refactor: named IR
  constructs replace the toggling element loop; `:geometry` phase
  unconditional with face geometry hoisted per bid; static programs
  unified into the phase pipeline (separate MLIR static emitter/driver
  deleted); Robin `parts` hack replaced by structural
  `:face_bilinear`/`:face_rhs` specials. Golden numbers stayed
  bit-identical through the kernel-boundary change.

## Era 8 — nonlinear PDEs, iter 7 (ce05ec4 … 2026-09)

Newton/quasi-Newton with SYMBOLICS-driven linearization (the user
explicitly rejected a hand-rolled polynomial product rule — "we already
have access to symbolics"; the rewrite made `sin(u)`/`exp(u)` work for
free). In-program residence chosen after a feasibility study proved
nested scf.while viable on IREE 3.11 (tmp/task_nl/nested*.mlir), per
the user's requirement that only per-step outputs reach the driver.
Landed: linearize pass + state interp/coefs, `IRNonlinearSolve`,
`nonlinear_solver` API, Julia while-loop lowering (full quasi-Newton),
MLIR nested-scf.while lowering, homogeneous solver callables, unified
1-based (D·Np, nel) gather-map contract, three canonical examples
(nonlinear Poisson / Burgers / Allen-Cahn) agreeing across backends to
12-13 digits.

## Era 8 — consolidation, then GPU (2f4219a … a34bb54)

Two halves.

*Cleanup*: the parser's `trial_expr` became uniformly `Symbol|Expr`
(single-pass classifier); `Term.state_factors` collapsed into
`state_coef`; coefficients inside nonlinear factors (`sin(κ·u)`) started
working by tracing them as extra Symbolics variables; coefficient and
Newton-prefactor buffers unified behind one qpt-helper mechanism; eight
dead `atom.kind === :coef` guards fixed (`CoefAtom` has no `kind`
field — the guards had never fired). Then a test/example audit:
manufactured-solution table, opt-in runners (`examples.jl`,
`mlir_goldens.jl`, `showcases.jl`), the example set rebalanced to 40
with an index.

*GPU*: `MLIRTarget(device = :cuda)`. The emitted `.mlir` was already
portable — what was not portable was the driver. Three real bugs came
out of it: buffer views were leaked (the driver never released its own
reference — VRAM on CUDA), the mesh prefix was re-uploaded every step
(73 MB/step on the 3-D plume), and readback used `map_range`, which
only works because the *local heap allocator* silently adds the MAPPING
bits. Then a profiling pass found 93% of GPU time in a single
1-thread kernel — IREE cannot distribute an f64 reduction-to-scalar at
all — and another 7.5 s of the 13 s wall in staging-buffer churn around
per-iteration scalar readbacks. Net on a 22801-DOF CUDA solve:
**12.64 s → 0.96 s**, output bit-identical, and the CPU path got ~12%
faster from the same scalar change.

Lesson that generalises: **portability bugs hide behind permissive
defaults.** Every one of those three driver bugs was invisible on CPU
because the local HAL is forgiving — it fixes up usage bits, host
allocation is cheap, and a leak is just RAM. The GPU was the forcing
function that surfaced correctness issues that were always there.

## Era 9 — robustness, periodic meshes, several variables (29784e1 … 2026-10-14)

Nonlinear robustness first (relative stopping, reported failures, line
search, `pow`, Taylor test), then periodic meshes as a DOF-map
identification, then generated builds without CMake state. Then several
variables: an equation reads other scalar variables as known fields
(`QArg(:field, …)` arguments of the state-coefficient helpers), and
`step_schedule` orders staggered solves, node-wise `update`s and integral
`monitor`s. Each entry is its own `IRProgram`; the Julia driver keeps one
module per entry, the MLIR one compiles all entries into one module under
per-entry prefixes. Forward Euler on nonlinear problems came with it,
which is what CDI needs. Monolithic groups are the next step.

Lesson that generalises: **reuse the single-program machinery whole
rather than generalising it.** The schedule adds no new kernel shape —
every entry is an ordinary program — so the Julia↔MLIR twins agreed on
the first run, and only the driver is new.

## Era 10 — refactor phases 0–1: typed foundations (a9c7393 … 849f479, 2026-10-30)

A refactor plan for coupled solvers and general time stepping, in five
phases. Phase 0 removed dead code and typed the problem/IR fields. Phase 1,
one commit per item: every program buffer declared and every read checked
(`declare_buffers!`); explicit `IRGenericLoop` inputs; a typed
`ProgramInfo` with no context in the IR; initial and Dirichlet values from
the pointwise compiler (Dirichlet values may read fields); node-level
restriction maps that each program expands for its own components (data
format 2); one shared mesh-geometry program per schedule; and an IR
reference interpreter (`ir/interpret.jl`) checked against the Julia
backend. Phase 2 (the form compiler) is next.

Lesson: **a checker pays for itself on the next change.** The buffer
validator found a monitor reading a map it should not see and a name clash
between boundaries with different face counts, both at IR build rather
than as wrong numbers. And an IREE packing hazard can surface from a change
that leaves the hazardous code byte-identical (landmine 25), so
verification runs every golden for every step.

## Era 11 — refactor phase 2: pointwise forms (3245d1b …, 2026-11-02)

The form compiler. A weak form is evaluated over typed slots (Symbolics
variables for the test function, variables with derivative / Dt / level,
coordinates, time, normal, dt, hK) into per-measure pointwise integrands
f0/f1; the Jacobian is their derivative in the unknown's slots. The monomial
`Term`, the parser's placeholders, `linearize`, the operator registry and
the traits planner are gone (−6000 lines). Time schemes became form
rewrites — θ (BE/FE/CN), BDF2 — so the five builders collapsed to two
(linear, Newton); explicit Runge–Kutta is a stage scheme solved for stage
values. `old(u, k)` / `old(T, k)` are driver-kept rings, so users write
multistep / IMEX-by-factor steps in the weak form.

Lessons: **pull a later phase forward when it deletes code now** — the
scheme-as-rewrite idea from Phase 4 removed three builders and the recipe
machinery in the same step that removed the parser. **A stability limit
can masquerade as a regression**: the forward-Euler test ran above
dt < h²/6, so two correct implementations disagreed by amplified round-off.
**Reserved names shadow user names silently** — a built-in `h` broke every
problem with Neumann data called `h`; reserved names are now rejected at
declaration.

The review of Phase 2 (2026-11-05) kept the design and fixed what it found.
**Check what an expression reads, not which operator built it**: per-operator
guards missed `div`, so `pointwise_value` now checks an expression's slots
(`_NODE_SLOTS`, `_MONITOR_SLOTS`) and a new operator needs no entry. **A failure
can have a silent twin**: RK's loud `ds` error came from one face list shared by
two residual forms, and the reverse case, a face term in the mass alone, passed
every check with a wrong answer. **A pass does not mean nothing moved**: three
goldens drifted by round-off through `rel < 1e-5`; only the printed `rel` showed it.

## Era 12 — new physics on the forms, solver outcomes, toolchain setup (2026-11-06)

Segregated Navier–Stokes (Khanwale et al., arXiv 2107.05123) and the wave equation
turned out to need no new features: both are hand-written step forms in a schedule
(`my-stuff/`, 2D and 3D double shear layers, a double slit). The paper's update
with −τR is inconsistent on Q1 and on Q2 without an accurate Laplacian, so the
examples drop it from the update and keep it in the predictor and pressure
equation. 128³ Q1 is the practical ceiling on an 80 GB GPU (47 GB peak), and
divergence there follows h: Krylov tolerance and dt do not change it.

Then three cleanups. Every loop counter became `i64`, which closes landmine 26:
`max_iter` works and a NaN operator ends in exit 2 instead of a hang. Every
generated function got a one-line comment (`phase_doc`, `scalar_fn_doc`). And
`setup_iree()` installs the pinned toolchain into `.iree/`, so the repository no
longer names a machine; anything above `sm_87` compiles for `sm_80`.

## Era 13 — time levels mean one thing (2026-11-09)

Before monolithic coupling (planned in `possible-refactors.md` §4.6.1), four
fixes to what a time level means. A scheme now rewrites only forms with `Dt`,
and moves only the new level: `old(...)` is the start of the step under every
scheme, and a form with both gets a warning. A schedule passes each solved
variable its start-of-step level as `u_curr`, so its own `old(u)` agrees with
`old(T)` of other variables, and a second solve in a step re-solves it.
`STEP_RK` rejects a mass that reads any variable, and `time_stepper` returns
the `(dt, Nsteps)` it uses instead of rounding `dt = T/N` for the caller.

## Era 14 — coupled systems (2026-11-10)

`step_schedule` became a tree of typed nodes (`SolveEntry`, `UpdateEntry`,
`MonitorEntry`, `Monolithic`, `Segregated`). `monolithic(u, p)` compiles the
members as one unknown over their components, reusing the vector-unknown block
machinery: the members' discretized forms are renamed onto the group and
stacked, and node-wise copies move values into and out of an internal group
field, so the drivers needed nothing new for it. `segregated(...; max_iter,
tol, atol)` became a `while` loop in both generated drivers, with L² change
norms from monitor-like programs and the pass count as a monitors.csv column.
Finding: the θ-schemes read other fields at their current value in both
halves, which made any field coupling first order under CN; they now move
every variable's new level, and a segregated group converges to the
monolithic answer (order 2.001 on a DAE test, against 0.97 before). Limit
found: with a resolved interface (κ/h² > 1) the κΔc coupling dominates the
diagonal of μ's rows, and every BiCGSTAB variant with Jacobi breaks down on the
monolithic Cahn–Hilliard Jacobian (MLIR CPU and CUDA alike; Julia's Newton only
survived by accepting partial steps). The example runs on Julia with LU; a
point-block preconditioner is the planned cure.

## Era 15 — solver settings per entry (2026-11-10)

Solver settings became values given where a solve is defined (18_solve_api.md
A15): `linear_solver(...)` / `nonlinear_solver(...)` (or a method Symbol)
hold only the fields they change, over defaults set by `init_finch(…; linear,
nonlinear)`; `with(u; …)` gives one variable's solve its own, `monolithic(…;
…)` a group's, `solve(u; …)` a single equation's. The IR already carried a
config per operator and per Newton node; what remained global was the build
reading `ctx.config`, the C++ failure messages printing the global tol, and
`solve(u; solver)` swapping the context's config in and out — all gone. The
target now resolves `:default` when an entry is built (LU on Julia, BiCGSTAB
on MLIR), so the IR always names a concrete method and the MLIR backend lost
its emit-time check and `:default` mapping. The keyword-only constructors and
renamed `init_finch` keywords make old scripts fail loudly (MethodError)
rather than silently ignore `nonlinear_solver(NL_NEWTON; …)` statements. The
internal `with(::Slot; …)` copy helper became `Slot(s; …)` so `with` is free
for the schedule.

Follow-up the same day (schedule audit): a variable may be in several groups
(the one-group rule protected nothing — the members' fields are the source of
truth and each group packs from them — and blocked overlapping block
Gauss–Seidel); every Newton solve of a schedule starts from its unknown's
field, the latest value, instead of the start of the step (stepping), the
initial value (static) or a group field's start-of-step snapshot; the group
field keeps no past levels; unpack programs are named per group, and merging
the programs' scalar functions errors on one name with two bodies. Then the
problem's declarations became ordered dicts keyed by name (variables,
coefficients, initial values stored per component, weak forms, internal
fields; `OrderedCollections` added) instead of lists searched with
`findfirst`, which had let the first `initial(u, …)` or `weak_form(u, …)` win
silently; a second `initial`, `weak_form`, `boundary` on the same (variable,
boundary, component) or `step_schedule` now replaces the first with a warning.
`group_form` was rewritten as rename-then-stack (`stacked_integral`), its
renaming carrying `Dt` slots through instead of filtering them (its forms are
already in step form); `Dt` of another member in a group's equation (a coupled
mass) got a test and a note on Crank–Nicolson's treatment of such equations.
Then the docs: a group's stopping tests mix members of different size
(17_schedules "Block scaling"; per-member tests planned), and the order of a
coupled run is the schedule's business (17_schedules "Order of accuracy in a
time loop", measured): `monolithic` or `segregated` with two or more passes
keeps CN's and BDF2's second order, a single pass in sequence with a
back-read lags one step (first order) — the earlier claim that the coupling
has the scheme's order "in sequence" was wrong for two-way coupling. CN with
algebraic members: an inconsistent algebraic initial value gives first order,
a vector variable's constraint rows are averaged (the `Dt` rule is per form),
and a multiplier (pressure) zigzags; BDF2 has none of this.

## Era 16 — BiCGSTAB(ℓ) (2026-11-12) — most recent

The block-preconditioner analysis (2026-11-11, `tmp/block_jacobi/`, no code)
measured the options on seven Newton systems of the real Cahn–Hilliard example
before building anything. The planned cure, point-block Jacobi, did not rescue
BiCGSTAB: the unpreconditioned Jacobian has a real spectrum, Jacobi rotates it
onto near-vertical lines (real parts 0.25–2.5, imaginary up to ±13), and
point-block puts the smooth modes on the imaginary axis; BiCGSTAB's real
degree-1 ω step breaks down on both. GMRES converged with either (point-block
about 1.6× fewer iterations), restarted GMRES stagnated below a basis of 50, and
BiCGSTAB(4) converged on all seven with plain Jacobi. Point-block earns its
place on at-node coupling (stiff kinetics: 22 iterations flat, Jacobi up to
1863), not here.

So `linear = :bicgstabl` (`ell = 4`, configurable) came first: Sleijpen &
Fokkema's BiCGSTAB(ℓ), right Jacobi, the same algorithm in the Julia runtime
(`__finch_bicgstabl`) and in the MLIR emitter (`_mlir_emit_bicgstabl!`), ℓ
unrolled into one `scf.while`, iterations counted in BiCG steps so `max_iter`
means what it does for BiCGSTAB. `LinearConfig` gained `ell`; `IRLinearSolve`
carries the whole config instead of copies of four fields; the MLIR solvers
read their settings from the operator handle and dispatch by method
(`_MLIR_KRYLOV`). `cahn_hilliard_2d` became `mlir_cahn_hilliard_2d`: 500 BDF2
steps on CPU (51 s) and CUDA (39 s), its energy matching the Julia LU run in
every printed digit.

Getting IREE to accept it took four detours, now landmines 20 and 27–29: two
zero fills merged and the Dirichlet preload wrote x0 into the iteration vector
(landmine 20 again); CUDA rejects a dispatch with more than 16 buffers; a
normal-equations minimal-residual step, its Gram entries packed into one
tensor, made iree-compile segfault at random (8 of 12 compiles, never under
gdb); and barriers on all 22 dots of a cycle broke the timepoint solver. The
minimal-residual step is now modified Gram–Schmidt (the original algorithm),
the dots are unbarriered like BiCGSTAB's, and CUDA results are bit-identical
run to run.

## Bug ledger — every non-trivial bug and its lesson

| Bug | Root cause | Lesson |
|---|---|---|
| t-dep Dirichlet off by ~9e-4 with BE | evaluated at t_n not t_{n+1} | time-shift is recipe data (`step_time_shift`); check WHERE in the step values are evaluated for every new stepper |
| Checkerboard 2000² "very slow" | not a bug: CG iterations × bandwidth; max_iter cap silently truncating | measure before optimizing; surface iteration counts |
| CG "fails" on CDR (MLIR) vs "works" (Julia) | CG on non-symmetric K; Julia Krylov happened to converge | solver choice is user config; check symmetry before debugging codegen |
| CSR payload SSA collision | reused `%k` inside `scf.while` | always `_mlir_fresh_ssa_local` |
| Workgroup-verifier crash on Dirichlet scatter | dest-producer fusion into scatter | `util.optimization_barrier` on scatter DEST only |
| `Ke_face_bid_4` missing (orbit showcase) | constant-Robin face-mass emitted in `:assemble` while consuming operator lived in `:assemble_step`; also `_mlir_find_solve_shape` scanned only one phase | face-MASS follows the operator's phase, face-SOURCE follows the BC's schedule (`robin_parts`); scan all phases for shapes |
| Orbit field peaked at 344 (≈700× too hot) | wrong Neumann/Robin payload signs for the `+κ∇u∇v` convention → non-SPD A → CG garbage | sign conventions are physics bugs that look like solver bugs; sanity-estimate expected magnitudes |
| River BiCGSTAB runtime `OUT_OF_RANGE copy_buffer` | aliased scf.while iter_args | materialize distinct buffers per iter_arg |
| Same error, per-step-operator variant | function-arg tensor as scatter update operand under inlined BiCGSTAB | copy `%arg_` tensors before scatter; general "no shared/raw buffers into scatter/iter_args" rule |
| `__b_step` "dest not registered" | new step-body alloc name missing from MLIR IRAlloc allow-list | the allow-list in `_mlir_emit_alloc` must know every named working vector |
| Suite failed once during 200² build | resource contention, not code | rerun suite cleanly before believing a failure |
| Test asserting no `dirichlet_values_bc_1` anywhere | name legitimately appears INSIDE the callable | assert on the precise artifact (`%arg_...` slot), not substrings |
| Julia backend silently ignored `solver_tol` / `solver_max_iter` / `preconditioner` | `IRLinearSolve` carried only the method, so LinearSolve used its own `sqrt(eps)` default and no preconditioner | a config knob that never reaches codegen is invisible; isolate cross-backend gaps on a LINEAR, constant-BC control before blaming the nonlinear path |
| `solver = :default` gave 6.2e+02 relative error on MLIR | `:default` meant LU in Julia but CG in MLIR, and CG needs SPD | a "default" must mean robust, not fast; the same symbol has to mean the same guarantee on every backend |
| Jacobi preconditioner made 3-D elasticity error out | Dirichlet rows were row-replaced with a hardcoded `+1` against a negative-definite operator, and `cg!` rejects a non-SPD `M` | the `+1` shortcut manufactures indefiniteness; keep the assembled diagonal (`DIAG_KEEP`) and eliminate symmetrically. Krylov's `⟨r,M⁻¹r⟩ ≥ 0` guard is vacuous at `M = I`, which is why unpreconditioned CG had run on those operators for months without complaint |
| Fix attempt: `abs(d)` in the Jacobi diagonal | treated the symptom; it is numerically identical for a uniformly-signed diagonal but permanently defeats the only SPD guard | when a guard fires, ask whether it is right before silencing it — here it was reporting a real (if harmless) negative-definite operator, and the honest fix was to canonicalise the sign |
| `ds` port: Robin example doubled its RHS | `_compute_rhs_shape_static` flattened `face_b_bids` with `face_K_bids` — a leftover from "a Robin BC feeds both sides". Once bids are term-derived, a boundary legitimately appears in both lists, so flattening added its source twice | when you re-derive a list from a new source, re-read every consumer that assumed the OLD list's invariants (here: disjointness) |
| `ds` port: heat_2d_mixed_bc heated the wrong way | assumed the natural-BC sign follows the form's own spelling; it does not — `+h*v*ds` is the Neumann term whether the stiffness is written `+grad(u)*grad(v)` or `-grad(u)*grad(v)` | derive the mapping from the OLD emitted code (it wrote `be -= w·detJ·h·Q`), not from re-deriving the weak form; and keep physics checks in examples — this one caught it |
| CG returned nondeterministic garbage on CUDA | `pAp`, a rank-0 dot consumed inside the `scf.while` body, lacked the `util.optimization_barrier` that `rho0`/`rho_new` have — IREE's CUDA path fused it into its producer and raced | apply a landmine's mitigation to EVERY instance of the pattern, not the ones a test happened to cover; and treat "same binary, different answers" as the first thing to check when a GPU result looks wrong |
| Spent hours blaming face integrals for that bug | the failing case had two Dirichlet sides and every "working control" had four — two variables changed at once, so the wrong one got the blame | when a control passes, check it differs from the failing case in exactly ONE way; here `b_global` was provably correct and deterministic on GPU, which should have redirected to the solver immediately |
| The bug survived months of green suites | the dot had a size threshold: goldens ran Nb = 2401 (split path), the failing config was Nb = 625 (flat path) | a size- or device-dependent branch needs coverage on BOTH sides, or it needs to not exist — this one was deleted |
| Driver-template surgery truncated at wrong line | `str.index` substring-matched a 12-space-indented line with an 8-space pattern | when patching generated-code templates by index, anchor on full lines (indentation included) and verify the emitted artifact, not just that Julia loads |
| Julia gather segfault in state interp | runtime gather_map_vol layout (nel, D·Np) differed from export (D·Np, nel) AND basing differed per backend | one contract everywhere: (D·Np, nel), 1-based (mesh_elements convention); adapters at consumers, verified goldens after |
| Newton jac lost between quasi-Newton iterations (Julia) | `while` bodies scope per-iteration; `local` bindings vanish | pre-declare loop-persistent bindings before the loop |
| 2× Jacobian terms from linearize | symbolic zero derivatives not detected as Numbers | differentiate only w.r.t. variables the expression actually reads (`Symbolics.get_variables`) |
| Static MLIR projects lost results manifest | old static driver wrote it; unified driver's static branch didn't; stale manifests in existing output dirs masked it | fresh-directory testing matters; port ALL output contracts when unifying paths |
| "failed to solve for timepoint coverage" (TS nonlinear MLIR) | two stacked triggers: pass-through r_hat iter_arg; barriers on compute-produced scatter dests in doubly-nested whiles | capture invariants; barrier only fill-produced dests; bisect mechanically, don't guess |
| CUDA readback `PERMISSION_DENIED` | `map_range` needs HOST_VISIBLE + MAPPING; the heap allocator silently ORs both in, the CUDA one does not | a call that works on one HAL is not portable evidence; use `transfer_d2h` |
| Driver leaked a buffer view per push | `push_back_buffer_view` retains, `call_deinitialize` drops that ref, nobody dropped ours | ownership rules of a C API are worth reading once, carefully; measured 1:1 leak vs payload |
| 93% of CUDA GPU time in one 1-thread kernel | IREE rejects f64 reduction-to-scalar outright (bitwidth ∈ {4,8,16,32}) and non-subgroup-multiple lengths | profile before optimising; the fix was ours to make (split the reduction), not a flag |
| `OUT_OF_RANGE ... binding table slot 0`, garbage length | rank-0 values crossing an `scf.while` carry get packed at a *varying* offset | barrier anything rank-0 that crosses a loop carry; read the stream IR, the differing `index` operands are visible there |
| Same error, CUDA time-stepping only | `extract_slice` folded back into an argument/packed producer | static CUDA and all CPU passed — always test a time-stepping CUDA case after touching the reduction path |
| Assumed rank-0 scalars would cost the CPU path | they replaced host syncs, not free instructions — CPU got 12% *faster* | measure the thing you are about to gate on; I was one step from device-gating a change that helps both backends |
| Device twin passed while testing nothing | twin problem was 625 DOF, below the 1024 split threshold, so CUDA never took the new path | a green assertion on a code path that did not execute is worse than no assertion; size the fixture to the feature |
| Newton "converged" to a wrong answer with no message | stopping test was absolute `‖R‖ < tol` (stopped at iteration 0 at magnitude 1e-12), and MLIR threw away every Newton/Krylov outcome | a solver outcome nobody reports is an outcome nobody checks; test one problem at extreme magnitudes (1e-12 … 1e6) |
| MLIR Newton δ came back as δ + u₀ | the zero-fill guess was CSE'd with the δ-solve's own `x0 = 0` fill and clobbered by the in-place Dirichlet scatter | a single-Newton-step twin against Julia (1e-15) localises this in one run; make such constants runtime-dependent (`x0 + (t·0)·x0`) |
| Constant `initial(u, 1.0)` crashed iree-compile | the same constant-into-scatter pattern, this time segfaulting in `executable-sources` (barrier and axpby copy both still crashed) | when a fix is "make it non-constant", apply it to every source of the value, not only the zero one |
| MLIR BiCGSTAB silently ran to max_iter on Laplace | normalised by ⟨b,b⟩, which is 0 for a zero-source Dirichlet problem | I had called Laplace "fine" from the answer alone; check iteration counts and relres, not just the field |
| Newton crawled at magnitude 1e-12 (Julia) | Krylov.jl also stops when `‖r‖ + 1 ≤ 1`, an absolute floor that `atol = 0` does not disable | third-party solvers have hidden absolute tests; normalise the RHS rather than trust the tolerance knobs |
| `coefficient("c", 1e24)` threw `InexactError` at MLIR emission | float literal formatter went through `Int(v)` for integer-valued floats | extreme-magnitude tests exercise codegen too, not only numerics |
| Goldens twin comment said Newton "plateaus near 1e-8, floor set by the inner solve" | the twin ran CG on a non-symmetric Newton Jacobian | a plateau is a symptom; a comment that explains one away hides a bug — the fix was `:bicgstab`, not a looser tol |
| `mlir_heat_1d` failed at runtime (`OUT_OF_RANGE` in `copy_buffer`) once kernels reported linear relres | any device read of the CG loop's results after the loop changed IREE's slab packing, so the carry's size differed between entry and back edge, and the VM's duplicate-ref move nulled a buffer | bisect on hand-edited `.mlir` (16 variants here), then read the VM source listing (`--iree-vm-bytecode-source-listing`) to turn `module@F:PC` into an op; a host-side counter beats a device value when a flag is all you need |
| Re-running a Julia-target problem into the same `out_dir` returned the PREVIOUS run's answer | emitted `main.jl` wrote its result only `if !isfile(results/manifest.json)` — meant as "the trajectory writer already wrote one", but a manifest left by an earlier run satisfies it too | a guard that tests for a file must also own the file's lifetime: clear `results/` at program start. Found by accident while testing periodic grids |
| Bare `ds` ("every boundary facet") was documented in README, docstring and spec, but errored at IR build (`ds(0)` out of range) | the parser produced bid 0 and nothing expanded it | a documented feature with no test is a claim, not a feature; now expanded at parse time (non-periodic boundaries) and covered by an MMS row |
| Switching an example to `device = :cuda` in the same out_dir: build fine, run failed with `flag 'cuda_async_allocations' not recognized` | `find_package(IREERuntime)` caches `IREERuntime_DIR`; reconfiguring with the cuda `FINCH_IREE_RUNTIME` left it on the cpu runtime, so the driver linked no CUDA HAL (same for the cached `FINCH_ENABLE_CUDA` option) | state that outlives the inputs it came from is the bug class: generated builds now keep none (no cache options, `include()` instead of `find_package`, build.sh deletes `CMakeCache.txt` first), and the one deliberate cache — the prebuilt runtime — is keyed by IREE checkout and device |
| A field-coefficient form `Dt(T)*v + k∇T·∇v − σ(φ)…` went to Newton although it is linear in `T` | `Symbolics.simplify` combines fractions by default: with `pow(1+a*T, -1)` in one term it merged the linear terms into one quotient, so each looked nonlinear in `T` | canonicalisation can change how a term is CLASSIFIED, not only how it prints; `simplify_fractions = false`, and check the term split, not just the final answer |
| Joule-heating schedule: Newton failed ("line search failed") at t ≈ 11.65, after the run reached steady state | ‖R₀‖ was already at round-off, so no λ reduced it; the negligible-step test only ran after an accepted step | near a steady state a failed line search on a negligible full step is convergence; test the stopping rules on a run that actually reaches steady state |
| FE nonlinear test: CG said "operator not SPD" | dt = 1e-4 was above the explicit limit; the field blew up to NaN and the CG guard fired on NaNs | a solver's complaint can be downstream of non-finite input; check finiteness (and the stability limit) before debugging the operator |
| Four CG goldens failed at run time (`OUT_OF_RANGE` in `copy_buffer`) after a change that only added `@assemble` arguments | the CG code was byte-identical, but IREE now packed r₀/z₀/ρ₀ into one slab passed twice into the loop carry (landmine 25) | packing is global: barrier every carried vector unconditionally; diff the emitted `.mlir` against the last good commit first to rule out a codegen change |
| Shared schedule geometry failed at IR build: `vertex_coords_face` declared with two shapes | face-geometry intermediates had one name for every boundary; one program now held boundaries with 8 and 4 faces | name anything per-boundary per boundary, intermediates included; the buffer validator caught it |
| MLIR read the first declared initial condition, not the solved variable's | the IC lookup took the first entry of the context's IC table | per-variable data must be looked up by variable; a single-variable test cannot catch it |
| MLIR RK4 differed from Julia by 4e-5 (not round-off) | MLIR rebuilt each handle's Dirichlet values buffer name from the BC index, so every stage handle read the final time's values | a name derived from one key silently aliases when a second key appears; carry the name (each Dirichlet set now holds its buffer name) |
| Every `ds` MMS row failed after adding the cell size `h` | the built-in name shadowed user coefficients called `h` | reserve names explicitly and reject them at declaration |
| Ported Taylor test gave rate 1.00 for every form | F was masked on Dirichlet rows, the raw J was not, so the remainder kept an O(ε) term there | keep the negative control (J = 0 → rate 1) beside the positive cases, and compare only the rows both sides define |
| `update(s => "div(w)")` stored w₁ + w₂ with no error | `nodal` guarded `grad` and `lap` but not `div`, and the nodal path reads a derivative slot as the field's value | check the slots an expression reads, in one place, not each operator |
| RK with a `ds` term failed; a face term in the mass alone was silently wrong (4.8e-4 on a solution that moved 1.2e-3) | one face list for M and S, while `_assembly_ir` fills `be_face_bid_<b>` only for a form with terms on b, so a stage read the mass's leftover vector | a program-wide list only fits one form; when a failure is loud, test the reverse case too |
| MLIR: `old(T)` only in the right-hand side failed with "expected 36 arguments but passed 37" | the driver asked `reads_history` about `phases[end]`, not the phase it was calling | ask about the phase being called; Julia and the kernel signature already did |
| Three time-dependent goldens drifted, up to rel 1.3e-8, unnoticed | 3245d1b divides the step by dt, changing rounding; the check is `rel < 1e-5` | the printed `rel` is the signal; bisect with the same node to rule out `target-cpu=host` |
| Krylov `max_iter` dead: NaN loops forever, a low cap fails falsely at step 1 | an `i32` beside `i64`s on a back edge is overwritten by a VM parallel move, so `k` sticks at a buffer offset (192, 64) | an iteration count that does not change with tolerance is not an iteration count; look for branches mixing widths in `--compile-to=vm` output |
| Q1 Navier–Stokes decayed at 0.55–0.71 of the exact rate | the paper's −τR in the update hands back τνΔu when Δ of Q1 is zero element by element, and τ ≈ dt/2 removes about half of ν | check a decay rate against an exact solution before trusting a published scheme on a lower-order element |
| Leapfrog and RK4 "stable" above their CFL limit | smooth data is a discrete eigenmode, and the solve never resolves the high modes that would grow | seed a high mode in any stability test |
| A hand-started wave converged at order 1.76 | `dt = T/N` rounded to N + 1 steps, so the script's u(−dt) used a different step from Finch's | a surprising order can be a mismatch in the test; compare the step counts first |
| A hand-written step under CN or forward Euler ran a different scheme, and `old(u)` beside `Dt` read uⁿ⁻¹ under θ < 1 | the θ-scheme's shift moved every level of the unknown, including levels the user wrote; backward Euler and BDF2 shift by 0, so the tests never saw it | give a symbol one meaning and test it under every scheme, not the default one |
| A segregated Crank–Nicolson coupling converged to a first-order answer (order 0.97) while the monolithic group was second order | the θ rewrite moved only the unknown's level, so a field read in the spatial part was at the new level in both halves: backward Euler in the coupling | test the iterated-to-convergence strategy against the coupled one; they must agree, and any difference is a scheme bug |
| A `Dt` variable solved twice in a schedule step advanced two steps | its own `old(u)` read `u_curr`, which the driver filled with the field's current value, while `old(T)` of others read the start-of-step ring | two reads of "the same" level from two sources drift apart; route both through one |
| iree-compile segfaulted on BiCGSTAB(ℓ) "for one change", then passed after the next, then crashed again on an unrelated one | a nondeterministic crash (address-randomised hash order) in IREE's stream affinity analysis, triggered by packing rank-0 values into a tensor; each "fix" was a coin toss | when a compiler crash moves with unrelated edits, measure its rate over a dozen compiles of the same input before changing anything; under gdb (no ASLR) it never crashed |
| A repeated Newton entry (or a later segregated pass) redid the whole solve, and a group's Newton could start from a stale snapshot | Newton's first iterate was `u_curr` (start of step) or the initial value, and a group's `u_curr` was a ring of the group field, which a member changed after the solve no longer matched | "start of the step" (what `old` reads) and "first iterate" (the latest value) are different quantities; give each its own source |

## Meta-lessons about how this project moves

- Big refactors go: design discussion (user asks "critiques, no coding
  yet") → approval → autonomous multi-step execution → single "all
  done" report with numbers. Milestone commits at stable points.
- Showcase examples are not decoration — building them is how the last
  three real bugs were found. When a new feature lands, immediately
  compose an example that stresses it against everything else.
- The Julia backend as reference implementation is what makes the MLIR
  backend debuggable (cross-backend twins). Keep them semantically
  identical; never let the Julia path rot.
- **`pgrep -f` / `pkill -f` match the searching process's own command
  line.** This burned four separate wait-loops in one session — each
  spun forever because its own `bash -c` argv contained the pattern.
  Either bracket a character (`[t]est/runtests`) or, better, wait on a
  marker written into a log file. Symptom: a chained job that never
  starts and a `sleep` that never ends.
