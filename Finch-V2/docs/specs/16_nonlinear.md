# Nonlinear PDEs — Newton via symbolic differentiation

Solve `R(u) = 0` (the weak-form residual) by Newton:
`J(u_k)·δ = −R(u_k)`, `u_{k+1} = u_k + λ·δ`. The residual and Jacobian are
just more integrals of the same pointwise form, so every downstream stage —
kernels, verbs, backends — is unaware of Newton.

## Residual and Jacobian (sym/forms.jl)

The weak form is already pointwise: per measure, the coefficients `f0[c]`
and `f1[c, k]` of the test function (02_sym.md). The residual is assembled
from them at the iterate; the Jacobian (`jacobian_entries`) is their
derivative in each slot of the unknown — value and first derivatives, per
component — by **Symbolics.jl**, so anything the tracer accepts
differentiates: polynomials, `sin(u)`, `exp(u)`, `ifelse`, coefficients
inside nonlinear factors (`sin(κu)` → `κ·cos(κu)`), fields and past levels
held fixed, `ρ(u)·Dt(u)` after the time scheme's rewrite. A vector unknown
differentiates into (test component, trial component) blocks with no extra
code.

The program is Newton iff some Jacobian coefficient reads the unknown;
otherwise the form is linear and one solve suffices (a field-dependent or
lagged form is linear). Each non-trivial coefficient is a scalar function of
the slots it reads, filled into a quadrature-point buffer inside the Newton
bodies after the iterate (`_e_st<c>`, `_q_st<c>`, `_g_st<c>`), past levels
and fields are interpolated; fixed ones are computed once in `:geometry`
(04_fem_ir.md, "Pointwise assembly"). `ds` terms are the same on the faces:
the Jacobian's assemble into `Ke_face_bid_<b>` inside the Newton loop, the
residual's into `be_face_bid_<b>` — radiation, nonlinear Robin and
field-dependent boundary terms are all just terms.

## The `IRNonlinearSolve` verb — the loop lives IN the program

Per the design decision (user: only per-timestep outputs are visible to
the driver), the WHOLE Newton loop is in-kernel:

```
IRNonlinearSolve(x_out, x0, handle, r_sym, jac_body, res_body, config)
```

- `res_body` runs FIRST each iteration (owns the state interpolation);
  it produces `r_sym` = the NEGATED residual in the b-convention (the
  existing source sign-flip makes the assembled vector −R(w), so the
  update solves `J δ = r` directly and `u += λ·δ`).
- `jac_body` assembles the `handle` operator (J); skipped on
  non-refresh iterations for quasi-Newton.
- The lowering owns loop mechanics:
  - **guess**: `x0` (the previous step, when time stepping), or for a
    static problem (`x0 = nothing`) the declared `initial(u, …)`, else
    zeros; then Dirichlet values preloaded at the phase's `t`;
  - δ-solve via the solver callable in **homogeneous mode** (Dirichlet
    rows solve δ = 0; masks only, no values, x0 = 0);
  - **line search**: Armijo backtracking on ‖R‖ (`NL_ARMIJO_C = 1e-4`,
    ≤ `NL_MAX_BACKTRACKS = 10`), each trial λ from a safeguarded quadratic
    fit, clamped to [0.1λ, 0.5λ]. A non-finite trial residual just
    shrinks λ, so steps out of a nonlinearity's domain are survivable;
  - **stopping test**, scale invariant: converged when
    `‖R‖ ≤ max(atol, rtol·‖R₀‖)`, or when a full, inner-converged step is
    negligible (`‖δ‖ ≤ stol·‖u‖`, which covers an R₀ already at round-off).
    A line search that fails on such a step is convergence too: ‖R‖ is at
    round-off and no λ can lower it (seen near a steady state, t ≈ 11.7 in
    a Joule-heating run). `atol` alone is absolute: R is the step form, with
    `Dt(u)` → (u − uⁿ)/dt, so in a time step it scales with 1/dt. Scale
    invariance is for the whole system: the norms run over every component,
    so a group whose members differ in size needs 17_schedules "Block
    scaling";
  - **failure is an error**, with a status: 1 converged, 2 max_iter,
    3 line search failed, 4 diverged, 5 non-finite initial residual.

Configuration: `nonlinear_solver(; method = NL_NEWTON | NL_QUASI_NEWTON,
rtol = 1e-10, atol = 0, stol = 1e-8, max_iter = 30, damping = 1,
linesearch = true, jacobian_every)` — the defaults through `init_finch(…;
nonlinear = …)`, one solve's through `solve(u; nonlinear = …)`, `with(u;
nonlinear = …)` or `monolithic(…; nonlinear = …)` (06_solvers.md); each
Newton node carries its own `NonlinearConfig`. `damping` caps the first trial
λ. Quasi-Newton = `jacobian_every > 1`. The user picks the inner solver (the
entry's `linear`); a nonlinear `κ(u)∇u·∇v` gives a non-symmetric J, so
`:bicgstab`, not `:cg`.

Powers: `pow(a, p)` is the one spelling (`^` and `/` are parser errors;
write `a/b` as `a*pow(b, -1)`). `u*u*u` still works. The Symbolics round
trip rewrites the `a/b` that `simplify` produces back to `a*b^(-1)`, or
the term would lose its test factor. `simplify` runs with
`simplify_fractions = false`: combining fractions merged `Dt(u)*v` and
the linear terms of a field-coefficient form into one quotient, which then
looked nonlinear in `u`.

## Program shapes

Static:
```
:geometry [once]   volume + face geometry, fixed quadrature-point values
:assemble [once]   initial guess; IRNonlinearSolve(u, x0, J_op, R_neg, …); return u
```

Time stepping — the scheme rewrites the form into one step's form in the new
level (backward Euler: `Dt(u)` → (u − old(u))/dt, the rest implicit;
04_fem_ir.md), and Newton solves it from the previous step:
```
:init_solution, :geometry [once]
:step [per_step]   IRNonlinearSolve(u_next, x0 = u_curr, …); the bodies read
                   old(u) = u_curr at quadrature points
```
In a step schedule every Newton solve (static, quasi-static or stepping)
starts from its unknown's field instead — the latest value, so a second pass
or a repeated entry continues from the last one; `old(u)` stays `u_curr`.
The Jacobian of `F(u) = ρ(u)(u − u_n)/dt + S(u)` is `∂F/∂u` itself, so a
state-dependent mass (`c(u)·Dt(u)`) needs nothing special. Forward Euler
rewrites every read but `Dt` to the old level, so its step is linear (a mass
solve) and takes the linear program.

The `@step` kernel takes the uniform mesh-input prefix plus geometry and
assemble output slots — in-step assembly reads detJ/grad_phys and the
hoisted buffers, and evaluates Dirichlet values from grid coords at `t_eval`.

## Backend lowerings

- **Julia**: a `while` loop in the phase function; bodies lowered
  inline; `solve_<handle>(...; homogeneous = true)` returns `(δ, info)`;
  loop-persistent bindings pre-declared (Julia while bodies scope per
  iteration). Failure raises `__finch_newton_failure` /
  `__finch_linear_failure`. State-coefficient helpers use NaN-returning
  `log`/`sqrt`/`pow` (`__finch_log` etc.), matching MLIR's math ops, so
  a trial step outside the domain backtracks instead of throwing a
  `DomainError`.
- **MLIR**: nested `scf.while` (`_mlir_emit_nonlinear_solve`), the same
  algorithm and the same λ rule. Outcomes travel back as two status
  vectors per kernel (`_MLIR_STATUS_I`: linear failures, iterations,
  Newton iterations; `_MLIR_STATUS_F`: Newton status, ‖R₀‖, ‖R‖, inner
  failures). The driver prints them and exits **2** (linear solve failed)
  or **3** (Newton failed). A top-level linear solve fails when its
  iteration count exceeds `max_iter` (the loop allows one spare
  iteration), read on the host; inside Newton the callable's relres is
  compared on the device. Quasi-Newton on
  MLIR is gated (`jacobian_every > 1` errors).
- **Taylor hook** (Julia only, for tests): a static Newton phase also
  emits `__finch_newton_ops_<phase>`, returning F(u) and the raw J(u)
  from the same lowered bodies; `Finch._newton_operators(target)` loads
  it.

## IREE rules for nested solver loops (each found by bisection)

1–5 were found on 3.11 and still hold on 3.12; 6–12 were found on 3.12
while adding the line search and status reporting.

1. Float loop-state rides as rank-0 tensors (`tensor<f64>`); bare f64
   iter_args fail stream conversion in nested whiles. Both Krylov
   emitters now carry ρ/α/ω this way.
2. Every iter_arg gets its own materialized buffer (aliasing bug).
3. Loop-INVARIANT tensors (BiCGSTAB's r_hat) are CAPTURED from the
   enclosing region as a distinct copy — a pass-through iter_arg
   breaks stream scheduling ("failed to solve for timepoint coverage").
4. `util.optimization_barrier` on scatter dests only when the dest
   producer is a `linalg.fill` (value preloads); compute-produced dests
   (residual/matvec masks) get NO barrier — barriers inside
   doubly-nested whiles overflow the timepoint solver.
5. Function arguments must not feed scatter dest chains (guess is
   copied to a local before the Dirichlet preload).
6. The host VM has no i32↔f64 conversion (`arith.sitofp` is illegal
   there), so status is two vectors, i32 and f64, the f64 one packed on
   the device.
7. Data-dependent loop state (Newton status, λ, acceptance) must be device
   rank-0 tensors built by `linalg.generic`. `tensor.extract` to the host
   only inside `scf.condition` regions.
8. **No dead after-args.** An iter_arg whose after-region block arg is
   never read, while the loop result is used, breaks stream conversion:
   "region branch point has 5 operands, but region successor needs 3
   inputs". Read every after-arg (reproducer: `tmp/nlwork/mini`).
9. In nested whiles: each `scf.condition` forwards exactly its
   iter_args; the inner loop never captures outer block args directly
   (distinct copies); every rank-0 dot feeding a loop gets a barrier.
10. **The Newton guess must not be a compile-time constant.** A zero fill
    (or a constant IC) is CSE'd with the δ-solve's own `x0 = 0` fill,
    and the in-place Dirichlet scatter then clobbers it: δ came back as
    δ + u₀, silently. A barrier does not prevent it, and an axpby copy
    of a constant crashes iree-compile (segfault in
    `executable-sources`). The guess is formed as `x0 + (t·0)·x0`:
    exactly x0, and arith cannot fold it without fast-math.
11. With `linesearch = false` a constant acceptance flag folds the inner
    loop into pass-throughs and the run fails with `OUT_OF_RANGE`. That
    path emits no inner loop at all.
12. A top-level Krylov solve's results must not be read on the device
    after its loop (relres from ρ, r or x): in `mlir_heat_1d` that made the
    loop carry's slab differ in size between entry and back edge, and the
    run failed with `OUT_OF_RANGE` in `copy_buffer`. Its status comes from
    the host iteration counter. Details: landmine 24 in
    `claude-export/03`.
13. Loop counters are `i64` (CG, BiCGSTAB, Newton, line search). An `i32`
    carried beside `i64`s on a branch can be overwritten, and the counter
    then never advances: `max_iter` stops working and a NaN loops forever.
    Counts become `i32` where they leave the loop, for the status vector.
    Details: landmine 26 in `claude-export/03`.

Debugging pattern that found 3–4: marker-based bisection — stub
function bodies, cut loop bodies at emitted `//` comment markers,
binary-search the first failing section (tmp/task_nl/reduce_step.py).

## Known gaps (audit 2026-10-12)

Probed against manufactured solutions with `f` derived symbolically, so each
form is exact. Items marked **fixed** landed on 2026-10-13; the rest are open.

**Works and is correct:** `exp(u)`, `|∇u|²` reaction, `κ(u)∇u·∇v`,
`κ(∇u)∇u·∇v`, `abs(u)`, Neumann sources under `ds`, backward Euler + Newton.

### Correctness and observability

1. **Fixed — absolute stopping test.** It was `‖R‖₂ < tol`: at magnitude
   1e-12 Newton stopped at iteration 0 with error 2.0, and at 1e4–1e6 it hit
   the round-off floor. It is now relative (see the loop mechanics above);
   the suite checks the answer scales exactly from 1e-12 to 1e6.
2. **Fixed — MLIR discarded every outcome.** Newton and Krylov now report
   through status vectors; the driver exits 2 or 3.
3. **Fixed — Julia only warned.** Both Newton and Krylov failures now
   raise (Krylov via LinearSolve's `retcode`).
4. **Fixed — MLIR Krylov returned all-NaN for a zero RHS** (`0/0`). CG and
   BiCGSTAB guard ρ₀ = 0. Found while fixing it: **MLIR BiCGSTAB
   normalised by ⟨b,b⟩**, so a zero-source, Dirichlet-driven problem
   (Laplace) never converged and silently ran to max_iter. It now
   normalises by ⟨r₀,r₀⟩.
5. **Fixed — examples on the wrong solver.** `mlir_nonlinear_poisson_2d`,
   `mlir_porous_plume_3d` (non-symmetric Newton Jacobian) and `cdr_2d`
   (advection) used `:cg`; now `:bicgstab`. The solver stays the user's
   choice.
6. **Fixed — Krylov.jl's absolute floor.** Besides `atol`/`rtol`,
   Krylov.jl stops once `‖r‖ + 1 ≤ 1`, so solves with ‖b‖ ≈ 1e-16 "converge"
   in one iteration. Newton at magnitude 1e-12 crawled after its fourth
   step. The Julia lowering now solves for a unit-norm RHS and rescales.
7. **Fixed — MLIR float literals ≥ 2⁶³** (`coefficient("c", 1e24)`) threw
   `InexactError` at emission (formatter went through `Int(v)`).

### Robustness

8. **Fixed — no initial guess for static problems.** Static Newton starts
   from `initial(u, …)` when declared; `log(u)` works with
   `initial(u, 1.0)`. Without one, a non-finite initial residual is an
   error that says to declare one. Second solution branches are now
   reachable through the guess.
9. **Fixed — fixed damping, no line search.** Armijo backtracking is on by
   default; `κ = exp(4u)` converges with it and diverges (as an error)
   without it.
10. No load/parameter continuation.

### Expressivity

11. **Fixed — no powers or division.** `pow(a, p)`, `^` and `/` cover minimal
    surface, Michaelis–Menten, regularised p-Laplacian, `1/(1+u²)`.
    Unregularised p-Laplacian still needs a guess away from ∇u = 0.
12. No user Julia function of `u` (material law, tabulated data).
13. **Fixed (2026-11-02) — nonlinear mass** `c(u)·Dt(u)` (nonlinear heat
    capacity, Richards, enthalpy methods), and `Dt` anywhere in a form.
14. **Fixed (2026-11-02) — second derivatives** of the unknown and fields in
    volume terms (refel Hessian tables; exact on affine elements). Test
    function Hessians and boundary second derivatives are not assembled.

### Boundaries

15. **Fixed (2026-10-27).** Linear and nonlinear `ds` terms in nonlinear
    problems (Robin, radiation `u⁴*v*ds`, terms reading `∇u` on the face),
    and fields in `ds` terms. Verified by an MMS row (vector unknown, a `ds`
    term reading another component's face gradient, rate 3.7 at order 2),
    the 1-D backward/forward Euler test with a nonlinear Robin end, and
    Julia↔MLIR twins on CPU and CUDA. A face term that transports along
    the boundary (`u·∂u/∂τ`) can have several discrete roots; Newton from
    zero may find another one — give `initial(u, …)`.

### Systems

16. **Fixed (2026-10-27) — vector unknowns.** Per-component state
    arguments and interpolation; the Jacobian block assembly was already
    there. Finite strain still needs `det`, `inv`, `log` and the rank-2 ·
    vector contraction (also what vector Nitsche `σ(u)·n` needs) —
    roadmap item 13.
17. **Fixed (2026-10-14, 2026-10-27, 2026-11-10) — coupled multi-variable
    systems.** A weak form may read other variables (scalar or vector) as
    known fields, in volume and `ds` terms; `step_schedule` runs the
    equations in a staggered order, iterates them with `segregated`, or solves
    them together with `monolithic` — one Newton over all members' unknowns
    with the coupling blocks of the Jacobian (`17_schedules.md`). Equal orders
    only; saddle points need stabilisation terms.

### Time integration

18. **Partly fixed (2026-10-14, 2026-11-02).** Forward Euler on a nonlinear
    problem works (no Newton; one mass solve per step) — CDI runs this way.
    Schemes are form rewrites, and a hand-written step with `old(u)` is the
    same form; Crank–Nicolson, the θ-scheme and BDF2 (second order, past
    levels kept by the drivers) and explicit Runge–Kutta (tableaux, a mass
    that reads neither u nor t) shipped 2026-11-02; implicit RK is not.
19. No step rejection or adaptive `dt` when Newton fails.

### Performance

20. Fixed inner Krylov tolerance (no Eisenstat–Walker); the constant part of
    `J` is reassembled every iteration; no Jacobian reuse across steps;
    quasi-Newton gated on MLIR; on MLIR `J` is materialised as `Ke_all`
    (O(nel·(D·Np)²) memory) every iteration — JFNK is the matrix-free route.

### Verification

21. **Fixed — no Taylor test.** The suite checks
    `‖F(u+εδ) − F(u) − εJδ‖ = O(ε²)` on free rows for κ(u), exp/sin,
    minimal surface, Michaelis–Menten and log forms, with a J = 0 negative
    control (rate 1). Use the asymptotic rates: the minimal surface reads
    1.70 at ε = 1/8 before settling at 1.93.
22. The Taylor hook covers only static problems on the Julia backend:
    time-stepping Jacobians (`M/dt + J`) and vector unknowns are not
    exercised (vector
    Jacobians are covered by Newton's convergence in the MMS row). MLIR
    Jacobians are covered only indirectly, by the Julia↔MLIR twins.

## Canonical examples / verification

| Example | Coverage | Verified |
|---|---|---|
| `mlir_nonlinear_poisson_2d` | static Newton, both J block types, BiCGSTAB | maxerr 4.05e-7 vs manufactured; = Julia to 1.2e-15 |
| `mlir_burgers_1d` | BE + Newton + BiCGSTAB (nonsymmetric J), gradient J slots | max&#124;u&#124;(t=0.5) = 0.74654 = Julia to ~12 digits |
| `mlir_cdi_periodic_2d` | forward Euler on a nonlinear form, `pow(·, −0.5)` of a gradient; slotted disk, solid-body rotation | 250², 10996 steps on CUDA: mass drift 1e-6, φ ∈ [−1e-7, 1], back to its start after one turn (L1 1.4 %); Julia twin of the forward-Euler path in the goldens |
| `mlir_rf_ablation_2d` | staggered schedule: quasi-static φ(T), BE for T (linear in T: field-dependent operator re-assembled per step, no Newton), updates, monitors | = Julia to every printed digit (CPU) |
| `mlir_allen_cahn_2d` | stiff cubic reaction (3u² mass block), no Dirichlet at all | extrema = Julia to ~13 digits; u ∈ [−1,1] |
| `mlir_sin_kappa_u_2d` | coefficient inside the nonlinear factor (`sin(k·u)`) | maxerr 2.12e-6 vs manufactured |

Suite: the form-compiler testset (integrands and Jacobian entries checked
numerically, linearity, time-level rewrites), Newton-vs-chord equivalence, tight-budget Newton
convergence, the Taylor test, and one testset for pow / line search /
initial guess / failure messages / scale invariance (1e-12 … 1e6).

Goldens (`test/mlir_goldens.jl`, "Newton / Krylov on MLIR"), CPU and
`--cuda`: exit 3 for a starved Newton, exit 2 for a starved Krylov, zero
RHS stays exactly zero, Dirichlet-only BiCGSTAB converges, and Julia twins
(< 1e-8) for line search + guess + pow and for magnitudes 1e6 and 1e-12.
