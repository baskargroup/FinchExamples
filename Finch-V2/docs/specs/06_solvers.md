# Module: `solvers`

Files: `src/solvers/stepper_recipes.jl`; the solves themselves are IR verbs
lowered by each backend (`src/codegen/`).

## Linear solver — baked into the IR

Every program emitted by `build_fem_ir` *includes* its solves. A static
linear problem's `:assemble` phase ends with:

```
IRAssembleOperator   K_op, OperatorShape   # Dirichlet elimination baked in
IRAssembleRHS        b_global, RhsShape
IRSolveOperator      u_curr, K_op, b_global
```

`IRSolveOperator` calls the emitted `solve_<handle>` callable. Julia
assembles a sparse matrix and factorises (direct) or runs Krylov.jl; MLIR
applies the operator matrix-free inside an emitted Krylov loop. Time
stepping reuses the same callables from the `:step` phase.

### Solver settings

Settings are values, given where a solve is defined; what an entry does not
name comes from the defaults:

```julia
init_finch("run"; target,                                   # the defaults
           linear    = linear_solver(method = :bicgstab, max_iter = 20000),
           nonlinear = nonlinear_solver(rtol = 1e-8))
step_schedule(
    monolithic(c, mu; linear = :lu, nonlinear = nonlinear_solver(max_iter = 15)),
    with(dp; linear = :cg),            # a Symbol sets only the method
    T)                                 # the defaults
solve(u; linear = linear_solver(tol = 1e-12))               # a single equation
```

- `linear_solver(; method, preconditioner, tol, max_iter, ell)` and
  `nonlinear_solver(; method, rtol, atol, stol, max_iter, damping, linesearch,
  jacobian_every)` hold only the fields given. `linear = :cg` is
  `linear_solver(method = :cg)`; `nonlinear = NL_QUASI_NEWTON` is
  `nonlinear_solver(method = NL_QUASI_NEWTON)`. Giving a nonlinear `method`
  without `jacobian_every` takes that method's own (1 for Newton, 5 for
  quasi-Newton).
- Unset defaults: `:default` method, `:jacobi`, `tol = 1e-9`,
  `max_iter = 500`, `ell = 4`; Newton with `rtol = 1e-10`, `atol = 0`, `stol = 1e-8`,
  `max_iter = 30`, line search from `damping = 1`.
- They go on the thing solved: `with(var; …)` for one variable,
  `monolithic(…; …)` for a group (its members have no solve of their own),
  `solve(u; …)` for a single equation. Each occurrence of a variable in a
  schedule is its own solve, so a repeated entry can take its own settings;
  `pc = with(p; …)` reuses one entry.
- `linear` is the solve of a linear equation, or each Newton step's inner
  solve. `nonlinear` on an entry whose equation is linear does nothing and
  warns.
- Values are checked where the settings are made; whether the target has the
  method (MLIR: `:default`, `:cg`, `:bicgstab`, `:bicgstabl`) when the entry is built, the
  error naming the entry.
- The framework never picks a solver from the operator (definiteness,
  symmetry): the user does.

Every operator carries its entry's settings (`OperatorShape.config`, a
`LinearConfig`; `IRNonlinearSolve.config`, a `NonlinearConfig`), and the
backends read them per operator — the iterative loops, the generated
comments, and the failure messages.

### Algorithm choice

The linear `method`:

| `alg` | Julia (LinearSolve.jl)         | MLIR (matrix-free, emitted)                     |
|---|---|---|
| `:default` | `lu(A)` direct                | BiCGSTAB — see note below                       |
| `:lu`      | `lu(A)` direct                | not supported (no assembled matrix)             |
| `:cholesky`| `cholesky(A)` direct          | not supported                                   |
| `:cg`      | `KrylovJL_CG()`               | emitted CG loop (SPD only)                      |
| `:gmres`   | `KrylovJL_GMRES()`            | not supported                                   |
| `:bicgstab`| `KrylovJL_BICGSTAB()`         | emitted BiCGSTAB loop                           |
| `:bicgstabl`| `__finch_bicgstabl` (fem/runtime.jl) | emitted BiCGSTAB(ℓ) loop, the same algorithm |

`:default` means "robust" on both backends: a direct LU in Julia, and
BiCGSTAB — not CG — in MLIR, since CG converges only on SPD operators and
the framework default must not silently mis-solve a non-symmetric one.

`:bicgstabl` is BiCGSTAB(ℓ) (Sleijpen & Fokkema 1993), `ell` = ℓ (default 4).
BiCGSTAB's minimal-residual step is a degree-1 real polynomial, so it
stagnates or breaks down (ω → 0) when the preconditioned spectrum lies near
the imaginary axis. Jacobi puts a strongly coupled group's spectrum there: for
the monolithic Cahn–Hilliard Jacobian (κ/h² = 4) the eigenvalues of D⁻¹J sit
at real parts 0.25–2.5 with imaginary parts up to ±13, and BiCGSTAB failed on
every Newton system tried, with Jacobi or with each node's 2×2 block inverted.
BiCGSTAB(ℓ) builds a degree-ℓ polynomial: ℓ = 4 converged on all of them in
110–150 iterations, and `mlir_cahn_hilliard_2d` runs on it. One iteration is
one BiCG step, two operator products as for BiCGSTAB, so `max_iter` means the
same work for both; the residual is tested after each cycle of ℓ steps. The
vector work of a cycle grows like ℓ² (ℓ = 4: about a third more updates than
four BiCGSTAB steps). Both backends run the same algorithm: right Jacobi, the minimal-residual
step by modified Gram–Schmidt, x₀ = 0 (MLIR: the Dirichlet values). A breakdown
(a non-finite residual) ends the solve as a failure at once.

`tol` and `max_iter` reach BOTH backends, and both stop on the
same rule: relative residual `‖r‖/‖r₀‖ < tol` with an absolute tolerance of
zero (x₀ = 0 except for the Dirichlet preload). `preconditioner` (`:jacobi`
by default, or `:none`) likewise applies to both — the Julia path emits it
as LinearSolve's `precs` (BiCGSTAB(ℓ) applies it itself).

**A Krylov solve that does not converge is an error**, never a warning or
a silent truncation. Julia checks LinearSolve's `retcode` (BiCGSTAB(ℓ): its
own convergence flag) and raises
`__finch_linear_failure` (iterations, relative residual, tol, max_iter, t).
On MLIR the Krylov loop allows one spare iteration, so a solve failed
exactly when its iteration count exceeds `max_iter`. The kernel reports
that host-side count in its status vector, and the driver exits **2**.
Unlike the Julia message, the MLIR one carries no relative residual (see
`99_roadmap.md` near-term 12).
(Reading the solve's relres on the device after the loop broke a
forward-Euler kernel at runtime; see landmine 24 in `claude-export/03`.)

Traps, each found the hard way:
- **Krylov.jl has an absolute floor** besides `atol`/`rtol`: it stops once
  `‖r‖ + 1 ≤ 1`. A solve whose ‖b‖ is near 1e-16 "converges" after one
  iteration with a useless answer (Newton at magnitude 1e-12 hit this).
  The Julia lowering solves for `b/‖b‖` and rescales.
- LinearSolve's defaults are `sqrt(eps)` for both tolerances, so leaving
  `abstol` unset silently ignores `tol`. Always pass `abstol = 0`.
- An exactly-zero RHS used to give all-NaN on MLIR (`ρ/ρ₀ = 0/0`); CG and
  BiCGSTAB now return x₀. BiCGSTAB once normalised by ⟨b,b⟩, which is zero
  for a Dirichlet-driven Laplace problem, so it never converged and ran to
  max_iter unnoticed; it normalises by ⟨r₀,r₀⟩.

A future backend adds its own column; the IR shape and the user-facing API
are unchanged.

### Essential vs natural boundary conditions

Only **essential** (Dirichlet) conditions are boundary *conditions* in the
solver's sense: they constrain the solution space, so they are eliminated from
the linear system. **Natural** conditions — Neumann, Robin, traction, pressure,
radiative — are weak-form terms integrated over a boundary measure, so they
reach the operator and the RHS through the ordinary assembly path:

    Neumann  ∂u/∂n = h        →   + h*v*ds(bid)
    Robin    αu + β∂u/∂n = γ  →   -(α/β)*u*v*ds(bid) + (γ/β)*v*ds(bid)
    no-flux                   →   no ds term at all

A boundary carries face matrices when its integral has Jacobian terms and
face vectors when it has residual terms (`_assembly_shape`), never from a
BC-kind enum; both are assembled like the volume terms, with face quadrature
(`face_qweights`, `detJ_s_bid_<b>`, `face_Q`) for volume quadrature.

`normal` is available inside a `ds` term (the outward unit normal at each face
quadrature point, already computed by `IRFaceMetric`); it is carried as a
vector coefficient so `dot(q, normal)` needs no special algebra.

Bare `ds` is one integral per boundary that still has faces; `ds(2)` and
`ds(xmax)` name one. Nonlinear and field-reading `ds` terms are differentiated
like volume terms, their coefficients evaluated at face quadrature points.

**Periodicity is not a boundary condition** here: it is declared on the mesh
(`mesh(…; periodic = :x)`) and applied to the DOF map when the grid is built,
so the two sides share unknowns and the seam is interior. Solvers, kernels and
backends see a smaller system and nothing else; see `03_mesh_grid_refel.md`.
A fully periodic static problem without a reaction term is singular (constant
null space); that case is not handled yet.

### Dirichlet elimination and the operator's sign

Matrices that get **solved** carry their strong Dirichlet BCs baked in (every
operator handle, `A_op` and `J_op`, is solved), which is what makes it safe to
delete columns here.

Elimination is **symmetric** and retains the operator's own diagonal entry —
MFEM's `DIAG_KEEP`, deal.II's `apply_boundary_values`, PETSc's
`MatZeroRowsColumns` with a caller-supplied diagonal:

1. capture the columns about to be deleted (they carry the coupling between
   interior rows and prescribed values),
2. zero the row **and** the column, writing back the assembled `dᵢᵢ`,
3. at solve time lift the prescribed values out of the RHS
   (`b -= A[:, bc]·g`), then set `b[bc] = dᵢᵢ·g`.

Writing a hardcoded `1` into that diagonal instead — the obvious shortcut —
is wrong here. Finch's residual convention admits both `grad(u)*grad(v) - f*v`
and its exact negation `-grad(u)*grad(v) + f*v`, and the negated spelling is
used across most of the examples. It assembles a **negative-definite**
operator, which is perfectly legitimate; but a `+1` on the Dirichlet diagonal
then makes the matrix genuinely *indefinite*, which destroys the Jacobi
preconditioner (Krylov's `cg!` rejects a non-SPD `M`) and erases the only
reliable read on the operator's sign. Keeping the assembled entry preserves
definiteness exactly: the eliminated matrix is block-diagonal — a principal
submatrix of `A`, which inherits definiteness, plus the kept diagonal.

With the diagonal uniformly signed, the sign is then **canonicalised**: if it
is negative, `A` and `b` are both negated so the solver sees a positive
diagonal. For a definite operator `dᵢᵢ = ⟨eᵢ, A eᵢ⟩`, so every diagonal entry
shares the operator's sign — reading it off is exact, not a heuristic. And
negating both sides of a linear system is an identity, so even a wrong read
cannot change the answer; it only decides whether Krylov's SPD convention is
met. A mixed-sign diagonal means the operator is indefinite and is left alone.

**Solver choice is the user's contract.** Finch does not verify that the
operator matches the requested method: `:cg` asserts SPD, and an indefinite
operator given to `:cg` will return a wrong answer rather than an error on
either backend (MLIR's convergence test is a ratio, and canonicalising the
sign makes Krylov's `⟨r, M⁻¹r⟩ ≥ 0` check — which guards `M`, not `A` —
always pass). Use `:bicgstab` for non-symmetric or indefinite operators, and
`:bicgstabl` where BiCGSTAB stalls (above).

## Nonlinear solver

Newton with a line search, in-program on both backends — see
[16_nonlinear.md](16_nonlinear.md). A Newton failure is an error on Julia
and exit code **3** on MLIR.

## Time stepping (IR-baked)

Time integration is **baked into the IR**, not delegated to an external
integrator. The user declares:

```julia
time_interval(T)                                         # or (t0, t1)
dt, N = time_stepper(STEP_EULER_IMPLICIT; Nsteps = 1000) # or dt = …
initial(u, "exp(-((x-0.5)^2 + (y-0.5)^2))")              # IC (optional)
```

and `solve(u)` emits a phased program; the driver owns the time loop.
`time_stepper` takes `Nsteps` (then `dt` = T/Nsteps) or `dt` (then `Nsteps` =
⌈T/dt⌉ and `dt` = T/Nsteps, so the steps end at T; in floating point
`dt = T/N` can give N + 1 steps) and returns the `dt` and `Nsteps` it uses.

A scheme is a **rewrite of the weak form** into the form of one step
(`discretize_in_time`, fem/build_ir.jl), solved for the new level u at
t = t_{n+1} like any other form — one linear solve, or Newton:

Each integrand splits into the part that reads `Dt(u)`, D, and the rest, S:

| scheme | rewrite | order |
|---|---|---|
| `STEP_THETA` (`theta = θ`) | D at the θ-average of u and old(u) (and t − (1−θ)dt) with `Dt(u)` → (u − old(u))/dt; S → θ·S(new) + (1−θ)·S(old) | 2 at θ = ½, else 1 |
| `STEP_EULER_IMPLICIT` | θ = 1: everything at the new level | 1 |
| `STEP_EULER_EXPLICIT` | θ = 0: everything but `Dt(u)`'s quotient at the start of the step | 1 |
| `STEP_CRANK_NICOLSON` | θ = ½ | 2 |
| `STEP_BDF2` | `Dt(u)` → (3u − 4·old(u) + old(u, 2))/(2dt), backward Euler's quotient in the first step; the rest at the new level | 2 |
| `STEP_RK` (`tableau = :rk4`) | explicit Runge–Kutta — a stage scheme, below | tableau's |

"Old" moves the new level of every variable the form reads — the unknown and
other fields alike — and `t` to the start of the step, so in a schedule a
field enters the start-of-step half as `old(T)`. The scheme then does not
degrade a coupling: solved together (`monolithic`) or iterated (`segregated`,
two passes usually enough) the coupling has the scheme's order, while a single
pass in sequence that reads a field solved later in the step lags one step,
first order (17_schedules.md, "Order of accuracy in a time loop"). The first BDF2
step is selected by `t`, so a BDF2 operator is re-assembled every step.

The form may also be written as the step itself, with `old(u)`, `old(u, k)`
and `dt` — any scheme, chosen per factor:
`"(u - old(u))*v/dt + exp(old(u))*grad(u)*grad(v) - f*v"` lags the
conductivity (one linear solve per step);
`"(3*u - 4*old(u) + old(u, 2))*v/(2*dt) + …"` is BDF2;
`(1.5*old(u)^2 - 0.5*old(u, 2)^2)` an Adams–Bashforth extrapolation.
`old(f)` of a coefficient is f at t − dt, and `old(T, k)` of another
variable its value at the start of the step k − 1 steps back (schedules).
A time stepper is still declared for `dt`, the step count and the loop; a
form without `Dt` is left as written by every level scheme.

`old(...)` is the value at the start of the step under every scheme: in a
form with `Dt` the scheme moves only the new level. Such a form gets a
warning, since `old(...)` terms are then not part of the scheme (first order
inside CN or BDF2 unless extrapolated by hand).

Past levels start at the initial value, so a hand-written k-step form's first
steps are of lower order (`STEP_BDF2` starts with backward Euler instead). This
can cost the whole run an order: a leapfrog or Newmark step for `u_tt` has
`old(u, 2) = u(0)` in its first step, which means u_t(0) ≈ (dt/2)·u_tt, and
measures order 1.03. Starting from rest with zero fields needs no fix. Otherwise
weight the first step with `ifelse(t < 1.5*dt, …)`, or keep the past level in an
auxiliary field with its own `initial` (`update(um => "old(u)")`).

**Explicit Runge–Kutta** (`tableau` = `:euler`, `:heun`, `:midpoint`,
`:ssprk3`, `:rk4`, or `(A = …, b = …, c = …)` strictly lower triangular)
is not a rewrite but a stage scheme (`_build_rk_program`). With
F = M·Dt(u) + S(u, t) and a mass M = ∂F/∂Dt(u) that reads no variable and
not t (it is assembled once), it solves for the stage values: R_j = −S(U_j, t_n + c_j·dt) assembled
as residual vectors, U_1 = u_n, U_i = M⁻¹(M·u_n + dt·Σ_{j<i} a_ij R_j) and
u_{n+1} = M⁻¹(M·u_n + dt·Σ b_i R_i), each solve imposing the Dirichlet values
at its own time — one operator handle per distinct stage time, sharing the
element matrices, assembled once. M and S may have different faces: each
residual form passes its own (`_face_bids`). Forms with `old(...)` are rejected.

**Past levels.** `old(u)` is `u_curr`, the value at the start of the step: a
single program's driver threads it from step to step, and a schedule passes
the start-of-step level it keeps for every solved variable, so a second solve
of u in the same step re-solves that step. Older levels of the unknown and the
past levels of other variables are kernel inputs (`hist_<f>_<k>`,
`ProgramInfo.history`) that the drivers keep as rings — every level the
initial value at first, rotated after (single programs) or at the start of
(schedules) every step — on both backends.

The program (04_fem_ir.md): `:init_solution` evaluates the initial value at
every node; `:geometry` the geometry and fixed values; `:assemble` the
operator when nothing it reads changes; `:step` the rest — the operator if it
changes, the RHS (which reads `u_curr` = old(u)), Dirichlet values that read
`t`, and the solve (or `IRNonlinearSolve` from `u_curr`). Per-step phases
run at the new time level (`TimeInfo.shift` = dt).

### Streaming trajectory output

`time_stepper(...; store_trajectory = true)` is a DRIVER concern — no
IR nodes exist for it.
The emitted Julia `main.jl` calls the `__finch_*_trajectory_writer`
helpers (src/output/vtk.jl) around its schedule loop: one `.vtu` per
snapshot (the IC frame plus every `snapshot_every`-th step plus the
final step), closing the `.pvd` at the end. The MLIR C++ driver writes
per-snapshot `.bin`s + `manifest.json`; `finch_export` converts to
VTU. Memory stays O(n_nodes) regardless of step count.

Knobs: `snapshot_every::Int = 1`, `trajectory_basename::String = ctx.name`,
`trajectory_viz_mode::Symbol = :sub_cells | :element`.

### Stepper recipes

`src/solvers/stepper_recipes.jl` holds the recipes (`dt`, `Nsteps`; the type
names the scheme); `discretize_in_time` holds the rewrites. A new level
scheme is a recipe type, its rewrite, and a branch in `api.jl::_build_recipe`;
no backend changes are needed.
