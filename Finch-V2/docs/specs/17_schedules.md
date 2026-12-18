# Step schedules — several variables, coupled solves, post-step entries

A problem with more than one variable declares the order of one time step
explicitly (`step_schedule`) and runs it with `solve()`. Implemented in
`src/fem/schedule.jl` (compilation), `src/codegen/schedule_julia.jl` and
`src/codegen/schedule_mlir.jl` (projects + drivers); the entries are the
typed nodes of `src/state/types.jl`.

## API

```julia
phi = variable("phi"); T = variable("T"); Omega = variable("Omega")
weak_form(phi, "sig0*(1 + alpha*(T - 310))*grad(phi)*grad(v) - s*v")    # reads T
weak_form(T,   "rhoc*Dt(T)*v + k*grad(T)*grad(v) - sig0*(1 + alpha*(T - 310))*dot(grad(phi), grad(phi))*v")
step_schedule(segregated(phi, T; max_iter = 20, tol = 1e-8),
              update(Omega => "Omega + dt*A*exp(-Ea/(R*T))"),
              monitor("power", "sig0*(1 + alpha*(T - 310))*dot(grad(phi), grad(phi))"))
solve()
```

Entries run in order every step (once, without a time stepper):

| entry | meaning |
|---|---|
| a variable | solve its `weak_form`. Variables it reads are **known fields**, held at their current values for this solve (staggered coupling). With time levels it solves the step from the variable's start-of-step value (`old(u)`), so solving it again in the same step re-solves that step (a Picard pass); without, it is solved at each step's time (quasi-static). |
| `with(u; linear, nonlinear)` | solve u's equation with its own solver settings (below). |
| `monolithic(u, p, …; linear, nonlinear)` | solve the members' equations **together**: one linear or Newton solve over all their unknowns, the full Jacobian with its coupling blocks (below). |
| `segregated(entries…; max_iter, tol = 0, atol = 0)` | run the entries (variables, `monolithic` groups, updates, nested groups) in order, then again — block Gauss–Seidel, each pass reading the latest values (below). |
| `update(f => "expr")` | overwrite field `f` node by node with `expr` (fields, coefficients, `x`, `y`, `z`, `t`, `dt`, `pow`, `ifelse`, …; no derivative of a field). A vector variable takes one expression per component, `update(w => ("e1", "e2"))`, or one component, `update(w[2] => "e")` (the others are kept). |
| `monitor(name, "expr")` | `∫ expr dx` each step (also at step 0) into `results/monitors.csv`; `grad(f)` allowed. A term with `ds(b)` (or bare `ds`, every boundary) is integrated over that boundary and may read `normal` — the force on a body: `"(p*normal[1] - …)*ds(Airfoil)"` (normal points out of the fluid). Top level only. |

In these expressions a vector variable is a vector (`w[1]`, `dot(w, w)`) and
its gradient a D×dim matrix (`grad(w)[1, 2]` = ∂w₁/∂y), as in weak forms.

A variable with no `weak_form` is an auxiliary field: it starts from its
`initial(...)` (zero if none) and changes only through `update`.

Inside a weak form another variable — scalar or vector — may appear in
volume and `ds` terms, by value or gradient (`grad(T)`, `grad(w)[1, 2]`),
anywhere the form language allows a coefficient-like factor, including inside
nonlinear functions, and `old(T, k)` reads its value at the start of the step
k − 1 steps back (the driver keeps a ring of past levels per variable,
rotated at the start of every step) — in weak forms, `update`s and
`monitor`s alike (`monitor("change", "(T - old(T))^2")`). The equation's own
`old(u)` is the start of the step too, whatever changed u earlier in the step:
the driver keeps level 1 of every solved variable and passes it as the entry's
`u_curr`. So an `update(u => …)` placed before u's own solve does not change
what that solve starts from; put it after the solve. Newton's first iterate
is different: it is the unknown's latest value (its field — the previous
step's, the last pass's, or a group's members just copied in), so a re-solve
starts from where the last one ended. `Dt(T)` is allowed only
for an unknown of the solve (a member of the same `monolithic` group).
`solve(u)` on an equation that reads other fields is an error pointing to
`step_schedule`.

Without a time loop, an entry that reads a field solved by a later entry gets
that field's initial value; `build_schedule` warns ("… reads :T, which a later
entry solves"). In a time loop such a read is the usual one-step lag (first
order in the coupling, below).

Rules: `monolithic` takes two or more distinct variables; `segregated` needs
`max_iter` and contains no monitor; names containing `__` are reserved for
Finch's own fields; a second `step_schedule` replaces the first, with a
warning. A variable may be in several groups, as it may be listed
several times: `segregated(monolithic(a, b), monolithic(b, c); tol = …)` solves
b with each partner in turn (overlapping block Gauss–Seidel), converging to
`monolithic(a, b, c)`.

### Order of accuracy in a time loop

Under a θ-scheme (CN, θ, forward Euler) the scheme moves every variable's
new level, fields included: the spatial part's start-of-step half reads
`old(T)` (06_solvers.md). The scheme therefore does not degrade a coupling;
whether a run keeps its order is up to the schedule — whether each equation
reads the other variables' values of the same step:

- **`monolithic`** solves the coupled step equations at once: the scheme's
  order.
- **`segregated`** re-reads the latest values every pass while `old(...)`
  stays at the start of the step, so converged it is the `monolithic` answer.
  For a coupling that is not stiff (coupling strength × dt small) each pass
  shrinks the lag by about that factor: two passes already give second order,
  three about the monolithic error. A stiff coupling needs many passes or
  diverges; group it.
- **In sequence** (each entry once, or one pass): an equation reading a field
  solved earlier in the step gets the new value, so CN's average
  ½(φⁿ⁺¹ + φⁿ) is exact; one reading a field solved later gets its
  start-of-step value in both halves, ½(bⁿ + bⁿ) — a one-step lag, first
  order. A one-way coupling in dependency order (φ, then T reading φ) keeps
  the scheme's order; a two-way coupling lags in either order.

Measured on a′ = −b, b = a under CN (error in a at T = 1, N = 10 … 80):

| schedule | order | error |
|---|---|---|
| `monolithic(a, b)` | 2.00 | 3.1e-4 … 4.8e-6 |
| `step_schedule(a, b)`, `(b, a)` or `segregated(a, b; max_iter = 1)` | 1.0 | 1.9e-2 … 2.3e-3 (twice that for `(b, a)`) |
| `segregated(a, b; max_iter = 2)` | 2.0 | 2× monolithic |
| `segregated(a, b; max_iter = 3)` | 2.0 | ≈ monolithic |
| `segregated(a, b; max_iter = 50, tol = 1e-12)` | 2.00 | = monolithic |

Backward Euler loses no order to a lag (it is first order anyway); BDF2 drops
to first order like CN, and two passes restore its second order (measured on
the same system). Crank–Nicolson has further conditions when a group has
algebraic members (below, "Monolithic groups").

### Solver settings

Each solve takes its settings where it is listed; the rest come from
`init_finch(…; linear, nonlinear)` (06_solvers.md):

```julia
step_schedule(monolithic(c, mu; linear = :lu, nonlinear = nonlinear_solver(rtol = 1e-8)),
              with(dp; linear = linear_solver(method = :cg, tol = 1e-10)),
              T)                                  # the defaults
```

A variable listed twice is two solves, each with its own settings (a loose
inner pass and a tight last one); `pc = with(dp; …)` lists one entry in
several places. `with` takes one variable and at least one setting; a group's
settings go on `monolithic` itself (its members have no solve of their own —
per-member solvers inside a group would be a block preconditioner);
`segregated`, `update` and `monitor` take none.

## Monolithic groups

`monolithic(c, mu)` compiles to one program whose unknown is the group — an
internal field `c_mu__group` whose components are the members' in order (a
vector member contributes all its components):

- **The form** (`build_group_ir`, `group_form`): each member's weak form is
  discretized in time with every member as an unknown (`discretize_in_time(...;
  unknowns)`), then the members' current-level slots are renamed onto the
  group's components (`member_offsets`) and the integrals stacked per measure
  (`stacked_integral`, zero rows for a member without one). Past levels stay
  the members' own (`old(c)` reads c's history). The Jacobian's coupling blocks
  come from the same differentiation as a vector unknown's.
- **Time levels:** an equation with `Dt` is rewritten by the scheme; one
  without is algebraic and holds at the new level (μ in Cahn–Hilliard).
  An equation may take `Dt` of any member (a coupled mass, `Dt(a)*v + Dt(b)*v`
  gives off-diagonal mass blocks). `STEP_RK` cannot advance a group.
- **Crank–Nicolson with algebraic members.** The θ-average reads the start of
  the step, algebraic members included. Measured on scalar systems; backward
  Euler and BDF2 (every term at the new level) have none of this, so prefer
  BDF2 for a differential-algebraic group:
  - An algebraic member's initial value enters the first step: an
    inconsistent one (b(0) ≠ a(0) for b = a) costs a one-time O(dt) error, so
    first order.
  - The rule is decided per form: a form with any `Dt` averages all its rows.
    Give algebraic components their own member rather than a vector variable
    with differential ones, where the constraint would hold only on average
    (an inconsistent start then alternates by a constant every step; as a
    group member the constraint holds from the first step on).
  - An equation reading only another member's `Dt` is averaged too:
    `b*v - Dt(a)*v` (b = a′) is (b + bⁿ)/2 = (a − aⁿ)/dt, so b needs
    b(0) = a′(0), or it alternates around the answer by a constant every step.
    Written without `Dt` (from a′ = −a: `b*v + a*v`) b is right from the first
    step.
  - A multiplier — a member its own equation does not read, as the pressure of
    Stokes — enters only through averaged terms, so only its average is
    determined: its values zigzag about the answer, and by the initial error
    for good if its initial value is not consistent (a′ = −a + p,
    0 = a − e^{−2t}: p(0) = 0 gives −1.81, 0.33, −1.54, 0.55, …). The other
    members are unaffected.
- **Dirichlet and initial values** are the members', at their component
  offsets (`unknown_members`, `_collect_dirichlet_bc_list`, `initial_exprs`).
- **In the schedule:** a node-wise copy of the members into the group field
  (`:update`), the group's solve (`:step` or `:solve`), and a copy back into
  each member (`:update`). Results stay per variable. The group's Newton
  starts from the copied-in values; the group field keeps no past levels.
- **Saddle points** (Stokes, Navier–Stokes) need stabilisation terms in the
  forms; a zero Jacobi diagonal is treated as 1, so an unstabilised block does
  not give NaNs, but Krylov will not converge. Every member shares the one
  function space (equal orders).
- **Krylov method for a coupled group.** When a group's rows are dominated
  by a coupling block, the Jacobi-preconditioned spectrum moves toward the
  imaginary axis, and plain BiCGSTAB breaks down (ω → 0). Cahn–Hilliard with
  a resolved interface (κ/h² > 1, where κΔc outweighs μ's mass diagonal)
  failed this way on every Newton system, with Jacobi or with each node's
  2×2 block inverted (point-block Jacobi). Use `linear = :bicgstabl`:
  BiCGSTAB(4) solves them in 110–150 iterations, and
  `examples/mlir_cahn_hilliard_2d.jl` runs on it (06_solvers.md, "Algorithm
  choice").
- **Block scaling.** Every stopping test of a group takes one norm over all
  its components (Dirichlet rows excluded): Newton's ‖R‖ ≤ max(atol,
  rtol·‖R₀‖) and ‖δ‖ ≤ stol·‖u‖, and the Krylov solver's relative residual.
  Members of very different size then mix, in two ways:
  - *Equations* of different size (rows in different units, ρc·T/dt against
    σφ): the large rows dominate the residual tests, and a small equation is
    solved only to the tolerance times the size ratio. Scale its form to weight
    it: the solution does not change. Krylov iterations change too, except for
    a left-preconditioned method that tests the preconditioned residual
    (Julia's GMRES with Jacobi). Don't scale a form under CG: scaling one
    equation of a symmetric coupled system makes it non-symmetric.
  - *Unknowns* of different size (T ≈ 300 against φ ≈ 1e-3): ‖u‖ is the large
    one's, so the step test can stop while the small one is off by up to
    stol·‖u_large‖/‖u_small‖, relative. Scaling a form does not help (the
    Newton step does not depend on row scaling); choose units that make the
    unknowns comparable, or set `stol = 0`. Full Newton usually jumps past the
    threshold (quadratic convergence); quasi-Newton, converging linearly,
    stops early.

  Measured on Julia (a ≈ 7e3, b ≈ 0.07, a's rows 1e5 times b's; error in b):
  Newton 1.4e-5 (2e-16 with a's form scaled by 1e-5), quasi-Newton 4.2e-5
  either way (7e-12 scaled and with `stol = 0`), BiCGSTAB at tol 1e-9 5.8e-5
  (4.4e-6 scaled). Per-member stopping tests (every member's block passing on
  its own) are planned for Newton and Krylov (claude-export 07).

## Segregated groups

`segregated(phi, T; max_iter, tol, atol)` repeats its entries:

- **Stopping:** with only `max_iter`, exactly that many passes. With `tol` or
  `atol`, it stops after the pass in which every variable solved inside
  (members of nested groups included) changed by at most max(atol, tol·‖f‖),
  ‖·‖ the L² norm over the domain (a vector field as one); or after
  `max_iter` passes, when the log says it did not converge and the run goes on.
- **Measuring:** for each checked field the group keeps the copy
  `<f>__prev<id>` taken at the start of the pass, and two monitor-like programs
  (`:norm` items) give ∫|f − f_prev|² and ∫|f|². `id` numbers the groups of a
  schedule depth first (`step_schedule`).
- **The pass count** of each group is a column `passes_<fields>` of
  `results/monitors.csv` (0 at step 0), after the monitors.
- **Time levels:** every solve in a pass starts from the start-of-step values,
  so a pass re-solves the step with the latest fields. How many passes the
  scheme's order needs: "Order of accuracy in a time loop".

## How a field reference is compiled

Another variable's name evaluates to its slots (`Slot(:var, name, c, d)`,
02_sym.md): inputs of the pointwise functions, interpolated at quadrature
points from the nodal vector `field_<f>` — all components, blocked
`(c-1)·nnodes + n` — by the same gather + interpolation the own state uses
(`_e_fd_<f>_<c>`, `_q_…`, `_g_…`; on a boundary `_ef_…_bid_<b>`, `_fq_…`,
`_fg_…`). They are never differentiated: the Jacobian is only with respect to
the equation's unknown (a group's members).

So an equation whose Jacobian does not read its unknown is **linear in it**
(field-dependent coefficients only): one solve, no Newton, its
field-reading operator re-assembled every step. Otherwise it is solved by
Newton.

## Compilation

`build_schedule` produces a `ScheduleProgram`:

- `fields`: the variables, then the internal fields (group fields, the copies
  of segregated groups; `ctx.problem.internal`, set by `step_schedule`);
  `noutputs` counts the variables, the only fields written to `results/`.
  `field_components` gives any field's component count.
- one `:geometry` program — the mesh geometry every entry reads (volume
  Jacobians, physical gradients, quadrature coordinates, and per boundary
  with `ds` terms the face geometry), computed once;
- one `:init` program per variable and group field — the IC evaluated
  node-wise (a group's: its members');
- `items`: every other program — `:step` (equation with time levels, the
  usual time-stepping program; its `:init_solution` phase is never called,
  since the `:init` programs set the fields — wasted compile time, to remove),
  `:solve` (static or quasi-static: a static program whose `:assemble` runs
  every step; Newton warm-starts from the field), `:update` (node-wise
  program), `:monitor` and `:norm` (per-element — and, for `ds` terms,
  per-face — integrals reduced to one
  scalar, `IRVecSum`);
- `steps`: one step as item numbers and `SweepLoop`s (a segregated group:
  label, pass-count column, body, `max_iter`, `tol`, `atol`, `ChangeCheck`s);
- `monitors`: the monitors.csv columns, the monitors then the pass counts.

The entries are built like single programs; `share_mesh_geometry!` then
lifts the mesh-geometry nodes out of each entry's `:geometry` phase (which
keeps the entry's own setup: restriction maps, constant coefficient buffers,
constant Dirichlet values) and records the geometry buffers it reads as
shared inputs (`prog.info.shared`). The geometry program computes the union
(`_xq` and face gradients only if some entry needs them); entry kernels take
the shared buffers after the fields.

Each program lists the fields its kernels read (`prog.info.fields`); every
phase kernel takes them after its other inputs. The programs share one mesh
data set with node-level restriction maps; each program expands them for its
own component count in its `:geometry` phase (fem/dofmap.jl). Nodal
programs read a vector field's components through
gathers at their block offsets. Each program also carries
the scalar functions its kernels call (`prog.info.functions`); names are
unique per equation or entry (`pw_<var>_k`, `pw_<entry>_k`), so the schedule
emits the union of its programs' functions into one module
(`merged_functions`). Pointwise expressions are evaluated over slots
(`pointwise_value`), with coefficients inlined from their traced bodies.

## Backends

Both drivers write one step by walking `steps`: an item number becomes the
item's call, a `SweepLoop` a `while` loop around its body (nested groups
nest loops; nothing recurses at run time) that first takes the copies, then
runs the body, then the `:norm` calls and the stopping test, and finally stores
the pass count and logs a group that did not converge.

- **Julia:** each program is emitted into its own module `S<k>`
  (`src/S<k>.jl`, including the shared preamble), so phase functions and
  solver callables never clash. `main.jl` initialises the fields, runs every
  entry's one-time phases (the geometry program, `S1`, first), then the loop;
  prior outputs are kept as `S<k>__<name>`, fields as `field_<f>`, and an
  entry reads the shared geometry as `S1__<name>`. A copy is a binding
  (kernels return new arrays).
- **MLIR:** every program goes into ONE module under the prefix
  `<fname>_s<k>` (one iree-compile); shared helpers are emitted once. The C++
  driver uploads the common mesh inputs once, adds per-entry extras (face
  data, Dirichlet node lists), keeps one slot map per entry and one buffer per
  field, passes the geometry program's slots (entry 1) as the shared inputs,
  and checks solver status per call. A copy retains the field's buffer
  (`copy_field`).

Both write `results/<field>_step<k>.bin` for every variable (snapshots per
`store_trajectory` / `snapshot_every`, else the final state; a vector field
blocked by component) and a manifest listing them with their component
counts, which `finch_export` and `run_emitted_julia!` read.

## Verification

Suite: a staggered field read (in a volume term and, through a vector
field's component, in a `ds` term) reproduces the equivalent single-variable
problem to round-off; a vector-field schedule (both `update` forms, indexed
monitors, Newton with a field-reading nonlinear `ds` term) against its closed
form; a vector and a scalar coupled both ways, exact in Q2, as a monolithic
group, as one 3-component variable and by segregated passes (all to
round-off, pass count recorded), each solve built with its own settings (the
group's BiCGSTAB(2); CG, GMRES and a repeated entry's BiCGSTAB in the passes; the
default's `max_iter` kept); the pair a′ = −b, b = a under Crank–Nicolson (an
algebraic member) of order 2 as a group, the segregated passes converging to
the group's answer, and a `max_iter`-only group making exactly its passes;
the error cases and the back-read and unused-`nonlinear` warnings; an MLIR
schedule module with a CG and a BiCGSTAB kernel at their own tolerances, and a
method the target lacks. Goldens: Julia↔MLIR twins (CPU,
CUDA) of a staggered Joule-heating schedule, an x-periodic CDI run, a
vector-field schedule (backward Euler + Newton on a vector unknown, Dirichlet
per component), a monolithic Cahn–Hilliard group (BDF2 + Newton +
BiCGSTAB(4), the group's own settings) and a two-way Joule heating iterated to tolerance under
Crank–Nicolson (φ by BiCGSTAB through `with`, T by the default CG; pass counts
compared). Showcases: `mlir_cdi_periodic_2d` (mass, boundedness),
`mlir_rf_ablation_2d`, `mlir_thermoelastic_plate_2d`, `mlir_cahn_hilliard_2d`
(mass, energy decay) and `mlir_joule_heating_2d` (convergence every step,
falling power).

## Next

- Block preconditioners for groups and vector unknowns, as `preconditioner`
  values: point-block Jacobi (strong at-node coupling, e.g. stiff kinetics:
  22 iterations flat where Jacobi grew to 1863; little for Cahn–Hilliard or
  elasticity), then field-split and Schur (with FGMRES).
- Mixed orders in a group (Taylor–Hood): a function space per variable.
- Relaxation and a residual-based stopping test for `segregated`.
