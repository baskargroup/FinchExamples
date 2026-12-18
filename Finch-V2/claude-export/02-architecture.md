# 02 — Architecture: analyze → plan → emit

The one-sentence design: **user declarations are traced into exact
facts; a planner turns facts into a phase-structured program; backends
translate phases 1:1 into kernels and render a driver from the
schedule.** Nothing downstream ever re-discovers structure by scanning
bodies, and nothing is decided by codegen.

## Pipeline walk-through

```
user script (examples/*.jl)
  │  init_finch / domain / mesh / function_space / variable / test_symbol
  │  boundary / initial / coefficient / time_interval / time_stepper / weak_form
  ▼
symbolic tracing (src/sym/func_trace.jl)              [at declaration time]
  │  every Number-or-(x,y,z,t)->Real payload traced with Symbolics.jl;
  │  helper-function stacks inlined; branching via ifelse only
  ▼
weak_form(u, str)  →  parse_weak_form (src/sym/forms.jl)
  │  evaluated over slots into f0/f1 per measure (pointwise integrands)
  ▼
solve(u)  →  build_fem_ir (src/fem/build_ir.jl)
  │  discretize_in_time: the scheme rewrites the form into one step's form
  │  jacobian_entries: linear (one solve) or Newton
  │  pointwise assembly: scalar functions → qpt buffers → block contractions
  ▼
lowering passes (src/ir/)                              [per phase body]
  │  expand_to_primitives, lower_fem_to_linalg → batched L3.5 IR
  ▼
codegen
  │  julia_target.jl  → per-phase Julia functions + main.jl driver
  │  mlir_target.jl   → per-phase func.func kernels + C++ driver + build.sh
  ▼
run
     Julia: Finch.run_emitted_julia!(ctx.target, u)
     MLIR:  bash output/<ex>/build.sh && bash output/<ex>/run.sh
```

## The IR root: `IRProgram` (src/ir/program.jl)

```
IRProgram(name, inputs, phases, solver_handles, info::ProgramInfo)   # + buffers, dims
IRPhase(name, schedule, outputs, body)
```

- Phase names are a **closed, validated set** — constants
  `PHASE_INIT_SOLUTION, PHASE_GEOMETRY, PHASE_ASSEMBLE,
  PHASE_STEP` (tuple `PHASE_NAMES`), schedules
  `SCHEDULE_ONCE / SCHEDULE_PER_STEP`. The `IRPhase` constructor rejects
  anything else. **This is the only place phase names are defined** —
  a user-requested invariant; never reintroduce scattered literals.
- Helpers: `program_phase(prog, name)` (nothing if absent),
  `has_time_stepping(prog)` (`prog.info.time !== nothing`),
  `prior_outputs(prog, name)`.
- `ProgramInfo` (typed): `var`, `components`, `shape`
  (AssemblyShape), `fields`, `functions::Vector{ScalarFn}` (pointwise
  functions of slots — integrand coefficients, Dirichlet, IC, updates,
  monitors; backends emit preambles from these), `time::TimeInfo(t0, dt,
  Nsteps, shift)`, `output::OutputInfo`. No weak form, recipe or context
  reach the backends. MLIR emission state (kernel
  schedule, @step args, solver callables) lives in the `_MlirEmitter`.
- **The driver owns**: the time loop, `t` advance, `u_curr` threading,
  snapshots/trajectory, final export. None of these are IR nodes —
  `IRLoop(:ti)`, `IRAdvanceTime`, and the trajectory externs were
  deliberately retired.

## Building a program (src/fem/build_ir.jl)

- **Forms** (02_sym.md in docs/specs): a weak form is a Symbolics value per
  measure — the coefficients `f0[c]`, `f1[c,k]` of the test function — over
  typed slots (`Slot`: test, var with derivative / Dt / level, coord, time,
  normal, dt). The Jacobian is `jacobian_entries` (differentiate in the
  unknown's level-0 slots). No monomials, no placeholders.
- **Time schemes are form rewrites** (`discretize_in_time`): BE `Dt(u)` →
  (u − old(u))/dt; FE also moves u and t to the old level. `t` in a step is
  always t_{n+1} (`TimeInfo.shift = dt`). CN / θ / BDF2 are rewrites too.
  A hand-written step with `old(u)`, `old(u, k)` is the same form. Older
  levels are `:step` inputs `hist_<f>_<k>` the drivers keep as rings
  (`ProgramInfo.history`). Explicit RK (`STEP_RK`, tableau) is a stage
  scheme: `_build_rk_program` solves for stage values with one mass handle
  per stage time (each carrying its own Dirichlet values buffer).
- **Two builders**: `_build_linear_program` (operator = Jacobian, RHS =
  −F(0)) and `_build_newton_program`, each static or per step. A
  field-dependent or lagged form is linear.
- **Pointwise assembly**: each term coefficient becomes a literal, a direct
  slot read, or a `ScalarFn` filled into a qpt buffer (`<fn>_q[e,q]`,
  `<fn>_qf_bid_<b>`), hoisted to `:geometry` when fixed for the program
  (`_when`: once / time / var / iter). One contraction kernel per (test,
  trial) component block into `Ke_all` / `be_all` and face tensors.
- Recipes (`solvers/stepper_recipes.jl`) are just (dt, Nsteps) plus the
  scheme's type.

**Boundary conditions split two ways, and only one of them is a "BC".**
Essential (Dirichlet) conditions constrain the solution space and are
eliminated from the system. Everything natural — Neumann, Robin, traction,
pressure, radiative — is a weak-form term under a boundary measure `ds(bid)`,
so it flows through the same evaluation and the same assembly machinery as a
volume term. `AssemblyShape`'s `face_K_bids` / `face_b_bids` come from the
integrals (Jacobian / residual entries), never from a kind enum. `normal` is
a slot reading `normal_phys_bid_<b>`.

The practical consequence: adding a new natural BC is a line of user weak
form, not a new enum value plus two backend lowerings. The practical limit:
`ds` covers natural conditions completely, Dirichlet covers DOF-aligned
essential ones, and neither covers non-DOF-aligned CONSTRAINTS (`u·n = 0`
slip, periodic, contact) — those need Nitsche or an affine-constraint
mechanism. Don't let a future design assume `ds` is universal.

**Every operator handle is solved** (`A_op`, `J_op`), so the Julia backend
eliminates Dirichlet DOFs *symmetrically* — deleting the columns, not just
the rows — and no matvec ever reads a matrix that had columns removed. If a
future scheme both matvecs and solves one handle, the elimination has to be
split off into its own matrix. See `docs/specs/06_solvers.md` for the
elimination itself (DIAG_KEEP + sign canonicalisation).

- Several variables: another variable's name evaluates to its slots
  (never differentiated). `build_schedule` (fem/schedule.jl) turns
  `step_schedule` entries into one `IRProgram` each (`ScheduleProgram`); the
  drivers in `codegen/schedule_julia.jl` / `schedule_mlir.jl` sequence them.
  Every phase kernel takes the fields it reads (`prog.info.fields`) after its
  other inputs. Full design: `docs/specs/17_schedules.md`.

## Julia backend (src/codegen/julia_target.jl)

- One function per phase; args = `prog.inputs + prior_outputs(phase) +
  field_<f>... + t` (`_phase_args`).
- `_julia_main_schedule_block` renders the driver: `:once` phases at
  `t0`; loop does `t_eval = t + shift` (= dt), calls
  `:per_step` phases (threading per-step outputs via `step_acc`), then
  `u_curr = u_next; t += dt`, snapshot cadence, trajectory writers
  (`__finch_*_trajectory_writer` in `src/output/vtk.jl`) driver-side.
- `solve_<handle>(handle, b, grid_bdry_nodes, grid_nodes, nnodes, t)` —
  evaluates t-dep Dirichlet at `t` inside the callable.

Static programs share the SAME phase pipeline (geometry → assemble),
just without `:init_solution` / `:step` — there is no separate static
code path in the planner or either backend.

## MLIR backend — see `03-mlir-backend-and-iree.md` (it deserves its own file).

## Sign conventions users must know (bit us once)

Finch's weak form is residual form ("sums to zero"). For the heat form
`Dt(u)*v + κ*grad(u)*grad(v)`, IBP puts `+κ ∂u/∂n v` on the boundary, so
**Neumann/Robin payloads carry a −κ factor**: heat INflow needs a
negative Neumann payload; a stabilizing Robin absorption needs negative
alpha. For Poisson written `-grad(u)*grad(v) - f*v` the payload is the
physical `∂u/∂n` directly. Documented in `examples/heat_2d_mixed_bc.jl`
(long note) and referenced from the river/orbiting examples. Getting
this wrong makes A non-SPD → CG silently returns garbage (field blows up
~700×) — that exact failure happened once.
