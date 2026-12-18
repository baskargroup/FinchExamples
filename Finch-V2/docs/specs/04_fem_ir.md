# Modules: `ir`, `fem`

## Pipeline

```
WeakForm                         (sym/forms.jl: pointwise integrands per measure)
   │  build_fem_ir               (fem/build_ir.jl)    — or fem/schedule.jl for
   ▼                                                     update / monitor / init programs
IRProgram with FEM IRSpecials
   │  lower_fem_to_linalg        (ir/lower_fem_to_linalg.jl)
   ▼
IRProgram, portable primitives only — no IRSpecial
   │  generate(target, ctx, prog)
   ▼
Julia project (phase functions + main.jl)  /  MLIR module + C++ driver
```

## Program root: `IRProgram` / `IRPhase` (driver contract)

`src/ir/program.jl`:

```
IRProgram
  inputs           — shared kernel inputs (mesh / refel / maps / bdry)
  phases           — ordered IRPhase(name, schedule, outputs, body)
  solver_handles   — operator handles that get an emitted `solve_<h>` callable
  info             — ProgramInfo: variable, components, assembly shape, fields,
                     scalar functions (`ScalarFn`: pointwise values of slots —
                     integrand coefficients, initial / Dirichlet values,
                     updates, monitors), time (t0, dt, Nsteps, shift), output
  buffers, dims    — typed buffer declarations (see Buffers below)
```

Each phase becomes one emitted function / kernel per backend. Phase names
are a closed set — `:init_solution`, `:geometry`, `:assemble`,
`:step` — and `schedule ∈ {:once, :per_step}` tells the
driver (C++ for MLIR, `main.jl` for Julia) when to call it. The driver owns
the time loop, `t`, threading `u_curr` between steps, and all output; none
of those are IR nodes.

Hoisting follows from what a value reads (`_when`): `:once` (coordinates,
the normal, constants), `:time` (`t`), `:var` (fields, past levels) or `:iter`
(the unknown at the Newton iterate). `:geometry` exists in every program and
computes the volume and face geometry (and the cell size `cell_h[e]` when a
form reads `hK`, the metric `metric_phys[e, i, j, q]` when it reads `metric`),
the restriction maps and every
quadrature-point value fixed for the program (also `:time` ones when the
program has no time loop). A time-stepping program assembles its operator in
`:assemble` when nothing it reads changes, otherwise in `:step`.

**Buffers.** Every tensor a program reads or produces is declared in
`prog.buffers` (`BufferDecl`: element type, named and sized axes in Julia
order, zero-init, input or produced), filled by `declare_buffers!`
(src/ir/buffers.jl) at the end of `lower_fem_to_linalg`. Inputs come from
the shared data layout; produced tensors from their producing node
(`IRGenericLoop.eltype`, its output axes; `IRAlloc` buffers start zeroed).
The same pass checks every read: declared, visible (a kernel input, an
output of an earlier phase, or produced earlier in the phase; Newton
sub-bodies are scopes of their own) and indexed with its rank. Backends
take shapes and element types from the table.

**Reference interpreter.** `interpret(prog, ctx)` (src/ir/interpret.jl)
runs a lowered program in plain Julia — every node's semantics written once,
independent of both backends, with dense operators and a plain Newton loop —
and returns every buffer. Inputs come from `ctx` and must match their
declarations. The suite checks it against the Julia backend on static,
vector, time-stepping and Newton programs. Semantics worth stating: an
`IRGenericLoop` assigns (or, with `:accumulate`, adds) at each output point
the sum of its body over the reduction axes; `IRInsertBlock` adds its source
into the destination block.

`IRSolveOperator` lowers to a call of the emitted solver callable
(`solve_<handle>` in Julia, `@<fname>_solve_<handle>` in MLIR), shared by
the time stepper and the Newton loop.

## `ir` — IR node types (`src/ir/types.jl`)

```
# structural
IRRef  IRLit  IRSym  IRCall  IRIterOffset  IRBdryFaceCount   (values)
IRAlloc  IRReturn  IRComment                                 (statements)
IRSpecial                                    (FEM ops; gone after lowering)

# tensor primitives (`linalg.generic`-like; each produces a fresh tensor)
IRGenericLoop   out[out_axes] (=|+=) Σ_reduce_axes body, over explicit inputs
                (IRInput, read as IRArg(k)); body_bindings for indirect indices
IRGather        out[out_axes] = src[src_axes]   (indirect indices allowed)
IRInsertBlock   dst[offsets + i] += src[i]      (component sub-blocks)
IRFnCall        call of one of the program's scalar functions (a value)

# small dim-specialised FEM math
IRDetInvPerQpt  closed-form det(J) and J⁻ᵀ per qpt
IRFaceMetric    detJ_s, physical normal, optionally the physical face gradient

# vectors and solver verbs
IRVecAxpby  IRVecSum
IRAssembleOperator(handle, OperatorShape)   the operator (Ke_all + face tensors), Dirichlet baked in
IRAssembleRHS(b, RhsShape)
IRMatVecOperator  IRSolveOperator
IRNonlinearSolve  (Newton loop: jac_body, res_body, NonlinearConfig)
IRFactorise  IRLinearSolve                  (Julia backend internals)
```

FEM `IRSpecial`s, expanded by `lower_fem_to_linalg`:

| IRSpecial | Lowers to |
|---|---|
| `:geo_factors` | `IRGenericLoop` (J ← vNgrad ⊗ vc) + `IRDetInvPerQpt` |
| `:phys_grad` | 1–3 `IRGenericLoop`s (one per Qr/Qs/Qt) |
| `:phys_hess` | one `IRGenericLoop`: `hess_phys[e,a,b,i,q] = Σ_kl Jinv[e,k,a,q]·Jinv[e,l,b,q]·Qhess[k,l,q,i]` — exact on affine elements (the ∂J terms of non-affine ones are left out); only when a form reads second derivatives, which also makes `Qhess` a kernel input |
| `:compute_xq` | `IRGenericLoop` (xq ← vN ⊗ vc) |
| `:face_geometry` | per bid, batched over `:face_idx`: `IRGather` (vc) + `IRGenericLoop` (J_face) + `IRFaceMetric` (→ `detJ_s_bid_<b>`, `normal_phys_bid_<b>`, and `grad_phys_face_bid_<b>` when a `ds` term reads a gradient) + `IRGenericLoop` (→ `_xq_face_bid_<b>`) |

## `fem` — IR builders

Files: `src/fem/build_ir.jl`, `src/fem/schedule.jl`, `src/fem/dofmap.jl`,
`src/fem/runtime.jl`, `src/solvers/stepper_recipes.jl`.

`build_fem_ir(ctx, weak; schedule, prefix, options) -> IRProgram` (and
`build_group_ir` for a monolithic group, whose form `group_form` stacks the
members' discretized forms over one unknown, 17_schedules.md); both end in
`_build_program`:

1. **Time scheme** (`discretize_in_time`): with a time stepper a form with
   `Dt` is rewritten into the form of one step, in the new level u at
   t = t_{n+1}: `Dt(u)` → (u − old(u))/dt, `dt` → the step, `t` at level k →
   t − k·dt. Backward Euler keeps the new level; forward Euler moves the new
   level of every variable read and `t` to the start of the step. Crank–Nicolson, the
   θ-scheme and BDF2 are rewrites of the same kind (06_solvers.md); levels
   written with `old` stay where they are. Explicit Runge–Kutta is a stage
   scheme with its own builder (`_build_rk_program`: per stage, a residual
   assembly at the stage value and a mass solve). A hand-written step
   (`(u - old(u))*v/dt + …`, no `Dt`) is left as written, so it compiles to
   the same program as the matching scheme. `old(u)` is `u_curr`, the start
   of the step; older levels and other variables' past levels are `:step`
   inputs the driver keeps (`_hist_vec`, `ProgramInfo.history`).
2. **Linear or Newton**, by the Jacobian (`jacobian_entries`): linear iff no
   Jacobian coefficient reads u.

| | static (or quasi-static schedule entry) | time stepping |
|---|---|---|
| linear | `:geometry`, `:assemble` [operator from the Jacobian, RHS = −F(0), solve] | `:init_solution`, `:geometry`, `:assemble` [operator, if fixed], `:step` [operator if it changes, RHS (reads `u_curr`), solve] |
| Newton | `:geometry`, `:assemble` [initial guess (a schedule entry: its field), `IRNonlinearSolve`] | `:init_solution`, `:geometry`, `:step` [`IRNonlinearSolve` from `u_curr` (a schedule entry: its field)] |

Step schedules add nodal programs (`update`, ICs) and monitor programs
(`fem/schedule.jl`, docs/specs/17_schedules.md).

### Pointwise assembly

Every term of a residual or Jacobian is `FormEntry(c, tk, trc, trk, coef)`
(02_sym.md). Its coefficient becomes a quadrature-point value
(`_qpt_value!`): a literal, a direct slot read, or — anything else — a
**scalar function** of the slots it reads (`ScalarFn`, deduplicated per
program) evaluated into a buffer `<fn>_q[e, q]` (`<fn>_qf_bid_<b>[f, q]` on
a boundary). Buffers fixed for the program go to `:geometry`; the others are
filled in the body that reads them, after the slots they read are gathered
and interpolated (`_interp_ir`: `_e_<s>[e, i]`, `_q_<s>[e, q]`,
`_g_<s>[e, d, q]`, and `_h_<s>[e, a, b, q]` for second derivatives, for
`s` = `st<c>` the unknown, `o1st<c>` its past level,
`fd_<f>_<c>` a field; `_ef_ / _fq_ / _fg_…_bid_<b>` on faces). The
contraction is one kernel per (test component, trial component) block:

```
Ke_all__c_trc[e,i,j] = Σ_q w_q detJ[e,q] Σ_entries coef[e,q] · B_tk[i,q] · B_trk[j,q]
be_all__c[e,i]       = −Σ_q w_q detJ[e,q] Σ_entries coef[e,q] · B_tk[i,q]
IRInsertBlock → Ke_all / be_all (nel, D·Np[, D·Np]),  Ke_face_bid_<b> / be_face_bid_<b>
```

`B_0` is the basis value `Q[q,i]`, `B_k` its physical derivative
`grad_phys[e,k,i,q]`, `B_ab` (a trial basis only) `hess_phys[e,a,b,i,q]` (on a face `face_Q[q,i,lf]`,
`grad_phys_face_bid_<b>[f,k,i,q]`). The right-hand side carries the
b-convention sign: the assembled vector is −F.

### Boundary conditions

Only Dirichlet is a `BCKind`; it applies to one component
(`boundary(u, …)` on a vector declares one per component) and is eliminated
strongly by the operator verbs (`OperatorShape.dirichlet_bcs`: Julia
symmetric elimination keeping the diagonal; MLIR value/mask scatters).
Its values are an IR buffer, `dirichlet_values_bc_<i>` (one value per node
of the boundary), from the same nodal evaluation as initial values and
schedule `update`s: a number, an `f(x, y, z, t)` function, or an expression
string that may read other variables. Constant values are computed in
`:geometry`; values reading `t` or a field right before the first solve that
uses them (`_place_dirichlet_values!`). Initial values (the `:init_solution`
phase, and a static Newton solve's initial guess) use the same evaluation.
Natural conditions are `ds` terms, assembled like volume ones over the
boundary's faces: their Jacobian into `Ke_face_bid_<b>` (the operator),
their residual into `be_face_bid_<b>`. No `ds` term is the natural
`∂u/∂n = 0`.

Face integration uses the refel's face quadrature (`face_Q`, `face_Qr/s/t`,
`face_vN`, `face_vNgrad`, `face_normal_ref`) and `Grid.bdry_face_list`.
The surface Jacobian is `|det J| · ‖J⁻ᵀ n_ref‖` and the physical normal
`J⁻ᵀ n_ref / ‖…‖` (affinely mapped tensor-product elements). The physical
face gradient is built only for boundaries whose terms read a gradient;
1-D faces are points and have none.

A symmetry plane on a vector variable (`u·n = 0`) is a constraint, not a
natural condition: it needs Nitsche or an affine-constraint mechanism.

### Backend support

Both backends consume lowered programs — no `IRSpecial` — and share the
node vocabulary above. The Julia backend assembles sparse matrices from the
block tensors (`src/fem/runtime.jl`); the MLIR backend applies them
matrix-free with Krylov loops in the kernels
(docs/specs/14_mlir_batched_linalg.md).
