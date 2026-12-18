# Operator verbs — IR contract for assembly, matvec, solve

A small verb vocabulary covers static, time-stepping and Newton programs in
one IR contract; both backends implement each verb once.

## Shape structs

`OperatorShape` — an assembled operator handle: a form's Jacobian, from the
element and face matrices, with Dirichlet conditions baked in.

```julia
struct OperatorShape
    K_element_tensor::Symbol                     # :Ke_all (nel, D·Np, D·Np)
    K_face_tensors::Vector{Tuple{Int,Symbol}}    # (bid, Ke_face_bid_<b>) per boundary with ds terms
    dirichlet_bcs::Vector{Tuple{Int,Int,Int,Symbol}}   # (bc_index, bid, component, values buffer)
    config::LinearConfig                         # the entry's linear solver settings (IRSolveOperator)
    components::Int
    nnodes::Int
end
```

`RhsShape` — a right-hand side, −F assembled from `be_all` and the face
vectors:

```julia
struct RhsShape
    b_element_tensor::Union{Symbol,Nothing}      # :be_all (nel, D·Np)
    b_face_tensors::Vector{Tuple{Int,Symbol}}    # (bid, be_face_bid_<b>)
    components::Int
    nnodes::Int
end
```

## The verbs

```julia
IRAssembleOperator(handle, ::OperatorShape)   # the operator handle
IRAssembleRHS(b_out, ::RhsShape)              # global vector from element / face vectors
IRMatVecOperator(y_out, handle, x_in)         # y = A·x, zero at Dirichlet rows
IRSolveOperator(x_out, handle, b_in)          # x = A⁻¹·b, x[dirichlet] = prescribed values
```

`IRNonlinearSolve` composes them into an in-program Newton loop (assembly
verbs in its per-iteration bodies, the solver callable in homogeneous mode
for the δ-solve) — 16_nonlinear.md.

## Programs

Every program is a linear solve or a Newton solve of one form (04_fem_ir.md);
a time stepper rewrites the form into its per-step form first, so stepping
needs no verbs of its own.

Static linear:
```
… element / face assembly
IRAssembleOperator(:A_op, op_shape)
IRAssembleRHS(:b_global, rhs_shape)        # −F(0)
IRSolveOperator(:u_curr, :A_op, :b_global)
```

Time stepping, linear (e.g. backward Euler: operator M/dt + K, RHS
M·u_n/dt + b(t_{n+1})):
```
phase :assemble [once]     IRAssembleOperator(:A_op)        — when nothing it reads changes
phase :step [per_step]     (IRAssembleOperator(:A_op))      — otherwise
                           RHS assembly reading u_curr = old(u); IRAssembleRHS(:b_global)
                           IRSolveOperator(:u_next, :A_op, :b_global)
```

Time stepping, Newton: `:step` holds `IRNonlinearSolve(u_next, x0 = u_curr, …)`.

Explicit Runge–Kutta: `:assemble` holds one mass handle per distinct stage
time (`M_op_<k>`, same element matrices, Dirichlet values at that time);
`:step` assembles −M·u_n and each stage's −S(U_j) as RHS vectors, each with
its own faces, combines them with `IRVecAxpby` and solves for each stage value
and u_{n+1}. Each
handle's Dirichlet sets name their own values buffer
(`dirichlet_values_bc_<i>_at<k>`), so the MLIR solver callables of the
stage handles read different values.

## Backend implementations

### Julia

The operator handle carries the sparse matrix, its factor and the Dirichlet
metadata. `_lower_assemble_operator_julia` scatters `Ke_all` and the face
matrices into COO triplets, builds the sparse matrix, eliminates Dirichlet
rows and columns symmetrically keeping the assembled diagonal, canonicalises
the sign (`__finch_prepare_solve_matrix!`, 06_solvers.md) and factorises per
`config.method`. The solve writes the prescribed values into the RHS and
lifts the eliminated columns; the matvec is `mul!` plus zero at Dirichlet
rows; the RHS assembly scatters `be_all` and the face vectors into
`b_global`.

### MLIR

`IRAssembleOperator` → a precompute stage: restriction maps, Dirichlet
index and value sets, and the Jacobi diagonal recovered from `Ke[i,i]` (and
the face matrices). The handle is a tuple of tensors (element / face
matrices, maps, Dirichlet sets, diagonal). `IRMatVecOperator` → gather,
element matmul and CSR-transpose scatter-add, plus Dirichlet masking.
`IRSolveOperator` → a call of the emitted solver callable, the
preconditioned CG / BiCGSTAB `scf.while`. `IRAssembleRHS` → scatter-add of
`be_all` and the face vectors into a zeroed `b_global`.

## MLIR kernel split

One `func.func` per program phase:

```
func @<f>_init_solution(mesh, t) → tensor<Nb x f64>                       [once]
func @<f>_geometry(mesh, t) → (maps, detJ, grad_phys, fixed values, ...)  [once]
func @<f>_assemble(mesh, geo_slots..., t) → (slots...)                    [once]
func @<f>_step(step_slots..., u_prev, t) → u_next                         [per_step]
```

Each phase's declared outputs expand into an ordered tensor-slot list
(`_mlir_ts_return_slots`): operator handles fan out into their element /
face tensors, restriction maps, Dirichlet sets and Jacobi diagonal.
Producing kernels return the slots; consumers receive them as `%arg`s. The
C++ driver moves buffers between calls by slot name; the emitted schedule
(`_MlirTsPhasePlan`) says which kernel consumes and produces which names:

```cpp
u = call_init(t0);
call once-phases (geometry, assemble) at t0, popping outputs into the slot map;
for (int k = 1; k <= Nsteps; k++) {
    double t_eval = t + kTimeShift;      // = dt: the new time level
    u = call_step(step_args from the slot map, u, t_eval);
    t += dt;
    if (k % snapshot_every == 0 || k == Nsteps) write_snapshot(u, k);
}
```

Dirichlet values are IR buffers, `dirichlet_values_bc_<i>` (one value per
node of the condition's boundary), compiled like any pointwise expression —
they may read `t` and other variables. Constant ones are computed in
`:geometry`; the others right before the first solve that uses them. The
solver callable takes them as slot arguments.

## Snapshot export

The driver writes a `.pvd` collection and a `.bin` per snapshot, every
`ctx.config.snapshot_every` steps, with the same `manifest.json` shape as
the Julia trajectory writer, so `finch_export` post-processes either
backend's dump.

## What is computed where

| Object | :once | :per_step |
|---|---|---|
| restriction maps, geometry, fixed quadrature-point values | `:geometry` (every program) | — |
| operator | `:assemble` when nothing it reads changes | `:step` (reads `t`, a past level or a field) |
| RHS | `:assemble` (static programs) | `:step` |
| Dirichlet values | `:geometry` (constant) | before the solve (read `t` or a field) |
