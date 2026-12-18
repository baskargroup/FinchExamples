# Primitive-Lowering Pass (L3.5)

> **Status: design record.** Written for the tensor-IR iteration; several
> nodes it describes (`IRScatter`, `IRSparseAccumCOO`, `IRSparseFromCOO`,
> `IRExtern`, `IRVecZero`, `IRIf`, `IRLoop`, `IRAssign`, the COO / triplet
> ops) and the `lower_to_primitives` (L2 → L3) pass no longer exist —
> assembly goes
> through block tensors and the operator verbs, and initial / Dirichlet
> values through the pointwise compiler (`nodal_eval`). The current node
> vocabulary and pipeline are in `04_fem_ir.md`.

## Goal

After this pass, the IR contains **only** target-portable primitives:
loops + conditionals + foreach, named tensor contractions, gathers,
scatters, sparse COO build, linalg, three small FEM-math primitives
(det/inv per qpt, face cofactor, face-list iteration), and a named-
extern escape hatch for trajectory I/O. **No `IRSpecial` node is left
in the IR fed to backends.** Each backend implements ~25 dispatch cases
total — none of which embeds FEM-kernel math.

```
L1  WeakForm DSL                          (user)
 │   build_fem_ir
 ▼
L2  FEM IRSpecials (Class A) + Stepper IRSpecials (Class B)
 │   lower_to_primitives
 ▼
L3  FEM IRSpecials (Class A) + linalg primitives
 │   lower_fem_to_linalg          ← THIS PASS
 ▼
L3.5  primitive IR (loop · einsum · gather · scatter · COO · linalg ·
                    det_inv · face_metric · face_iter · extern)
 │   target codegen
 ▼
L4  Julia / C++ / MATLAB / CUDA / …
```

## Why

Before this pass, every backend hand-templated the same FEM kernels
(`:geo_factors`, `:phys_grad`, `:scatter_block`, the face BCs, …).
Adding a new target (CUDA, MATLAB) meant re-typing ~1k lines of
arithmetic, and a bug in one backend did not auto-propagate. Lowering
all FEM ops to a portable vocabulary fixes both. The Julia and C++
backends are now strict mirrors of each other — same IR vocabulary,
same dispatch table size.

## New IR nodes

### `IRGenericLoop`

Structured tensor-iteration op, modelled on MLIR's `linalg.generic`.
**All** FEM element-matrix accumulations — single-product contractions
(geometry, basis transforms) and multi-product fused kernel blocks
(`_emit_group_block!`) — flow through this one primitive.

```julia
struct IRGenericLoop <: IRNode
    out::Symbol
    out_axes::Vector{Symbol}           # parallel iteration axes
    axis_ranges::Dict{Symbol,Any}      # every axis → range/upper-bound IR value
                                       # reduction axes = keys \ out_axes
    body::Any                          # arbitrary IR expression evaluated per iteration
    op::Symbol                         # :assign | :accumulate
end
```

Semantics:

```
out[out_axes...]  (= | +=)  Σ_{reduce_axes}  body
```

`body` may be any expression built from `IRRef` / `IRCall` / `IRLit` /
`IRSym`. IRRefs in body use the same axis Symbols declared in
`axis_ranges`; the lowering substitutes the current loop variable
when emitting the inner-most expression.

Example — stiffness accumulation
`Ke[i, j] += qweights[q]·detJ[q]·cq[q]·grad_phys[d, i, q]·grad_phys[d, j, q]`:

```julia
IRGenericLoop(
    :Ke, [:i, :j],
    Dict(:i => :Np, :j => :Np, :q => :Nq, :d => :dim),
    IRCall(:*,
        IRRef(:qweights,  :q),
        IRRef(:detJ,      :q),
        IRRef(:cq,        :q),
        IRRef(:grad_phys, :d, :i, :q),
        IRRef(:grad_phys, :d, :j, :q)),
    :accumulate)
```

Example — fused multi-Term kernel block (sum of products):

```julia
IRGenericLoop(
    :Ke, [:i, :j],
    Dict(:i => :Np, :j => :Np, :q => :Nq),
    IRCall(:*, IRRef(:qweights, :q), IRRef(:detJ, :q),
        IRCall(:+,
            IRCall(:*, IRRef(:_cq_D_1, :q),
                       IRRef(:grad_phys, IRLit(1), :i, :q),
                       IRRef(:grad_phys, IRLit(1), :j, :q)),
            IRCall(:*, IRRef(:_cq_b_1, :q),
                       IRRef(:Q, :q, :i),
                       IRRef(:grad_phys, IRLit(1), :j, :q)),
            ...)),
    :accumulate)
```

Lowering: each backend emits `out_axes` outer loops, declares a scalar
accumulator, emits `reduce_axes` inner loops, evaluates `body` and
accumulates. The same code path handles both single-product and
sum-of-products bodies — the backend doesn't care about the body
shape, it just lowers the Expr tree using the existing IRRef / IRCall
machinery.

**Backend-agnostic targets**: an MLIR backend can map IRGenericLoop
directly to `linalg.generic` (out_axes → parallel iterators, reduce
axes → reduction iterators, body → inner region). A future CUDA
backend can pattern-match per-output-element kernels with tree
reduction. Reactant/XLA traces the body as straight-line HLO.

Slicing: a fixed IR value (e.g. `IRLit(1)`) inside an IRRef's `idx`
selects a slice. Used for face quadrature (`lf` from the surrounding
face loop) and for matched-axes basis evaluation (`grad_phys[1, i, q]`
fixes the first axis to direction 1).

### `IRGather`

Indirect read into a dense buffer.

```julia
struct IRGather <: IRNode
    dst::Symbol
    dst_axes::Vector{Symbol}
    src::Symbol
    src_axes::Vector{Any}             # Symbol (looped) or IR value (indirect index)
    axis_ranges::Dict{Symbol,Any}
end
```

Used for fetching vertex coordinates of an element:
`vc[d, v] = mesh_nodes[d, mesh_elements[v, e]]`.

### `IRScatter`

Indirect write into a dense buffer.

```julia
struct IRScatter <: IRNode
    dst::Symbol
    src::Symbol
    src_axes::Vector{Symbol}
    address::Any                      # IR expression giving the destination index
    axis_ranges::Dict{Symbol,Any}
    op::Symbol                         # :assign | :add
    atomic::Bool                       # true → CUDA atomicAdd / Threads.@atomic
end
```

Used for element-to-global residual scatter:
`b_global[loc2glb[i,e] - 1] += be[i]`.

### `IRSparseAccumCOO`

Element-matrix block scatter into COO triplets, with optional Dirichlet
mask. This is the *only* sparse assembly primitive backends see; the
mask check folds strong-Dirichlet handling into assembly time instead of
post-processing.

```julia
struct IRSparseAccumCOO <: IRNode
    rows::Symbol                       # COO row-id push buffer
    cols::Symbol                       # COO col-id push buffer
    vals::Symbol                       # COO val push buffer
    block::Symbol                      # element-local Np × Np buffer (Ke)
    row_index::Any                     # IR expr in (:i, :e) giving global row (1-based)
    col_index::Any                     # IR expr in (:j, :e) giving global col (1-based)
    Ni::Any                            # row count (Np)
    Nj::Any                            # col count (Np)
    mask::Union{Nothing,Symbol}        # is_dirichlet array; skip pushes where mask[row-1]
end
```

### `IRSparseFromCOO`

Convert COO triplets into a backend-native sparse matrix. After this the
matrix participates in `IRMatVec`, `IRFactorise`, etc.

```julia
struct IRSparseFromCOO <: IRNode
    out::Symbol                        # sparse matrix name
    rows::Symbol                       # COO buffers
    cols::Symbol
    vals::Symbol
    nrows::Any
    ncols::Any
end
```

### `IRCoefEval`

Evaluate a user-defined coefficient (or BC / IC value) at a point. This
is a **pure value-producing node**, semantically identical to `IRCall`
or `IRRef`: it appears wherever a value is expected — inside `IRCall.args`,
as `IRGenericLoop.body`, as the RHS of `IRAssign`, etc. It is **not** a
statement.

Assignment, multiplication, accumulation, etc. are the responsibility
of the surrounding IR node (`IRAssign`, `IRAccum`, `IRGenericLoop`,
`IRCall`). For example:

* per-qpt scalar helper (`_build_helper_eval`):
  `IRGenericLoop(:_cq_<name>_<comp>, [:e, :q], …, IRCoefEval(:<name>, xq_args), :assign)`
* per-face-qpt h (`:apply_neumann`):
  `IRGenericLoop(:cq_face, [:q], …, IRCoefEval(:bc_face_value_<i>_h, …), :assign)`
* per-(node,component) IC (`:init_solution`):
  `IRLoop(:n) { IRLoop(:c) { IRAssign(IRRef(:u_curr, linear_addr), IRCoefEval(:ic_value_<var>, [:n, :c], …)) } }`

```julia
struct IRCoefEval <: IRNode
    coef::Symbol                       # deterministic call-site name
    args::Vector{Any}                  # (x, y, z, t) or (n, c)
    info::Dict{Symbol,Any}             # :kind plus kind-specific lookup keys
end
```

A constant coefficient is folded at lowering time into a literal scale
factor; it does **not** become an `IRCoefEval`. Backends never walk the
IR to discover which coefficient / BC helpers to emit — the preamble is
generated directly from `ctx.problem.{coefficients, bcs, initial}`, and
both call-site and preamble derive the function name from the same
source, so they can never disagree.

### `IRExtern`

Backend-pluggable opcode for things that don't lower cleanly: trajectory
I/O, final-solution export, MPI primitives. Each backend chooses what to
emit. Targets that don't support an opcode emit a comment.

```julia
struct IRExtern <: IRNode
    op::Symbol                         # :init_trajectory_writer, :write_vtu, …
    args::Vector{Any}
    info::Dict{Symbol,Any}
end
```

### `IRIf`

Conditional, used by lowering passes when no other node fits.

```julia
struct IRIf <: IRNode
    cond::Any
    then_body::Vector{IRNode}
    else_body::Vector{IRNode}
end
```

## Class-A IRSpecial → primitive expansions

For each existing IRSpecial, the lowering pass emits the listed primitive
sequence. **No backend sees these IRSpecials after L3.5.**

### `:geo_factors`

1. `IRGenericLoop` Jacobian per quadrature point:
   `_J_local[i, k, q] = vNgrad[k, q, v] · vc[i, v]`  (reduce over `v`).
2. `IRDetInvPerQpt(_J_local → detJ, Jinv)` — dim-specialised closed-form
   det + J⁻ᵀ per qpt. Kept as an IR primitive (not decomposed further)
   because the 1×1 / 2×2 / 3×3 formulas are small and dim-specific.

The element vertex-coord fetch `vc[d, v] = mesh_nodes[d, mesh_elements[v, e]]`
is emitted by `build_fem_ir` itself as a single `IRGather` — same primitive
the face-setup path uses for `e_face`-based gathers — so the lowering
doesn't need to re-emit it.

### `:phys_grad`

`grad_phys[d, i, q] = Σ_k Jinv[k, d, q] · Q*_k[q, i]` where `Q*_1 = Qr`,
`Q*_2 = Qs`, `Q*_3 = Qt`. `dim` is known at IR-build time
(`ctx.refels[1].dim`), so the lowering emits **1, 2, or 3 IRGenericLoops**
(one per `k`, first one with `:assign`, subsequent ones with
`:accumulate`). No runtime dim guards in the emitted code.

### Quadrature-point scalar helpers (no IRSpecial)

Scalar-helper evaluation is **not** an IRSpecial — `build_ir.jl` emits
the loops directly (`_build_helper_eval`), one per helper in the plan
built by `_collect_qpt_helpers`. `:compute_xq` runs upstream and
populates `_xq[e, d, q]`.

```
for (e, q):
    _cq_<name>_<comp>[e, q] = coef_<name>_<comp>(_xq[e,1,q], _xq[e,2,q], _xq[e,3,q], t)
    <nlstate_k>_q[e, q]     = nlstate_k(_q_st1[e,q], _g_st1[e,d,q]…, _cq_κ_1[e,q]…)
```

Buffers are **per helper**, not per coefficient *product*: a coefficient
read by five Terms is evaluated once, and each Term multiplies in one
buffer ref per coefficient factor. Dimensions the problem doesn't have
are passed as `IRLit(0.0)` rather than read from a padded `_xq`, so
`_xq` keeps its natural `(dim × Nq)` shape.

The `IRGenericLoop` carries `op = :assign`, `out_axes = [:e, :q]`.
Backend value-side `_lj(IRCoefEval)` renders the embedded calls; no
statement-level `IRCoefEval` is emitted.

Which phase a helper lands in follows from what it reads
(`_route_helpers`): a helper that reads the Newton iterate, or reads `t`
in a program with a time loop, is re-evaluated inside that loop;
everything else hoists into `:geometry` and is evaluated once.

### Fused kernel block (no `:accum_*` IRSpecials)

After the symbolic-flow refactor (iter 2g) and the Axis-A fusion pass
(iter 2i.1), `build_fem_ir::_emit_group_block!` emits **one fused
(q, i, j) loop nest per scatter block**. All Terms targeting the same
`(test_comp, trial_comp)` block contribute to a single local scalar
`__acc`, then `Ke[i, j] += wdetJ_q * __acc` (or `be[i] += …` for
sources). For each Term in the block:

- Bilinear (`has_trial(t)`):
  `__acc += scale · Π_k _cq_<name_k>_<comp_k>[e, q] · basis(test_atom)[…, i, …] · basis(trial_atom)[…, j, …]`
- Source-only: same shape, sign-flipped by Finch's sums-to-zero
  convention (`scale ← -t.scale`), no trial-basis factor.

`basis(atom)` picks the reference-basis array from the atom's `deriv`
multi-index:
- `deriv = []` → `Q[q, axis_var]`
- `deriv = [k]` → `grad_phys[k, axis_var, q]`

The implementation in `build_ir.jl::_basis_factor_expr` is one
function. Coefficient evaluation is **not** per-Term: each unique
`(coef_name, component)` pair gets one `_cq_<name>_<comp>[Nel × Nq]`
buffer, filled once before all kernel blocks. So
`lower_fem_to_linalg` doesn't see per-Term accumulators at all — the
fused loop nest is already there from `build_ir.jl`.

### `:scatter_block`

For terms with a trial side (`has_trial=true`):
`IRSparseAccumCOO(K_rows, K_cols, K_vals, …, row_index=(tc-1)*nnodes + loc2glb[i,e],
col_index=(trc-1)*nnodes + loc2glb[j,e], val_index=Ke[i,j])`. For
mass-matrix targets, the rows/cols/vals buffers are M_rows/cols/vals.

For all terms, an `IRScatter` for `be` → `b_global` at row offset
`(tc - 1) * nnodes`. The Dirichlet mask is **not** applied at scatter
time — the row-zero scan happens post-assembly (see below).

### `:make_sparse_K_uniform` / `:make_sparse_M_uniform`

A single `IRSparseFromCOO(K, K_rows, K_cols, K_vals, D·nnodes, D·nnodes)`.

### `:apply_strong_dirichlet`

Two L3.5 primitives:

1. `IRApplyDirichletRowsMat(:K, bdry_nodes, D, :nnodes)` — kept as an L3
   primitive. Each backend implements the small row-zero scan
   (`__finch_prepare_solve_matrix!` in Julia; `finch_apply_dirichlet_rows`
   in C++). Future "filtered COO at assembly time" optimisation would
   only apply to static problems, so we kept the row-scan for uniformity
   with the time-stepping path.
2. `IRForeach(:n, bdry_nodes, [IRLoop(:c, 1, D, [IRAssign(IRRef(:b_global, addr), IRCoefEval(...))])])`
   for the rhs write — `b_global[row] = bc_value_fn(n, c, grid)` per
   (n, c) pair. The destination address is linearised
   (`(c-1)*nnodes + n`) and `IRForeach` walks a runtime-sparse boundary
   list, so this stays on plain `IRLoop` / `IRForeach` (rather than
   `IRGenericLoop`). The `IRCoefEval` is just the RHS value; the
   `IRAssign` wrapping it owns the placement.

### `:apply_neumann`

For the given `bid`:

```
IRFaceListIterate(bid, :e_face, :lf):
    IRGather        vertex_coords[d, v] = mesh_nodes[d, mesh_elements[v, e_face]]
    IRGenericLoop   _J_face[i, k, q] = face_vNgrad[k, q, v, lf] · vertex_coords[i, v]
    IRFaceMetric(_J_face, face_normal_ref, lf → detJ_s, normal_phys)
    IRGenericLoop   _xq_face[d, q]  = face_vN[q, v, lf] · vertex_coords[d, v]
    IRGenericLoop   cq_face[q]      = bc_face_value_<bc>_h(_xq_face[1..3,q], t)
                                       # body is expression-form IRCoefEval
    IRFill          be_face 0
    IRGenericLoop   be_face[i] += face_qweights[q] · detJ_s[q] · cq_face[q]
                                · face_Q[q, i, lf] · (-1)
    IRScatter       b_global[loc2glb[i, e_face]] += be_face[i]
```

### `:apply_robin`

Same `IRFaceListIterate` shell as Neumann, plus three coefficient evals
(α/β/γ at face qpts) as separate `IRGenericLoop`s, then the ratio
computations as pure-scalar `IRGenericLoop`s:

```
IRGenericLoop   _alpha_face[q] = bc_face_value_<bc>_alpha(_xq_face[1..3,q], t)
IRGenericLoop   _beta_face[q]  = bc_face_value_<bc>_beta (_xq_face[1..3,q], t)
IRGenericLoop   _gamma_face[q] = bc_face_value_<bc>_gamma(_xq_face[1..3,q], t)

# Face mass:  cq = -α/β;  Ke_face += w·detJ_s·cq · face_Q·face_Q
IRGenericLoop   cq_face[q] = (-1.0 · _alpha_face[q]) / _beta_face[q]
IRFill          Ke_face 0
IRGenericLoop   Ke_face[i,j] += face_qweights[q] · detJ_s[q] · cq_face[q]
                              · face_Q[q,i,lf] · face_Q[q,j,lf]
IRSparseAccumCOO push (loc2glb[i,e_face], loc2glb[j,e_face], Ke_face[i,j])

# Face source:  cq = +γ/β;  be_face += w·detJ_s·cq · face_Q · (-1)
IRGenericLoop   cq_face[q] = _gamma_face[q] / _beta_face[q]
IRFill          be_face 0
IRGenericLoop   be_face[i] += face_qweights[q] · detJ_s[q] · cq_face[q]
                            · face_Q[q,i,lf] · (-1)
IRScatter       b_global[loc2glb[i, e_face]] += be_face[i]
```

The face-side scratch buffers (`_J_face`, `_xq_face`, `_alpha_face`,
`_beta_face`, `_gamma_face`, plus the existing `Ke_face` / `be_face` /
`cq_face` / `detJ_s` / `normal_phys`) are allocated once by
`_emit_face_scratch!` in `build_ir.jl` when any face BC is declared.

### `:init_solution`

`IRAlloc(:u_curr, Float64, [D · nnodes])` followed by:

* No declared IC → `IRVecZero(:u_curr)`.
* Otherwise → `IRLoop(:n)` over nodes containing `IRLoop(:c)` over
  components, each wrapping
  `IRAssign(IRRef(:u_curr, linear_addr), IRCoefEval(:ic_value_<var>, [:n, :c], …))`.
  Same rationale as the strong-Dirichlet RHS write: linearised
  destination address doesn't fit `IRGenericLoop`'s flat output
  indexing.

### `:init_trajectory_writer`, `:capture_ic_frame`,
### `:maybe_write_step_frame`, `:finalize_trajectory_writer`,
### `:scatter_solution_to_var`

All wrapped as `IRExtern(:opcode, args, info)`. The Julia backend
implements each (open / capture / flush / close + final-state copy);
the C++ backend currently emits a `// TODO` comment.

## Mixed-element handling

Mixed-element meshes have multiple refels. The Class-A IRSpecials today
emit *per-kind* assembly loops via `IRLoop(:e)` driven by
`ctx.grid.elem_refel`. The lowering pass preserves this: for each kind,
emit a `IRLoop` over elements of that kind whose body uses that kind's
`Np`, `Nq`, `Nv`, `Q`, `Qr/Qs/Qt`, `vN`, `vNgrad` constants. The IR
emitter resolves these to the right loader-struct field per kind:

* Julia: per-kind refel object held in `ctx.refels[k]`.
* C++: `load_refel(dir, k)` returns the right one, captured per kind.

`IRGenericLoop` shape resolution happens at codegen time inside the per-kind
loop scope, so axis sizes (`Np`, `Nq`, …) bind to the active refel.

## Multiphysics planning

Multi-variable systems require:
* A `:var` axis on `IRRef` referring to which variable a buffer belongs
  to. Buffers themselves stay component-major-then-node-major.
* Block-coupled assembly: per (var1, var2) block, `IRSparseAccumCOO` to
  the global `K` with `row_index` / `col_index` adjusted by the variable
  base offsets. The current primitive vocabulary covers this with no new
  node types — only the lowering pass needs to compute the right offsets
  from `ctx.problem.variables`.

Monolithic multi-variable assembly is **not implemented**: each program
still solves one variable. Several variables run as a staggered step
schedule (`17_schedules.md`), each equation reading the others as known
fields. The vocabulary is forward-compatible with block assembly.

## Performance preservation

The element-matrix accumulators today rely on `@inbounds` (Julia) and
`-O2` loop unrolling (C++). Two policies keep parity:

* `IRLoop` carries `pragma::Symbol`. The lowering pass emits `:simd`
  on the innermost reduction axis and `:none` elsewhere; the Julia
  emitter translates this to `@inbounds @simd`.
* `IRGenericLoop` lowering generates loops in the canonical order
  `out_axes → reduce_axes`, putting the slowest-varying axis outermost.
  Backends choose memory-friendly orderings within that constraint.

## Worked example — Poisson 2D, single element-kind

After the iter-2g symbolic refactor, `grad(u)·grad(v)` in 2-D expands at
**parse time** into two Terms: `D₁u·D₁v` and `D₂u·D₂v` (one per
directional partial). The `-f·v` term becomes one source Term. So the
L2 IR for one element looks like:

```
fetch vc                                                # IRLoop + IRAssign
:geo_factors
:phys_grad
:compute_xq

# Scalar helpers, once per element, before every kernel block
IRGenericLoop  _cq_f_1[e,q] = coef_f_1(_xq[e,1,q], _xq[e,2,q], 0.0, t)

# Source block: -f·v
fill be 0
IRGenericLoop  be[i] += qweights·detJ · (-1)·_cq_f_1[e,q]·Q[q,i]
:scatter_block info=Dict(:has_trial=>false)

# Stiffness block: both -D₁u·D₁v and -D₂u·D₂v fuse into one loop nest
fill Ke 0
IRGenericLoop  Ke[i,j] += qweights·detJ ·
                 ((-1)·grad_phys[1,i,q]·grad_phys[1,j,q] +
                  (-1)·grad_phys[2,i,q]·grad_phys[2,j,q])
:scatter_block info=Dict(:has_trial=>true)

… (over all elements)
:make_sparse_K_uniform
:apply_strong_dirichlet × n_bids
```

L3.5 (after `lower_fem_to_linalg`), per element:

```
fetch vc                                                # IRLoop + IRAssign
IRGenericLoop  _J_local[i,k,q] = vNgrad[k,q,v] · vc[i,v]
IRDetInvPerQpt(_J_local → detJ, Jinv)
IRGenericLoop  grad_phys[d,i,q]  = Jinv[1,d,q] · Qr[q,i]    (:assign)
IRGenericLoop  grad_phys[d,i,q] += Jinv[2,d,q] · Qs[q,i]    (:accumulate; dim≥2)
IRGenericLoop  _xq[d,q] = vN[q,v] · vc[d,v]
# … (per-Term blocks unchanged from the L2 example above) …
… element loop ends …
IRSparseFromCOO K ← (K_rows, K_cols, K_vals)
IRApplyDirichletRowsMat(K, bdry_nodes_bid1, D, nnodes)
IRForeach n in bdry_nodes_bid1:  IRLoop c in 1:D:
    b_global[(c-1)·nnodes + n] = IRCoefEval(:bc_value_dirichlet_1, n, c)
… (per bid) …
```

Then the existing L3 linalg primitives (`IRFactorise`, `IRLinearSolve`,
…) finish the solve.

## Backend dispatch table size

Before this pass: per backend, ~13 Class-A `IRSpecial` cases × ~50 LOC
each (hand-written nested loops) ≈ 650 LOC of FEM kernels.

After this pass: per backend, the new primitives expand mechanically.
`IRGenericLoop` emits nested loops, `IRGather` / `IRScatter` emit indirect
indexing, `IRSparseAccumCOO` / `IRSparseFromCOO` emit COO build,
`IRCoefEval` emits a function call, `IRForeach` / `IRIf` emit control
flow. Only `IRDetInvPerQpt`, `IRFaceMetric`, and `IRFaceListIterate`
contain backend-specific math (closed-form det/inv/cofactor over dim ∈
{1, 2, 3} plus a 2-int paired loop) — together ~150 LOC per backend.

A new backend (CUDA, MATLAB, MLIR) implements ~25 dispatch cases. None
of them embed FEM math beyond the three small primitives above.

## What's NOT in scope this iter

* **Multi-variable block assembly** — planned. The L3.5 vocabulary
  supports it: `IRSparseAccumCOO.row_index` / `col_index` are arbitrary
  IR expressions, so adding (var1, var2) block offsets is a lowering-
  pass change, not a vocabulary change.
* **Adjoint / sensitivity passes** — out of scope.
* **In-IR loop fusion / reordering** — backends generate the canonical
  nest; backend-side compilers (LLVM, Julia, etc.) handle fusion.
* **MLIR / CUDA backends** — out of scope, but the L3.5 IR is shaped to
  map cleanly. `IRGenericLoop` ≈ `linalg.generic`; `IRScatter.atomic` ≈
  `atomicAdd`.
* **Filtered-COO Dirichlet** (skip element triplets at assembly time;
  push identity triplets later) — considered. Works cleanly for static
  problems but breaks the time-stepping path (`A = M + dt·K` would get
  `1 + dt` on Dirichlet diagonals). Kept `IRApplyDirichletRowsMat` for
  uniformity.

## Roadmap

See iter 2e in `docs/specs/99_roadmap.md`.
