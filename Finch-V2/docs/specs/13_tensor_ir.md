# Tensor-mode IR (iter 2l)

> **Status: design record.** Written for the tensor-IR iteration; several
> nodes it describes (`IRScatter`, `IRSparseAccumCOO`, `IRSparseFromCOO`,
> `IRExtern`, `IRVecZero`, `IRIf`, the COO / triplet ops) and the
> `lower_to_primitives` (L2 → L3) pass no longer exist — assembly goes
> through block tensors and the operator verbs. The current node
> vocabulary and pipeline are in `04_fem_ir.md`.

## Why

Today's IR is memref-style: ops mutate named buffers in place
(`IRGenericLoop(:Ke, ...)` writes to `Ke`; `IRSparseAccumCOO` pushes to
growing `K_rows`/`cols`/`vals`; `IRScatter` writes into `b_global`).
This is fine for serial Julia + C++, but blocks CUDA / MLIR / future
parallel backends because:

1. **Aliasing is structural.** Two iterations of the e-loop touching
   the same `Ke` is a data race. Today nothing in the IR says they
   *don't*.
2. **Storage decisions are baked in.** Hoisting scratch outside the
   e-loop is a serial optimisation. GPU wants shared / register
   memory per block; threaded CPU wants per-thread scratch. The IR
   doesn't carry the information to make these decisions.
3. **Atomic / partition policy is implicit.** Scatter into globals
   needs atomic on GPU, partitioned writes on CPU threads, plain
   writes serially. Today it's all "plain writes."
4. **Sparse accumulation is push-based.** `IRSparseAccumCOO` pushes
   into a growing `Vector`, which (a) needs atomic counters under
   parallelism and (b) hides the fact that triplet count is known
   statically (`nel × Np²`).

The fix is to move the IR toward **SSA / tensor semantics**: ops
produce *fresh* tensor values (named, single-assignment); a
bufferization pass per backend decides physical storage at lowering
time. Parallelism correctness becomes structural (no aliasing → no
race); atomic / partition is inferred from context; scratch
allocation is a bufferizer decision, not an IR encoding.

The hybrid we adopt: **tensor-mode for element-local computation,
memref-mode at the scatter boundary into globals.** Three ops stay
fundamentally memref / side-effecting: `IRFactorise` (stateful
library object), `IRApplyDirichletRowsMat` (sparse-matrix row
replacement), and trajectory I/O `IRExtern`s.

## Vocabulary

| Term | Meaning |
|---|---|
| **Tensor value** | An SSA-named value produced by exactly one op. Read-only after construction. Backends decide its physical storage. |
| **Memref / buffer** | A named mutable buffer with explicit allocation. Lives for a declared scope (kernel / iteration). |
| **Bufferization pass** | Per-backend lowering step that walks the IR, decides physical storage for tensor values, and emits code that reuses buffers where safe. |
| **Scatter boundary** | The IR point where tensor values are written into globals (`IRScatter`, `IRWriteTriplets`). Atomic / partition policy chosen here by the bufferizer. |
| **Iteration scope** | The lifetime of a value bounded by one iteration of an enclosing loop. Tensor values produced inside a loop have iteration scope by default. |
| **Indexing map** | The (i, j, k, …) → (a, b, …) mapping that says how an iteration-axis tuple lands on an operand. *Derivable* from the body — we don't carry it in the IR; backends compute when needed (e.g., for MLIR emission). |

## New / changed IR ops

### `IRGenericLoop` — now a tensor producer

**Old (memref)**:

```julia
struct IRGenericLoop <: IRNode
    out::Symbol                            # buffer being mutated
    out_axes::Vector{Symbol}
    axis_ranges::Dict{Symbol,Any}
    body::Any
    op::Symbol                             # :assign | :accumulate
end
```

**New (tensor)**:

```julia
struct IRGenericLoop <: IRNode
    name::Symbol                           # SSA name of the OUTPUT tensor
    out_axes::Vector{Symbol}               # parallel axes (output shape)
    axis_ranges::Dict{Symbol,Any}          # all axes (parallel + reduction)
    body::Any                              # scalar expression (uses axis Symbols + IRRefs into inputs)
    init::Any                              # initial value for reduction (Float64(0.0) typical, or :no_init)
    op::Symbol                             # :assign | :accumulate
end
```

Semantics: produces a *fresh tensor value* named `name`. Backends
treat `name` as an SSA value; the bufferizer decides where it
physically lives.

Body conventions (unchanged): refer to other tensor values by name
via `IRRef(name, axis_syms...)`. The axis Symbols match those in
`axis_ranges`.

### `IRGather` — tensor producer

**Old**: writes into `dst` buffer.
**New**: produces tensor named `name`.

```julia
struct IRGather <: IRNode
    name::Symbol                           # SSA name of output tensor
    dst_axes::Vector{Symbol}               # output shape
    src::Symbol                            # source (kernel input / global)
    src_axes::Vector{Any}                  # indexing pattern
    axis_ranges::Dict{Symbol,Any}
end
```

### `IRDetInvPerQpt` — tensor producer (two outputs)

```julia
struct IRDetInvPerQpt <: IRNode
    detJ_name::Symbol                      # SSA name for detJ output
    Jinv_name::Symbol                      # SSA name for Jinv output
    J::Symbol                              # input tensor
end
```

### `IRFaceMetric` — tensor producer (two outputs)

```julia
struct IRFaceMetric <: IRNode
    detJ_s_name::Symbol
    normal_phys_name::Symbol
    J::Symbol
    n_ref_buf::Symbol
    lf::Any
end
```

### `IRScatter` — scatter boundary (memref)

Writes a tensor value into a global buffer. Atomic policy is
inferred by the bufferizer from the enclosing-loop parallel mapping.

```julia
struct IRScatter <: IRNode
    dst::Symbol                            # global memref (e.g. :b_global)
    src::Symbol                            # tensor value to scatter
    src_axes::Vector{Symbol}
    axis_ranges::Dict{Symbol,Any}
    address::Any                           # destination index expression
    src_value::Any                         # value to write (IR expression in axis vars)
    op::Symbol                             # :assign | :add
    mask::Any                              # optional gating predicate
end
```

### `IRWriteTriplets` — preallocated COO write (memref)

Replaces `IRSparseAccumCOO`. Writes Np² triplets to *preallocated
slots* offset by element index. No push, no atomic counter.

```julia
struct IRWriteTriplets <: IRNode
    rows::Symbol                           # preallocated K_rows buffer
    cols::Symbol
    vals::Symbol
    i_axis::Symbol                         # loop var for row dim
    j_axis::Symbol                         # loop var for col dim
    Ni::Any                                # row count (Np)
    Nj::Any                                # col count (Np)
    base_slot::Any                         # offset into the triplet buffer (typically (e-1)*Np*Np)
    row_index::Any                         # global row index expression
    col_index::Any                         # global col index expression
    val_value::Any                         # the triplet value (IRRef into a tensor, or expression)
    mask::Any                              # optional
end
```

### `IRAlloc` — gains scope

```julia
struct IRAlloc <: IRNode
    name::Symbol
    T::DataType
    dims::Vector{Any}
    scope::Symbol                          # :kernel (default) | :iteration
end
```

* `:kernel` — allocated once for the kernel's duration (current
  behaviour). Backends materialise once at kernel start.
* `:iteration` — fresh storage per iteration of the immediately
  enclosing loop. Backends: serial → hoist to kernel scope and
  treat as "reset on each iter"; parallel-threaded → per-thread
  allocation; CUDA → shared / register per block / thread.

For now, `:kernel` is the default; iteration-scoped allocations
become the natural way to express "this is element-local
scratch."

### `IRAllocTriplets` — preallocated COO triplet buffers

```julia
struct IRAllocTriplets <: IRNode
    rows::Symbol                           # K_rows / M_rows
    cols::Symbol
    vals::Symbol
    total_size::Any                        # nel * Ni * Nj
end
```

Replaces the current `IRAlloc(rows, Int64, [0])` (zero-length
push buffer). Sizes are known up front.

### `IRAssembleSparse` — sparse-matrix assembly

Replaces `IRSparseFromCOO` with the same semantics but is meant to
follow `IRWriteTriplets` (whose slots are preallocated).

```julia
struct IRAssembleSparse <: IRNode
    out::Symbol                            # the sparse matrix
    rows::Symbol
    cols::Symbol
    vals::Symbol
    nrows::Any
    ncols::Any
end
```

### `IRLoop` — gains parallel mapping

```julia
struct IRLoop <: IRNode
    var::Symbol
    start::Any
    stop::Any
    body::Vector{IRNode}
    pragma::Symbol                         # :none / :threads / :simd / :openmp / :cuda_grid / :cuda_block
    iter_args::Vector{Symbol}              # NEW: SSA values flowing through iterations (e.g. for accumulator-tensor patterns)
    yields::Vector{Any}                    # NEW: per-iteration yield values matching iter_args
end
```

* `pragma` gains `:cuda_grid` and `:cuda_block` values for GPU
  mapping. Serial / OpenMP / threads continue to work.
* `iter_args` / `yields` express "value carried through the loop"
  (analogous to MLIR's `scf.for` with iter args). Empty by default —
  most loops still mutate or sequence side effects.

## Removed ops

* `IRFill` — its semantics (zero a buffer) are folded into the
  `IRGenericLoop`'s `init` field. The bufferizer emits the zero on
  buffer reuse.
* `IRAccum` — folded into the `IRGenericLoop` `:accumulate` op
  (which knows its init value).
* `IRSparseAccumCOO` — replaced by `IRWriteTriplets` + `IRAllocTriplets`.
* `IRSparseFromCOO` — renamed `IRAssembleSparse` for symmetry with
  the new vocabulary.
* `IRPushTriplet` — was used by the now-dead Dirichlet RHS path; no
  longer needed.

## Unchanged ops

* `IRLoad` / `IRStore` / `IRForeach` / `IRFaceListIterate` / `IRIf` /
  `IRReturn` / `IRComment` — control flow / sequencing.
* `IRRef` / `IRCall` / `IRSym` / `IRLit` — value expressions.
* `IRCoefEval` — already SSA-like (value-producing).
* `IRMatVec` / `IRMatrixAxpby` / `IRVecAxpby` / `IRVecCopy` /
  `IRVecScale` / `IRVecZero` — destination-passing semantics
  (output buffer mutated; could be made tensor in a future phase
  but currently fine).
* `IRFactorise` / `IRLinearSolve` — opaque library calls (the factor
  is a stateful library object, not a tensor).
* `IRApplyDirichletRowsMat` / `IRApplyDirichletRhs` — explicit
  sparse-matrix mutation. Not worth tensor-fying.
* `IRExtern` — opaque side-effects (trajectory I/O).
* `IRAssign` for linearised-address writes — still memref insert.

## Bufferization model

Each backend implements a bufferization pass: a walk of the IR that
decides physical storage for each tensor value. The contract:

### Pattern 1: single-writer, single-iteration-use (scratch)

A tensor produced inside a loop and consumed only within the same
loop iteration. Bufferizer **hoists** allocation to the immediately-
enclosing scope (kernel-scope today) and reuses the buffer across
iterations. Initialisation (zeroing for `:accumulate` ops) happens
at the start of each iteration as needed.

This covers: `vc`, `J_local`, `detJ`, `Jinv`, `grad_phys`, `_xq`,
`_cq_*`, `Ke`, `be`, all face scratch.

### Pattern 2: parallel loop with scratch

If the enclosing loop has `pragma ∈ {:threads, :openmp}`, scratch
gets **per-thread storage**: either allocated inside the loop body
(Julia / C++ private vars) or indexed by `threadid()` (Julia threads
pool).

For `pragma == :cuda_block`, scratch goes to `__shared__` (CUDA);
for `pragma == :cuda_grid`, to registers / local memory.

### Pattern 3: scatter into globals

`IRScatter` and `IRWriteTriplets` write tensor values into globals.
Bufferizer infers from the parallel-mapping of the enclosing loop:

| Parallel mapping | Behaviour |
|---|---|
| Serial / `:none` | Plain write |
| `:threads` / `:openmp` | Atomic write (`Threads.atomic_add!`, `#pragma omp atomic`) when index might collide; partition (per-thread accumulator + merge) otherwise |
| `:cuda_grid` / `:cuda_block` | `atomicAdd` for collisions; precomputed offsets for triplet writes |

For `IRWriteTriplets` specifically: triplet slots are **disjoint by
construction** (each `e` writes to its own `[base_slot : base_slot+Np²-1]`
range). No atomics needed even under parallelism. This is one of the
key wins over the old push-based COO accumulator.

## Per-backend lowering responsibilities

### Julia

Bufferization rules (small, ~150 lines):

* Tensor produced inside a loop + consumed inside same loop body →
  allocate at kernel scope as `Matrix{T}(undef, dims)`. Reuse via
  `fill!(name, init)` at the top of each iteration (when init is set
  + the op is :accumulate).
* `IRScatter` to global → plain `b_global[address] += value` (or
  `Threads.atomic_add!` if parallel).
* `IRWriteTriplets` → write to slots `K_rows[base_slot + (i-1)*Nj + (j-1)] = row_index` etc.
* `IRAlloc(scope = :iteration)` → for parallel loops, materialise as
  per-thread `Vector{Matrix}` indexed by `threadid()`.

### C++

Same patterns as Julia. Bufferizer emits Eigen types:

* Kernel-scope scratch → `Eigen::MatrixXd Ke(Np, Np)` declared at
  the top of the assembler.
* Per-thread scratch (OpenMP) → declared inside the `#pragma omp parallel for` body.
* Triplet writes → fixed-offset stores into `std::vector<int32_t>` /
  `std::vector<double>`.
* Atomic writes → `#pragma omp atomic`.

### CUDA (future)

* Element-per-block: scratch in `__shared__`, threads cooperate
  inside the block.
* Element-per-thread: scratch in registers / local memory.
* Scatter → `atomicAdd` for collisions; precomputed offsets for
  triplets.
* Kernel launch wrapper emitted in `main.cu`.

### MLIR (future)

* `IRGenericLoop` → `linalg.generic`. Indexing maps derived from
  body's IRRef accesses.
* `IRWriteTriplets` → `sparse_tensor.assemble` input.
* `IRAssembleSparse` → `sparse_tensor.assemble`.
* `IRScatter` → `tensor.scatter` + bufferize.
* Bufferization → `one-shot-bufferize` upstream pass.

## Phase plan

We migrate the IR + backends in **four** phases, each leaving the
codebase tested and working:

### Phase 1 — schema foundations (this iter)

* `IRGenericLoop` gains `name` field; `init::Any` separates "init
  value" from `op`. `out::Symbol` is dropped (replaced by `name`).
* `IRAlloc` gains `scope::Symbol` field (`:kernel` default).
* `IRLoop` gains `iter_args` / `yields` (empty default).
* `IRFill` removed (folded into op semantics).
* `IRAccum` removed (folded into `IRGenericLoop` accumulate).
* `IRSparseAccumCOO` replaced by `IRWriteTriplets` (preallocated).
* `IRSparseFromCOO` renamed `IRAssembleSparse`.
* `IRAllocTriplets` added.
* IR builder rewritten to produce the new shape.
* Julia + C++ backends rewritten to bufferize. Same generated code
  (semantically), just driven by the new schema.
* All tests pass.

### Phase 2 — element-local tensor SSA chain

* `IRGather` / `IRDetInvPerQpt` / `IRFaceMetric` migrate from
  output-buffer to tensor-producer style.
* IR builder emits a clean SSA chain inside the e-loop.
* Bufferizer recognises the chain and allocates one buffer per
  named tensor at kernel scope.

### Phase 3 — parallel-loop support

* `IRLoop.pragma` gains `:cuda_grid` / `:cuda_block`.
* Bufferizer interprets parallel pragmas: per-thread scratch,
  atomic / partitioned scatter, CUDA kernel-launch carve-out.
* First parallel-by-default test: Julia `:threads` on the e-loop.

### Phase 4 — CUDA + MLIR backends

* CUDA backend, built on the same IR + bufferization contract.
* MLIR backend, leveraging upstream linalg + sparse_tensor +
  bufferization.

This document describes the **complete plan**. Each phase brings the
code one step closer; the IR shape is the long-term contract.

## Migration table (Phase 1)

| Old shape | New shape |
|---|---|
| `IRGenericLoop(:Ke, axes, ranges, body, :accumulate)` | `IRGenericLoop(:Ke, axes, ranges, body, init=0.0, op=:accumulate)` |
| `IRGenericLoop(:cq, axes, ranges, body, :assign)` | `IRGenericLoop(:cq, axes, ranges, body, init=:no_init, op=:assign)` |
| `IRFill(:Ke, 0.0)` (immediately before an `IRGenericLoop` on `:Ke`) | gone — the loop's `init=0.0` handles it |
| `IRAlloc(:Ke, Float64, [Np, Np])` | `IRAlloc(:Ke, Float64, [Np, Np], scope=:kernel)` |
| `IRAlloc(:K_rows, Int64, [0])` + push pattern | `IRAllocTriplets(:K_rows, :K_cols, :K_vals, total_size=nel*Np*Np)` |
| `IRSparseAccumCOO(...)` | `IRWriteTriplets(...)` |
| `IRSparseFromCOO(...)` | `IRAssembleSparse(...)` |
| `IRAccum(IRRef(:Ke, :i, :j), expr)` | absorbed into `IRGenericLoop`'s body when fused |
| `IRPushTriplet(...)` | (removed; was unused after iter 2k Phase 7) |

## Where things live in the source tree

| File | Role |
|---|---|
| `src/ir/types.jl` | Schema definitions (this doc is the spec) |
| `src/ir/pprint.jl` | Tree-print of the IR |
| `src/ir/lower_primitives.jl` | L2 → L3 (stepper IRSpecial expansion) |
| `src/ir/lower_fem_to_linalg.jl` | L3 → L3.5 (FEM IRSpecial expansion). Major rewrite. |
| `src/fem/build_ir.jl` | L1 → L2 (weak-form → IRSpecials). Smaller updates. |
| `src/codegen/julia_target.jl` | Julia codegen + bufferizer |
| `src/codegen/cpp_target.jl` | C++ codegen + bufferizer |
| `src/codegen/bufferize.jl` (NEW, Phase 2) | Shared bufferization helpers |

## Invariants

Across all phases, the IR maintains these invariants:

1. **No tensor value is mutated.** `IRGenericLoop` produces a new
   tensor named by its `name` field; subsequent ops *read* it via
   `IRRef`. The bufferizer may *physically* reuse storage, but the
   semantic value is fresh.
2. **Memref ops are explicit.** Anything that mutates a buffer in
   place (`IRScatter`, `IRWriteTriplets`, `IRApplyDirichletRowsMat`,
   `IRMatVec` (today), trajectory I/O) is named clearly. The set is
   small and stable.
3. **Allocations declare scope.** `IRAlloc.scope` says whether the
   buffer lives for the kernel duration or one loop iteration.
   Parallel correctness flows from this.
4. **Indexing maps are derivable from the body.** Backends that need
   them (MLIR primarily) compute them from `IRGenericLoop`'s
   `axis_ranges`, `out_axes`, and IRRef accesses inside `body`. The
   IR doesn't carry maps explicitly.
5. **`IRGenericLoop` body is straight-line scalar.** No conditionals
   in the body (compatible with `linalg.generic` payload semantics).
   `IRCall`, `IRRef`, `IRLit`, `IRSym`, `IRCoefEval` only.
