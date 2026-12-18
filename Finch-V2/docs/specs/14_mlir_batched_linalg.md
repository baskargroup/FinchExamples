# MLIR batched-`linalg.generic` codegen — design decisions and IREE constraints

This document records the design decisions for restructuring the MLIR
target so its input to IREE is a chain of function-scope
`linalg.generic` ops with an outer `e` (element) axis. It complements
`13_tensor_ir.md` (which covers the IR-level SSA / tensor semantics) by
documenting the IREE-specific constraints and the fusion / atomicity
findings that shaped the current plan.

The findings below are measured, not assumed. Test files:
`tmp/forall-tests/{fuse_1..4}_*.mlir` and
`tmp/forall-tests/{1..10}_*.mlir`. Reproducer for the underlying IREE
bug that forced the batched design: `mlir-forall-bug.mlir` + `.sh` in
the repo root; full write-up in `iree-bug-analysis.md`.

## Why the batched form is the only option in IREE

The natural MLIR spelling of a parallel element loop is
`scf.forall (%e) in (nel) shared_outs(...) { … parallel_insert_slice … }`.
IREE's Stream `AffinityAnalysis` has no handler for
`scf::ForallOp` and crashes with an assertion failure inside
`Explorer::walkTransitiveUses`. Found on 3.11; re-checked on the pinned
3.12.0rc20260428, where a function-scope `scf.forall` still segfaults
`iree-compile` for both `:cpu` and `:cuda`. Every workaround (wrapping in
`flow.dispatch.region`, adding `#iree_codegen.workgroup_mapping<x>`,
nesting with `#iree_linalg_ext.split_reduction_mapping<0>`, running
`iree-codegen-convert-workgroup-forall-to-pcf` as preprocessing,
pre-converting to `pcf.loop`) is rejected at one of three points:
Stream affinity analysis, Flow's dispatch-formation, or HAL's
workgroup-distribution verifier.

`scf.forall` and `pcf.loop` in IREE are **codegen outputs** produced
inside dispatch regions by `TileAndDistributeToWorkgroupsUsingForallOp`
and `ConvertWorkgroupForallToPCF`. They are not codegen inputs at
function scope.

**The only supported input shape** for outer-loop workgroup parallelism
is a plain chain of `linalg.generic` (or `linalg.fill`, `linalg.matmul`,
etc.) ops. IREE forms the dispatch region itself and tiles into
workgroup-mapped `scf.forall` at codegen. Verified in test 10 of
`tmp/forall-tests/`: a bare function-scope `linalg.fill` becomes
`scf.forall (%arg0) = (0) to (256) step (32) mapping = [#iree_codegen.workgroup_mapping<x>]`
after tiling — outer parallelism obtained for free.

## Shape of the emitted IR — batched linalg.generic per phase

Every per-element `IRGenericLoop` currently emitted inside `IRLoop(:e)`
becomes a batched `linalg.generic` at function scope with `e` promoted
to an outer parallel iterator axis. Element-local intermediates
(`vertex_coords`, `_J_local`, `Jinv`, `grad_phys`, `_xq`, `<fn>_q`, `Ke`,
`be`, `_be_indices`) become full-mesh tensors (`tensor<Nel × …>`).

Rough shape of the chain (2-D quad, order 2 as the running example —
`Nel=256, Np=Nq=9, Nv=4, dim=2`):

```
vc         : tensor<Nel × Nv × dim>          (gather from mesh_nodes via loc2glb)
J_all      : tensor<Nel × dim × dim × Nq>    (reduce over v)
detJ_all   : tensor<Nel × Nq>                (dim-specialised closed form; reads J via operand affine maps)
Jinv_all   : tensor<Nel × dim × dim × Nq>    (same)
grad_phys  : tensor<Nel × dim × Np × Nq>     (reduce over k; reads Jinv, Q*_k)
_xq_all    : tensor<Nel × dim × Nq>          (reduce over v)
<fn>_q     : tensor<Nel × Nq>                (one per scalar function; func.call inside body)
Ke_all     : tensor<Nel × Np × Np>           (reduce over q)
be_all     : tensor<Nel × Np>                (reduce over q; source terms only)
```

Followed by scatter into `b_global` (`iree_linalg_ext.scatter
unique_indices(false)`) and COO triplet insert-slices into the K
accumulators — same shape as today, just with `e` as a batched axis.

## What has to happen structurally in the IR

Two decisions:

1. **Retire `IRLoop(:e)`.** Both backends want the batched form. The
   Julia backend emits an outer `for e in 1:nel` around the same body
   shape it uses today; the MLIR backend emits a `linalg.generic` with
   `e` as an outer parallel iterator. No shared "batched vs
   per-element" IR shape — one canonical form.

2. **`IRGenericLoop` mirrors `linalg.generic` explicitly** (done
   2026-10-30). The node lists its inputs (`ins::Vector{IRInput}`, each a
   buffer and its indices) and the body reads input `k` as `IRArg(k)`, so
   the body is the payload. An input indexed only by iteration axes and
   literals is affine (`is_affine`) and becomes an operand with an
   indexing map; the others are `tensor.extract`ed in the payload at the
   bound indices. The constructor rejects a reduction axis that indexes
   no affine input — the case linalg reports as "indexing maps are
   non-invertible" — at IR build time. The output's element type is the
   node's `eltype`, its shape comes from `prog.buffers`.

The K / b sparse-chain IR nodes were retired in Phase E (see
docs/specs/15_operator_verbs.md). Element assembly now produces block
tensors `:Ke_all` / `:be_all` via `IRInsertBlock`; the
operator verbs (`IRAssembleOperator` / `IRAssembleRHS` /
`IRMatVecOperator` / `IRSolveOperator`) consume those directly. The
batched-emit pattern still applies to `IRGenericLoop` / `IRGather` /
`IRDetInvPerQpt` / `IRFaceMetric`.

## Fusion — what IREE actually does

Measured, not assumed. `tmp/forall-tests/fuse_{1..4}_*.mlir`, compiled
with `--compile-to=flow` on IREE 3.11 and dispatch count read off the
output.

| Producer/consumer shape | Dispatches formed |
|---|---|
| Two elementwise `linalg.generic`, matching parallel iter space (`fuse_1`) | **1** (fused) |
| Reduction producer + elementwise consumer via `tensor.extract` (`fuse_2`) | **2** (not fused) |
| 4 sibling reductions, same output shape, no producer-consumer chain (`fuse_3`) | **4** (worse — IREE doesn't do sibling fusion) |
| Reduction producer + elementwise consumer, `tensor.extract` replaced by 4 same-tensor operands with constant-projecting affine maps (`fuse_4`) | **2** (same as `fuse_2` — no help) |

Key learnings:

- **Producer-consumer with matching parallel iteration space fuses.**
  This is the sweet spot — consecutive ops on `(e, q)` or `(e, i, j)`
  will land in one dispatch.
- **`tensor.extract` inside a `linalg.generic` body is a fusion
  barrier.** But NOT for the reason we first thought.
- **The real barrier is shape mismatch of the parallel iteration
  spaces.** `fuse_4` avoids `tensor.extract` by passing `%J` four
  times with constant-projecting affine maps (`(e,q) -> (e,0,0,q)`
  etc.). Syntactically clean, semantically clear, but still 2
  dispatches — the producer's `(e,i,k,q)` iteration doesn't collapse
  into the consumer's `(e,q)` iteration through IREE's fusion
  heuristic.
- **Sibling ops with identical outputs don't fuse.** Splitting a
  4-component Jacobian into four `tensor<Nel × Nq>` producers instead
  of one `tensor<Nel × 2 × 2 × Nq>` producer makes fusion **worse**
  (4 dispatches vs 2). Do NOT component-split for fusion reasons.
- **Some dispatch boundaries are inherent to FEM.** Any hop that
  reduces / re-shapes / consumes a subset of a producer's output axes
  will be a boundary. J → detJ / Jinv / grad_phys is one such hop; be
  → global-b is another (that's why we use `iree_linalg_ext.scatter`
  there). Grad_phys → Ke may fuse if their outer iteration axes
  match.

**Consequences for memory:** un-fused intermediates get materialised
to memory between dispatches. For our reference sizes:

| Tensor | Shape | 2D 16×16 order-2 | 3D 32³ order-2 | 3D 64³ order-3 |
|---|---|---|---|---|
| J_all       | (Nel, dim², Nq) | 74 KB | 74 MB | 460 MB |
| grad_phys   | (Nel, dim, Np, Nq) | 332 KB | 332 MB | ~ |
| Ke_all      | (Nel, Np, Np) | 166 KB | 68 MB | 3.3 GB |

Small-to-medium sizes are fine even fully un-fused. Very large 3D at
higher order breaks. Matrix-free (see below) is the escape.

## Scatter atomicity — the `unique_indices(false)` path in IREE

Verified in `iree/compiler/src/iree/compiler/Dialect/LinalgExt/IR/TilingInterfaceImpl.cpp`.

```cpp
// Line 111-121
SmallVector<utils::IteratorType> ScatterOp::getLoopIteratorTypes() {
  SmallVector<utils::IteratorType> iteratorTypes(getUpdateType().getRank(),
                                                 utils::IteratorType::parallel);
  if (!getUniqueIndices()) {
    int64_t batchRank = getBatchRank();
    for (auto i : llvm::seq<int64_t>(0, batchRank)) {
      iteratorTypes[i] = utils::IteratorType::reduction;   // ← batch → reduction
    }
  }
  return iteratorTypes;
}
```

With `unique_indices(false)`, the batch axis becomes a **reduction**
iterator, not parallel. Codegen therefore does not parallelise over
the batch axis; the scatter runs sequentially with plain
load / apply / store (line 300-313 of the same file — no atomics
anywhere).

**RESOLVED — CSR-transpose scatter (2026-08).** All accumulating
scatters (b_global assembly, face-b, matvec y accumulation, Jacobi
diag) no longer use `iree_linalg_ext.scatter`. Instead, the scatter
maps are precomputed on the Julia side as the CSR transpose of the
gather map (MFEM `ElementRestriction`-style; see
`docs/specs/06_data_export.md`) and shipped as kernel inputs. The emit
is ONE parallel `linalg.generic` over output DOFs whose payload runs
the ragged per-DOF accumulation as an `scf.for` with bounds read from
the offsets tensor:

    out[j] = dst[j] + Σ_{p = offsets[j] .. offsets[j+1]-1} evec[indices[p]]

Race-free by construction (each j owns its output slot), parallel over
j, sits inside the CG `scf.while` hot loop. Only the unique-index
Dirichlet value/mask scatters remain on `iree_linalg_ext.scatter`
(those parallelise fine with `unique_indices(true)` semantics). The
in-kernel gather-map construction from `loc2glb` is gone too — gather
maps arrive precomputed via `data/`, and `loc2glb` /
`mesh_elements`-based indirection no longer appears in kernels except
for the vertex-coordinate gather (where `mesh_elements` *is* the map).

## Sparse matrix support — none in IREE

Confirmed. `grep -rln "sparse_tensor" /home/budvin/research/iree/`
returns exactly ONE non-test file: a StableHLO input converter that
**rejects** sparse tensors. No `sparse_tensor` dialect lowering, no
CSR / COO encoding, no SpMV via sparse ops, no sparse compiler.

Consequences:

- Global sparse `K` inside the vmfb is not possible. Sparse assembly
  stays in the C++ driver via Eigen — where it is today.
- If we ever want the solve inside the vmfb (avoid host-device round
  trips on GPU, unify assembly + solve inside one IREE dispatch
  graph), it MUST be **matrix-free**: iterative solver (CG / GMRES /
  BiCGSTAB) whose only kernel is a MatVec.
- The matrix-free MatVec is naturally batched-linalg-shaped:

  ```
  Per iteration:
    u_e         = gather(u, loc2glb)                # linalg.generic (or iree_linalg_ext.gather)
                    tensor<Nel × Np × f64>
    Ku_e[e,i]   = Σ_j Ke_all[e,i,j] · u_e[e,j]      # linalg.generic reduction
                    tensor<Nel × Np × f64>
    Ku_global   = scatter_add(Ku_e, loc2glb)        # iree_linalg_ext.scatter unique_indices(false)
                    tensor<Nb × f64>
  ```

- We would **not** materialise a global sparse K. The per-element
  `Ke_all` produced by assembly is reused unchanged across every CG
  iteration. This is the standard high-order-FEM operator form.
- Deferred to a Phase 2 milestone. Short-term the sparse solve
  continues to run in the C++ driver.

## Design decisions — summary

| Question | Decision | Reason |
|---|---|---|
| Retire `IRLoop(:e)` in favour of batched `IRGenericLoop`? | Yes | Both backends want batched form; separate lift pass would complicate coupling |
| Do the batching in a separate MLIR-only pass? | No | Fold it into the walker; one canonical IR shape shared across backends |
| Component-split structured tensors (Jacobian → J11/J12/J21/J22)? | No | Measured: makes fusion WORSE (4 dispatches vs 2), same-tensor multi-operand-with-affine-map is cleaner but doesn't help fusion either |
| Rewrite `IRDetInvPerQpt` / `IRFaceMetric` as `linalg.generic`? | Yes | Removes the last non-linalg producers in the chain; enables uniform emit |
| First-class indexing maps in `IRGenericLoop`? | Yes | Removes fragile emit-time ref-scanning; matches `linalg.generic` 1:1 |
| Parallel scatter atomics? | Not needed — CSR-transpose scatter | Precomputed offsets/indices maps make the accumulation parallel over output DOFs; `iree_linalg_ext.scatter` retired for accumulating scatters (see RESOLVED note above) |
| Global sparse K inside vmfb? | Not possible | No sparse dialect support in IREE — stay with Eigen in the driver |
| In-vmfb solve path when needed? | Matrix-free CG on `Ke_all` | Standard high-order FEM operator form; naturally batched-linalg-shaped |

## f64 Krylov reductions (2026-09-11)

IREE will not distribute an f64 reduction-to-scalar on NVIDIA: its
VectorDistribute pipeline needs `gpu.shuffle` at the element width, and
upstream added >32-bit shuffle decomposition only for ROCDL
(llvm-project#136320 → iree#24432, AMD only). A flat f64 dot therefore runs on
one thread — 1.81 ms at N = 37249.

Krylov dots are emitted flat with `iree_linalg_ext.split_reduction = [256]`,
which asks IREE's dispatch-creation passes to tile the reduction into
`ceil(N/256)` partials and fold them: 0.160 ms at the same N. A hand-written
`(K parallel × M reduction)` split measured the same (0.156 ms) but emitted
`extract_slice` / `expand_shape` inside the Krylov loop, and that structure —
with BiCGSTAB nested in Newton on CUDA — made IREE record an indirect binding
reference into a command buffer it had declared with no binding table
(`OUT_OF_RANGE ... binding capacity`). The attribute form has no slicing and
does not hit it.

Emitted identically for both devices: splitting costs CPU a little (0.051 ms
flat vs 0.060–0.076 ms split at 22801 elements) and a single code path is
worth more than that margin.

On AMD the flat form distributes natively (`workgroup_size = [1024,1,1]` on
gfx942) **when the reduction length is a multiple of the subgroup size** —
N = 36864 qualifies, N = 37249 does not. Padding DOF counts would retire the
split on ROCm.

## Matrix-free solver — LANDED (2026-08-06)

The batched-linalg IR shape unlocked a full in-kernel matrix-free
solver. What's currently in the MLIR path:

- Restriction maps (`gather_map_vol`, per-bid `gather_map_face_bid_<N>`,
  and their CSR scatter transposes) are expanded for the program's
  components in `@geometry` from the node-level kernel inputs
  (fem/dofmap.jl) and passed to the later kernels as slots. In-kernel
  precompute covers Dirichlet global-DOF indices and the Jacobi diagonal;
  Dirichlet values arrive as the IR's `dirichlet_values_bc_<i>` buffers
  (one per condition, which constrains one component).
- Matvec helper: gather → `linalg.generic` matmul reduction →
  CSR-transpose scatter accumulation (volume + one gather / matmul /
  scatter per Robin bid), Dirichlet-masked outputs.
- Preconditioned CG (`linear = :cg`) and preconditioned BiCGSTAB
  (`linear = :bicgstab`, also what `:default` means here) as `scf.while`
  loops, one per operator with that entry's settings. Vector primitives
  (dot, axpby) are all `linalg.generic`.
- Jacobi preconditioner recovered from element-matrix diagonals;
  pluggable via `_mlir_emit_precondition_apply!(r, diag_ssa, Nb)`.
  Chebyshev slots in with the same signature.
- Non-zero Dirichlet handled via initial-guess pattern + mask, no
  matrix modification.

Driver is now a thin IREE-runtime wrapper: load mesh + refel, call
kernel, write `u_curr::tensor<D·nnodes x f64>` to disk. No Eigen, no
sparse assembly on the C++ side. `iree_solve.{hpp,cpp}` retired.

## Deferred until useful

- **Time-stepping loop inside the vmfb.** The steady-state matrix-free
  path is done; time-stepping still routes through the sparse chain
  in the IR builder (Julia backend consumes; MLIR errors). Extending
  needs `SolveShape.M_element_tensor` for the mass matrix + hoist of
  Ke / Me assembly outside the `scf.for` time loop. Per-step solve is
  the same CG/BiCGSTAB.
- **Nonlinear (Newton).** Same matrix-free matvec pattern; needs the
  Jacobian reassembled per Newton step.
- **Chebyshev preconditioner.** Slots into the existing precondition-
  apply helper. Needs eigenvalue-bound estimation (Gershgorin bound
  or power-method warm-up).
- **Fusion of J → detJ / Jinv via a single wide `linalg.generic`.**
  Would require expressing dim-specialised det/inv formulas as a
  reduction over `(i, k)`. Not worth the walker complexity given the
  small intermediate memory at research sizes.

## Related files

- `13_tensor_ir.md` — the IR-level SSA / tensor semantics this
  document builds on
- `iree-bug-analysis.md` — root cause of the `scf.forall` crash that
  forced the batched design
- `mlir-forall-bug.mlir` / `mlir-forall-bug.sh` — minimal reproducer
- `tmp/forall-tests/fuse_{1..4}_*.mlir` — the fusion tests behind the
  table above
- `tmp/forall-tests/{1..10}_*.mlir` — the `scf.forall` acceptance
  tests behind the "batched is the only option" claim


## Kernel split is IR-driven (2026-08)

The kernel split is no longer recovered by partitioning a flat body
(`_mlir_partition_ts_body` and its node-classification heuristics are
deleted). The IR root is an `IRProgram` whose phases map 1:1 onto the
emitted kernels — `@<f>_init_solution` (time-stepping only),
`@<f>_geometry` (ALWAYS — static programs too), `@<f>_assemble`
(optional when stepping), `@<f>_step` (time-stepping only) —
via one generic emitter (`_mlir_emit_ts_body_kernel!` driven by
`_mlir_emit_phase_kernels!`). There is no separate static emitter or
static driver: `_mlir_render_main_cpp_phases` renders once-phases for
every program and adds the init call + time loop + manifest only when
the program has `:time` metadata; a static program's `@assemble`
returns `u_curr`, which the driver writes as the step-0 result.
Hoisted face geometry crosses kernels as plain named slots
(`detJ_s_bid_<b>`, `_xq_face_bid_<b>`). A phase's declared
outputs expand into an ordered tensor-slot list
(`_mlir_ts_return_slots`; operator handles fan out into element/face
tensors, maps, Dirichlet sets, Jacobi diag) returned as a multi-value
return; consuming kernels take the same slots as `%arg`s and rebuild
handles from `_MlirTsHandleSnapshot`s. The C++ driver renders the
schedule from `_MlirTsPhasePlan` metadata: `:once` phases run before
the loop at t0, `:per_step` phases inside it at
`t_eval = t + shift` (= dt, the new level), with buffers moved by slot
name through a `std::map` (per-step outputs released/overwritten each
iteration).

The CG/BiCGSTAB solver is emitted as a module-level
`func.func @<fname>_solve_<handle>` called from `IRSolveOperator`
sites — the per-handle argument contract is the deterministic slot
list from `_mlir_handle_slot_names`, plus the RHS `%b` and a trailing
`%t_scalar: f64`. Dirichlet values arrive as `dirichlet_values_bc_<i>`
slots, computed in `:geometry` (constant) or in the solving phase before
the solve (reading `t` or a field). Past levels the step reads
(`hist_<f>_<k>`) are `@step` arguments after `%u_prev`; the driver keeps
them as a ring of buffer views. Verified: t-dep RHS /
operator / Dirichlet manufactured problems match the Julia backend
(Dirichlet boundary values bit-exact on the boundary rows).


## Device targeting: CPU and CUDA (2026-09)

`MLIRTarget(device = :cpu | :cuda)` selects the HAL the emitted project
runs on. The **`.mlir` is identical either way** — device choice only
changes three generated artefacts:

| | `:cpu` | `:cuda` |
|---|---|---|
| `build.sh` | `--iree-hal-target-device=local`, `--iree-hal-local-target-device-backends=llvm-cpu`, plus the `--iree-llvmcpu-*` tuning flags | `--iree-hal-target-device=cuda`, `--iree-cuda-target=<arch>` |
| `CMakeLists.txt` | runtime `.iree/runtime/<checkout>/cpu`, fallback without CUDA HAL | runtime `…/cuda`, fallback with `IREE_HAL_DRIVER_CUDA` |
| `main.cpp` | opens `local-task`, sets `--task_topology_group_count` to `cpu_workers` | opens `cuda`, sets `--cuda_async_allocations=false` |

`cpu_workers` (default: the CPUs the process may run on, as `nproc` counts
them — a Slurm allocation, not the whole node) also sizes the CPU distribution
tile (`_mlir_distribution_tile`).
`cuda_arch` defaults to auto-detection from `nvidia-smi
--query-gpu=compute_cap` ("6.1" → `sm_61`); set it explicitly to
cross-compile. Detection failure is an error, never a guessed default —
a wrong `sm_XX` yields a module the driver cannot load. The pinned IREE has no
target above `sm_87`, so anything newer compiles for `sm_80`
(`_mlir_usable_cuda_arch`) and the driver JITs that PTX for the local GPU.

The CUDA HAL is built only for `:cuda` projects: enabling it always
would make every CPU build depend on a CUDA toolkit (IREE downloads an
SDK when it can't find one).

**Generated builds keep no state.** Every input of the generated
`CMakeLists.txt` (device, runtime path, IREE checkout) is a plain value
fixed at emit time — no cache options — and `build.sh` deletes
`build/CMakeCache.txt` before configuring, so a build depends only on the
generated files and the current environment. The prebuilt runtime is
included directly (`include(…/IREERuntimeConfig.cmake)`) because
`find_package` would cache its location. The one persistent cache, the
prebuilt runtime, is keyed by IREE checkout *and* device
(`.iree/runtime/<checkout>/<device>`), so neither a device switch nor a pin
bump can link the wrong one. To change device or runtime: re-emit.

### Two IREE behaviours the driver must respect

1. **`iree_hal_buffer_map_range` is not portable.** Mapping requires
   `HOST_VISIBLE` memory plus a `MAPPING` usage bit. `allocator_heap.c`
   silently ORs both into every allocation, so mapping *looks* universal
   when only the local HAL is exercised; the CUDA allocator does not, and
   mapping a `DEVICE_LOCAL` buffer there fails with `PERMISSION_DENIED`.
   Readback therefore goes through `iree_hal_device_transfer_d2h`, which
   works on both HALs and lets inputs stay `DEVICE_LOCAL` (real VRAM
   rather than managed memory).
2. **CUDA stream-ordered allocation is broken for our programs.**
   `iree_hal_cuda_device_queue_dealloca` returns pooled buffers with
   `cuMemFreeAsync` on the dispatch stream while deferred command buffers
   still read them from another stream; a Krylov loop has enough
   transients to hit the resulting use-after-free, faulting inside
   `cuMemcpyAsync`. `--cuda_async_allocations=false` is the mitigation
   IREE's own GPU debugging playbook prescribes. Graph command buffers
   are not an escape — they fail separately in `cuGraphAddMemcpyNode`.

Device parameters are reachable only through IREE's global flag
registry, so the driver assembles its own flag vector before creating
the instance and appends anything passed after the project directory on
its command line (`./<name> <project> --cuda_tracing=2`), letting a run
be retuned without regeneration.

### Buffer lifetime

Every `iree_hal_buffer_view_t` the driver creates starts at refcount 1;
pushing it onto a call *retains* a second reference that
`iree_runtime_call_deinitialize` drops. The driver must therefore
release its own reference or the buffer leaks — on CUDA that leak is
VRAM.

Consequently the driver:

- uploads the mesh / refel / face / boundary prefix **once** into
  `mesh_inputs` and replays those buffer views by pointer on every call
  (previously re-uploaded per step: 191 KB/step for a 2-D 4225-DOF heat
  problem, 73 MB/step for the 3-D plume);
- keeps two 1-element time buffers and rewrites the per-step one in
  place via `iree_hal_device_transfer_h2d` instead of allocating one per
  call — invocations are synchronous (`iree_vm_invoke` runs to
  completion), so the previous call has released it;
- tracks everything it owns in `owned` and releases it at teardown,
  alongside the `slot_map` buffers and the device handle.

Geometry outputs were already resident: they cross kernels as `slot_map`
entries pushed by pointer, never re-uploaded.


## Krylov scalars and f64 reductions on GPU (2026-09)

Profiling a 22801-DOF CUDA heat solve found 93% of GPU time in a single
kernel — the CG dot product — launched at `grid 1x1x1, block 1x1x1`.
Three separate causes, all now addressed.

### 1. IREE cannot distribute an f64 reduction-to-scalar

`Codegen/Dialect/GPU/TargetUtils/ReductionConfigUtils.cpp`:

```cpp
// Reduction distribution only supports 4/8/16/32 bit types now.
if (!llvm::is_contained({4, 8, 16, 32}, *bitWidth)) return failure();
...
for (int s : wgp.getSubgroupSizeChoices())          // [32] on sm_61
  if (reductionSize % s == 0 || hasDynamicReductionDim) { subgroupSize = s; break; }
if (subgroupSize == 0) return failure();
```

Both reject us: f64 is 64-bit, and a DOF count is rarely a multiple of
the subgroup size. `setReductionConfig` fails and codegen falls back to
`LLVMGPUDistribute` at workgroup_size `[1,1,1]` — one thread over the
whole vector. Confirmed orthogonal to our solver loops (a standalone
dot outside any loop behaves identically) and not reachable from a
compiler flag; `--iree-dispatch-creation-enable-split-reduction` does
not help, since both halves stay f64.

Measured at N = 22801 on sm_61:

| form | time | error vs 50-digit exact |
|---|---|---|
| flat (1 thread) | 2.99 ms | 2.6e-13 |
| split, M = 256 | 0.056 ms | 2.1e-14 |

`_mlir_emit_dot_t!` therefore gives the reduction a parallel dimension
on CUDA: reduce the contiguous `K*M` prefix as `(K parallel x M
reduction)`, reduce the `<M` tail separately, and fold the partials via
`_mlir_emit_sum_into_t!`, which splits again while the fold is long
enough to matter. `_mlir_dot_chunk` picks `M` per `N` to minimise the
work that stays serial (`N % M` tail plus `N ÷ M` partials).

**CPU keeps the flat form.** LLVM already vectorises it (0.051 ms at
N = 22801) and every split width measured 0.060-0.076 ms, so the split
is gated on `MLIRTarget.device === :cuda`. This is why the emitted
`.mlir` is no longer device-independent.

### 2. Scalars crossing to the host cost a full round trip

Each `tensor.extract` of a device value lowers to a fresh 8-byte
`stream.resource<staging>` alloca, a DtoH copy, a `timepoint.await` and
a dealloca. On CUDA the staging buffer is a pinned `cuMemHostAlloc`
(~1.15 ms) plus `cuMemFreeHost` (~0.66 ms) — `queue_alloca` excludes
`HOST_VISIBLE` from the memory pool, so `--cuda_async_allocations` does
not help. Isolated cost: 100 loop iterations took 179 ms with a
device-scalar condition vs 9.34 ms with a host counter.

Two fixes, and they compose:

- The driver installs `iree_hal_caching_allocator_create_unbounded`
  (see `main.cpp`), which drops the per-readback overhead from ~1.94 ms
  to ~0.04 ms — 49x. Every Finch shape is static and each iteration
  allocates the same sizes, which is the workload IREE documents
  unbounded caching for. **This is what makes an exact per-iteration
  convergence test affordable**; no need to check every k iterations.
- CG, BiCGSTAB and the Newton loop keep rho / alpha / beta / omega as
  rank-0 tensors (`_mlir_t0_binop!`, `_mlir_t0_neg!`,
  `_mlir_emit_axpby_t!` with `affine_map<(k) -> ()>` broadcast
  coefficients), so only the `scf.condition` reads a host value.

  This is **not** gated on the device, unlike the split above. It reads
  like a GPU-only concern -- host scalars look free on CPU, and the
  rank-0 form trades three scalar instructions per CG iteration for
  three tiny dispatches -- but measuring says otherwise: the same
  22801-DOF checkerboard on `local-task` went 1.72 s -> 1.52 s
  (~12% faster), bit-identical. Each `tensor.extract` was forcing a
  staging readback and host sync on the CPU path too, just a cheaper
  one; removing those sync points lets more of an iteration sit in one
  command buffer, which more than pays for the extra dispatches.

### 3. Two IREE constructs that need `util.optimization_barrier`

Both produce a runtime `OUT_OF_RANGE ... binding table slot 0` with a
garbage length rather than a compile error, so they are worth naming:

- **Rank-0 values crossing an `scf.while` carry.** Without a barrier
  IREE packs them into a shared transient at a *varying* offset — the
  stream IR carries the resource plus two `index` values that differ
  between the entry and back edges (`%c8768, %c17536` vs `%c8832,
  %c8768`). Barrier every carried rank-0 tensor.
- **`tensor.extract_slice` in the split dot.** Inside `@step` the
  operands are subviews of argument / packed resources; folding the
  slice back into that producer yields the same bogus binding. Barrier
  both operands before slicing. This one fails *only* on CUDA
  time-stepping — static CUDA and every CPU case pass — so it is easy
  to miss.

`affine_map<(i, j) -> (i * M + j)>` would avoid the slice entirely but
linalg rejects it: "invalid indexing maps are non-invertible".

### Result

22801-DOF CUDA checkerboard, 20 backward-Euler steps (~1560 CG
iterations), output bit-identical to before:

| | GPU busy | wall |
|---|---|---|
| before | 5.45 s | 12.64 s |
| after | 0.41 s | 0.96 s |

The dot went from 1637.8 us/call at 93.1% of GPU time to 10.0 us/call
at 7.6%; the matrix-free matvec now dominates, as it should.

## Solver outcomes reach the driver (2026-10)

Every body kernel and `@step` returns two status vectors next to its
outputs: `tensor<3 x i32>` (linear failures, linear iterations, Newton
iterations) and `tensor<4 x f64>` (Newton status, ‖R₀‖, ‖R‖, inner
failures). Two vectors because the host VM cannot convert i32↔f64. The
driver checks them after each call and exits 2 (linear) or 3 (Newton)
with a message. A top-level linear solve counts as failed when its host
iteration counter exceeds `max_iter`; reading its relres on the device
after the loop broke `mlir_heat_1d` at runtime (landmine 24). Status values are computed on the
device as rank-0 tensors; only `scf.condition` regions extract to the
host. The nested-loop rules this needed are in
[16_nonlinear.md](16_nonlinear.md#iree-rules-for-nested-solver-loops-each-found-by-bisection)
and landmines 19–24 in `claude-export/03`.
