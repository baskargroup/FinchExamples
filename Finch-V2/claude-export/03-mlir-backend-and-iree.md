# 03 — MLIR backend and IREE landmines

File: `src/codegen/mlir_target.jl` (~5.5k lines). Read
`docs/specs/14_mlir_batched_linalg.md` first — it documents why batched
`linalg.generic` is the only viable form in IREE 3.11, the fusion /
scatter / sparse constraints, device targeting, driver buffer lifetime,
and the GPU reduction problem. This file records the operational
knowledge on top of that.

## Kernel layout (time-stepping)

One `func.func` per program phase, emitted by ONE generic emitter
(`_mlir_emit_ts_body_kernel!`) for all assemble-like phases:

```
@<f>_init_solution(mesh, t)                -> tensor<Nb x f64>
@<f>_geometry(mesh, t)                     -> (maps, detJ, grad_phys, _xq, face geo, fixed qpt values)  [once, ALWAYS]
@<f>_assemble(mesh, geo_slots..., t)       -> (handle slots...)                      [once, when the operator is fixed]
@<f>_step(step_slots..., u_prev, t)        -> u_next                                 [per_step]
```

Static programs go through the SAME emitter
(`_mlir_emit_phase_kernels!`): `@<f>_geometry` + `@<f>_assemble`
returning `u_curr` — the separate static emitter and static driver are
deleted. `_mlir_render_main_cpp_phases` renders every program: once-
phases in order, plus init call + time loop + manifest only when
the program has a time loop (`prog.info.time`); static writes `u_step0.bin` from the
`u_curr` slot. Hoisted face geometry crosses kernels as plain named
slots (`detJ_s_bid_<b>`, `_xq_face_bid_<b>`).

## Slot plumbing (the load-bearing mechanism)

`_mlir_ts_return_slots(em, phase.outputs)` expands a phase's *declared
outputs* into an ordered tensor-slot list — plan-driven, nothing scanned
from bodies:

- A plain output name → its registered tensor.
- An operator-handle output fans out into: K element tensor, per-Robin
  face K tensors, M element tensor, `gather_map_vol` +
  `scatter_vol_offsets/indices`, per-bid face map triples, per-BC
  Dirichlet index tensors, values tensors (constant BCs only), the
  Jacobi diagonal.
- **t-dep Dirichlet BCs get NO values slot** — instead `grid_nodes` +
  `bdry_nodes_bid_<b>` are forwarded so the solver callable can evaluate
  at the live t.

Producers return slots as a multi-value return; consumers take
`%arg_<name>` args and rebuild handles from `_MlirTsHandleSnapshot`s
(taken right after each assemble kernel's walk; `@step` merges snapshots
from both). Same list on both sides → argument positions match by
construction. The C++ driver moves buffers between calls **by slot
name** through a `std::map` (`pop_into_slot` releases the previous
buffer under a name — that's how per-step outputs are recycled).
Kernel schedule: `em.phase_plan`
(`_MlirTsPhasePlan(name, schedule, input_names, output_names)`) and
`em.step_args`.

Driver time handling: constants `kT0`, `kDt`, `kTimeShift` (= dt: every
step runs at its new level); `:once` phases at `kT0`; in-loop
`t_eval = t + kTimeShift` fed to per-step phases AND `@step`.

Step schedules (`codegen/schedule_mlir.jl`): every entry's program is
emitted into ONE module, entry k under the func prefix `<fname>_s<k>`
(an `MLIRTarget` copy per entry); coefficient/state helpers are emitted
once, by the first emitter. Field inputs `%field_<f>` sit just before
`%t` in every kernel (`_mlir_ts_mesh_inputs`). The driver uploads the
common mesh inputs once, keeps per-entry extras (face data, Dirichlet
node lists), one slot map per entry and one buffer per field, and writes
`<field>_step<k>.bin` plus `monitors.csv` (host sum of per-element
integrals).

## Device targeting (`:cpu` / `:cuda`)

`MLIRTarget.device` changes exactly three emitted artefacts. The `.mlir`
itself is identical for both devices: the Krylov reduction split is a
device-independent attribute (landmine 11).

| | `:cpu` | `:cuda` |
|---|---|---|
| `build.sh` | `--iree-hal-target-device=local`, `llvm-cpu` backend, `--iree-llvmcpu-*` tuning | `--iree-hal-target-device=cuda`, `--iree-cuda-target=<arch>` |
| `CMakeLists.txt` | `.iree/runtime/<checkout>/cpu` | `…/cuda`; fallback adds `IREE_HAL_DRIVER_CUDA` |
| `main.cpp` | opens `local-task` with `cpu_workers` workers (default `nproc`) | opens `cuda`, disables async allocations |

Toolchain paths are NOT per-example: `setup_iree()` installs the pinned toolchain
into `.iree/`, and `src/codegen/iree_config.jl` (or `FINCH_IREE_ROOT` /
`FINCH_IREE_TOOLS` / `FINCH_IREE_RUNTIME` / `FINCH_CUDA_ARCH`) is the single place
to retarget a machine. A pin bump is `IREE_VERSION`, `IREE_REVISION` and the two
wheel hashes there.

What the release gives us, measured for that setup (2026-11-06):

- The compiler comes from the `cp312-abi3` wheel, used as a plain zip. Python is
  not involved, and `iree-compile` links none. `python -m zipfile` drops the exec
  bit; `unzip` keeps it.
- `iree-dist-*.tar.xz` looks like one-stop, but it is **CPU only**: its compiler
  has no `cuda` backend, reports version "unknown", and its runtime has no CUDA
  HAL. Do not switch to it.
- `build_tools/scripts/git/runtime_submodules.txt` is enough for every build path
  we use, CPU and CUDA, cached and fallback, with `IREE_BUILD_COMPILER=OFF`: only
  `llvm-project`, `stablehlo` and `torch-mlir` are left out, 193 MB against 6.4 GB.
- IREE prunes old snapshot tags and their releases (`prune_old_tags.sh`). The
  oldest rc tag was two years old on 2026-11-06, which looks like a rolling window
  (inferred). So the source is fetched by commit, which survives the tag. The
  wheel would not: `FINCH_IREE_WHEEL_URL` is the hook for a mirror, which is not
  published yet.

`build_iree_runtime(device = ...)` builds IREE's runtime once into
`.iree/runtime/<iree checkout>/<device>` and emitted projects consume it through
its **build-tree** export — `IREERuntimeConfig.cmake` plus headers from the
checkout, since the install tree ships only declared public headers and
its export references third-party archives that a runtime-only install
never places. A driver build goes ~60 s → ~7 s. `CMakeLists.txt` keeps
the `add_subdirectory` path as a fallback when the cache is absent, so an
emitted project remains standalone.

**Generated builds keep no state** (2026-10): the CMakeLists has no cache
options — every input is a plain value fixed at emit time — it `include()`s
the runtime config instead of `find_package` (which caches its location), and
build.sh deletes `build/CMakeCache.txt` before configuring (+1.7 s; compilers
are re-detected too). The runtime cache is keyed by checkout and device. Before
this, re-emitting an example for another device into the same out_dir kept the
old runtime via the cached `IREERuntime_DIR` (symptom: `flag
'cuda_async_allocations' not recognized` at run time), and `FINCH_IREE_RUNTIME`
meant the cache root to Julia but the device dir to build.sh. Do not add cache
variables back; to change device or runtime, re-emit.

`cuda_arch` is auto-detected from `nvidia-smi --query-gpu=compute_cap`
("6.1" → `sm_61`) and errors rather than guessing — a wrong `sm_XX`
produces a module the driver cannot load. Detection is faithful, which
is a problem when the real arch is one IREE has no entry for (sm_90):
set `FINCH_CUDA_ARCH` to an arch it can target and let the driver JIT. The CUDA HAL is built only
for `:cuda` projects because enabling it always would make every
CPU-only build require a CUDA toolkit (IREE downloads an SDK when it
cannot find one). The device is fixed at emit time — the `.vmfb` is compiled
for it anyway — so switching device means re-emitting.

## Driver buffer lifetime

Three rules, all learned the hard way (landmines 16–18):

- The mesh / refel / face / boundary prefix is uploaded **once** into
  `mesh_inputs` and replayed by pointer. It used to be re-uploaded per
  call — 191 KB/step for a 2-D heat problem, 73 MB/step for the 3-D
  plume.
- The per-step time scalar is rewritten in place with
  `transfer_h2d` rather than reallocated. Invocations are synchronous
  (`iree_vm_invoke` runs to completion), so the previous call has
  released it.
- Everything the driver creates is tracked in `owned` and released at
  teardown, along with the `slot_map` buffers and the device handle.

Geometry outputs were already resident — they cross kernels as
`slot_map` entries pushed by pointer.

## Solver callables

Every `IRSolveOperator` site records a pending callable (deduped per
handle) in `em.solver_callables`; `_mlir_emit_solver_callables!`
emits them after kernels as `func.func private @<f>_solve_<handle>`.
Contract: per-handle slot list (`_mlir_handle_slot_names` — shared by
call site and emission), then `%b`, then `%t_scalar: f64`.

Inside the callable: rebuild handle from args → t-dep Dirichlet values
evaluated at `%t_scalar` (via `_mlir_emit_dirichlet_values_bc!` reading
the forwarded coords/boundary-node args) → x0 preload (Dirichlet values
scattered into zeros) → CG or BiCGSTAB loop (`_mlir_emit_cg!` /
`_mlir_emit_bicgstab!`, `scf.while` with masked matvecs). Returns
`(x, iterations: i32, relres: tensor<f64>)`. The loop cap is
`max_iter + 1`, so a top-level call site reports failure as
`iterations > max_iter` from the host counter alone and never reads relres
(landmine 24); Newton's δ-solves use relres on the device. Every body
kernel returns status vectors that the driver checks after each call (exit
2 linear, 3 Newton).

## Assembly mechanics worth knowing

- **Restriction maps** are precomputed on the Julia side
  (`_build_restriction_maps!` in grid build, node-level; each program's
  `@geometry` expands them for its components, fem/dofmap.jl):
  gather = element→global map `(Np·D, nel)`, scatter = its CSR transpose
  (`offsets`, `indices`). b_global scatter-add is a parallel
  `linalg.generic` over global DOFs with a small `scf.for` over the CSR
  row *in the payload* — race-free by construction, replaced the
  serialized `iree_linalg_ext.scatter`. E-order convention:
  `k = (i-1)*nel + e`.
- **Dirichlet** applies per-BC: indices are unique within one BC, so
  each BC gets its own `iree_linalg_ext.scatter` with
  `unique_indices(true)` (parallel batch dim, producer fusion allowed),
  chained through SSA; a `util.optimization_barrier` goes on the DEST
  only (dest-producer fusion into a scatter trips IREE's
  workgroup-distribution verifier).
- All index tensors are `i32` end-to-end (never floats).
- `_mlir_parse_tensor_type` converts MLIR type strings back to
  Julia-order shapes; MLIR axis order is the reverse of Julia's
  (`_mlir_axis_order`).
- Every `IRAlloc` is a zero-filled tensor, shaped from `prog.buffers`.
- `_mlir_find_solve_shape` scans ALL program phases (a per-step operator
  is assembled in `:step`), preferring the Dirichlet-carrying shape.

## IREE landmines (each cost a debugging session)

Pinned toolchain: **3.12.0rc20260428 @ af030e43**. Numbered entries below
were re-verified against that build unless noted; do NOT assume a bump
clears any of them. Two version-specific facts worth carrying:

- IREE 3.11 **silently miscompiled** the batched element matvec on CUDA
  (wrong numbers, no error) via an unsound MLIR
  `ShapeCastBroadcastFolder`. Fixed by llvm/llvm-project#190230; that fix
  is why we moved off 3.11. Any older compiler is unusable for GPU runs.
- Nightlies from `rc20260429` on carry a CPU HAL rewrite that breaks our
  nonlinear CPU kernels (`transient buffer has not been committed`), which
  is why the pin sits just before it. Re-test both the CUDA numerics and a
  nonlinear CPU case before moving forward.

### The known-target gap (H100 / Blackwell)

`--iree-cuda-target=sm_90` fails with `missing GPU target in
#hal.executable.target`: `KnownTargets.cpp` has no Hopper entry in ANY
release, including current nightlies, even though the docs table and the
flag's own help text advertise it. `_mlir_usable_cuda_arch` therefore compiles
anything above `sm_87` for `sm_80` (`sm_89` fails on the pin too) — IREE embeds
PTX by default and the driver JITs it, measured within noise of native Hopper
codegen on our kernels. Blackwell is a *different* bug: `sm_120`/`sm_121` are
known to recent nightlies but need `--iree-cuda-target-features=+ptx87`/`+ptx88`,
since the default `+ptx76` is too old. The `sm_80` rule has not been run on
Blackwell hardware.

1. **Aliased `scf.while` iter_args** → compile succeeds, RUNTIME fails
   with `OUT_OF_RANGE; indirect buffer reference slot 0 ... capacity`
   in `hal.command_buffer.copy_buffer`. Cause: passing one SSA tensor
   into two loop-carried slots (r0 as `%r` and `%rhat`; one zero-fill as
   `%p` and `%v`). Fix (in `_mlir_emit_bicgstab!`): every iter_arg gets
   its own materialized buffer — separate `tensor.empty + linalg.fill`
   per zero init; `r_hat` is a real elementwise copy (axpby with β=0)
   and is threaded through iter_args, not captured from the outer
   region.
2. **Function-argument tensor as scatter update operand** → same
   runtime error, triggered when the BiCGSTAB loop is inlined around the
   x0-preload scatter whose `ins` is `%arg_dirichlet_values_bc_<i>`
   directly. CG tolerates it; BiCGSTAB does not. Fix (in
   `_mlir_emit_one_solver_callable!`): the callable materializes a
   LOCAL values tensor for every Dirichlet set — t-dep sets are
   evaluated in-callable, constant sets (which are always slot args by
   the callable's contract) get an axpby copy. Structural, no SSA-name
   sniffing.
   **Rule of thumb from 1+2: never let raw args or shared SSA values
   feed scatter updates or while iter_args — materialize a fresh local
   tensor first.**
3. **`scf.forall` stream crash** in IREE 3.11 → all parallel loops are
   emitted as `scf.for`-in-payload; the walker state is already wired so
   flipping to `scf.forall` is small once upstream fixes land.
4. **`unique_indices(false)` scatters serialize** — avoid; the per-BC
   split exists precisely to keep `unique_indices(true)`.
5. **Build flags** (generated `build.sh`): keep
   `--iree-input-demote-f64-to-f32=false`,
   `--iree-input-demote-i64-to-i32=false` (numerical code!), and
   `--iree-llvmcpu-link-embedded=false` (system libm for
   `math.sin/cos/exp` in coefficient bodies).
6. **MLIR type strings use ASCII `x`** (`tensor<Np x Nq x f64>`) —
   the Unicode `×` breaks the parser; keep the rule even in emitted
   comments.
7. Device parameters reach IREE only through its **global flag
   registry**, so the driver assembles its own flag vector before
   creating the instance: `--task_topology_group_count` on CPU,
   `--cuda_async_allocations=false` on CUDA. Anything after the project
   directory on the driver's command line is appended, so a run can be
   retuned without regenerating.
8. Fresh SSA names matter: CSR payload emission inside `scf.while` once
   collided with the loop's `%k` — emitters use
   `_mlir_fresh_ssa_local(em)` everywhere for a reason.
9. **Nested-solver-loop rules** (Newton wrapping Krylov; each found by
   bisection, see docs/specs/16_nonlinear.md): float loop-state as
   rank-0 tensors (bare f64 iter_args fail stream conversion when
   nested); loop-INVARIANT tensors captured (a pass-through iter_arg
   fails "timepoint coverage"); `util.optimization_barrier` on scatter
   dests ONLY when the producer is a `linalg.fill` — barriers on
   compute-produced dests inside doubly-nested whiles overflow the
   timepoint solver; function args never feed scatter dest chains.
10. The `@step` kernel takes the UNIFORM mesh-input prefix + geometry
   and assemble output slots (in-step assembly and Dirichlet
   evaluation need them); the volume gather map is julia-(D·Np, nel),
   1-BASED on both backends (mesh_elements contract) — matvec-local
   gathers transpose+rebase via `_mlir_emit_gather_local!` kwargs.
11. **f64 reduction-to-scalar never distributes on NVIDIA.** The
   VectorDistribute reduction pipeline needs `gpu.shuffle` at the
   element width; upstream LLVM grew >32-bit shuffle decomposition only
   in `GPUToROCDL` (llvm-project#136320), so IREE relaxed its ceiling
   for AMD alone (iree#24432): `targetSupportsShuffleBitwidth` returns
   `target.isAMD()` above 32 bits. On NVIDIA every Krylov dot therefore
   falls back to `LLVMGPUDistribute` at workgroup_size [1,1,1] — one
   thread over the whole vector, 1.81 ms at N = 37249.
   Fix: `_mlir_emit_dot_t!` emits a flat reduction carrying
   `iree_linalg_ext.split_reduction = [256]` and lets IREE split it
   (0.160 ms, matching a hand-written split at 0.156 ms). Device
   independent on purpose — splitting costs CPU a little (0.051 flat vs
   0.060-0.076 split at 22801) and one code path is worth more.
   A hand-written `(K parallel × M reduction)` split works too but
   emits `extract_slice`/`expand_shape` inside the Krylov loop, which
   is what made IREE record an indirect binding into a command buffer
   declared with no binding table (`OUT_OF_RANGE ... capacity`) for
   BiCGSTAB nested in Newton on CUDA. Do not go back to it.
   On AMD a flat f64 dot distributes natively (`[1024,1,1]` on gfx942)
   **when the reduction length is a multiple of the subgroup size** —
   N = 36864 does, N = 37249 does not — so padding DOF counts is what
   would retire the split there.
12. **Rank-0 values crossing an `scf.while` carry need a barrier — in
   CG.** Without one IREE packs them into a shared transient at a
   *varying* offset (the stream IR carries the resource plus two `index`
   values that differ between entry and back edge) and the binding table
   gets a garbage length at runtime.
   After the reduction rewrite (11) only **CG's two** (`rho0`,
   `rho_new`) are still needed: dropping them fails linear
   time-stepping on BOTH devices at step 1. BiCGSTAB's three were
   retried and removed — the whole suite passes without them. Those two
   are the scalars carried across the step loop. The line-search Newton
   (2026-10) barriers every rank-0 value entering its loops (‖R‖², λ,
   status), plus CG's `pAp` — see the CG race in the bug ledger.
   If you retry the remaining pair, sample the whole device × schedule ×
   solver grid: the failures occupy one cell each, and isolated
   `iree-run-module` probes pass either way and prove nothing.
13. **`tensor.extract_slice` feeding a dispatch needs its operands
   barriered** when they may be subviews of argument / packed
   resources. Same garbage-binding symptom — but it fails **only on
   CUDA time-stepping**; static CUDA and every CPU case pass, so it is
   easy to ship broken. Test a time-stepping CUDA case after any change
   to the reduction path.
14. **`affine_map<(i,j) -> (i*M + j)>` is not an option** — linalg
   rejects non-invertible indexing maps, so chunking must go through
   `extract_slice` + `expand_shape` (hence 13).
15. **CUDA stream-ordered allocation is broken for our programs.**
   `queue_dealloca` returns pooled buffers with `cuMemFreeAsync` on the
   dispatch stream while deferred command buffers still read them from
   another; a Krylov loop has enough transients to fault inside
   `cuMemcpyAsync`. The driver passes
   `--cuda_async_allocations=false`, which is the mitigation IREE's own
   GPU debugging playbook prescribes. Graph command buffers are not an
   escape — they fail separately in `cuGraphAddMemcpyNode`.
   On the pinned 3.12 the fault no longer reproduces (37k dofs × 20
   steps, 3/3 runs correct with the flag flipped on), but dropping the
   flag measured 1.247 s → 1.219 s, i.e. nothing: the driver's caching
   allocator (18) already recovered that cost. Left as-is deliberately.
16. **`iree_hal_buffer_map_range` is not portable.** Mapping needs
   `HOST_VISIBLE` plus a `MAPPING` usage bit; the local heap allocator
   silently ORs both into every allocation, so mapping *looks*
   universal until you try CUDA, where it returns PERMISSION_DENIED on
   a DEVICE_LOCAL buffer. Read back with
   `iree_hal_device_transfer_d2h` instead.
17. **Buffer views are retained by a call, not owned by it.**
   `push_back_buffer_view` retains; `call_deinitialize` drops that
   reference. The driver must release its own or it leaks — VRAM on
   CUDA. Measured 1:1 with the payload before the fix.
18. **Every host readback costs a staging allocation.** Each
   `tensor.extract` of a device scalar lowers to a fresh 8-byte
   `stream.resource<staging>` alloca + DtoH + await + dealloca; on CUDA
   the staging buffer is a pinned `cuMemHostAlloc` (~1.15 ms). Two
   fixes, and they compose: install
   `iree_hal_caching_allocator_create_unbounded` in the driver
   (1.94 ms → 0.04 ms per readback), and keep solver scalars in rank-0
   tensors so only the `scf.condition` reads one.
19. **No dead after-args in `scf.while`.** An iter_arg whose after-region
   block arg is never read, while the loop's result IS used afterwards,
   fails stream conversion: "region branch point has 5 operands, but
   region successor needs 3 inputs". Read every after-arg. Same family:
   each `scf.condition` forwards exactly its iter_args, and an inner loop
   never captures an outer block arg directly (use a distinct copy).
20. **A compile-time-constant tensor feeding an in-place scatter can be
   CSE'd with another constant and clobbered.** The Newton guess (zero
   fill) merged with the δ-solve callable's own `x0 = 0` fill, and the
   Dirichlet scatter wrote into the shared buffer: δ came back as
   δ + u₀ with no error. A barrier does not stop it; an axpby copy of a
   constant crashes iree-compile in `executable-sources`. Make the value
   runtime-dependent: `x0 + (t·0)·x0` (arith does not fold it without
   fast-math).
21. **The host VM cannot convert i32↔f64** (`arith.sitofp` is illegal
   there), so anything the host packs must stay in one type. Solver status
   is two vectors (i32 and f64), the f64 one built on the device.
22. **Data-dependent loop state lives on the device.** λ, Newton status,
   acceptance flags: rank-0 tensors from `linalg.generic`; host
   `tensor.extract` only inside `scf.condition`. Host-side scalar state
   in nested whiles fails stream conversion.
23. **A loop whose condition folds to a constant becomes pass-throughs**
   and fails at RUNTIME with `OUT_OF_RANGE` (seen when `linesearch =
   false` made the acceptance flag constant). Don't emit a loop whose
   trip count is statically known; we emit the fixed step straight-line.
24. **Don't read a Krylov loop's results on the device after the loop**
   (top-level solves). Computing relres from the loop's ρ, from its final
   r, or even from x, then using it in the kernel, made `mlir_heat_1d`
   (forward Euler) fail at runtime: `OUT_OF_RANGE; indirect buffer
   reference slot 0 ... binding capacity of the command buffer 0` in
   `copy_buffer`. Barriers did not help. Mechanism, from the VM listing:
   IREE packs r₀ and p₀ into one slab, so the loop-entry branch passes the
   same buffer ref twice. The extra post-loop uses change the packing so
   that the slab's size differs between entry (1216 B) and back edge
   (1280 B), i.e. landmine 12's varying-offset carry. The second copy of
   the ref then arrives null, and `copy_buffer` reads a null buffer as
   "indirect slot 0". Poisson and heat_2d ran the same code without
   trouble: one cell of the grid again. Fix: report top-level failure from
   the host iteration counter (`k > max_iter`, loop cap `max_iter + 1`).
   **Locating a runtime fault:** compile with
   `--iree-vm-bytecode-source-listing=<file>`; the `bytecode module@F:PC`
   in the error is function ordinal F of that listing.
25. **Every vector a Krylov loop carries enters through a barrier** (CG:
   x₀, r₀, p₀; BiCGSTAB already gives each carry a fresh buffer). Without
   it IREE may pack r₀, z₀ = p₀ and ρ₀ into one transient slab, and the
   entry branch passes that buffer for two carries whose back-edge layout
   differs (r at offset 0 vs 64): the second arrives null, `copy_buffer`
   fails with OUT_OF_RANGE — landmine 24's mechanism. Found 2026-10-30
   when node-level restriction maps changed only the `@assemble`
   signature (two extra arguments): the CG code was byte-identical, yet
   four goldens failed. Packing depends on the whole kernel, so the
   barrier is unconditional.

26. **An `i32` beside `i64`s on a back edge can be overwritten** (an IREE VM
   bug, worked around in Finch). The register allocator's parallel-move
   ordering does not see that `i62` overlaps `i62+63`, so a 64-bit branch
   move can destroy the 32-bit `k + 1` before it is copied to `k`. The
   Krylov counter sticks (192 for BiCGSTAB, 64 for CG): solves that converge
   are right, `max_iter` is dead, a NaN loops forever at full GPU use, and a
   `max_iter` below the stuck value fails falsely at step 1. It depends on
   register layout, so an unrelated constant toggles it. Every loop counter
   is now `i64` (CG, BiCGSTAB, Newton, line search), truncated to `i32` where
   it leaves the loop, so no branch mixes the two widths. IREE's own `i32`
   branch operands are on error paths, alone on their branch, so they are
   safe. Check: `--compile-to=vm --output-format=vm-asm` and look for a branch
   with both `i32` and `i64` operands. Keep this if the IREE bug is fixed
   upstream; a new loop must follow it. The standalone reproducer is
   `my-stuff/iree-vm-i32-i64-branch-move-clobber/`, not filed upstream yet.
27. **A CUDA dispatch takes at most 16 buffers.** More fails when the module
   loads: `exports[N] binding_flags count 18 exceeds maximum of 16`. The CPU
   runtime allows 64, so it passes there. IREE fuses elementwise chains, and
   every outside input of the fused dispatch counts, so splitting the source
   op is not enough: packing 44 rank-0 values in chunks of 12 fused back into
   one 45-buffer dispatch. Ops with a variable operand count are chunked
   (`_MLIR_MAX_TERMS`), and a rank-0 value feeding several dispatches is
   barriered so its producer chain stays separate (BiCGSTAB(ℓ)'s γ).
   Hit again 2026-12-05 (count 19): an operator with face terms on four
   boundaries chains five scatter-adds, two map buffers each, and IREE fused
   the chain with the BiCGSTAB(ℓ) update that consumes it. IREE's fusion guard
   (`kIreeMaxOperandCount = 16`) does not count function or loop arguments,
   which is what our maps and Krylov vectors are. The limit is only a load-time
   check in the CUDA runtime (`IREE_HAL_CUDA_MAX_DISPATCH_BINDING_COUNT` in
   `drivers/cuda/native_executable.h`; kernel arguments are sized per
   dispatch), so `setup_iree` now raises it to 64, the CPU runtime's limit.
   What can still pass 64: face terms on ~15+ boundaries of one operator
   (each boundary has its own scatter maps).
28. **Packing rank-0 values into one small tensor crashes iree-compile at
   random** (2026-11-12, BiCGSTAB(ℓ) normal equations). The Gram entries,
   packed by select-chain generics and read back through constant indexing
   maps (or a dispatch that only copies an entry out, which becomes
   `stream.tensor.slice`), made `iree-stream-specialize-encodings` segfault
   in `Explorer::getTraversalAction` (`ValueConsumerAffinityPVS`). It crashed
   in 8 of 12 runs of the same input, and never under gdb, which disables
   address randomisation. The pointer-keyed hash order decides it. Without
   the packing: 0 in 12. Measure a crash rate over a dozen compiles before
   trusting a variant; one clean build proves nothing. BiCGSTAB(ℓ) uses
   modified Gram–Schmidt instead, which needs no ℓ×ℓ solve.
29. **Barriers on many rank-0 dots in one loop body: "failed to solve for
   timepoint coverage".** CG's three barriered dots compile; BiCGSTAB(4)'s 22
   do not, in every compile. Its dots are unbarriered, like BiCGSTAB's, and
   the CUDA results were bit-identical over 5 runs of the same binary (the
   race of landmine 12 / the CG `pAp` bug did not appear).

## Performance flags — what actually helped

Measured on this machine; re-measure before trusting any of it
elsewhere.

- `--iree-llvmcpu-distribution-size` (CPU) defaults to **64**, tuned for
  ML tensor shapes and pathological for FEM vectors. Sized from DOF
  count and worker threads by `_mlir_distribution_tile`; worth
  1.6–1.8× on large solves, and the win is mostly *serial* (tiny tiles
  also defeat vectorisation).
- `--iree-dispatch-creation-enable-aggressive-fusion` (which
  `--iree-opt-level=O2` turns on) **breaks compilation**: it fuses
  elementwise producers into the CG dot reduction and materialises
  full-length vectors as `memref.alloca`, scaling linearly with DOFs
  (4 MB at 251k). Raising the stack limit compiles but segfaults — the
  compile-time check is protective, not conservative.
- `--iree-opt-data-tiling=true` is **+68% slower** here; relayout cost
  swamps 9×9 element contractions.
- The four LLVM backend flags (loop vectorisation / SLP / unrolling /
  interleaving) all default off and turning them on does nothing —
  IREE vectorises at the MLIR level first.
- `--iree-llvmcpu-reassociate-fp-reductions` is worth ~3.4% but costs
  bit-exactness; left off so the goldens stay exact.

## Debugging playbook for MLIR failures

What worked repeatedly:

1. Reproduce at TINY size (8×8, order 1, 2-4 steps) — same error class,
   seconds per iteration.
2. Bisect along ONE axis at a time via generated variants in
   `tmp/task104/`-style scratch scripts (constant-vs-t-dep BC,
   CG-vs-BiCGSTAB, once-vs-per-step operator).
3. Diff emitted `.mlir` between a working and failing variant with SSA
   numbers and shapes normalized (`%v\d+ → %v`,
   `tensor<...> → tensor<N x f64>`) — the real difference is usually
   3-10 lines.
4. Scan for structural hazards mechanically (duplicate operands in
   `scf.while` inits and `func.call`s).
5. Remember: `iree-compile` succeeding means nothing for this bug class
   — failures appear at first `invoke` of the affected kernel.
6. For compile-time stream errors ("timepoint coverage"): marker-based
   bisection — stub function bodies to `return %arg`, cut loop bodies
   at emitted `//` comment markers with a synthetic yield tail, and
   binary-search the first failing section (pattern in
   tmp/task_nl/reduce_step.py).
