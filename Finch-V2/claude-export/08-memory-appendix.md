# 08 — Memory appendix (verbatim)

Raw contents of the previous agent's persistent memory directory
(`~/.claude/projects/-home-budvin-research-Finch-V2/memory/`).
The substance is woven into files 02–06; this appendix preserves the
originals so a new agent can seed its own memory system from them.

---

## `MEMORY.md`

```markdown
- [Never search from /](feedback_find_root.md) — don't run `find /` even with depth caps; start from a specific directory.
- [Example outputs under output/<example>/](feedback_example_output_dir.md) — all example artefacts (codegen, VTU/PVD) go to `output/<name>/`, computed from `@__DIR__`, not `/tmp` and not CWD.
- [No hand-rolled parsers](feedback_no_hand_rolled_parsers.md) — vendor a single-header lib (e.g. nlohmann/json) into `src/codegen/loaders/<target>/` instead of writing parsers by hand.
- [Use project tmp/, not /tmp or root](feedback_project_tmp_dir.md) — my own scratch listings/logs go under `<project>/tmp/`, never `/tmp/...` or `/<anything>` at root.
- [`:cg` on non-symmetric = user misconfig](project_solver_choice_nonsymmetric.md) — C++ Eigen CG fails visibly on advection/CDR while Julia Krylov CG happens to converge; check solver choice before chasing codegen bugs.
- [MLIR types use ASCII `x`, never `×`](feedback_mlir_ascii_x.md) — `tensor<Np x Nq x f64>` in emit strings and doc comments; MLIR parser rejects the Unicode multiplication sign.
- [No shortcuts on IR-driven codegen](feedback_no_shortcuts.md) — when the task is "codegen for full IR", write a real walker that dispatches on node types, not a hardcoded fast path for one problem shape.
- [Tensor shapes match the problem's dim](feedback_dim_natural_shapes.md) — don't over-allocate scratch buffers (e.g. `_xq` shape (3, Nq) in 2D) just to keep a fixed downstream signature; pass `0.0` at the call site or fix the signature instead.
- [IREE 3.11 scf.forall stream crash](project_iree_3_11_scf_forall_bug.md) — MLIRTarget falls back to scf.for; walker state is already wired for scf.forall so flip is small when the upstream bug lands.
- [b_global scatter = `iree_linalg_ext.scatter`](project_iree_linalg_ext_scatter_for_b_global.md) — single-op scatter-add replaces nested scf.for; use for any new scatter-add pattern.
- [Simple commit messages](feedback_simple_commit_messages.md) — one-line subject; skip long rationale bodies and verification lists.
- [No backward compat](feedback_no_backward_compat.md) — sweep and modify freely; robust foundation over compatibility; OK to break tests during phased refactors as long as final state works.
- [No ulimit -s unlimited](feedback_no_ulimit_unlimited.md) — never set unbounded stack; it masks real overflow signals. Test with default stack; if it crashes, that's the honest signal.
- [IREE aliased iter_args bug](project_iree_aliased_iter_args_bug.md) — same SSA into two scf.while iter_args → runtime OUT_OF_RANGE; materialize distinct buffers in solver loops.
```

---

## `feedback_dim_natural_shapes.md`

```markdown
---
name: feedback-dim-natural-shapes
description: Keep tensor shapes aligned with the problem's actual dimension (1D/2D/3D). Don't pad tensors to a maximum dim (e.g. `_xq` always shape (3, Nq) even in 2D) just to make some downstream API happy — fix the API instead.
metadata:
  type: feedback
---

When a downstream node (e.g. a coefficient call signature) wants a fixed number of args regardless of the problem dim, do NOT solve that by over-allocating tensors and zero-padding the extras. Fix it at the SOURCE:

* Pass literal `0.0` (via `IRLit(0.0)`) at the call site for the missing dimensions, instead of reading from a padded scratch buffer.
* Or narrow the call signature to only the args the dim uses.

Padding produces MLIR that has to invent `linalg.fill 0 + tensor.insert_slice` dances, and buys nothing at the Julia layer either — those zero reads only work because Julia mutates in place. It's a leaky abstraction.

Rule: every scratch tensor's shape should match what the enclosing loop actually iterates. If a coefficient body reads a component that doesn't exist for this dim, that's a call-site problem, not a shape problem.
```

---

## `feedback_example_output_dir.md`

```markdown
---
name: example outputs live under output/<example>/
description: All Finch v2 example artefacts (codegen files, VTU/VTK output) go under output/<example_name>/ in the project root, not /tmp.
type: feedback
originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---
When creating or modifying Finch v2 examples, route all generated
artefacts (codegen `.cpp` / `.h` / `CMakeLists.txt` / data dirs, VTU /
VTK / PVD output) to `output/<example_name>/` under the project root —
**not** `/tmp/` and **not** the example's CWD.

**Why:** the user wants to inspect example outputs (browse the
generated C++, open the `.pvd` in ParaView) and `/tmp` is volatile +
hidden; per-example dirs scattered next to `.jl` files clutter the
examples directory.

**How to apply:** in every example script, compute the output path
relative to `@__DIR__` so the example runs correctly regardless of the
caller's CWD:

```julia
const OUT_DIR = joinpath(@__DIR__, "..", "output", "<example_name>")
mkpath(OUT_DIR)
output_values(u, joinpath(OUT_DIR, "<example_name>"); ...)
```

For `CppTarget`, point `out_dir` at `OUT_DIR`. For `time_stepper(...;
trajectory_basename = ...)`, pass `joinpath(OUT_DIR, "<example_name>")`.

`output/` is one shared top-level directory at the project root with
one subdirectory per example — keeps everything browsable in one place.
Add `output/` to `.gitignore` if not already present.
```

---

## `feedback_find_root.md`

```markdown
---
name: never find from /
description: Don't run `find /` or any recursive search from the filesystem root.
type: feedback
originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---
Never run `find /` (or any recursive search from `/`).

**Why:** the user pushed back when I ran `find / -maxdepth 4 -name "..."`. Even with a depth cap, traversing from `/` is wasteful, hits paths the user doesn't care about (system dirs, mounts, etc.), and looks careless.

**How to apply:** when looking for a file whose location is unclear, start from the most specific reasonable directory — the v2 repo `/home/budvin/research/Finch-V2/`, `/tmp/`, the user's home, or wherever the recent CWD has been. If a generated file is "missing", first check the CWD that the last command ran in (Bash tool's session-cwd note tells you when it resets), then sweep the small set of plausible roots one at a time.
```

---

## `feedback_mlir_ascii_x.md`

```markdown
---
name: feedback-mlir-ascii-x
description: "In MLIR tensor / vector types always use the ASCII `x` character, never the Unicode multiplication sign `×`."
metadata: 
  node_type: memory
  type: feedback
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

Use `tensor<Np x Nq x f64>`, not `tensor<Np × Nq × f64>`.

**Why:** MLIR's parser recognises only the ASCII `x` (LATIN SMALL LETTER X) as the shape-dimension separator in tensor / vector / memref types. The Unicode `×` (MULTIPLICATION SIGN) is *not* accepted and produces confusing parse errors. All MLIR frontends (linalg, tensor, arith, etc.) follow this convention — the type grammar is `tensor<dim x dim x ... x element_type>`.

**How to apply:** When emitting MLIR text from Julia (`_ml_line!(em, "tensor<$Np x $Nq x f64>")`, `_mlir_render_*` helpers, doc comments in `mlir_target.jl`), never interpolate `× `. The same rule applies to comments *inside* the emitted `.mlir` when they reference tensor shapes — mixing the two sows confusion during grep / diff work.
```

---

## `feedback_no_backward_compat.md`

```markdown
---
name: no-backward-compat
description: "Don't preserve backward compatibility when doing refactors. Modify any part of the code freely — the goal is a robust foundation, not compatibility."
metadata: 
  node_type: memory
  type: feedback
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

Don't try to preserve backward compatibility during refactors. Modify any part of the code freely — API signatures, IR schemas, tensor names, config fields, driver structure, tests. The goal is a **robust foundation for future plans**, not compatibility with the current shape.

**Why:** User explicitly stated (matrix-free MLIR refactor, 2026-08-05): "dont try to be backward compatible when doing new things. you are free to modify any part of the code. we dont care about compatibility. we care about being a robust foundation for future plans." Half-migrated dual paths and back-compat shims accumulate complexity and hide the real design.

**How to apply:**
- No opt-in / dual-path dispatch to keep both old + new working "just in case." Pick the new design and go.
- Fine to break tests during intermediate phases of a multi-phase refactor — everything must work at the end, not at every intermediate commit.
- Retire dead code eagerly. If a function / IR node / config field is no longer emitted, delete it (not "kept for future dim checks" or "legacy call sites may still use it").
- No `renamed_to` shims, deprecation warnings, or fallback branches. Sweep every call site and remove the old form.
- Ask about scope for large refactors up-front, then execute without hedging inside.
```

---

## `feedback_no_hand_rolled_parsers.md`

```markdown
---
name: No hand-rolled parsers when a small lib will do
description: For utility code like JSON/XML/YAML parsers in generated C++ output, vendor a known header-only library instead of writing one by hand
type: feedback
originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---
When the C++ codegen needed JSON parsing, the initial implementation hand-rolled
a tiny recursive-descent parser. User pushed back: vendor nlohmann/json (single
header) and let the codegen copy it alongside other loader files.

**Why:** Hand-rolled parsers are bug magnets (the original parser threw `stoll` in
the middle of valid manifests), and shipping ~30 KB of header-only code for a
well-known parser is much easier to maintain than a custom one.

**How to apply:** When generating C++ (or any non-Julia target) that needs
parsing, dependency-light helpers, or numeric utilities, prefer pulling in a
single-header library and stashing it in `src/codegen/loaders/<target>/` so the
codegen can copy it. Same logic for any future MATLAB / Fortran / Rust targets:
don't reinvent json/yaml/xml/argparse — vendor a tiny lib.

If a header isn't trivially redistributable (license issues, multi-file libs),
flag it and ask the user.
```

---

## `feedback_no_shortcuts.md`

```markdown
---
name: feedback-no-shortcuts
description: "Don't cut scope on Finch codegen work — implement things properly through the IR, even when the task is large. The user prefers taking the time to build the correct abstraction over shipping a hardcoded fast path."
metadata: 
  node_type: memory
  type: feedback
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

When faced with a large codegen task (e.g. "implement full MLIR codegen from the L3.5 IR"), do **not** shortcut by hardcoding one problem shape and calling it done. The user wants proper IR-walking implementations that generalise across problem types (multiple K/M groups, arbitrary coefficient expressions, face BCs, vector coefficients, &c.).

**Why:** Hardcoded fast paths accumulate technical debt — every new example needs another hand-coded pattern, and the "MLIR backend" becomes a set of stapled-together templates instead of a real backend. The user explicitly said "you have all the time in the world" when I proposed narrowing to a hardcoded Neumann emit.

**How to apply:** When the task is "implement codegen for full IR", the deliverable is a walker that dispatches on each L3.5 IR node type. Take the time to design tensor / SSA / scope bookkeeping properly, write a body-expression → payload compiler, handle multiple accumulators cleanly. Test at multiple problem shapes — a regression run at one shape is not a proof of generality. If a piece is genuinely deferred (e.g. time stepping), say so explicitly rather than doing a partial hardcoded version.
```

---

## `feedback_no_ulimit_unlimited.md`

```markdown
---
name: no-ulimit-unlimited
description: "Do not run `ulimit -s unlimited` — it masks real stack-overflow signals and is genuinely dangerous"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

Do not run `ulimit -s unlimited` (or any `ulimit -s <huge>`) in shell commands.

**Why:** It's a system-wide change that masks real stack-overflow signals from
runtime crashes. If code was going to fail with a stack overflow at the real
limit (typically 8 MB on Linux), we want to see that failure — not paper over
it and let it corrupt neighbouring memory silently.

**How to apply:** When testing whether an IREE-compiled kernel actually fits in
stack after the `--iree-llvmcpu-fail-on-out-of-bounds-stack-allocation=false`
flag, just run it with the default stack limit. If it works, good — the
stack allocations were bounded enough. If it segfaults, that's the honest
signal that the code is stack-hungry and needs a structural fix (heap
promotion, restructure emit, etc.), not a workaround.
```

---

## `feedback_project_tmp_dir.md`

```markdown
---
name: Use project tmp dir, not /tmp or root
description: Scratch files (listings, logs, intermediate scripts) belong in the project's `tmp/` dir, not in /tmp or anywhere at filesystem root
type: feedback
originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---
When I need a scratch file (test listing, intermediate output, working script that's not part of the actual codebase), write it under `<project root>/tmp/`. For Finch-V2 that is `/home/budvin/research/Finch-V2/tmp/`. Create the dir with `mkdir -p` if it doesn't exist yet.

**Why:** The user explicitly corrected me when I wrote `/tmp_myaccount_listing.txt` at the filesystem root. `/tmp` was already 100% full (32 GB tmpfs exhausted) so writing more there would compound an active problem, and root-level paths are not theirs to litter in. Project-local `tmp/` keeps scratch contained, owned by the project, and easy to wipe.

**How to apply:** For any `>`, `tee`, `mktemp`, or write-to-file I do for my own analysis (NOT artefacts the example/test code itself produces, those follow the example_output_dir rule), the path goes under `<project>/tmp/`. Don't write to `/tmp/...` and don't write to `/<anything>` at root. If the project has no `tmp/` dir yet, create it first.
```

---

## `feedback_simple_commit_messages.md`

```markdown
---
name: simple-commit-messages
description: "Keep commit messages short and to the point — one-line subject plus brief body only if the \"why\" isn't obvious from the diff. Skip elaborate rationale sections and bulleted lists of deleted symbols."
metadata: 
  node_type: memory
  type: feedback
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

Keep commit messages simple. One-line subject; a brief body only if the reason isn't obvious from the diff. Don't add long rationale sections, bulleted lists of deleted symbols, "verified: N/M tests" lines, or explanation-heavy paragraphs.

**Why:** User told me to keep messages simpler after several commits where I wrote 15-25 line bodies with detailed rationale, deleted-symbol tables, and verification results. Long bodies are noise the diff and PR description already cover.

**How to apply:** For every `git commit -m`:
- Subject: one clear line, conventional-commit style if useful (`fix:`, `refactor:`, etc.)
- Body: skip unless a non-obvious "why" needs recording. If used, keep to 1-3 short lines
- Do not enumerate every deleted function / renamed field / verification result — the diff shows what changed; PR description is the place for the walkthrough
- Skip `Verified: N/M tests pass, L∞ matches` — that belongs in the user-facing message when reporting done, not in the commit
- Keep the `Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>` footer
```

---

## `project_iree_3_11_scf_forall_bug.md`

```markdown
---
name: iree-3-11-scf-forall-bug
description: "IREE 3.11 rejects both scf.forall AND pcf.loop at input function scope. scf.forall crashes stream's AffinityAnalysis (no case handler); pcf.loop is marked explicitly illegal at input. Both are codegen-layer constructs, produced INSIDE dispatch regions by tiling passes. MLIRTarget stays on scf.for at input scope."
metadata: 
  node_type: memory
  type: project
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

`MLIRTarget` emits the element (and face-list) loop as `scf.for` with `iter_args` threading K accumulators + b-scatter buffers. Every write inside the loop is to a disjoint slot (`IRWriteTriplets` for K, `IRWriteScatterSlice` for b) so `scf.forall` + `tensor.parallel_insert_slice` would be the natural MLIR — but IREE 3.11 rejects it, and `pcf.loop` too.

## Investigations tried (all failed, all rooted in the same design constraint)

**1. Plain `scf.forall` at input scope (verified 2026-07-25).** `AffinityAnalysis` in `iree/compiler/src/iree/compiler/Dialect/Stream/Analysis/Affinity.cpp` has explicit case handlers for `scf::ForOp` / `scf::WhileOp` / `scf::IfOp` / `scf::YieldOp` / `scf::ConditionOp` — but **zero** handling for `scf::ForallOp`, `scf::InParallelOp`, or `tensor::ParallelInsertSliceOp`. `grep -r "Forall\|forall"` on the entire Stream dialect returns nothing. The `scf::YieldOp` case asserts `unhandled scf yield parent` when the parent isn't recognised. `iree-compile --compile-to=flow` accepts it (outlines each iteration into per-element `flow.dispatch` cleanly); `--compile-to=stream` segfaults in `CloneToConsumersPass`.

**2. `scf.forall` with `#iree_codegen.workgroup_mapping<x>` attribute (verified 2026-07-26).** Suggested by the `-iree-codegen-convert-workgroup-forall-to-pcf` pass docs. The attribute is a codegen-only concept — `grep -rln "workgroup_mapping"` across IREE's Stream / Flow dialects returns zero. Adding the mapping doesn't help Stream's AffinityAnalysis: same crash location.

**3. Preprocessing pipeline with `iree-codegen-convert-workgroup-forall-to-pcf` (verified 2026-07-26).** Tried `--iree-preprocessing-pass-pipeline='builtin.module(func.func(iree-codegen-convert-workgroup-forall-to-pcf))'`. The pass didn't run (no `pcf.loop` appeared in `--mlir-print-ir-before-all` output; no `IR Dump Before ConvertWorkgroupForallToPCF` header) — the codegen-namespaced pass isn't exposed at the preprocessing stage. Same crash regardless.

**4. Pre-converted `pcf.loop` fed directly to iree-compile (verified 2026-07-26).** Ran `iree-opt --pass-pipeline='builtin.module(func.func(iree-codegen-convert-workgroup-forall-to-pcf))'` standalone to produce `pcf.loop` MLIR, then fed to `iree-compile`. Got explicit error: `failed to legalize operation 'pcf.loop' that was explicitly marked illegal`. So `pcf.loop` is also codegen-layer only, not accepted at input.

## Root cause (design)

IREE 3.11's model is:
1. Input MLIR: `linalg.generic` / other tensor ops at function scope
2. Flow: outline dispatches
3. Stream: schedule dispatches
4. HAL: convert to executables
5. **Codegen** (per executable): tile `linalg.generic` inside dispatches into `scf.forall` with `workgroup_mapping` via `TileAndDistributeToWorkgroupsUsingForallOpPass` (in `Codegen/Common/TileDispatchUsingForall.cpp`), then convert to `pcf.loop` via `ConvertWorkgroupForallToPCF` for the LLVMCPU/GPU backends.

So `scf.forall` (with or without workgroup_mapping) and `pcf.loop` are **codegen outputs**, not codegen inputs. There's no supported way to express workgroup-parallel `scf.forall` at input scope.

## How to apply

- Keep `scf.for` at input scope for MLIRTarget's outer element / face loops.
- Intra-iteration `linalg.generic` ops (which dominate compute — Ke assembly, gradient / coord builds, coefficient evaluation) ARE tiled + vectorised by IREE's LLVMCPU codegen. That's the ILP / vector win we already get.
- The walker's `em.in_forall` / `em.forall_deferred` state + the `if em.in_forall` branches in `_mlir_emit_write_triplets` and `_mlir_emit_write_scatter_slice` are kept as dormant infrastructure. `_mlir_emit_scffor_skeleton` in `src/codegen/mlir_target.jl` can be swapped for a forall skeleton in one place if a future IREE version grows Stream-side ForallOp support.
- **Real path forward if outer-loop workgroup parallelism becomes critical**: restructure the walker so the outer loop is expressed as ONE batched `linalg.generic` per phase with `e` as an outer parallel iterator axis (fuse every per-element intermediate into one body). That's the input shape IREE natively expects and will tile into `scf.forall` itself in codegen. Substantial refactor.

Related: [[iree-linalg-ext-scatter-for-b-global]] — the b-vector assembly uses `iree_linalg_ext.scatter` after the loop, mirror of the K COO family.
```

---

## `project_iree_aliased_iter_args_bug.md`

```markdown
---
name: iree-aliased-iter-args-bug
description: IREE 3.11 runtime OUT_OF_RANGE (hal.command_buffer.copy_buffer) when one SSA tensor feeds two scf.while iter_args — always materialize distinct buffers
metadata: 
  node_type: memory
  type: project
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

Passing the same tensor SSA value into two `scf.while` iter_args (e.g.
`%r = %v396, %rhat = %v396` or one zero-fill as both `%p` and `%v`)
makes IREE 3.11's stream pass insert a `hal.command_buffer.copy_buffer`
that fails at RUNTIME with `OUT_OF_RANGE; indirect buffer reference
slot 0 is out range of the declared binding capacity`. Triggered
reliably when the producer chain includes the in-callable t-dep
Dirichlet evaluation; the static path sometimes gets away with it.

**Why:** compile succeeds silently — the failure only shows on invoke,
and only for some producer chains, so it looks like a t-dep-Dirichlet
or BiCGSTAB bug when it's really iter_arg aliasing.

**How to apply:** in solver-loop emitters (`_mlir_emit_bicgstab!`,
future Newton/GMRES loops), give every loop-carried tensor its own
materialized buffer: separate `tensor.empty + linalg.fill` per zero
init, and a real elementwise copy (axpby with β=0) when an init value
is reused (r_hat = copy of r0). Related: [[iree-3-11-scf-forall-bug]].

**Second variant (same OUT_OF_RANGE error):** feeding a function
ARGUMENT tensor directly as the update operand of
`iree_linalg_ext.scatter` (the x0 Dirichlet preload with precomputed
`%arg_dirichlet_values_bc_<i>`) inside a module whose BiCGSTAB loop
gets inlined around it. CG tolerates it; BiCGSTAB does not. Fix in
`_mlir_emit_one_solver_callable!`: axpby-copy any `%arg_`-backed
values tensor before scattering. Rule of thumb: never let raw args or
shared SSA values feed scatter updates / while iter_args — always
materialize a fresh local tensor first.
```

---

## `project_iree_linalg_ext_scatter_for_b_global.md`

```markdown
---
name: iree-linalg-ext-scatter-for-b-global
description: "MLIRTarget's b_global assembly is a single `iree_linalg_ext.scatter` with unique_indices(false) + addf — replaces a nested scf.for that IREE turned into per-DOF host-side flow.tensor.load/store."
metadata: 
  node_type: memory
  type: project
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

`_mlir_emit_element_loop` builds a per-element `be_all: tensor<nel x Np x f64>` inside `scf.for`, then after the loop closes emits a **single** `iree_linalg_ext.scatter` op with `dimension_map = [0]`, `unique_indices(false)` and a body that does `arith.addf` between the incoming value and the current one. The indices tensor comes from `loc2glb - 1` (0-based) reshaped to `tensor<Ntot x 1 x i32>`. Same pattern in `_mlir_emit_face_list_loop`, using `bdry_face_list_<bid>[f, 0] - 1` → `loc2glb[e_face_0, i] - 1` as the index source.

**Why:** the previous emit (nested `scf.for` with `tensor.extract`/`arith.addf`/`tensor.insert` per DOF) became host-side `flow.tensor.load` / `flow.tensor.store` in a per-DOF loop after IREE flowered it. That was pathologically slow (nel × Np = 2304 host dispatches for a 16×16 Poisson mesh) and also happened to trigger the [[iree-3-11-scf-forall-bug]] in the stream stage.

**How to apply:** For any new scatter-add pattern (b, b_face, Robin face-mass rhs, …), express it as `iree_linalg_ext.scatter` rather than emitting a hand-rolled `scf.for` chain. The atomic-add semantics come for free with `unique_indices(false)` on CPU, and the whole scatter is one dispatch. Only fall back to nested `scf.for` if the pattern genuinely can't be expressed as a scatter (rare — even bin-sort style patterns fit).
```

---

## `project_solver_choice_nonsymmetric.md`

```markdown
---
name: project-solver-choice-nonsymmetric
description: "In Finch, `:cg` on non-symmetric problems (advection / CDR / any weak form with `dot(b, grad(u))*v`) is a user misconfiguration, not a codegen bug — Julia's `KrylovJL_CG` happens to converge acceptably but Eigen's `ConjugateGradient` produces a visibly-skewed solution."
metadata: 
  node_type: memory
  type: project
  originSessionId: de2b6c77-bba2-47ca-a073-0ef17bfe138b
---

CG (`solver = :cg`) requires a symmetric-positive-definite `K`. Any Finch weak form that includes an advection / convection term (e.g. `dot(b, grad(u))*v`) or non-symmetric coefficient couples yields a non-symmetric `K`. On such problems:

- **Julia backend (`KrylovJL_CG`)**: often converges to acceptable accuracy (~1e-8) — the iteration is "wrong theoretically" but numerically well-behaved for mild advection.
- **C++ backend (`Eigen::ConjugateGradient`)**: uses a much tighter default tolerance + Jacobi preconditioner and typically terminates at `maxIter` with a *visibly wrong* solution (skewed / non-symmetric error patterns).

**Why:** Julia's `KrylovJL_CG` and Eigen's `ConjugateGradient` implement the same theoretical algorithm but with very different defaults (max iters, tolerance, preconditioner). Neither is guaranteed to converge for non-SPD matrices; they only differ in *how* they fail.

**How to apply:** When a user reports "the C++ solution looks skewed but Julia looks fine" on a problem with advection or non-symmetric terms, first check `ctx.config.solver`. If it's `:cg`, that's the bug — not the codegen. Recommend `:bicgstab` / `:gmres` for iterative or `:default` / `:lu` for direct. The vector-coefficient codegen path (`_cpp_emit_coefficient_helpers`, `_cpp_coef_eval_call_str`) *is* correct as of 2026-07-20; don't re-investigate it for skew reports without first ruling out solver choice.
```

