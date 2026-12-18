# 04 — Working agreements with the user

These are standing preferences, most learned from explicit corrections.
Violating them costs trust. Follow exactly.

## Engineering philosophy

- **No backward compatibility, ever.** Modify anything freely — API,
  IR schemas, tensor names, tests. No dual paths, no shims, no
  deprecation warnings. It's fine to break tests MID-refactor, but
  everything must be green at the end. Retire dead code eagerly.
  (User, verbatim: "we care about being a robust foundation for future
  plans.")
- **No shortcuts on IR-driven codegen.** When the task is "codegen for
  the full IR", the deliverable is a real walker dispatching on node
  types — never a hardcoded fast path for one problem shape. Test at
  multiple problem shapes. If something is deferred, say so explicitly
  with a typed error, don't fake it.
- **One place to manage closed sets.** Phase names live ONLY in
  `ir/program.jl` as constants with constructor validation. Apply the
  same instinct to any new finite name set.
- **Naming convention for operator handles**: `<matrix>_op` for
  single-role, `<matrix>_matvec_op` / `<matrix>_solve_op` when one
  matrix has two roles. (`K_op, M_matvec_op, M_solve_op, A_op`.)
- **Tensor shapes match the problem's dim.** Never over-allocate
  scratch (e.g. a (3, Nq) coord buffer in 2-D) to keep a fixed callee
  signature — pass `IRLit(0.0)` at the call site or narrow the
  signature.
- **No hand-rolled parsers** in generated code — vendor a single-header
  library (nlohmann/json lives in `src/codegen/helpers/cpp/json.hpp`).
- **Update `docs/specs/*.md` alongside code changes** — a standing
  instruction ("while doing this refactor update the plans/docs along
  the way accordingly").
- Only Julia + MLIR targets. MATLAB and C++ targets are retired; don't
  resurrect them. MLIR covers both CPU and CUDA via
  `MLIRTarget(device = ...)` — GPU support is not a separate backend.

## Process & hygiene

- **Commits**: one-line subject, no long bodies, no verification lists.
  Footer: `Co-Authored-By: <model name> <noreply@anthropic.com>`.
  Commit code changes when a piece of work lands; do NOT commit when the
  change is example-only and the user said so ("dont git commit unless
  we need modifications to mlir codegen as well" — that instruction was
  for a specific task, but ask yourself which regime you're in).
- **Example outputs** → `output/<example>/` computed via
  `joinpath(@__DIR__, "..", "output", "<name>")`. Never `/tmp`, never
  CWD-relative.
- **Agent scratch** (analysis scripts, logs, twins) →
  `<repo>/tmp/` (e.g. `tmp/task104/`, `tmp/logs/`). Never system `/tmp`,
  never root-level paths.
- **Never search from `/`** (`find /` even depth-capped) — start from
  the repo or another specific dir.
- **Never wait on `pgrep -f "<pattern>"`** where the pattern appears in
  your own command line — it matches itself and the loop never exits.
  Bracket a character (`[t]est/runtests`) or wait on a marker string in
  a log file. This has cost real time more than once.
- **Never `ulimit -s unlimited`** — masks real stack-overflow signals.
  Run with default stack; a segfault is the honest signal.
- **Don't run big examples for verification.** If an example has
  `elsperdim` in the hundreds, make a TEMPORARY downsized copy in
  `tmp/` (fix its relative OUT_DIR!), run that, delete it after. Leave
  the example file untouched.
- Clean up scratch output dirs (`output/river_dbg_*` etc.) when done.
- The user edits files mid-session (examples especially). Diffs arrive
  as system notes — incorporate them, never revert silently.

## Numerical / solver rules

- **`:cg` on a non-symmetric operator is user misconfig** — advection ⇒
  `linear = :bicgstab`. Julia's Krylov CG sometimes happens to converge
  where the MLIR CG visibly fails; check solver choice before chasing
  "codegen bugs".
- Weak-form sign conventions (residual form): see the end of
  `02-architecture.md`. For the `+κ∇u∇v` heat form, Neumann/Robin
  payloads carry a −κ factor.
- Cross-backend agreement expectations: constant problems are
  **bit-identical** across refactors; t-dep problems agree to solver
  tolerance (1e-5..1e-4 L∞ for CG, up to ~5e-4 for long BiCGSTAB runs).

## Communication

- Weekly PhD-meeting decks: raw `<section>` HTML fragments (reveal.js
  style) with `slide-title` / `slide-content` / `slide-table` /
  `language-julia code-block` classes — the user has CSS already.
  Files named `progress-M-D.html` at repo root, deliberately NOT
  committed. Content preference: new features + direction, real
  measured numbers, code samples where they help, not too much text per
  slide, don't dwell on examples.
- When reporting done: lead with the outcome, include the actual
  numbers, admit caveats plainly (e.g. Galerkin undershoot near sharp
  features), mention what was NOT done.
- The user reviews code between sessions and returns with concrete
  improvement lists — expect "make X consistent / centralize Y" items
  and treat them as small, verify-heavy refactors.

## Model/harness notes for a non-Claude successor

- The `Co-Authored-By` footer should name the actual model in use.
- The user types short, lowercase, fast messages; requests are precise
  even when informal. "report when everything is done" means: work the
  whole task list autonomously, verify everything, then one summary.
