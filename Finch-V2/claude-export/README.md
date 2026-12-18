# Finch V2 — agent knowledge transfer

This directory is a full knowledge export for continuing work on Finch V2
with a fresh agent (Claude or otherwise). It captures everything the
previous agent knew that is NOT already obvious from the code: history,
design rationale, hard-won IREE workarounds, the user's working
preferences, verification baselines, and the roadmap.

Read order for a fresh agent:

| File | What it covers |
|---|---|
| `01-project-and-state.md` | What Finch V2 is, environment (incl. the GPU), current git state, what works today, the example inventory |
| `02-architecture.md` | The full pipeline: API → tracing → traits → planner → IRProgram → backends → drivers, with a file/function map |
| `03-mlir-backend-and-iree.md` | MLIR kernel split, slot plumbing, CPU/CUDA device targeting, driver buffer lifetime, solver callables — and the 18-entry IREE bug list with workarounds (**read before touching mlir_target.jl**) |
| `04-working-agreements.md` | The user's standing preferences and correction history — follow these exactly |
| `05-verification-playbook.md` | How to verify changes: commands, golden numbers, the cross-backend twin pattern |
| `06-history-and-lessons.md` | Complete project timeline (~120 commits condensed) + every bug found and the lesson each taught |
| `07-roadmap.md` | What comes next and how the current design anticipates it |

Two sources of truth that this export complements but does not replace:

- **`docs/specs/*.md`** in the repo — 18 living design documents, kept
  current alongside code changes (that's a standing rule). Start with
  `00_overview.md`, `04_fem_ir.md`, `14_mlir_batched_linalg.md`,
  `15_operator_verbs.md`. The top-level `README.md` is the user-facing
  entry point.
- **The test suite** (`test/runtests.jl`, 413 assertions) — encodes the
  behavioral contract, including emission-level assertions about the
  MLIR phase split. Three opt-in runners sit beside it:
  `test/examples.jl`, `test/mlir_goldens.jl` and `test/showcases.jl`.

The single most important operational rule, repeated here because
everything else depends on it: **after any change, run the suite AND
regenerate + build + run the MLIR examples; constant-coefficient
problems must stay bit-identical to the golden numbers in
`05-verification-playbook.md`, unless the emitted arithmetic changed on
purpose.** The user routinely checks these.

Since the CUDA target landed there is a second rule of the same kind:
**a change to the MLIR path is not verified until a time-stepping CUDA
case has run.** Two separate IREE bugs were invisible on CPU and on
static CUDA, and surfaced only there.
