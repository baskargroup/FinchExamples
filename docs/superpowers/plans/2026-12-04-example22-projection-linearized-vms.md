# Example 22 (linearized projection NS, VMS, Nitsche) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the examples to Finch V2 dev `c424260`, then add Example 22 (the P2 note's stabilized projection scheme) with a lid-driven cavity and a channel case, run on Nova.

**Architecture:** Part 1 updates the one Finch checkout on each machine and migrates `common.jl` to the new solver-settings API; the 17 regression cases guard it. Part 2 is one `main.jl` with a case switch, forms as inline strings, as in Example 21.

**Tech Stack:** Julia 1.12 (`julia +1.12` on the laptop, plain `julia` on Nova), Finch V2 dev, SLURM on Nova, `tools/compare_runlog.py`.

**Spec:** `docs/superpowers/specs/2026-12-04-example22-projection-linearized-vms-design.md`

## Global Constraints

- Finch checkout: `~/Packages/Finch-V2` (laptop), `/work/mech-ai/suresh/packages/Finch-V2` (Nova), branch dev at `c424260`. Never edit Finch itself.
- Nova gets code only through `git pull` (never rsync). Commit and push only when the user says so.
- `scancel`/`scontrol` on Nova are the user's to run.
- A regression number that moves is reported with its cause before any file in `regression/` changes.
- Every deviation from the note is listed in the header of Example 22's `main.jl`.
- Comments and docs: plain words, no em dashes.

## Review Focus

- A run on the MLIR target after the migration: `finch_solver_kwargs` must still give BiCGSTAB + Jacobi there (test in Task 2).
- `old(phi, 2)` in Examples 7 and 8 after the `old()` change: numbers must match the references or the cause must be named (Task 3).
- Example 22 first step: BDF2 and second-order extrapolation need `u^oo`; the first step must use BDF1 and first-order extrapolation (Task 5 test: one step from rest equals the BDF1 run's first step).
- Cavity pressure is all-Neumann: the pin must not change the velocity (Task 5: `NS_PREG` 1e-6 vs 1e-8, centerline difference below 1e-6).
- `NS_VMS=0` must still run (plain Galerkin), so a VMS regression is separable from a Nitsche one (Task 5).

---

### Task 1: Finch V2 to dev c424260 on the laptop

**Files:** none in this repository (`~/Packages/Finch-V2` is fast-forwarded).

- [ ] **Step 1:** `git -C ~/Packages/Finch-V2 merge --ff-only origin/dev`; expected HEAD `c424260`.
- [ ] **Step 2:** `julia +1.12 --project=$HOME/Packages/Finch-V2 -e 'using Pkg; Pkg.instantiate(); using Finch'`; expected: loads.
- [ ] **Step 3:** `julia +1.12 --project=. test/runtests.jl` in the Finch checkout; expected: all pass.

### Task 2: common.jl on the new solver API

**Files:**
- Modify: `common.jl` (`finch_solver_kwargs`)
- Test: `tools/test_common.jl`

**Interfaces:**
- Produces: `finch_solver_kwargs(julia_solver::Symbol; tol = 1e-9, max_iter = 500)` returns `(linear = linear_solver(...),)`, splatted into `init_finch` exactly as today, so no example changes. Julia target: `method = julia_solver, tol, max_iter`; MLIR targets: `method = :bicgstab, preconditioner = :jacobi, tol, max_iter`.

- [ ] **Step 1:** Change the three `finch_solver_kwargs` tests to the new shape: the result has the single key `linear`; on `julia` its method is the one asked for with the given tol and max_iter; in a fresh `mlir_cuda` process the method is `bicgstab` and the preconditioner `jacobi` (read the fields `linear_solver` actually stores from `Finch-V2/src/api.jl` first).
- [ ] **Step 2:** Run `julia +1.12 --project=$HOME/Packages/Finch-V2 tools/test_common.jl`; expected: those tests fail.
- [ ] **Step 3:** Implement; update the docstring.
- [ ] **Step 4:** Run the tests; expected: all pass.

### Task 3: regression on the laptop

- [ ] **Step 1:** Run `./run.sh` for Examples 1 to 5, 7, 31, Example 6 and 8 `circle`, Example 21 case A; compare each log with `python3 tools/compare_runlog.py --rtol R --atol A regression/<ref> <log>` using the tolerances of `tools/nova_submit_all.sh`.
- [ ] **Step 2:** For each failure: script error (fix the script, API change) or number change (find the cause in the Finch commits; report to the user; no reference file touched).
- [ ] **Step 3:** Commit `common.jl`, the test and any script fix when the user says so; push.

### Task 4: Nova

- [ ] **Step 1:** `ssh nova-key`: `git pull --ff-only` in `/work/mech-ai/suresh/packages/Finch-V2` (expected `c424260`), `Pkg.instantiate` with the Nova depot; `setup_iree(device = :cuda)` again only if the MLIR smoke run of `tools/nova_submit_mlir.sh` fails on a version mismatch.
- [ ] **Step 2:** `git pull` in `/work/mech-ai/suresh/projects/FinchExamples`; `bash tools/nova_submit_all.sh`.
- [ ] **Step 3:** When the jobs end, collect the verdict lines of each `nova_<jobid>.txt`; report the table.

### Task 5: Example 22, cavity

**Files:**
- Create: `Example22_NavierStokesProjectionLinearizedVMS2D/main.jl`, `run.sh`, `reference_ghia/ghia_re100.csv`, `matlabscripts/` plot script
- Modify: `README.md`, `tools/nova_submit_all.sh` (one line, after the reference exists)

- [ ] **Step 1 (throwaway, scratchpad):** a script with a vector unknown on a 4 x 4 mesh whose form has per-component Nitsche terms under `ds(b)` and a `tau*R` product with `lap`; expected: builds and solves on the Julia target. If a piece is rejected, report which and stop.
- [ ] **Step 2:** `main.jl` as the spec's Part 2 fixes it: variables, schedule, options and defaults, deviations in the header. `R`, `tau` and the boundary sums are Julia strings built by helpers (`resid(i, w)` for component i with predicted velocity `w`, `tau`, `nitsche_u(b, i, uD)`).
- [ ] **Step 3:** Checks at `NS_NEL=16`, short time: (a) one step with the defaults equals the first step of `NS_BDF=1 NS_EXTRAP=1`; (b) `NS_VMS=0` runs; (c) `NS_PREG=1e-6` and `1e-8` centerlines differ by less than 1e-6; (d) the divergence monitor stays bounded.
- [ ] **Step 4:** Cavity at 64 x 64 on the laptop to steady state; verdict line: max difference from Ghia's `u(0.5, y)` and `v(x, 0.5)`; expected below 0.02 (Ghia's table has three digits; 64 x 64 Q1).
- [ ] **Step 5:** Commit and push when the user says so; 128 x 128 on Nova through `tools/nova_run.sh`; store the log in `regression/`; README entry.

### Task 6: Example 22, channel

- [ ] **Step 1:** Case block `channel`: mesh `(4*NEL, NEL)` stretched to `[0, 4] x [0, 1]`, inflow `u = (4y(1 - y), 0)` and walls by Nitsche, outlet with the Neumann form of `g_ut` (zero normal gradient) and `phat^D = 0` by the Nitsche form of `g_phat`; no pressure pin.
- [ ] **Step 2:** Verdict: max error of `u_x` against `4y(1 - y)` at `x = 3` and the pressure gradient against `-8/Re`; expected both below 1e-2 relative at `NEL = 32`.
- [ ] **Step 3:** Nova run, reference log, README, as in Task 5.

### Task 7: MLIR target on Nova

- [ ] **Step 1:** Cavity with `FINCH_TARGET=mlir_cuda` through `tools/nova_submit_mlir.sh`; expected: the Julia run's verdict within the script's tolerances. A build failure of the MLIR target is reported with the error, not worked around in the forms.
