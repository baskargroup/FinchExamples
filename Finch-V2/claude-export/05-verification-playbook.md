# 05 — Verification playbook

## The four verification layers

All four are scripts. Nothing here is a manual checklist any more.
Layer 1 is cheap and always run; 2–4 are opt-in because they invoke
`iree-compile` and CMake.

1. **Suite** (fast, always):
   ```bash
   cd /home/budvin/research/Finch-V2
   timeout 1500 julia --project=. test/runtests.jl
   ```
   Expected: `Finch v2 | 413  413` in ~4 min. Covers the parser /
   linearize / IR layers, emission-level MLIR assertions (five-kernel
   split, t-dep Dirichlet has no precomputed slot, Robin phase-split,
   per-BC unique scatters, nonlinear state-coef helpers, 3-D det/inv,
   BiCGSTAB, `math.powf`), and a manufactured-solution table.

   The MMS table (`@testset "manufactured solutions (accuracy + order)"`)
   is where new physics coverage goes — one row per problem. Rows with
   `rate = true` also solve at 2× resolution and assert the order of
   accuracy. That bound is a LOWER bound (`rate > order + 0.5`) because
   nodal values superconverge here (≈3.7–4.3 observed for p=2, ≈4.9–5.1
   for p=3, against a nominal p+1); it still catches a lost order, which
   is the failure a broken basis or quadrature rule actually produces.

   NOTE: don't run the suite concurrently with a big IREE build — flaky
   under resource contention; rerun cleanly before believing a failure.

2. **Example smoke** (after any change that touches public or internal API
   an example might reach into):
   ```bash
   julia --project=. test/examples.jl                    # every example
   julia --project=. test/examples.jl poisson mlir_heat  # substring filter
   ```
   Runs each example in its own process (`FINCH_TEST_WORKERS`, default
   2), asserts a clean exit. Julia-target examples get a full
   emit+solve; MLIR-target ones are emission-only. ~30 min for the full
   set at 2 workers.

   This exists because `examples/cdr_2d.jl` reaches into `Finch._…`
   internals for its optimisation report and silently broke when those
   were renamed — nothing else would have caught it.

3. **MLIR numerical goldens + cross-backend twin** (after any codegen or
   planner change) — small, canonical, fast:
   ```bash
   julia --project=. test/mlir_goldens.jl               # ~25 min
   julia --project=. test/mlir_goldens.jl poisson       # one example
   julia --project=. test/mlir_goldens.jl --skip-twin   # goldens only
   julia --project=. test/mlir_goldens.jl --twin-only --cuda   # twins only
   ```
   Compiles and RUNS the canonical MLIR examples (iree-compile + cmake +
   driver) and asserts recorded numbers; then solves one nonlinear problem
   on BOTH backends and compares node-by-node. A last section ("Newton /
   Krylov on MLIR") builds seven tiny projects per device: driver exit 3
   for a starved Newton and 2 for a starved Krylov, zero RHS stays zero,
   Dirichlet-only BiCGSTAB converges, and Julia twins for line search +
   guess + `pow` and for magnitudes 1e6 / 1e-12 (scale invariance). The
   final section ("Step schedules on MLIR") builds two schedule projects per
   device and compares every field and the monitor column with the Julia
   backend (`rel < 1e-7`): staggered Joule heating (quasi-static φ(T), BE
   Newton for T, an `update`, a monitor; measured 2.9e-9 CPU, 2.7e-9 CUDA —
   Newton/CG tolerance) and an x-periodic CDI run (forward Euler nonlinear;
   4e-15). This is the only automated
   check on the MLIR numerical path — the suite verifies MLIR at the
   emission level only, because compiling takes minutes.

   Only SMALL canonical problems belong here. The big showcases (phase
   separation, orbiting source, the 3-D plume) are minutes of compile
   plus simulation each and have no closed form — they live in
   `test/showcases.jl` (layer 4 below), which asserts physics
   invariants instead.

   Goldens live in the `golden_cases` table in that script, not here, so
   they cannot drift out of sync with the checker. Manufactured cases
   pass at `rel < 1e-5`, which checks the answer, not the bits, so read the
   printed `rel` after a change to the emitted arithmetic.

   | Quantity | Golden value |
   |---|---|
   | `mlir_poisson_2d` L∞ | `2.0711827029007424e-6` (re-recorded 2026-10-13; the always-split f64 dot of 8bc238a moved it by 2e-9) |
   | `mlir_heat_2d` L∞ at t=0.02 (u_step10) | `7.477403077160716e-5` |
   | `mlir_nonlinear_poisson_2d` L∞ | `4.048539514744931e-7` |
   | `mlir_sin_kappa_u_2d` L∞ | `2.118633091408029e-6` |
   | `mlir_heat_1d` L∞ (forward Euler, 500 steps) | `2.0589776281720873e-6` |
   | `mlir_periodic_advection_2d` L∞ vs exact (BE, 500 steps) | `0.02475614872012788` |
   | `mlir_burgers_1d` u_step50 range | `[0, 0.746539]` |
   | `mlir_allen_cahn_2d` u_step700 range | `[-1, -0.997017]` |
   | Julia↔MLIR twin (nonlinear Poisson, 2401 DOF, BiCGSTAB) | `1.221e-15` (was 2.4e-9 when it ran CG on the non-symmetric Jacobian) |
   | CPU↔CUDA device twin | `3.220e-15` |
   | t-dep Dirichlet boundary value (suite/tdep tests) | exactly `exp(-0.1) = 0.9048374180359595` |
   | Julia suite heat maxerr (log line) | `0.0016327476768089877` |

   The goldens print `rel 0.00e+00` when the emitted arithmetic did not
   change (`mlir_sin_kappa_u_2d` prints `2.00e-16`: it was recorded with 16
   digits). The three time-dependent ones were re-recorded 2026-11-05: since
   3245d1b the step is divided by dt, which moved the solutions by round-off,
   about 1e-14 relative to u. Record new values with `repr`, not from the log,
   whose `%.16g` does not round-trip.

4. **Showcase physics invariants** (before a release):
   ```bash
   julia --project=. test/showcases.jl          # ~25 min
   julia --project=. test/showcases.jl plume    # one of them
   ```
   Includes the two step-schedule examples: `mlir_cdi_periodic_2d` (mass
   drift < 1e-5, φ within [−0.01, 1.01]; the shape change after one turn
   of the slotted disk is printed, not asserted) and `mlir_rf_ablation_2d` (peak 55–80 °C, `Tmax ≥ T`, lesion
   area non-decreasing and non-zero, power falling as σ(T) rises).

## The cross-backend twin pattern (for problems with no closed form)

The strongest check we have: run the IDENTICAL problem on both backends
and compare final fields node-by-node. It needs no analytic solution, so
it covers problems that have none.

This is now automated — see the twin section of `test/mlir_goldens.jl`,
which solves the nonlinear Poisson problem on `JuliaCPUTarget` and
`MLIRTarget` with identical parameters and asserts agreement to
`rel < 1e-8`. A **device twin** (`--cuda`) does the same across
`device = :cpu` and `device = :cuda`, and additionally asserts the CUDA
kernel actually took the split-reduction path — the twin problem is
sized at 2401 DOF specifically to clear that threshold, because at
625 DOF it silently did not.

Both backends solve the same discrete system and differ only in Krylov
arithmetic order, so agreement should sit near solver tolerance; a
looser band means a real divergence. Do not loosen a tolerance to make
a twin pass without first checking what the number actually is — when
the CUDA split landed I relaxed the device twin to 1e-9 expecting tree
summation to shift the result, and it measured 2.8e-16, so the
tolerance went straight back to 1e-12.

To add a twin for another problem, copy that section and swap the
`setup!` closure — keep the solver, mesh, and order identical on both
sides (`:cg` vs `:bicgstab` alone will move the last digits).

Also probe PHYSICS, not just diffs — examples of checks that caught
real issues: boundary value tracks `exp(-t)` exactly; plume front
position = release-time × local velocity; obstacle interior stays ~100×
below plume; cross-stream spread ≫ pure-diffusion width; field min only
slightly negative (Galerkin undershoot ~1–3% of peak is normal near
sharp features; growing beyond that means the operator lost SPD or Pe_h
is too high).

## Debug-variant workflow

For a failing MLIR problem: write minimal variants into
`tmp/task104/<topic>/gen_<v>.jl` (tiny mesh, few steps, one axis changed
per variant), gen+build+run each, and diff normalized `.mlir` between
pass/fail (see the playbook at the end of `03`). Delete
`output/<debug dirs>` when finished.

## Run mechanics reference

- Generated example layout: `output/<name>/{src/<f>.mlir + .vmfb,
  helpers/main.cpp + loaders, build.sh, run.sh, data/*.bin,
  results/u_step*.bin + manifest.json + *.pvd/vtu}`.
- `run.sh` runs the driver then `Finch.finch_export` → VTU.
- In-process Julia backend: `Finch.run_emitted_julia!(ctx.target, u)`
  then `u.values :: (D, nnodes)`.
- Suite invocation is plain `julia --project=. test/runtests.jl`
  (Test.jl; RNG seeded).
