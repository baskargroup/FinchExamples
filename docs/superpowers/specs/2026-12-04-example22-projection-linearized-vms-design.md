# Example 22: linearized projection Navier-Stokes with VMS and Nitsche (design)

Date: 2026-12-04. Source note: `~/Library/CloudStorage/Dropbox/ISU/Projects/P2_ProjectionLinearized/main.tex`.

## Intent

Implement the stabilized weak forms of the P2 note in Finch V2 and run them on Nova. First case:
lid-driven cavity (user's choice, fastest). Second case, after the first is verified: channel flow.
More cases later. This needs the latest Finch V2 dev, which breaks the existing examples, so the
update and the migration of the examples are part of the work.

## Goals, non-goals

- Goals: Finch V2 at dev `c424260` on the laptop and Nova with all 17 regression cases passing or
  their changes explained; Example 22 with the cavity matching Ghia et al. (1982) at Re = 100; then
  channel flow matching the Poiseuille profile; both run on Nova.
- Non-goals: 3D, octree meshes, turbulence cases, CDI coupling, slides.
- Anti-goal: a form in the code that differs from the note without being flagged. Every deviation
  is listed below and in the header of `main.jl`.

## Approaches

1. One `main.jl` with a `CDI_CASE` switch (`cavity`, `channel`), forms written once, case blocks
   set mesh, boundary lists and data. Chosen: it is the repository's rule (same equation and
   scheme, different test case) and how Example 21 is built.
2. One script per case. Rejected: duplicates the forms.
3. Strong Dirichlet conditions instead of Nitsche. Rejected: the note imposes them weakly; strong
   conditions stay only as a debugging switch (`NS_BC=strong`).

## Part 1: Finch update

- Fast-forward `~/Packages/Finch-V2` (clean, branch dev) from `172f4fb` to `c424260`;
  `Pkg.instantiate`; Finch `test/runtests.jl`.
- `common.jl`: `finch_solver_kwargs` returns `linear = linear_solver(method, preconditioner, tol,
  max_iter)`; fix any script that passes solver settings itself. No other change to the examples
  unless a run fails.
- Regression: short cases on the laptop, then commit, push, `git pull` in both Nova clones,
  `setup_iree` again only if the IREE pin moved, `tools/nova_submit_all.sh`. A number that moves
  (the `old()` change is the likely cause, Examples 7, 8, 21) is reported to the user with its
  cause before any reference file is replaced.

## Part 2: Example 22

Folder `Example22_NavierStokesProjectionLinearizedVMS2D/` (`main.jl`, `run.sh`, `matlabscripts/`
as in the other examples). 2D, Q1 quads, equal order, non-dimensional thetas (`th23 = 1/Re`).

Variables: `u`, `uo`, `uoo`, `a`, `ut` (vectors), `phat`, `p`.

Schedule per step:
1. `update(uoo => uo)`, `update(uo => u)`
2. `update(a => gam1*uo + gam2*uoo)`: node-wise; equal to the note's L2 projection because all
   three fields are in the same space.
3. `ut`: stabilized momentum predictor with `g_ut` (BiCGSTAB; LU on the Julia target for small meshes).
4. `phat`: pressure Poisson with the `(th11 tau R, grad q)` term and `g_phat` (CG).
5. `u`: velocity correction with `(tau R, v)` and `g_u`.
6. `update(p => p + phat)`.

`R` is the note's residual written as an inline string: in step 3 with the unknown `ut` (linear,
goes into the matrix), in steps 4 and 5 with the solved `ut`. `lap(ut)` is kept in `R` (zero on
rectangular Q1, so no cost in accuracy either way).

Options (environment variables, note's symbols): `NS_S` (s, default 0.5), `NS_BDF` (1 or 2,
default 2, first step BDF1), `NS_EXTRAP` (1 or 2, default 2, first step 1), `NS_CI` (36),
`NS_CB` (penalty constant, default 4), `NS_VMS` (1/0), `NS_RE`, `NS_NEL`, `NS_T`, `NS_DTFAC`.
The BDF and extrapolation coefficients change after the first step: they are time-dependent
coefficients (`t < 1.5 dt` branch with `ifelse`), not a second form.

Deviations from the note (builder's calls):
- `G_ij`: Finch has no metric tensor; `G = (2/hK)^2 I`, exact on square elements, so
  `a G a = 4|a|^2/hK^2` and `G:G = 32/hK^4` in 2D.
- `h_b = hK`.
- Nitsche terms written per component (Finch has no tensor-vector product).
- All-Neumann pressure (cavity): the constant is pinned with `preg*phat*q` as in Example 21.

Case `cavity`: unit square, Re = 100, `u^D = (1, 0)` on the lid, zero on the other walls, all by
Nitsche; pressure Neumann with zero normal gradient on all walls. Start from rest, run to steady
state (stop time 30, change in `u` per step monitored). Default 64 x 64 on the laptop, 128 x 128
on Nova. Output: fields, `history.csv` (kinetic energy, divergence norm, step change), centerline
profiles `u(0.5, y)` and `v(x, 0.5)` against Ghia's table (stored in `reference_ghia/`), and the
maximum difference printed as the verdict.

Case `channel` (after the cavity is verified): `[0, 4] x [0, 1]` (stretched built-in mesh),
parabolic inflow by Nitsche at `xmin`, no slip on the walls, outlet with zero velocity normal
gradient and `phat^D = 0` by Nitsche (exercises the pressure Dirichlet terms and the Neumann
terms of the note). Verdict: error against the Poiseuille profile and the linear pressure drop.

Before writing the example: a throwaway script checking that per-component vector Nitsche under
`ds` and a `tau*R` product with `lap` inside a form build on the Julia target.

## Running on Nova

Julia target first through `tools/nova_run.sh` (one case per job), reference log stored in
`regression/`, README entry. `FINCH_TARGET=mlir_cuda` after the Julia run is accepted; a failure
of the MLIR target on these forms is reported, not worked around in the forms.

## Left to the builder

Step size (start with CFL 0.5 on the lid speed), solver tolerances, plot scripts, the exact
monitor list.
