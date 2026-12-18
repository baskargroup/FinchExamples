# Finch V2 examples

33 runnable programs. Every one is exercised by `julia --project=. test/examples.jl`,
which runs each in its own process and asserts a clean exit.

Two targets ship. A `mlir_` prefix means the program **emits** an MLIR module plus
a C++/IREE driver — running it only writes source, so you then do:

```bash
julia --project=. examples/mlir_poisson_2d.jl   # emit
bash output/mlir_poisson_2d/build.sh            # iree-compile + cmake
bash output/mlir_poisson_2d/run.sh              # driver + VTU export
```

Everything else targets the Julia backend and solves in-process.

## How each is verified

| Kind | Where |
|---|---|
| Manufactured solution, checked in-file | the script prints an L∞ error |
| Physics invariant, checked in-file | a `=== physics checks ===` block that **errors** on violation |
| MLIR numerics, canonical | `test/mlir_goldens.jl` — compiles, runs, asserts recorded numbers. Small and fast; run it after any codegen change. |
| MLIR physics, showcases | `test/showcases.jl` — compiles, runs, asserts invariants (maximum principle, conserved mass, curvature law). Minutes each; run before a release. |
| Nothing yet | see "Gaps" below |

---

## 1 · Start here

The ladder — each adds one concept over the previous.

| Example | Adds |
|---|---|
| `poisson1d` | the minimum: domain, mesh, variable, weak form, solve |
| `poisson2d_quad` | 2-D |
| `poisson3d_hex` | 3-D; VTK `:sub_cells` vs `:element` output views |
| `heat_1d` | time stepping (forward Euler) |
| `vector_poisson_2d` | vector unknowns (`VAR_VECTOR`) |
| `nonlinear_preview` | Newton — polynomial, transcendental, and mixed-differential nonlinearities |
| `mlir_poisson_2d` | the same Poisson problem on the MLIR target; diff it against `poisson2d_quad` to see that only `target =` changes |
| `mlir_cuda_poisson_2d` | the same again with `device = :cuda` — the MLIR is unchanged, only the build and HAL driver differ (skips itself without an NVIDIA GPU) |

## 2 · Feature demos

One distinctive capability each.

| Example | Stresses |
|---|---|
| `heat_2d` | streaming trajectory output (`.pvd` animation), O(nodes) memory |
| `heat_2d_mixed_bc` | Dirichlet + Neumann + symmetric, with an **inward** flux — pins the Neumann sign convention |
| `gmsh_cooling_plate_2d` | transient heat on an unstructured Gmsh mesh read from `meshes/cooling_plate.geo` (triangles, order 2); boundaries by physical-group name |
| `mixed_bc_poisson_3d` | all four BC kinds on one 3-D box |
| `cdr_2d` | the symbolic-optimisation report (reaches into `Finch._*` internals) |
| `elasticity_3d` | rank-2 tensor operators — `transpose`, `trace`, `eye` |
| `quasi_newton_2d` | `NL_QUASI_NEWTON` — frozen Jacobian vs full Newton, same answer |

## 3 · Showcases

Physically interesting, and each stresses several paths at once. These are the
ones worth opening in ParaView.

| Example | Physics | Stresses |
|---|---|---|
| `mlir_river_pollutant_2d` | continuous leak into a turbulent river | unsteady divergence-free vector coefficient, `ifelse`, BiCGSTAB, 250² |
| `mlir_orbiting_source_2d` | heated plate, orbiting laser | `ifelse` + t-dependent conductivity, three BC kinds |
| `mlir_phase_separation_2d` | spinodal decomposition, two substances | nonlinear + discontinuous ε², **fully periodic** |
| `mlir_periodic_advection_2d` | a blob carried through a periodic box | **periodic** in x and y, crosses both seams; exact solution, mass conserved to solver tolerance |
| `mlir_allen_cahn_2d` | interface collapse | stiff cubic reaction, **no Dirichlet anywhere** |
| `mlir_allen_cahn_3d` | 3-D droplet shrinking by curvature | nonlinear 3-D: Newton × hex geometry, **reaction**-type Jacobian block |
| `mlir_porous_plume_3d` | gas fingering through heterogeneous rock | nonlinear 3-D **diffusion** ⇒ *both* Jacobian block types, `ifelse` permeability channels, exact mass conservation |
| `mlir_burgers_1d` | shock-forming viscous Burgers | nonlinear + non-symmetric Jacobian ⇒ BiCGSTAB |
| `mlir_cdi_periodic_2d` | a slotted phase-field disk (circle with a rectangular cut, any angle) in solid-body rotation — Zalesak's test (conservative diffuse interface) | forward Euler on a nonlinear form (sharpening `φ(1−φ)∇φ/|∇φ|`), x-periodic mesh, `monitor` of the mass; one turn returns to the start |
| `mlir_rf_ablation_2d` | radio-frequency tissue ablation | **four fields in a `step_schedule`**: quasi-static potential σ(T), bioheat with Joule source (Newton), Arrhenius damage and peak temperature as `update`s, power and lesion area as `monitor`s |
| `mlir_thermoelastic_plate_2d` | a laser sweeping a plate that expands against rollers and a stiffening spring foundation | **vector unknown in a schedule**: Newton on the displacement, Dirichlet on single components (`u[1]`), nonlinear `ds` terms (radiation, cubic spring), a field read inside a `ds` term, tensor operators, vector `update`s (tuple and `u[2] =>` forms) and `monitor`s over `grad(u)[i,j]`; **per-entry solvers** (`with(u; linear = :cg)` for the SPD displacement, BiCGSTAB for the non-symmetric T Jacobian) |
| `mlir_cahn_hilliard_2d` | conserved spinodal decomposition (Cahn–Hilliard) | **`monolithic(c, mu)`**: one Newton over concentration and chemical potential, BDF2 on c, μ algebraic; mass and free energy as `monitor`s; **`linear = :bicgstabl`**: BiCGSTAB(4), where plain BiCGSTAB breaks down on this Jacobi-preconditioned Jacobian |
| `mlir_joule_heating_2d` | a notched resistor heated by its own current | **`segregated(phi, T; max_iter, tol)`** every Crank–Nicolson step: σ(T) ⇄ Joule heating iterated to convergence, pass count in `monitors.csv` |
| `mlir_heat_2d_checkerboard` | heat through a checkerboard material | discontinuous coefficient, maximum principle |
| `source_sink_2d` | injection balanced by a reactor | closed container (symmetric everywhere), steady balance |
| `advection_diffusion_3d` | 3-D tracer plume | 3-D backward Euler with a vector coefficient |

## 4 · MLIR regression anchors

Small, fast, and pinned by `test/mlir_goldens.jl`. Change codegen and these tell
you immediately.

| Example | Anchors |
|---|---|
| `mlir_heat_1d` | forward Euler — no Krylov loop in the emitted program |
| `mlir_heat_2d` | backward Euler + CG inside the step |
| `mlir_nonlinear_poisson_2d` | static Newton, both Jacobian block types |
| `mlir_sin_kappa_u_2d` | a coefficient **inside** the nonlinear factor |
| `mlir_elasticity_3d` | 3-D vector, rank-2 tensor operators |

Natural BCs (`ds` terms), vector unknowns and vector fields on MLIR are pinned
by the Julia-vs-MLIR twins in `test/mlir_goldens.jl` (CPU and CUDA) rather than
by example programs: a twin needs no closed form and covers the combination
directly.

---

## Gaps

Known and deliberate, so nobody re-derives them:

- **`mlir_elasticity_3d` has no numerical check.** It has a verified Julia twin
  (`elasticity_3d`); wiring a cross-backend comparison the way
  `test/mlir_goldens.jl` does for nonlinear Poisson would close it.
- **No `MESH_TRI` / `MESH_TET` example.** Both are declared but gated
  ("scheduled for iter 2c"); the gate itself is covered in `test/runtests.jl`.
- **Quasi-Newton is Julia-only.** `jacobian_every > 1` is gated on the MLIR
  target, so `quasi_newton_2d` has no MLIR counterpart.

## Adding one

Put it in the tier it belongs to and add a row above. If it has a closed-form
solution, check the L∞ error in-file; if it does not, assert a physics invariant
(bounds, a maximum principle, a conserved quantity, a front position) — see the
`=== physics checks ===` blocks in `heat_2d.jl` or `source_sink_2d.jl`. For an
MLIR example, add a case to `golden_cases` in `test/mlir_goldens.jl` if it is
small and has a closed form; if it is a big showcase with no analytic solution,
add it to `cases` in `test/showcases.jl` instead, where the `check` field takes
any predicate over the solution vector. Keeping goldens small is what keeps them
runnable as a routine check.
