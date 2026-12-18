# Finch (v2)

Finch is a Julia DSL and code generator for solving PDEs by finite
elements. You declare a mesh, a function space, coefficients, boundary
conditions and a weak form as ordinary Julia; Finch traces it
symbolically, lowers it through a typed IR, and **emits a complete,
standalone solver project** for the target you pick.

This is the **v2** rewrite of [Finch](https://github.com/paralab/Finch):
clean architecture, Julia 1.10+, Symbolics.jl, LinearSolve.jl,
WriteVTK.jl. See `docs/specs/00_overview.md` for the architecture and
`docs/specs/99_roadmap.md` for what is stubbed.

## Two code targets

| Target | What it emits | Runs on |
|---|---|---|
| `JuliaCPUTarget` | a Julia project (`main.jl` + kernels) | CPU, in-process or `bash run.sh` |
| `MLIRTarget` | an MLIR module + a C++ IREE-runtime driver | **CPU** (`llvm-cpu` / `local-task` HAL) or **CUDA** (NVPTX / `cuda` HAL) |

```julia
ctx = init_finch("name")                                          # Julia (default)
ctx = init_finch("name"; target = MLIRTarget(out_dir = "out"))     # MLIR → CPU
ctx = init_finch("name"; target = MLIRTarget(out_dir = "out",
                                             device = :cuda))     # MLIR → GPU
```

The **emitted `.mlir` is identical for CPU and CUDA** — only the
`iree-compile` flags, the HAL driver the C++ driver opens, and whether
IREE's CUDA HAL is built change. `cuda_arch` is auto-detected from
`nvidia-smi` (pass it explicitly to cross-compile); `cpu_workers` sets the CPU
driver's threads (default: `nproc`).

The Julia backend is the semantic reference implementation; the MLIR
backend is the performance/portability path. They are kept numerically
equivalent, and `test/mlir_goldens.jl` asserts it node-by-node.

Solvers are **matrix-free**. An operator is an opaque handle
(`A = α·M + β·K` built from batched element tensors plus restriction
maps), and CG / BiCGSTAB with optional Jacobi preconditioning are
emitted directly into the kernel. There is no sparse-matrix assembly —
IREE has no sparse support, and the design leans into that.

## What works today

- **CG-FEM** on 1-D line, 2-D quad and 3-D hex meshes, arbitrary order.
- **Scalar and vector unknowns** (`VAR_VECTOR`), with `dot` / `inner`
  contractions expanded per component through one code path.
- **All four BC kinds**: Dirichlet, Neumann/flux, Robin, symmetric —
  including time-dependent payloads — plus **periodic** meshes.
- **Weak forms as pointwise integrands**: any expression linear in the
  test function — `Dt`, fields and nonlinear factors anywhere, `grad` of
  whole expressions; the Jacobian by symbolic differentiation, and a form
  is linear exactly when its Jacobian does not read the unknown.
- **Time stepping**: forward and backward Euler as rewrites of the form, or
  the step written by hand with `old(u)` (lagged or extrapolated factors);
  streaming trajectory output.
- **Nonlinear PDEs**: Newton and quasi-Newton. The whole Newton loop lives
  *inside* the emitted kernel (nested `scf.while` on MLIR). See
  `docs/specs/16_nonlinear.md`.
- **Several variables** on one mesh, coupled in a `step_schedule`: in
  sequence, iterated to convergence (`segregated`), or solved together as one
  system (`monolithic`), with node-wise `update`s and integral `monitor`s
  between the solves. See `docs/specs/17_schedules.md`.
- **Coefficients** as `Number` or `(x, y, z, t) -> Real`, traced once at
  declaration; `ifelse` gives branching; time-dependence is exact
  ("is `t` a free variable").

33 runnable programs live in `examples/` — see
[`examples/README.md`](examples/README.md) for the annotated index. A
few landmarks:

| Example | Exercises |
|---|---|
| `poisson1d`, `poisson2d_quad`, `poisson3d_hex` | the basics, one dimension at a time |
| `mlir_poisson_2d` | the same Poisson on the MLIR target — diff it against `poisson2d_quad` to see that only `target =` changes |
| `mlir_cuda_poisson_2d` | the same again with `device = :cuda` |
| `mlir_nonlinear_poisson_2d`, `mlir_burgers_1d`, `mlir_allen_cahn_2d` | Newton, Newton+BiCGSTAB per step, stiff reaction |
| `mlir_river_pollutant_2d` | advection, unsteady flow, fictitious-domain obstacle |
| `mlir_periodic_advection_2d`, `mlir_phase_separation_2d` | doubly periodic boxes: a blob crossing both seams; spinodal decomposition |
| `mlir_porous_plume_3d` | 3-D nonlinear showcase |
| `mlir_rf_ablation_2d` | four fields in a step schedule: potential, bioheat, Arrhenius damage, peak temperature |
| `mlir_thermoelastic_plate_2d` | a vector unknown in a schedule: Newton displacement on rollers (`u[1]`, `u[2]` Dirichlet) with a nonlinear spring `ds` term, radiation-cooled temperature, vector updates and monitors |
| `mlir_cdi_periodic_2d` | conservative diffuse interface: a slotted disk in solid-body rotation; nonlinear forward Euler, mass monitor |

## Install

```bash
git clone <this-repo> Finch-V2
cd Finch-V2
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Requirements:

- **Julia 1.10 LTS or newer** (developed against 1.12).
- ~150 transitive packages (~250 MB) on first instantiate — the large
  ones are `Symbolics`, `SymbolicUtils`, `LinearSolve`, `WriteVTK`,
  `FastGaussQuadrature`, `RuntimeGeneratedFunctions`.
- **For `MLIRTarget` only**: `setup_iree()` (below), which needs CMake ≥ 3.21,
  Ninja, a C++17 compiler, `git`, `curl` and `unzip`.
- **For `device = :cuda`**: a CUDA 12+ toolkit and an NVIDIA GPU.

The Julia target needs no C/C++ toolchain.

### Setting up IREE

Run this once, on a machine with internet, before using `MLIRTarget`:

```julia
using Finch
setup_iree()        # or setup_iree(device = :cpu)
```

It takes about 3 minutes and 900 MB, all inside `.iree/` in this repository, and
installs the pinned IREE revision: the prebuilt compiler (checked by sha256), a
shallow source checkout, and the runtime, for the CPU and also for CUDA if a GPU
is present. Python is not needed. Run it again and finished steps are skipped;
delete `.iree/` to start over.

After pulling a new Finch version, delete `.iree/runtime/` and run `setup_iree()`
again: the runtime is rebuilt (about a minute) from the source as the new
version sets it up.

To use a copy elsewhere, such as one shared by a group, set these before running
`setup_iree()`, or instead of it:

```bash
export FINCH_IREE_ROOT=/path/to/iree            # source checkout
export FINCH_IREE_TOOLS=/path/to/compiler       # holds prebuilt iree-compile
export FINCH_IREE_RUNTIME=/path/to/cache        # runtime cache
export FINCH_IREE_WHEEL_URL=https://...         # a mirror of the compiler wheel
export FINCH_CUDA_ARCH=sm_80                    # default is autodetect
```

The checkout and the compiler must be the **same IREE revision**. Mixing them
fails at runtime with `hal module version mismatch`.

GPUs newer than IREE can target (above `sm_87`, so H100 and later) compile for
`sm_80`, and the driver JITs that PTX for the local GPU.

Paths are fixed when a project is emitted, so changing a project's device (or
IREE) means re-running its Julia script. If no runtime cache exists, `build.sh`
creates one, and falls back to compiling the runtime inside the project.

## Running

```bash
julia --project=. examples/poisson2d_quad.jl     # Julia target: emits and solves
```

```bash
julia --project=. examples/mlir_poisson_2d.jl    # MLIR target: emits only
bash output/mlir_poisson_2d/build.sh             # iree-compile + cmake
bash output/mlir_poisson_2d/run.sh               # driver + VTU export
```

Every emitted project has the same shape:

```
output/<name>/
  manifest.json     data/           # mesh / grid / refel binaries
  src/              helpers/        # kernel source; driver + loaders
  build.sh          run.sh          results/
```

### Tests

```bash
julia --project=. test/runtests.jl        # 262 assertions, ~4 min
julia --project=. test/examples.jl        # all 33 examples in subprocesses
julia --project=. test/mlir_goldens.jl    # compile+run canonical MLIR, check numbers
julia --project=. test/mlir_goldens.jl --cuda   # + a CPU-vs-CUDA device twin
julia --project=. test/showcases.jl       # heavy examples, physics invariants
```

Only the first is fast. The rest are opt-in because they invoke
`iree-compile` and CMake; see `claude-export/05-verification-playbook.md`
for what each layer covers and the recorded golden values.

## Writing a problem

```julia
using Finch

ctx = init_finch("myproblem"; verbose = true)

domain(2)
mesh(MESH_QUAD; elsperdim = 32, interval = (0.0, 1.0))
function_space(order = 3)

u = variable("u")
test_symbol("v")

for b in (:xmin, :xmax, :ymin, :ymax)       # or ids 1:4
    boundary(u, b, BC_DIRICHLET, 0.0)
end

coefficient("f", (x, y, z, t) -> 2*pi^2 * sin(pi*x) * sin(pi*y))

weak_form(u, "grad(u)*grad(v) - f*v")      # the integrand of "= 0"

solve(u)
output_values(u, "myproblem"; format = OUT_VTK)
```

Switch dimension by changing `domain(n)` and the mesh kind
(`MESH_LINE` / `MESH_QUAD` / `MESH_HEX`); nothing else changes.
`elsperdim` takes an `Int` or a per-axis tuple.

### Weak-form syntax

A term is any expression linear in the test function, built from the
unknown, the test function, other variables, coefficients, `x y z t dt`,
`hK` (the cell size), `metric` (the element metric J⁻ᵀJ⁻¹, a matrix, for directional
stabilisation), `normal` (on boundaries), numbers, `+ - * / ^`, `grad`, `div`,
`lap` (second derivatives, volume terms), `Dt`,
`old`, `dot` / `inner`, `transpose`, `trace`, `eye`, and `sin cos exp log
sqrt abs tanh pow min max ifelse …`. `*` of two arrays of one shape is
their full contraction. Each term may end in a measure (`dx` by default,
`ds(b)` on a boundary). See `docs/specs/02_sym.md`.

```
grad(u)*grad(v) - f*v                       # Poisson
-(c1 + c2)*grad(u)*grad(v) - f*v            # auto-distributes
inner(grad(u), grad(v)) - dot(f, v)         # vector Poisson
Dt(u)*v + kappa*grad(u)*grad(v)             # heat
(1 + u*u)*Dt(u)*v + exp(u)*grad(u)*grad(v)  # nonlinear heat capacity and conductivity
grad(u)*grad(v) + sin(k*u)*v - f*v          # nonlinear, coefficient inside
grad(u)*grad(v)/sqrt(1 + dot(grad(u),grad(u)))   # minimal surface
(u - old(u))*v/dt + exp(old(u))*grad(u)*grad(v)  # a hand-written step, lagged conductivity
kx*grad(u)[1]*grad(v)[1] + ky*grad(u)[2]*grad(v)[2] # anisotropic: indexed partials
```

Indexing takes integer literals, one per dimension: `grad(u)[k]` is the
partial derivative ∂u/∂x_k, `grad(w)[c, k]` the same for component c of a
vector variable, and `w[c]`, `b[c]`, `normal[c]` pick components of a vector
variable, coefficient or the face normal.

The Jacobian is differentiated with Symbolics, so anything the tracer
accepts works: polynomials, transcendentals, `ifelse`, powers. `grad` and
`Dt` of a whole expression use the chain rule (`grad(k*u)`, `grad(f)` of a
coefficient).

### Boundaries

Built-in meshes number and name their boundaries; use either form:

| mesh | boundaries |
|---|---|
| `MESH_LINE` | 1 = `:xmin`, 2 = `:xmax` |
| `MESH_QUAD` | 1 = `:xmin`, 2 = `:xmax`, 3 = `:ymin`, 4 = `:ymax` |
| `MESH_HEX`  | 1 = `:xmin`, 2 = `:xmax`, 3 = `:ymin`, 4 = `:ymax`, 5 = `:zmin`, 6 = `:zmax` |

**Periodic** boundaries are declared on the mesh, since they change its
connectivity rather than the boundary data:

```julia
mesh(MESH_QUAD; elsperdim = 64, periodic = :x)          # :xmin ≡ :xmax
mesh(MESH_HEX;  elsperdim = 16, periodic = (:x, :y))    # or pairs: :xmin => :xmax
```

The two sides then share their unknowns, so the solution is continuous
across the seam. A periodic boundary is interior: it takes no Dirichlet
condition and no `ds` term. Initial conditions and Dirichlet data on the
remaining walls should be periodic too; the seam takes its value from the
`min` side.

### Boundary conditions

Finch splits boundary conditions the way FEniCS, MFEM and deal.II do —
**essential** conditions constrain the solution space, **natural** conditions
are just terms in the weak form. So there is exactly one BC call:

```julia
boundary(u, bid, BC_DIRICHLET, value)      # Number / Vector / Function; may use t
boundary(u[2], :ymin, BC_DIRICHLET, 0.0)   # one component of a vector (a roller)
```

Everything else — Neumann, Robin, traction, pressure, radiative cooling — is a
term under a boundary measure `ds`:

```julia
# Neumann,  ∂u/∂n = h  on boundary 2 (:xmax)
weak_form(u, "grad(u)*grad(v) - f*v + h*v*ds(xmax)")

# Robin,  α·u + β·∂u/∂n = γ  on boundary 2
weak_form(u, "grad(u)*grad(v) - f*v - (a/b)*u*v*ds(2) + (g/b)*v*ds(2)")

# no-flux / symmetry: write no ds term for that boundary at all
```

A `ds` term with a trial factor lands in the operator; one without lands in
the RHS — the same routing volume terms get, so time-dependent, nonlinear and
field-dependent surface conditions need no new machinery:

```julia
weak_form(u, "... + eps*pow(u, 4)*v*ds(2)")       # radiation — Newton, as in the volume
weak_form(T, "... + h*w[1]*T*v*ds(ymax)")         # a coefficient read from field w
```

Bare `ds` integrates over every (non-periodic) boundary; `ds(2)` or `ds(xmax)`
restricts to one.

The outward unit normal is available as `normal` inside a `ds` term, so
normal-dependent conditions are ordinary terms:

```julia
weak_form(u, "... + dot(q, normal)*v*ds(2)")   # prescribe a flux VECTOR
weak_form(u, "... + p*dot(normal, v)*ds(3)")   # pressure load (vector v)
```

Strong Dirichlet is applied last, so it wins at shared DOFs.

Strong Dirichlet is applied by **symmetric elimination keeping the operator's
own diagonal** (MFEM's `DIAG_KEEP`): row and column are zeroed, the assembled
`dᵢᵢ` is written back, and the prescribed values are lifted into the RHS. That
keeps the matrix symmetric and definiteness-preserving, which matters because
Finch's residual convention lets you write `grad(u)*grad(v) - f*v` or its exact
negation `-grad(u)*grad(v) + f*v` — the latter assembles a negative-definite
operator, and its sign is canonicalised at assembly so `:cg` and a Jacobi
preconditioner work either way.

**Picking the solver is yours.** `:cg` asserts the operator is SPD; Finch does
not check it, and an indefinite operator given to `:cg` returns a wrong answer
rather than an error. Use `:bicgstab` when the operator is non-symmetric (any
advection term) or indefinite, and `:bicgstabl` (BiCGSTAB(ℓ)) where BiCGSTAB
stalls or breaks down — typically a strongly coupled `monolithic` group.

```julia
ctx = init_finch("name"; linear = linear_solver(method = :cg, tol = 1e-10, max_iter = 2000))
solve(u; linear = :bicgstab)        # this solve only; the rest from the defaults
```

`linear_solver(; method, preconditioner, tol, max_iter, ell)` names only what
it changes; a Symbol is the method alone. Methods: `:default` (LU on Julia,
BiCGSTAB on MLIR), `:lu`, `:cholesky`, `:gmres` (Julia only), `:cg`,
`:bicgstab`, `:bicgstabl`; preconditioner `:jacobi` (default) or `:none`;
`tol = 1e-9`, `max_iter = 500` and `ell = 4` (BiCGSTAB(ℓ)'s ℓ) by default.

### Time stepping

```julia
time_interval(0.0, 0.02)
dt, N = time_stepper(STEP_EULER_IMPLICIT; Nsteps = 20)   # or dt = …
initial(u, (x, y, z, t) -> sin(pi*x))
weak_form(u, "Dt(u)*v + grad(u)*grad(v)")
solve(u)
```

`time_stepper` takes the step count or the largest step (`dt`, rounded up to a
whole number of steps) and returns the `dt` and step count it uses.
Steppers: `STEP_EULER_IMPLICIT`, `STEP_EULER_EXPLICIT`, `STEP_CRANK_NICOLSON`,
`STEP_THETA` (`theta = …`), `STEP_BDF2`, and explicit Runge–Kutta `STEP_RK`
(`tableau = :rk4`, `:ssprk3`, `:heun`, … or your own `(A, b, c)`; the mass
term must not read a variable). A level scheme rewrites a form with `Dt` into
the form of one step (backward Euler: `Dt(u)` → (u − old(u))/dt), which is then
solved like any form. The step can also be written directly with `old(u)`,
`old(u, k)` and `dt`, and every scheme leaves it as written:
`"(u - old(u))*v/dt + grad(u)*grad(v)"` is backward
Euler, `"(3*u - 4*old(u) + old(u, 2))*v/(2*dt) + …"` BDF2, and lagging or
extrapolating a factor with `old(...)` chooses implicit or explicit per
factor. `old(u)` is always the value at the start of the step. On the Julia target, `store_trajectory = true` streams one `.vtu` per snapshot
plus a `.pvd` index, at `O(n_nodes)` memory regardless of step count.

### Nonlinear

```julia
ctx = init_finch("name"; nonlinear = nonlinear_solver(rtol = 1e-10, max_iter = 20))
initial(u, 1.0)               # static problems: the Newton starting guess
weak_form(u, "grad(u)*grad(v) + log(u)*v - f*v")
```

Converged when `‖R‖ ≤ max(atol, rtol·‖R₀‖)`. A backtracking line search is
on by default (`linesearch = false` takes full, `damping`-scaled steps);
`method = NL_QUASI_NEWTON` refreshes the Jacobian every `jacobian_every`
iterations.
Failure is an error on Julia, and exit code 3 (Newton) or 2 (linear solve)
from an MLIR driver. Choose the inner solver for the *Jacobian*: `κ(u)∇u·∇v`
gives a non-symmetric one, so `:bicgstab`, not `:cg`.

### Several variables

Declare each variable and its equation; an equation may use the other
variables like coefficients (values and `grad`). `step_schedule` fixes the
order of one step and `solve()` runs it:

```julia
phi = variable("phi"); T = variable("T"); Tmax = variable("Tmax")
weak_form(phi, "sig0*(1 + alpha*T)*grad(phi)*grad(v)")              # quasi-static
weak_form(T,   "Dt(T)*v + k*grad(T)*grad(v) - sig0*(1 + alpha*T)*dot(grad(phi), grad(phi))*v")
step_schedule(phi, T,
              update(Tmax => "ifelse(T > Tmax, T, Tmax)"),            # node-wise
              monitor("power", "sig0*(1 + alpha*T)*dot(grad(phi), grad(phi))"))  # ∫ dx
solve()
```

Each solve holds the other variables at their current values (staggered
coupling); an equation without `Dt` is re-solved every step. A variable with
no equation (`Tmax`) changes only through `update`. Monitors go to
`results/monitors.csv`, one row per step.

Strongly coupled variables can be iterated to convergence every step, or
solved together:

```julia
step_schedule(segregated(phi, T; max_iter = 20, tol = 1e-8), monitor(...))   # passes until converged
step_schedule(monolithic(c, mu), monitor(...))   # one Newton over (c, μ), coupling blocks included
```

`segregated` repeats its entries (at most `max_iter` passes; with `tol` or
`atol`, until no solved field changes by more than that over a pass) and
records its pass count in `monitors.csv`. `monolithic` builds one unknown over
the members' components; an equation without `Dt` (Cahn–Hilliard's μ) holds
at the new level. Examples: `mlir_joule_heating_2d.jl`, `mlir_cahn_hilliard_2d.jl`.

Each solve can have its own solver settings, over the `init_finch` defaults:

```julia
step_schedule(monolithic(u, p; linear = :lu, nonlinear = nonlinear_solver(rtol = 1e-8)),
              with(T; linear = :cg),     # one variable
              phi)                       # the defaults
```

A variable listed twice is two solves, each with its own settings.

Vector variables work the same way: in weak forms, updates and monitors `w`
is a vector and `grad(w)` a D×dim matrix, indexed as `w[1]`, `grad(w)[1, 2]`.
An update gives every component or one:

```julia
update(w => ("x", "2*y"))           # both components
update(w[2] => "w[2] + dt*T")       # one; the others are kept
```

### Output

`output_values(u, path; format = OUT_VTK | OUT_CSV)`. VTK takes
`viz_mode = :sub_cells` (default; splits each order-N element into
N^dim linear cells so ParaView sees every nodal value) or `:element`
(one cell per element — use it to see the actual FEM mesh).

For emitted projects, `run.sh` calls `finch_export` to turn
`results/*.bin` into VTU/PVD.

## How it lowers

```
WeakForm ──evaluate──▶ f0/f1 per measure ──scheme──▶ one step's form ──∂/∂u──▶ Jacobian
                                       │
                                       ▼
                              IRProgram (phases)
                    init_solution │ geometry │ assemble │ step
                                       │
                                       ▼
                        generate(target, ctx, program)
                          Julia source        MLIR module + C++ driver
```

The IR root is an `IRProgram` whose phases are the driver contract:
each is scheduled `:once` or `:per_step`, and what a value reads (time,
other variables, past levels, the iterate) decides where it is computed.
Backends see a small verb vocabulary (`IRAssembleOperator`,
`IRAssembleRHS`, `IRMatVecOperator`, `IRSolveOperator`) plus structural
and tensor primitives — no FEM math, no stepper knowledge.

## Project layout

```
Finch-V2/
  src/
    Finch.jl            # module entry
    api.jl              # public verbs
    constants/          # @enums
    state/              # FinchContext
    sym/                # the form language (slots, pointwise integrands)
    mesh/ refel/ grid/  # geometry
    ir/                 # typed IR + IRProgram
    fem/                # FEM IR builders
    codegen/            # target.jl, julia_target.jl, mlir_target.jl
    solvers/            # time-stepper recipes
    output/             # vtk / csv / export
  examples/             # 33 runnable programs (see examples/README.md)
  test/                 # runtests + opt-in example/golden/showcase runners
  docs/specs/           # design documents
  claude-export/        # agent knowledge transfer
```

## Documentation

`docs/specs/`, roughly in dependency order:

| | |
|---|---|
| `00_overview.md` | architecture, principles, reading order |
| `01_state.md` | `FinchContext` |
| `02_sym.md` | the form language: slots, integrands, Jacobian |
| `03_mesh_grid_refel.md` | geometry plumbing |
| `04_fem_ir.md` | FEM IR builder, `IRProgram`, pointwise assembly |
| `05_codegen.md` | code targets |
| `06_solvers.md` | steppers, Krylov, scheduling |
| `06_data_export.md` | on-disk mesh/grid format |
| `07_output.md` | VTK / CSV / results dumps |
| `09_primitive_lowering.md` | FEM-to-linalg lowering (design record) |
| `10_canonicalization_cse.md` | term canonicalisation (design record, superseded) |
| `13_tensor_ir.md` | tensor-level IR semantics (design record) |
| `14_mlir_batched_linalg.md` | **MLIR/IREE**: batched form, device targeting, buffer lifetime, GPU reductions, IREE landmines |
| `15_operator_verbs.md` | the backend ISA |
| `16_nonlinear.md` | Newton / quasi-Newton |
| `17_schedules.md` | several variables: step schedules, updates, monitors |
| `99_roadmap.md` | current state + per-iteration history |

`claude-export/` is a knowledge transfer for continuing work with an AI
agent: environment, working agreements, verification playbook, the IREE
landmine list, and the bug ledger.

## Contributing

- New module: add under `src/`, include from `src/Finch.jl`, add a spec
  in `docs/specs/`.
- **Update the spec alongside the code** — that is a standing rule, not
  a nicety.
- New tests go in `test/runtests.jl`; new physics coverage goes in its
  manufactured-solution table.
- Style: match the surrounding file; comment the *why*, not the what.

## License

MIT, inherited from upstream Finch.
