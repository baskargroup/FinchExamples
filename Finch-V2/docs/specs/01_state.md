# Module: `state`

Files: `src/state/state.jl`, `src/state/config.jl`, `src/state/problem.jl`

## Purpose

Replace v1's single mutable global `finch_state` with an **explicit
context object** threaded through every public entry point and every
internal builder. Two solvers can run in the same Julia session with no
interference.

## Public types

```julia
# Solver-side numeric configuration.
mutable struct FinchConfig
    float_type::DataType            # default Float64
    index_type::DataType            # default Int64
    dimension::Int                  # 1, 2, 3
    discretization::DiscretizationKind   # CG / DG / FV / MIXED   (enum)
    stepper::StepperKind            # NONE / EULER_E / EULER_I / …
    stepper_recipe                  # concrete AbstractStepperRecipe (or nothing)
    solver::Symbol                  # :default | :lu | :cholesky | :cg | :gmres | :bicgstab
    store_trajectory::Bool          # streaming VTK output during the time loop
    trajectory_basename             # ::Union{Nothing,String}
    snapshot_every::Int
    trajectory_viz_mode::Symbol     # :sub_cells | :element
    num_threads::Int
    verbose::Bool
end

# Math-side problem definition. Declarations are keyed by name, in
# declaration order: a variable or coefficient name is declared once (a second
# is an error); a second initial value, weak form, Dirichlet condition on the
# same (variable, boundary, component) or step schedule replaces the first,
# with a warning.
mutable struct FinchProblem
    variables::OrderedDict{Symbol,Variable}
    coefficients::OrderedDict{Symbol,Coefficient}
    bcs::Vector{BoundaryCondition}             # where two share a node, the later wins
    initial::OrderedDict{Symbol,Vector{Any}}   # one expression per component
    weak_forms::OrderedDict{Symbol,WeakForm}   # by variable
    test_symbol::Union{Nothing,Symbol}
    time_interval::Tuple{Float64,Float64}
    schedule::Vector{ScheduleNode}
    internal::OrderedDict{Symbol,Int}          # fields Finch keeps (groups, pass copies)
end

# Aggregate context — passed to every internal function that used to
# read the v1 global.
mutable struct FinchContext
    name::String
    config::FinchConfig
    problem::FinchProblem
    mesh::Union{Nothing, MeshData}
    grid::Union{Nothing, Grid}
    refels::Vector{Refel}             # one per element type
    target::CodeTarget                # what we emit
end
```

## Public functions

```julia
init_finch(name::AbstractString=""; T::Type=Float64, verbose::Bool=false) -> FinchContext
finalize_finch!(ctx::FinchContext)        # close logs, flush output
set_verbose(on::Bool)                     # or set_verbose(ctx, on) — toggle step output
```

### Verbose mode (one toggle, no levels)

When `ctx.config.verbose` is true, every public API call emits one
`[Finch] step: ...` line so the user sees which step is currently
running. Implemented in `src/util/log.jl`:

- `_vlog(ctx, "msg")` — emit one tagged line, no-op when `verbose=false`.
- `@vstep ctx "label" expr` — runs `expr`, emits `[Finch] label  (X ms)`
  when verbose, and returns `expr`'s value. It times the mesh, the function
  space, each weak form, then the solve: IR build, lowering, `solve: codegen`,
  `solve: emit code` and `solve: emit data`. Steps do not nest, so the times
  add up. A first call's time is mostly Julia compiling the step.

We deliberately avoid stdlib `Logging`/`@info` here: the user asked for
on/off only, not for filterable levels, and `@info` adds prefix/colour
machinery that obscures the "did this step happen yet" signal.

## Iteration 1 scope

- `FinchContext`, `FinchConfig`, `FinchProblem` types created.
- `init_finch` returns a context with default config: 1D, CG, Float64,
  no stepper, Julia-CPU target, Symbolics backend.
- No global state. The convenience function `Finch.current_context()`
  returns a per-task context for users who don't want to thread it
  manually (uses task-local storage; not a module-level mutable global).

## Out of scope for iter 1
- MPI fields (will come back as `parallel::Union{Nothing, ParallelInfo}`).
- Multi-mesh.

## Why a task-local context, not a module global

Julia 1.10+ tasks each have their own task-local storage. By keying the
"current context" on `Base.current_task()`, we get the ergonomics of v1
(no need to pass `ctx` to every API call) without the thread-safety
hazard of a module-level mutable global. Internal code never reads the
task-local; it always takes `ctx` as the first argument.
