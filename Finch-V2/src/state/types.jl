#==============================================================================
state/types.jl

`FinchContext` is the single carrier of run-time state — config knobs,
the problem (variables, coefficients, BCs, weak forms), mesh + grid +
refels and the code target. It is threaded explicitly through every public
entry point.
==============================================================================#

# The linear solve of one entry — how its emitted kernel solves K u = b:
#   method          :default (Julia: direct LU; MLIR: BiCGSTAB), :lu, :cholesky,
#                   :gmres (Julia only), :cg (SPD operators), :bicgstab,
#                   :bicgstabl (BiCGSTAB(ℓ))
#   preconditioner  :jacobi (the operator's diagonal) or :none
#   tol, max_iter   stop at ‖r‖/‖r₀‖ < tol, fail after max_iter iterations
#   ell             BiCGSTAB(ℓ)'s ℓ, the degree of its minimal-residual polynomial
# The last four apply to iterative methods only.
struct LinearConfig
    method::Symbol
    preconditioner::Symbol
    tol::Float64
    max_iter::Int
    ell::Int
end
LinearConfig(; method::Symbol = :default, preconditioner::Symbol = :jacobi,
               tol::Float64 = 1e-9, max_iter::Int = 500, ell::Int = 4) =
    LinearConfig(method, preconditioner, tol, max_iter, ell)

const LINEAR_METHODS  = (:default, :lu, :cholesky, :cg, :gmres, :bicgstab, :bicgstabl)
const PRECONDITIONERS = (:none, :jacobi)

# The Newton iteration of one entry (`:newton`, or `:quasi_newton` refreshing
# the Jacobian every `jacobian_every` iterations). Converged when
# ‖R‖ ≤ max(atol, rtol·‖R₀‖), or when the full step is negligible,
# ‖δ‖ ≤ stol·‖u‖ (only trusted if the inner solve converged). With
# `linesearch`, `damping` is the first trial step of an Armijo backtracking
# search; without it, a fixed step.
struct NonlinearConfig
    method::Symbol
    rtol::Float64
    atol::Float64
    stol::Float64
    max_iter::Int
    damping::Float64
    linesearch::Bool
    jacobian_every::Int
end
NonlinearConfig(; method::Symbol = :newton,
                 rtol::Float64 = 1e-10, atol::Float64 = 0.0, stol::Float64 = 1e-8,
                 max_iter::Int = 30, damping::Float64 = 1.0, linesearch::Bool = true,
                 jacobian_every::Int = method === :quasi_newton ? 5 : 1) =
    NonlinearConfig(method, rtol, atol, stol, max_iter, damping, linesearch,
                    jacobian_every)

# Solver settings as the user gives them (`linear_solver`, `nonlinear_solver`):
# only the fields named, which replace the defaults' (`resolve`).
struct SolverSettings{C}
    given::NamedTuple
end
SolverSettings{C}() where {C} = SolverSettings{C}((;))
Base.isempty(s::SolverSettings) = isempty(s.given)
resolve(default::C, s::SolverSettings{C}) where {C} =
    C((get(s.given, f, getfield(default, f)) for f in fieldnames(C))...)
Base.show(io::IO, s::SolverSettings{C}) where {C} =
    print(io, C === LinearConfig ? "linear_solver(" : "nonlinear_solver(",
          join(("$k = $(repr(v))" for (k, v) in pairs(s.given)), ", "), ")")

# What a schedule entry sets for its own solve (`with`, `monolithic`, and
# `solve(u; …)`), over the context defaults.
struct EntryOptions
    linear::SolverSettings{LinearConfig}
    nonlinear::SolverSettings{NonlinearConfig}
end
EntryOptions() = EntryOptions(SolverSettings{LinearConfig}(), SolverSettings{NonlinearConfig}())
Base.isempty(o::EntryOptions) = isempty(o.linear) && isempty(o.nonlinear)

# The settings one solve runs with: its entry's over the context defaults.
struct Solvers
    linear::LinearConfig
    nonlinear::NonlinearConfig
end

# Armijo constant and backtracking limit for the Newton line search.
const NL_ARMIJO_C        = 1e-4
const NL_MAX_BACKTRACKS  = 10

# Time-stepper recipes (`solvers/stepper_recipes.jl`).
abstract type AbstractStepperRecipe end

mutable struct FinchConfig
    dimension::Int
    stepper::StepperKind
    # Concrete stepper recipe (`solvers/stepper_recipes.jl`): dt, Nsteps and
    # the operator/verb declarations the time-stepping builder composes.
    # `nothing` when stepper == STEP_NONE; set by `time_stepper(...)`.
    stepper_recipe::Union{Nothing,AbstractStepperRecipe}
    # The solver settings an entry does not set itself
    # (`init_finch(…; linear, nonlinear)`).
    linear::LinearConfig
    nonlinear::NonlinearConfig
    # Trajectory streaming. When `store_trajectory == true`, the IR
    # emits a `paraview_collection(...)` writer that flushes one .vtu
    # per snapshot to disk as the simulation runs — memory usage stays
    # O(n_nodes) regardless of step count. `trajectory_basename`
    # defaults to `ctx.name`; `snapshot_every` controls the snapshot
    # stride (1 = every step, k = every k-th step + IC + final).
    store_trajectory::Bool
    trajectory_basename::Union{Nothing,String}
    snapshot_every::Int
    trajectory_viz_mode::Symbol
    verbose::Bool
end

FinchConfig() = FinchConfig(1, STEP_NONE, nothing, LinearConfig(), NonlinearConfig(),
                            false, nothing, 1, :sub_cells, false)

# A Dirichlet condition on one component of a variable, one boundary id (a
# vector variable's `boundary(u, …)` declares one per component). Dirichlet
# is the only kind: natural conditions (Neumann, Robin, traction, pressure,
# radiative) are weak-form terms under a `ds` measure. See `boundary`.
struct BoundaryCondition
    var_name::Symbol
    bid::Int
    comp::Int
    value::Any       # Float64 | traced Expr | pointwise expression String
end

# The entries of a step schedule (`step_schedule`), a tree:
abstract type ScheduleNode end

# Solve a variable's equation.
struct SolveEntry <: ScheduleNode
    var::Symbol
    options::EntryOptions
end

# Overwrite a field node by node, one expression per component.
struct UpdateEntry <: ScheduleNode
    var::Symbol
    exprs::Vector{String}
end

# Record `∫ expr dx` in monitors.csv.
struct MonitorEntry <: ScheduleNode
    name::Symbol
    expr::String
end

# One solve over several variables of the same space: one unknown whose
# components are the members' in order, kept in the internal field `name`.
struct Monolithic <: ScheduleNode
    vars::Vector{Symbol}
    components::Vector{Int}   # per member
    name::Symbol
    options::EntryOptions
end

# Repeat the children in order: `max_iter` passes, or fewer once every field
# solved inside changes by at most max(atol, tol·‖f‖) over a pass (L² norms).
# `id` numbers the groups of a schedule (`step_schedule`), naming each
# group's copies of the fields it checks (`prev_field`).
struct Segregated <: ScheduleNode
    children::Vector{ScheduleNode}
    max_iter::Int
    tol::Float64
    atol::Float64
    id::Int
end

# The problem as declared. Declarations are keyed by name, in declaration
# order: variables and coefficients (a name is declared once), and each
# variable's initial value (one expression per component) and weak form (a
# second declaration replaces the first, with a warning). Dirichlet conditions
# are a list: a variable has several, and where two share a node the later
# one wins.
mutable struct FinchProblem
    variables::OrderedDict{Symbol,Variable}
    coefficients::OrderedDict{Symbol,Coefficient}
    bcs::Vector{BoundaryCondition}
    initial::OrderedDict{Symbol,Vector{Any}}
    weak_forms::OrderedDict{Symbol,WeakForm}
    test_symbol::Union{Nothing,Symbol}
    time_interval::Tuple{Float64,Float64}
    schedule::Vector{ScheduleNode}    # empty unless step_schedule(...) was called
    # Fields the schedule keeps besides the variables (monolithic groups, the
    # copies a segregated group compares), with their component counts.
    internal::OrderedDict{Symbol,Int}
end

FinchProblem() = FinchProblem(
    OrderedDict{Symbol,Variable}(), OrderedDict{Symbol,Coefficient}(), BoundaryCondition[],
    OrderedDict{Symbol,Vector{Any}}(), OrderedDict{Symbol,WeakForm}(),
    nothing, (0.0, 0.0), ScheduleNode[], OrderedDict{Symbol,Int}(),
)

# Forward declarations — concrete types defined in their own modules.
abstract type AbstractMeshData end
abstract type AbstractGrid end
abstract type AbstractRefel end
abstract type AbstractCodeTarget end

mutable struct FinchContext
    name::String
    config::FinchConfig
    problem::FinchProblem
    mesh::Union{Nothing,AbstractMeshData}
    grid::Union{Nothing,AbstractGrid}
    refels::Vector{AbstractRefel}
    target::AbstractCodeTarget
end

# ── schedule trees ──────────────────────────────────────────────────────────

# Every node of a schedule tree, depth first (a segregated group before its
# children).
tree_nodes(nodes) = ScheduleNode[m for n in nodes
                                 for m in (n isa Segregated ? [n; tree_nodes(n.children)] : [n])]

# The monolithic groups of a schedule tree, each once.
schedule_groups(nodes) = unique(g -> g.name, Monolithic[n for n in tree_nodes(nodes) if n isa Monolithic])

# The variables a schedule node solves (a group's members, a segregated
# group's every solved variable).
solved_fields(n::SolveEntry) = [n.var]
solved_fields(n::Monolithic) = n.vars
solved_fields(n::Segregated) = solved_fields(n.children)
solved_fields(::ScheduleNode) = Symbol[]
solved_fields(nodes::AbstractVector) = unique(Symbol[f for n in nodes for f in solved_fields(n)])

# Whether a segregated group tests convergence, or runs exactly max_iter passes.
checks_change(n::Segregated) = n.tol > 0 || n.atol > 0

# The copy of field `f` a segregated group keeps from the start of its pass.
prev_field(f::Symbol, n::Segregated) = Symbol(f, "__prev", n.id)

# The component count of a field: a variable's, or an internal field's (0 if
# neither).
function field_components(ctx::FinchContext, name::Symbol)
    v = get(ctx.problem.variables, name, nothing)
    return v === nothing ? get(ctx.problem.internal, name, 0) : v.components
end

# The members of a monolithic group with the offsets of their components in
# the group's unknown.
member_offsets(g::Monolithic) = collect(zip(g.vars, cumsum([0; g.components[1:end-1]])))

# The members of the unknown `name` with their component offsets: a variable
# alone, or the members of a monolithic group.
function unknown_members(ctx::FinchContext, name::Symbol)
    groups = schedule_groups(ctx.problem.schedule)
    i = findfirst(g -> g.name === name, groups)
    return i === nothing ? [(name, 0)] : member_offsets(groups[i])
end
