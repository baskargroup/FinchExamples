#==============================================================================
ir/program.jl

`IRProgram` — the IR root. A program is the *driver contract*: an ordered
list of phases the driver executes, plus solver callables that phase
bodies invoke. Codegen translates each phase to one kernel/function per
backend and renders a driver (C++ for MLIR, main.jl for Julia) from the
schedule — no backend ever re-discovers structure by partitioning a
flat body.

Schedule semantics:
  • `:once`     — executed once, in program order, before any stepping.
  • `:per_step` — executed every time step, in program order, inside the
                  driver's time loop. Present only for time-dependent
                  problems (`prog.info.time !== nothing`).

The driver owns: the time loop itself, advancing `t`, threading
`u_curr` between steps, snapshot/trajectory output, and the final
solution export. None of those appear as IR nodes.

Phase `outputs` are the semantic data-flow contract: tensors/handles a
later phase (or the driver) consumes. Backends derive kernel signatures
from `program.inputs` + accumulated prior outputs; the MLIR backend
additionally expands operator handles into their backend-specific
tensor slot lists (see `_mlir_ts_return_slots`).

Hoisting is structural: the planner (`_build_fem_ir_time_stepping`)
places each object in the `:once` or `:per_step` bucket from the
`ProblemTraits`. Codegen never decides when to recompute.
==============================================================================#

# ── Canonical phase names ────────────────────────────────────────────────
#
# The complete, closed set of phase names — the ONLY place they are
# defined. Everything else (planner, backends, drivers, tests) refers
# to these constants; the `IRPhase` constructor rejects anything not in
# `PHASE_NAMES`, so an unknown phase fails at IR build time, not deep
# inside a backend.
#
#   PHASE_INIT_SOLUTION  evaluate the IC into u_curr                    [:once]
#   PHASE_GEOMETRY       restriction maps, geometry, fixed qpt values    [:once]
#   PHASE_ASSEMBLE       a static solve, or a fixed operator             [:once]
#   PHASE_STEP           one time step: assembly that changes + solve    [:per_step]
const PHASE_INIT_SOLUTION = :init_solution
const PHASE_GEOMETRY      = :geometry
const PHASE_ASSEMBLE      = :assemble
const PHASE_STEP          = :step
const PHASE_NAMES = (PHASE_INIT_SOLUTION, PHASE_GEOMETRY, PHASE_ASSEMBLE, PHASE_STEP)

# Schedule buckets — equally closed.
const SCHEDULE_ONCE     = :once
const SCHEDULE_PER_STEP = :per_step
const SCHEDULES = (SCHEDULE_ONCE, SCHEDULE_PER_STEP)

struct IRPhase
    name::Symbol                # ∈ PHASE_NAMES (validated)
    schedule::Symbol            # ∈ SCHEDULES (validated)
    outputs::Vector{Symbol}     # consumed by later phases / the driver
    body::Vector{IRNode}

    function IRPhase(name::Symbol, schedule::Symbol,
                     outputs::Vector{Symbol}, body::Vector{IRNode})
        name in PHASE_NAMES ||
            error("IRPhase: unknown phase name :$name — the closed set is " *
                  "$(PHASE_NAMES) (add new phases in ir/program.jl)")
        schedule in SCHEDULES ||
            error("IRPhase: unknown schedule :$schedule — must be one of $(SCHEDULES)")
        return new(name, schedule, outputs, body)
    end
end
IRPhase(name::Symbol, schedule::Symbol, outputs::AbstractVector, body::AbstractVector) =
    IRPhase(name, schedule, collect(Symbol, outputs), collect(IRNode, body))

# The time loop of a time-stepping program: start time, step, step count,
# and the offset from the step's start at which per-step phases run (dt:
# every step is computed at its new time level).
struct TimeInfo
    t0::Float64
    dt::Float64
    Nsteps::Int
    shift::Float64
end

# Trajectory output of a time-stepping program.
struct OutputInfo
    store::Bool              # write snapshots during the run
    every::Int               # every `every` steps (plus the initial state)
    basename::String
    viz_mode::Symbol         # :sub_cells | :element
end

# A named scalar function the program's kernels call: a pointwise value of
# the slots it reads (sym/forms.jl), its parameters named by `_slot_name` —
# integrand coefficients, initial and Dirichlet values, updates, monitors.
struct ScalarFn
    name::Symbol
    params::Vector{Symbol}
    body::Any                # Number, or an Expr / Symbol over `params`
end

# Everything a backend needs about a program besides its phases.
mutable struct ProgramInfo
    var::Symbol                         # the variable the program writes (u_curr)
    components::Int                     # its component count
    shape::AssemblyShape
    fields::Vector{Symbol}              # other variables its kernels read
    history::Vector{Tuple{Symbol,Int}}  # past levels (variable, k) its :step reads (`_hist_vec`)
    shared::Vector{Symbol}              # buffers another program computes for it
                                        # (a schedule's mesh geometry)
    functions::Vector{ScalarFn}         # helpers its kernels call, by name
    time::Union{Nothing,TimeInfo}       # nothing: no time loop
    output::Union{Nothing,OutputInfo}
    about::String                       # what it computes, for the generated comments
end
ProgramInfo(var::Symbol, components::Int, shape::AssemblyShape, functions::Vector{ScalarFn}) =
    ProgramInfo(var, components, shape, Symbol[], Tuple{Symbol,Int}[], Symbol[], functions,
                nothing, nothing, "weak form of $var")

mutable struct IRProgram
    name::Symbol
    inputs::Vector{Symbol}          # shared kernel inputs (mesh / refel / maps / bdry)
    phases::Vector{IRPhase}
    # Operator handles that get an emitted, named solver callable
    # (`solve_<handle>`); `IRSolveOperator` lowers to a call to it.
    # The time stepper calls it per step; a future Newton loop is just
    # another caller.
    solver_handles::Vector{Symbol}
    info::ProgramInfo
    # Every tensor the program reads or produces, and the extents they are
    # sized with — filled by `declare_buffers!` after lowering (ir/buffers.jl).
    buffers::Dict{Symbol,BufferDecl}
    dims::Union{Nothing,ProgramDims}
end
IRProgram(name::Symbol, inputs::Vector{Symbol}, phases::Vector{IRPhase},
          solver_handles::Vector{Symbol}, info::ProgramInfo) =
    IRProgram(name, inputs, phases, solver_handles, info,
              Dict{Symbol,BufferDecl}(), nothing)

program_fields(p::IRProgram) = p.info.fields

# Does phase `ph` take the past levels the program reads? A time step does;
# so does the evaluation (:assemble) of a program without one — a
# schedule's `update` or `monitor`, called every step.
reads_history(p::IRProgram, ph::IRPhase) = !isempty(p.info.history) &&
    (ph.name === PHASE_STEP ||
     (ph.name === PHASE_ASSEMBLE && !any(q -> q.name === PHASE_STEP, p.phases)))

# Scalar functions, appended once each.
function add_functions!(info::ProgramInfo, fns)
    for f in fns
        any(g -> g.name === f.name, info.functions) || push!(info.functions, f)
    end
    return info
end

# The functions of several programs emitted into one module, each once. A
# name means one function: programs share helpers by name, so two different
# bodies under one name would silently call the wrong one.
function merged_functions(progs)
    fns = unique(f -> f.name, ScalarFn[f for p in progs for f in p.info.functions])
    for p in progs, f in p.info.functions
        g = fns[findfirst(g -> g.name === f.name, fns)]
        g.params == f.params && isequal(g.body, f.body) ||
            error("two programs define the scalar function $(f.name) differently: a clash of " *
                  "generated names (a Finch bug, or a variable named like a generated helper)")
    end
    return fns
end

# Find a phase by name; `nothing` if absent.
function program_phase(p::IRProgram, name::Symbol)
    for ph in p.phases
        ph.name === name && return ph
    end
    return nothing
end

has_time_stepping(p::IRProgram) = p.info.time !== nothing

# Outputs of every phase before (exclusive) the named one, in program
# order — the extra arguments a phase's kernel receives beyond
# `program.inputs`.
function prior_outputs(p::IRProgram, name::Symbol)
    acc = Symbol[]
    for ph in p.phases
        ph.name === name && break
        append!(acc, ph.outputs)
    end
    return acc
end

# The nodes of a body, those of its Newton solves' bodies included.
function ir_nodes(body)
    out = IRNode[]
    for n in body
        push!(out, n)
        n isa IRNonlinearSolve && append!(out, ir_nodes(n.jac_body), ir_nodes(n.res_body))
    end
    return out
end
program_nodes(p::IRProgram) = IRNode[n for ph in p.phases for n in ir_nodes(ph.body)]

# Whether the program solves by Newton.
is_newton(p::IRProgram) = any(n -> n isa IRNonlinearSolve, program_nodes(p))

# The solver settings of a program, in words, for the drivers' failure
# messages ("" if it solves nothing). A program is one entry's, so its
# operators share one LinearConfig.
function solver_summary(p::IRProgram)
    nodes = program_nodes(p)
    i = findfirst(n -> n isa IRAssembleOperator, nodes)
    i === nothing && return ""
    l = nodes[i].shape.config
    lin = "$(l.method)$(l.method === :bicgstabl ? ", ell $(l.ell)" : ""), $(l.preconditioner), " *
          "tol $(l.tol), max_iter $(l.max_iter)"
    j = findfirst(n -> n isa IRNonlinearSolve, nodes)
    j === nothing && return lin
    c = nodes[j].config
    return "$(c.method) rtol $(c.rtol), atol $(c.atol), max_iter $(c.max_iter); linear $lin"
end
