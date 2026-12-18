#==============================================================================
sym/types.jl

User-facing symbolic-side types: Variable, Coefficient, and the compiled
weak form (its integrals as pointwise integrands, sym/forms.jl).
==============================================================================#

mutable struct Variable
    name::Symbol
    components::Int
    kind::VariableKind
    values::Matrix{Float64}       # (components, n_nodes) — final/current state
    # ----------------------------------------------------------------------
    # Trajectory metadata. With `time_stepper(...; store_trajectory = true)`
    # snapshots stream to disk during the simulation (no full in-memory copy
    # — keeps memory at O(n_nodes) regardless of step count). After `solve`
    # completes:
    #   trajectory_pvd   : path of the ParaView collection (.pvd) file, or
    #                      `nothing` if streaming was off
    #   trajectory_times : matching snapshot times (same length as the
    #                      number of frames in the .pvd)
    # ----------------------------------------------------------------------
    trajectory_pvd::Union{Nothing,String}
    trajectory_times::Vector{Float64}
end
Variable(name::Symbol, components::Int, kind::VariableKind, values::Matrix{Float64}) =
    Variable(name, components, kind, values, nothing, Float64[])

# One component of a vector variable, `u[2]`: the target of a per-component
# Dirichlet condition or update.
struct VariableComponent
    var::Variable
    comp::Int
end
function Base.getindex(v::Variable, c::Integer)
    1 <= c <= v.components ||
        error(":$(v.name) has $(v.components) component(s); `$(v.name)[$c]` is out of range")
    return VariableComponent(v, Int(c))
end

mutable struct Coefficient
    name::Symbol
    components::Int                                # 1 for scalar; D for vector; D² for full tensor
    is_constant::Bool                              # all components are constants
    constant_value::Vector{Float64}                # length=components when is_constant, else 0
    # Per-component traced body (see `sym/func_trace.jl`): a Float64
    # literal or an Expr over (x, y, z, t) with any chained functions
    # already inlined by the trace. `nothing` entries when `is_constant`
    # (codegen reads `constant_value` instead). Consumed verbatim by
    # backend emission and future CAS passes.
    body_expr::Vector{Any}
    # Does this coefficient depend on `t`? Exact — the traced body either
    # references `t` or it doesn't. Used by the time-stepping IR builder
    # to decide whether the source vector needs re-assembly inside the
    # time loop.
    time_dependent::Bool
end

# Integration measure: the volume `dx`, or the boundary `ds(bid)`. The
# measure is what makes natural boundary conditions ordinary weak-form
# terms: `g*v*ds(2)` is Neumann, `a*u*v*ds(2) - g*v*ds(2)` is Robin,
# `dot(T, v)*ds(2)` a traction. Only Dirichlet conditions are a separate
# mechanism, because they constrain the solution space.
struct Measure
    kind::Symbol     # :dx | :ds
    bid::Int         # boundary id for :ds (0 = every boundary, before expansion)
end
const MEASURE_DX = Measure(:dx, 0)
is_surface_measure(m::Measure) = m.kind === :ds
Base.show(io::IO, m::Measure) =
    print(io, m.kind === :dx ? "dx" : (m.bid == 0 ? "ds" : "ds($(m.bid))"))

# One integral of a weak form: the coefficients of the test function's
# components (`f0[c]`) and of their derivatives (`f1[c, k]`) — Symbolics
# values over slots (sym/forms.jl).
struct FormIntegral
    measure::Measure
    f0::Vector{Any}
    f1::Matrix{Any}
end

# The weak form of the equation for `var`: one integral per measure.
struct WeakForm
    var::Variable
    source::String
    integrals::Vector{FormIntegral}
end
