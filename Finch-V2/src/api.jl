#==============================================================================
api.jl

Public API: the verbs a Finch user writes in their script.

Every public function has two methods:

    f(args...)        # uses task-local context set by `init_finch`
    f(ctx, args...)   # explicit-context form

Internal builders never touch the task-local fallback — they take `ctx`
as their first argument.
==============================================================================#

# ---- domain --------------------------------------------------------------

"""
    domain(dim::Integer)
    domain(ctx, dim)

Set the spatial dimension (1, 2, or 3).
"""
domain(dim::Integer) = domain(current_context(), Int(dim))
function domain(ctx::FinchContext, dim::Int)
    1 <= dim <= 3 || error("domain dimension must be 1, 2, or 3 (got $dim)")
    ctx.config.dimension = dim
    _vlog(ctx, "domain: dimension = $dim")
    return dim
end

# ---- mesh ----------------------------------------------------------------

"""
    mesh(kind::MeshKind; elsperdim, interval=(0.0, 1.0), periodic=nothing)
    mesh(path::AbstractString; refine=0)
    mesh(ctx, …)

Build a built-in box mesh of the given `kind` (`MESH_LINE`, `MESH_QUAD`,
`MESH_TRI`, `MESH_HEX`, `MESH_TET`), or read one from a file.

Box meshes: `elsperdim` may be an `Int` or a tuple of `Int`s for anisotropic
resolution; triangles and tets cut each quad or hex cell into 2 or 6.
Boundaries are tagged and named `1 = :xmin, 2 = :xmax, 3 = :ymin,
4 = :ymax, 5 = :zmin, 6 = :zmax` (as far as the dimension goes); either form
works in `boundary(u, …)` and `ds(…)`. `periodic` identifies opposite
boundaries: `:x`, `(:x, :y)`, or explicit pairs such as `:xmin => :xmax`.
The solution then takes the same value on both sides, and those boundaries
are interior — no Dirichlet or `ds` there.

Files are read with Gmsh (any MSH version, ASCII or binary; a `.geo` is
meshed first), one element kind per mesh, straight-sided. Each physical
group of dimension `dim - 1` is a boundary: its tag is the integer and its
name, made an identifier ("Bottom Wall" → `:Bottom_Wall`), the symbol.
Exterior faces in no group form `:untagged`. `refine` splits every element
that many times. Imported meshes cannot be periodic.
"""
mesh(kind::MeshKind; kw...) = mesh(current_context(), kind; kw...)
function mesh(ctx::FinchContext, kind::MeshKind; periodic = nothing, kw...)
    m, dim = @vstep ctx "mesh: build" (kind == MESH_LINE ? (build_line_mesh(; kw...), 1) :
                                       kind == MESH_QUAD ? (build_quad_mesh(; kw...), 2) :
                                       kind == MESH_TRI  ? (build_tri_mesh(; kw...), 2)  :
                                       kind == MESH_HEX  ? (build_hex_mesh(; kw...), 3)  :
                                                           (build_tet_mesh(; kw...), 3))
    m.periodic = _periodic_pairs(m, periodic)
    ctx.config.dimension = dim
    ctx.mesh = m
    _vlog(ctx, "mesh: built $(kind) — $(m.nel) elements, $(m.nx) vertices ($(m.dim)-D)")
    _vlog_boundaries(ctx, m)
    isempty(m.periodic) || _vlog(ctx, "mesh: periodic " *
        join((":$(m.bdry_names[p.a]) ≡ :$(m.bdry_names[p.b])" for p in m.periodic), ", "))
    return m
end

mesh(path::AbstractString; kw...) = mesh(current_context(), path; kw...)
function mesh(ctx::FinchContext, path::AbstractString; refine::Integer = 0, periodic = nothing)
    periodic === nothing || error("mesh: periodic boundaries are for built-in box meshes; " *
                                  "an imported mesh cannot be periodic")
    m, info = @vstep ctx "mesh: read $(basename(path))" read_gmsh(path; refine, verbose = ctx.config.verbose)
    ctx.config.dimension = m.dim
    ctx.mesh = m
    _vlog(ctx, "mesh: read $(m.elem_kind[1]) — $(m.nel) elements, $(m.nx) vertices ($(m.dim)-D)" *
               (info.flipped > 0 ? ", $(info.flipped) reoriented" : ""))
    _vlog_boundaries(ctx, m)
    return m
end

_vlog_boundaries(ctx, m::MeshData) = _vlog(ctx, "mesh: boundaries (tag = name: faces) " *
    join(("$t = :$n: $(length(f))" for (t, n, f) in zip(m.bdry_tags, m.bdry_names, m.bdry_faces)), ", "))

# `periodic = ...` → PeriodicPair list. An axis `:x` means `:xmin => :xmax`.
# The shift between the two sides comes from their (parallel) face planes.
_periodic_pairs(m::MeshData, ::Nothing) = PeriodicPair[]
_periodic_pairs(m::MeshData, spec::Union{Symbol,Pair}) = _periodic_pairs(m, (spec,))
function _periodic_pairs(m::MeshData, spec)
    pairs = PeriodicPair[]
    for item in spec
        if item isa Symbol
            item in COORD_NAMES || error("periodic: expected an axis $COORD_NAMES or a " *
                                         "pair like :xmin => :xmax, got :$item")
            item = Symbol(item, :min) => Symbol(item, :max)
        end
        item isa Pair || error("periodic: expected an axis or a pair of boundaries, got $item")
        a, b = bdry_id(m, item.first), bdry_id(m, item.second)
        a != b && !any(p -> a in (p.a, p.b) || b in (p.a, p.b), pairs) ||
            error("periodic: each boundary may appear in one pair only ($item)")
        (ax_a, va), (ax_b, vb) = (_face_constant(first(m.bdry_faces[i]), m) for i in (a, b))
        ax_a == ax_b && va != vb || error("periodic: :$(m.bdry_names[a]) and " *
            ":$(m.bdry_names[b]) are not opposite, parallel faces")
        shift = zeros(m.dim); shift[ax_a] = vb - va
        push!(pairs, PeriodicPair(a, b, shift))
    end
    return pairs
end

# The axis a box-mesh face is normal to and its coordinate there.
function _face_constant(face::BdryFace, m::MeshData)
    for ax in 1:m.dim
        v0 = m.nodes[ax, face.verts[1]]
        all(v -> abs(m.nodes[ax, v] - v0) <= 1e-12, face.verts) && return (ax, v0)
    end
    error("periodic: boundary faces must be axis-aligned planes")
end

# ---- function space -----------------------------------------------------

"""
    function_space(; order=1)
    function_space(ctx; order=1)

Build the reference element matching the current mesh's element kind
and the corresponding `Grid`.
"""
function_space(; order::Integer = 1) = function_space(current_context(); order = Int(order))
function function_space(ctx::FinchContext; order::Integer = 1)
    ctx.mesh === nothing && error("call mesh(...) before function_space(...)")
    m = ctx.mesh::MeshData
    kind = m.elem_kind[1]   # one element kind per mesh
    refel = @vstep ctx "function_space: build refel" build_refel(kind, Int(order))
    _vlog(ctx, "function_space: order=$order  kind=$kind  Np=$(refel.Np)  Nq=$(refel.Nq)")
    g = @vstep ctx "function_space: build grid" build_grid(ctx, m, refel)
    _vlog(ctx, "function_space: built grid — $(g.nnodes) nodes, $(g.nel) elements")
    return refel
end

# ---- test symbol --------------------------------------------------------

"""
    test_symbol(name)
    test_symbol(ctx, name)

Register the test-function symbol used in subsequent `weak_form` calls, once.
"""
test_symbol(name) = test_symbol(current_context(), name)
function test_symbol(ctx::FinchContext, name)
    sym = name isa Symbol ? name : Symbol(name)
    ctx.problem.test_symbol === nothing ||
        error("the test symbol is already :$(ctx.problem.test_symbol); it is declared once")
    _check_free_name(ctx, sym, "test symbol")
    ctx.problem.test_symbol = sym
    _vlog(ctx, "test_symbol: $sym")
    return sym
end

# ---- variables and coefficients -----------------------------------------

"""
    variable(name; kind = VAR_SCALAR, components = nothing)
    variable(ctx, name; ...)

Declare an unknown field.

  - `kind = VAR_SCALAR`  → scalar field, `components = 1`.
  - `kind = VAR_VECTOR`  → vector field; `components` defaults to the
                            domain dimension or may be set explicitly.
"""
variable(name; kw...) = variable(current_context(), name; kw...)
function variable(ctx::FinchContext, name;
                  kind::VariableKind = VAR_SCALAR,
                  components::Union{Nothing,Int} = nothing)
    sym = name isa Symbol ? name : Symbol(name)
    _check_free_name(ctx, sym, "variable")
    grid = ctx.grid
    nnodes = grid === nothing ? 0 : grid.nnodes
    n_comp = kind == VAR_SCALAR ? something(components, 1) :
                                  something(components, ctx.config.dimension)
    var = Variable(sym, n_comp, kind, zeros(Float64, n_comp, nnodes))
    ctx.problem.variables[sym] = var
    _vlog(ctx, "variable: :$(var.name) (components=$(var.components), kind=$(var.kind))")
    return var
end

"""
    coefficient(name, value)
    coefficient(ctx, name, value)

`value` may be:

  - `Number`         — constant scalar
  - `Function`       — `f(x, y, z, t) -> Real`, traced symbolically at
                       declaration (see below)
  - `AbstractVector` — vector coefficient; each element is a Number or
                       Function and produces one component. The
                       coefficient's `components` is `length(value)`.

Functions are **traced**: the body is executed once with symbolic
`(x, y, z, t)` and captured as an AST, which both backends emit inline.
Consequences:

  • Chaining is plain Julia composition — a coefficient function may call
    any other `(x, y, z, t)` function and it inlines automatically:

        D(x, y, z, t) = 1 + 0.5 * (x + y + z)
        coefficient("D", D)
        coefficient("f", (x, y, z, t) -> D(x, y, z, t) * sin(pi*x))

  • Branching must use `ifelse(cond, a, b)` (plus `min`/`max`/`abs`) —
    a literal `if` on a traced argument errors at declaration:

        coefficient("k", (x, y, z, t) -> ifelse(x < 0.5, 1.0, 10.0))

  • Time dependence is detected exactly (does the traced body reference
    `t`?) and drives the time-stepping assembly-caching policy.
"""
coefficient(name, value) = coefficient(current_context(), name, value)

# A name is declared once, as a variable, a coefficient or the test symbol, and
# cannot be reserved: the form language would read only one of them.
function _check_free_name(ctx::FinchContext, sym::Symbol, what::String)
    sym in RESERVED_NAMES &&
        error("$what name :$sym is reserved in the form language " *
              "($(join(RESERVED_NAMES, " "))); choose a different name")
    occursin("__", String(sym)) &&
        error("$what name :$sym contains `__`, which Finch reserves for its own names")
    taken = sym === ctx.problem.test_symbol ? "the test symbol" :
            haskey(ctx.problem.variables, sym) ? "a variable" :
            haskey(ctx.problem.coefficients, sym) ? "a coefficient" : nothing
    taken === nothing || error("$what name :$sym is already $taken; choose a different name")
end
function coefficient(ctx::FinchContext, name, value)
    sym = name isa Symbol ? name : Symbol(name)
    _check_free_name(ctx, sym, "coefficient")

    components, is_const, const_vals, body_exprs, time_dep =
        _process_coefficient_value(sym, value)

    coef = Coefficient(sym, components, is_const, const_vals,
                       body_exprs, time_dep)
    ctx.problem.coefficients[sym] = coef

    if components == 1
        if is_const
            _vlog(ctx, "coefficient: :$(coef.name) = $(const_vals[1]) (constant)")
        else
            _vlog(ctx, "coefficient: :$(coef.name) = $(body_exprs[1])" *
                       (time_dep ? " (time-dependent)" : ""))
        end
    else
        kind = is_const ? "constant" : "traced"
        _vlog(ctx, "coefficient: :$(coef.name) = $kind vector ($(components) components)")
    end
    return coef
end

# Returns (components, is_constant, const_vals, body_exprs, time_dependent).
# Vector outputs have length=components. When `is_constant` the values
# live in `const_vals` and `body_exprs` entries are `nothing`; otherwise
# every entry of `body_exprs` is a Float64 literal or a traced Expr.
function _process_coefficient_value(sym::Symbol, value)
    vals = value isa AbstractVector ? value : [value]
    n = length(vals)
    n > 0 || error("vector coefficient :$sym must have at least one component")

    normalized = Any[_normalize_value_payload(v, "coefficient :$sym component $c")
                     for (c, v) in enumerate(vals)]
    is_const = all(v -> v isa Float64, normalized)
    if is_const
        return n, true, Float64[v for v in normalized], Any[nothing for _ in 1:n], false
    end
    time_dep = any(v -> !(v isa Float64) && _expr_references_t(v), normalized)
    return n, false, Float64[], normalized, time_dep
end

# Normalise one scalar payload into `Float64` (constant) or a traced
# `Expr` over (x, y, z, t). The single funnel for coefficient, BC, and
# IC values.
function _normalize_value_payload(v, what::AbstractString)
    if v isa Number
        return Float64(v)
    elseif v isa Function
        tv = trace_xyzt(v; what = what)
        return tv.is_const ? tv.const_value : tv.body_expr
    elseif v isa AbstractString
        error("$what: string expressions are no longer supported — pass a " *
              "function instead, e.g. `(x, y, z, t) -> $(v)`.")
    else
        error("$what: expected a Number or a function (x, y, z, t) -> Real; " *
              "got $(typeof(v)).")
    end
end

# Does a normalised body Expr reference `:t`? Exact — the trace already
# inlined any chained functions, so a plain walk is authoritative.
_expr_references_t(node) = node === :t ||
    (node isa Expr && any(_expr_references_t, node.args))

# ---- boundary -----------------------------------------------------------

"""
    boundary(var, bid, BC_DIRICHLET, value)
    boundary(var[c], bid, BC_DIRICHLET, value)     # one component of a vector
    boundary(ctx, var, bid, BC_DIRICHLET, value)

Essential (Dirichlet) boundary condition on `var` at boundary `bid` — an id
or a name such as `:xmin` (see `mesh`):
`u = value` on that boundary, imposed strongly by eliminating those DOFs
from the linear system.

`value` is a `Number`, an `f(x, y, z, t)` function (traced symbolically at
declaration — see `coefficient` for the tracing rules), a pointwise
expression string in the language of `update` (other variables' current
values, coordinates `x y z`, `t`, coefficients — e.g. `"0.5*T + 1"` in a
step schedule), or an `AbstractVector` of those giving per-component values
on a vector variable (length must equal `var.components`). A scalar value
broadcasts across components. `var[c]` constrains component `c` only (e.g.
a roller: `boundary(u[2], :ymin, BC_DIRICHLET, 0.0)`), leaving the others
free. Values reading `t` or another variable are re-evaluated before every
solve.

**Dirichlet is the only boundary *condition*.** Everything else — Neumann,
Robin, traction, pressure loading, radiative cooling — is a *natural* BC,
which means it is simply a term in the weak form integrated over a boundary
measure. Write it with `ds`:

```julia
# Neumann,  ∂u/∂n = h  on boundary 2
weak_form(u, "grad(u)*grad(v) - h*v*ds(2)")

# Robin,  α·u + β·∂u/∂n = γ  on boundary 2
weak_form(u, "grad(u)*grad(v) + (a/b)*u*v*ds(2) - (g/b)*v*ds(2)")

# no-flux / symmetry: write no ds term for that boundary at all
```

Inside a `ds` term the outward unit normal is available as `normal`, so
normal-dependent conditions (pressure loading `p*dot(normal, v)*ds(3)`) are
ordinary terms too. `ds` with no argument integrates over every
(non-periodic) boundary; `ds(2)` or `ds(xmax)` restricts to one.
"""
boundary(var, bid, kind, value) = boundary(current_context(), var, bid, kind, value)

function boundary(ctx::FinchContext, target::Union{Variable,VariableComponent},
                  bid::Union{Integer,Symbol}, kind::BCKind, value)
    var = target isa Variable ? target : target.var
    m = ctx.mesh
    bid_i = m === nothing ? Int(bid) : bdry_id(m, bid)
    m !== nothing && is_periodic_bid(m, bid_i) && error("boundary: :$(m.bdry_names[bid_i]) " *
        "is periodic (declared in mesh(...; periodic = ...)), so it is not a boundary")

    comps = target isa Variable ? (1:var.components) : (target.comp:target.comp)
    if value isa AbstractVector
        length(value) == length(comps) ||
            error("boundary: vector value length $(length(value)) ≠ $(length(comps)) " *
                  "component(s) for :$(var.name)")
    else
        value = fill(value, length(comps))
    end
    # One condition per component. Values reading `t` or a field are
    # re-evaluated before every solve.
    for (c, v) in zip(comps, value)
        payload = v isa AbstractString ? String(v) : _normalize_value_payload(v,
                    "boundary: Dirichlet value on :$(var.name)[$c] BID=$bid_i")
        bcs = ctx.problem.bcs
        i = findfirst(b -> b.var_name === var.name && b.bid == bid_i && b.comp == c, bcs)
        i === nothing || (_warn_redeclared("boundary(:$(var.name)" * (var.components > 1 ? "[$c]" : "") *
                                           ", $(repr(bid)))"); deleteat!(bcs, i))
        push!(bcs, BoundaryCondition(var.name, bid_i, c, payload))
        _vlog(ctx, "boundary: :$(var.name)[$c] BID=$bid_i  BC_DIRICHLET  value=$payload")
    end
    return nothing
end

# A second declaration of the same thing replaces the first; it is almost
# always a mistake, so say so.
_warn_redeclared(what::String) =
    @warn "$what is declared again: the new declaration replaces the earlier one"

# Reject time-dependent Dirichlet / IC payloads: the solvers evaluate
# node-value functions once at t = 0, so a `t`-dependent value would be
# silently wrong. (Neumann / Robin face values ARE re-evaluated with the
# running `t` and stay unrestricted.)
function _check_not_time_dependent(payload, what::AbstractString)
    vals = payload isa AbstractVector ? payload : [payload]
    for v in vals
        if !(v isa Float64) && _expr_references_t(v)
            error("$what: time-dependent values are not supported yet — the " *
                  "value is evaluated once at t = 0. Drop the `t` dependence.")
        end
    end
    return nothing
end

# ---- time stepping ------------------------------------------------------

"""
    time_interval(T)
    time_interval(t0, t1)
    time_interval(ctx, t0, t1)

Set the integration interval. The single-argument form starts at 0.
"""
time_interval(T::Real) = time_interval(current_context(), 0.0, Float64(T))
time_interval(t0::Real, t1::Real) = time_interval(current_context(), Float64(t0), Float64(t1))
function time_interval(ctx::FinchContext, t0::Real, t1::Real)
    t0_f = Float64(t0); t1_f = Float64(t1)
    t1_f > t0_f || error("time_interval: t1 ($t1_f) must be greater than t0 ($t0_f)")
    ctx.problem.time_interval = (t0_f, t1_f)
    _vlog(ctx, "time_interval: [$t0_f, $t1_f]")
    return (t0_f, t1_f)
end

"""
    dt, Nsteps = time_stepper(stepper::StepperKind; dt or Nsteps, store_trajectory=false, …)
    time_stepper(ctx, stepper; ...)

Choose a time-stepping scheme and the step, from *one* of:
  - `Nsteps` — the number of steps; `dt` = T/Nsteps.
  - `dt`     — the largest step wanted; `Nsteps` = ⌈T/dt⌉ and `dt` = T/Nsteps,
               so that the steps end at T. In floating point `dt = T/N` can
               give N + 1 steps.
Returns the step and the step count used.

`store_trajectory = true` keeps every per-step snapshot in `var.values`
as a `(components, nnodes, Nsteps+1)` array. Default `false` keeps only
the final solution and `var.values` stays `(components, nnodes)`.

Stepper kinds (each rewrites a weak form with `Dt` into one step's form):
  - `STEP_EULER_EXPLICIT` — forward Euler
  - `STEP_EULER_IMPLICIT` — backward Euler
  - `STEP_CRANK_NICOLSON` — θ = 1/2
  - `STEP_THETA`          — the θ-scheme, `theta = …` in [0, 1]
  - `STEP_BDF2`           — two-step BDF (backward Euler for the first step)
  - `STEP_RK`             — explicit Runge–Kutta, `tableau = :rk4` (`:euler`,
                            `:heun`, `:midpoint`, `:ssprk3`, or `(A = …, b = …, c = …)`);
                            the mass term ∂F/∂Dt(u) must not read a variable or t
A weak form may instead be written as the step itself, with `old(u)`,
`old(u, k)` and `dt` and no `Dt`: every level scheme leaves it as written and
only provides `dt` and the loop; `STEP_RK` rejects it. `old(...)` is the value
at the start of the step under every scheme; a form with both `Dt` and `old`
gets a warning saying so.
"""
time_stepper(stepper::StepperKind; kw...) = time_stepper(current_context(), stepper; kw...)

# ---- solver settings ------------------------------------------------------

"""
    linear_solver(; method, preconditioner, tol, max_iter, ell)

Linear solver settings, for `init_finch(…; linear = …)` (the defaults) or a
schedule entry's own solve (`with(u; linear = …)`, `monolithic(…; linear = …)`,
`solve(u; linear = …)`). Only the settings given change; the others stay as the
defaults have them. A Symbol in their place is the method alone:
`linear = :cg` is `linear_solver(method = :cg)`.

  - `method` — `:default` (direct LU on Julia, BiCGSTAB on MLIR), `:lu`,
    `:cholesky`, `:gmres` (Julia only), `:cg` (SPD operators), `:bicgstab`,
    `:bicgstabl` (BiCGSTAB(ℓ): converges where BiCGSTAB stalls on a
    preconditioned spectrum near the imaginary axis, e.g. coupled groups).
  - `preconditioner` — `:jacobi` (default) or `:none`.
  - `tol` — stop at relative residual ‖r‖/‖r₀‖ < tol (default 1e-9).
  - `max_iter` — fail after this many iterations (default 500). An iteration
    is two operator products for `:bicgstab` and `:bicgstabl` alike.
  - `ell` — BiCGSTAB(ℓ)'s ℓ (default 4), for `:bicgstabl`.

All but `method` apply to iterative methods. A solve that does not converge is
an error (Julia) or exit code 2 (MLIR).
"""
function linear_solver(; method = nothing, preconditioner = nothing,
                       tol = nothing, max_iter = nothing, ell = nothing)
    method === nothing || method in LINEAR_METHODS ||
        error("linear_solver: unknown method :$method (:$(join(LINEAR_METHODS, ", :")))")
    preconditioner === nothing || preconditioner in PRECONDITIONERS ||
        error("linear_solver: unknown preconditioner :$preconditioner " *
              "(:$(join(PRECONDITIONERS, ", :")))")
    tol === nothing || tol > 0 || error("linear_solver: tol must be > 0")
    max_iter === nothing || max_iter >= 1 || error("linear_solver: max_iter must be ≥ 1")
    ell === nothing || ell >= 1 || error("linear_solver: ell must be ≥ 1")
    return _settings(LinearConfig; method, preconditioner, tol, max_iter, ell)
end

"""
    nonlinear_solver(; method, rtol, atol, stol, max_iter, damping, linesearch,
                     jacobian_every)

Newton settings, for `init_finch(…; nonlinear = …)` (the defaults) or a
schedule entry's own solve (`with(u; nonlinear = …)`, `monolithic(…;
nonlinear = …)`, `solve(u; nonlinear = …)`). Only the settings given change.
`NL_NEWTON` / `NL_QUASI_NEWTON` in their place is the method alone.

  - `method` — `NL_NEWTON` (default) or `NL_QUASI_NEWTON` (the Jacobian
    refreshed every `jacobian_every` iterations; giving the method alone
    sets `jacobian_every` to 1 for Newton, 5 for quasi-Newton).
  - Converged when `‖R‖ ≤ max(atol, rtol·‖R₀‖)` (defaults 1e-10, 0) or the
    Newton step is negligible, `‖δ‖ ≤ stol·‖u‖` (default 1e-8).
  - `max_iter` (default 30); `linesearch` (default on): Armijo backtracking
    starting from step `damping` (default 1), else a fixed step `damping`.

Failure to converge is an error (Julia) or exit code 3 (MLIR). For a static
problem, `initial(u, …)` supplies the initial guess. Each Newton step's linear
solve takes the entry's `linear` settings.
"""
function nonlinear_solver(; method = nothing, rtol = nothing, atol = nothing,
                          stol = nothing, max_iter = nothing, damping = nothing,
                          linesearch = nothing, jacobian_every = nothing)
    method === nothing || method in (NL_NEWTON, NL_QUASI_NEWTON) ||
        error("nonlinear_solver: unknown method :$method (NL_NEWTON or NL_QUASI_NEWTON)")
    all(x -> x === nothing || x >= 0, (rtol, atol, stol)) ||
        error("nonlinear_solver: rtol, atol and stol must be ≥ 0")
    max_iter === nothing || max_iter >= 1 || error("nonlinear_solver: max_iter must be ≥ 1")
    damping === nothing || 0 < damping <= 1 || error("nonlinear_solver: damping must be in (0, 1]")
    jacobian_every === nothing || jacobian_every >= 1 ||
        error("nonlinear_solver: jacobian_every must be ≥ 1")
    # A method comes with its own Jacobian refresh unless one is given.
    method !== nothing && jacobian_every === nothing &&
        (jacobian_every = NonlinearConfig(method = method).jacobian_every)
    return _settings(NonlinearConfig; method, rtol, atol, stol, max_iter, damping,
                     linesearch, jacobian_every)
end

# The settings given (the keywords that are not `nothing`), converted to the
# config's field types.
function _settings(::Type{C}; kw...) where {C}
    given = [k => convert(fieldtype(C, k), v) for (k, v) in kw if v !== nothing]
    return SolverSettings{C}(NamedTuple(given))
end

# A `linear = …` / `nonlinear = …` argument as settings: nothing, a method
# Symbol, or the settings themselves.
solver_settings(::Type{C}, ::Nothing, where) where {C} = SolverSettings{C}()
solver_settings(::Type{C}, s::SolverSettings{C}, where) where {C} = s
solver_settings(::Type{LinearConfig}, m::Symbol, where) = linear_solver(method = m)
solver_settings(::Type{NonlinearConfig}, m::Symbol, where) = nonlinear_solver(method = m)
solver_settings(::Type{C}, x, where) where {C} =
    error("$where: $(C === LinearConfig ? "linear" : "nonlinear") = expects " *
          "$(C === LinearConfig ? "linear_solver(...)" : "nonlinear_solver(...)") " *
          "or a method Symbol, got $(repr(x))")

entry_options(linear, nonlinear, where) =
    EntryOptions(solver_settings(LinearConfig, linear, where),
                 solver_settings(NonlinearConfig, nonlinear, where))

function time_stepper(ctx::FinchContext, stepper::StepperKind;
                      dt::Union{Nothing,Real} = nothing,
                      Nsteps::Union{Nothing,Integer} = nothing,
                      theta::Union{Nothing,Real} = nothing,
                      tableau = :rk4,
                      store_trajectory::Bool = false,
                      trajectory_basename::Union{Nothing,AbstractString} = nothing,
                      snapshot_every::Integer = 1,
                      trajectory_viz_mode::Symbol = :sub_cells)
    stepper == STEP_NONE && error("time_stepper: STEP_NONE has no recipe — omit the call entirely for a steady-state solve")

    t0, t1 = ctx.problem.time_interval
    t1 > t0 || error("time_stepper: call `time_interval(t0, t1)` (with t1 > t0) before `time_stepper`")
    T = t1 - t0
    (dt === nothing) != (Nsteps === nothing) ||
        error("time_stepper: pass either `dt` or `Nsteps`")
    if dt !== nothing
        dt > 0 || error("time_stepper: dt must be > 0 (got $dt)")
        Nsteps_i = max(1, ceil(Int, T / dt))
    else
        Nsteps > 0 || error("time_stepper: Nsteps must be > 0")
        Nsteps_i = Int(Nsteps)
    end
    dt_f = T / Nsteps_i

    snapshot_every_i = Int(snapshot_every)
    snapshot_every_i >= 1 ||
        error("time_stepper: snapshot_every must be ≥ 1 (got $snapshot_every_i)")

    recipe = _build_recipe(stepper, dt_f, Nsteps_i, theta, tableau)
    ctx.config.stepper             = stepper
    ctx.config.stepper_recipe      = recipe
    ctx.config.store_trajectory    = store_trajectory
    ctx.config.trajectory_basename = trajectory_basename === nothing ? nothing :
                                      String(trajectory_basename)
    ctx.config.snapshot_every      = snapshot_every_i
    ctx.config.trajectory_viz_mode = trajectory_viz_mode
    if store_trajectory
        _vlog(ctx, "time_stepper: $stepper  dt=$dt_f  Nsteps=$Nsteps_i  " *
                  "trajectory=streaming (basename=$(ctx.config.trajectory_basename === nothing ? ctx.name : ctx.config.trajectory_basename), every=$snapshot_every_i, viz=$trajectory_viz_mode)")
    else
        _vlog(ctx, "time_stepper: $stepper  dt=$dt_f  Nsteps=$Nsteps_i  trajectory=off")
    end
    return dt_f, Nsteps_i
end

# Map StepperKind → concrete recipe struct. New steppers land here.
function _build_recipe(stepper::StepperKind, dt::Float64, Nsteps::Int, theta, tableau)
    stepper == STEP_BDF2 && return BDF2Recipe(dt, Nsteps)
    stepper == STEP_RK && return RKRecipe(dt, Nsteps, tableau)
    θ = stepper == STEP_EULER_EXPLICIT ? 0.0 : stepper == STEP_EULER_IMPLICIT ? 1.0 :
        stepper == STEP_CRANK_NICOLSON ? 0.5 :
        theta === nothing ? error("time_stepper(STEP_THETA; theta = …): theta is required") :
        Float64(theta)
    0 <= θ <= 1 || error("time_stepper: theta must be in [0, 1] (got $θ)")
    return ThetaRecipe(dt, Nsteps, θ)
end

# ---- initial condition --------------------------------------------------

"""
    initial(var, value)
    initial(ctx, var, value)

Set the initial condition for a variable (zero if none). `value` payload
matches `boundary(BC_DIRICHLET, …)`:
  - `Number`        — broadcast across all components
  - `Function`      — `(x, y, z, t) -> Real`, traced at declaration
                      (evaluated at t = 0; time-dependent bodies error)
  - `AbstractVector`— per-component Numbers / Functions
                      (length == var.components)
A second `initial` for the same variable replaces the first, with a warning.
"""
initial(var, value) = initial(current_context(), var, value)
function initial(ctx::FinchContext, var::Variable, value)
    what = "initial: :$(var.name)"
    exprs = if value isa AbstractVector
        length(value) == var.components ||
            error("$what: vector value length $(length(value)) ≠ var.components $(var.components)")
        Any[_normalize_value_payload(v, "$what component $c") for (c, v) in enumerate(value)]
    else
        payload = _normalize_value_payload(value, what)
        Any[payload for _ in 1:var.components]
    end
    _check_not_time_dependent(exprs, what)
    haskey(ctx.problem.initial, var.name) && _warn_redeclared("initial(:$(var.name), …)")
    ctx.problem.initial[var.name] = exprs
    _vlog(ctx, "$what = $(var.components == 1 ? only(exprs) : exprs)")
    return nothing
end

# ---- weak form ----------------------------------------------------------

"""
    weak_form(var, expr_str::AbstractString)
    weak_form(ctx, var, expr_str)

Parse the weak form into terms and attach it to `var`. A second `weak_form`
for the same variable replaces the first, with a warning.
"""
weak_form(var, expr_str) = weak_form(current_context(), var, expr_str)
function weak_form(ctx::FinchContext, var::Variable, expr_str::AbstractString)
    weak = @vstep ctx "weak_form: parse" parse_weak_form(ctx, var, expr_str)
    haskey(ctx.problem.weak_forms, var.name) && _warn_redeclared("weak_form(:$(var.name), …)")
    ctx.problem.weak_forms[var.name] = weak
    _vlog(ctx, "weak_form: :$(var.name)  \"$expr_str\"  ($(join(string.(I.measure for I in weak.integrals), ", ")))")
    return weak
end

# ---- output -------------------------------------------------------------

"""
    output_values(vars, path; format = OUT_VTK, time = 0.0, collection = nothing)
    output_values(ctx, vars, path; ...)

Write `vars` (a `Variable` or list of them) to disk.

| `format`        | Backend                                |
|-----------------|----------------------------------------|
| `OUT_VTK`       | WriteVTK.jl `.vtu` (default)           |
| `OUT_CSV`       | flat CSV (single variable only)        |
"""
output_values(vars, path; kw...) = output_values(current_context(), vars, path; kw...)

function output_values(ctx::FinchContext, vars, path::AbstractString;
                        format::OutputKind = OUT_VTK,
                        viz_mode::Symbol   = :sub_cells,
                        time::Real         = 0.0,
                        collection         = nothing)
    grid = ctx.grid
    grid === nothing && error("no grid built; call mesh(...) and function_space(...) first")

    files = if format == OUT_VTK
        write_vtk(path, grid::Grid, ctx.refels[1], vars;
                  viz_mode  = viz_mode,
                  collection = collection,
                  time       = time)
    elseif format == OUT_CSV
        v = vars isa Variable ? vars :
            (length(vars) == 1 ? vars[1] :
             error("OUT_CSV writes a single Variable; got $(length(vars))"))
        write_csv(path, grid::Grid, v)
        [path]
    else
        error("output format $format not implemented")
    end
    _vlog(ctx, "output_values: $format → $files")
    return files
end

# ---- target switching ---------------------------------------------------

"""
    set_target(target)
    set_target(ctx, target)

Set the code target for subsequent `solve` calls. Both targets emit a
self-contained project to `target.out_dir`: `JuliaCPUTarget` a Julia one
(`Finch.run_emitted_julia!` runs it in-process), `MLIRTarget` an MLIR module
plus an IREE/C++ driver (`build.sh`, `run.sh`).
"""
function set_target(target::AbstractCodeTarget)
    set_target(current_context(), target)
end
function set_target(ctx::FinchContext, target::AbstractCodeTarget)
    ctx.target = target
    _vlog(ctx, "set_target: $(typeof(target).name.name)")
    return target
end

# ---- solve --------------------------------------------------------------

"""
    solve(var; linear = nothing, nonlinear = nothing)
    solve(ctx, var; …)

Build the FEM IR, lower its FEM operations to portable primitives, and
emit a project for `ctx.target`:

  - `JuliaCPUTarget` — Julia phase functions + `main.jl`;
    `Finch.run_emitted_julia!(target, var)` runs it and fills `var.values`.
  - `MLIRTarget` — an MLIR module + IREE/C++ driver; `build.sh` / `run.sh`
    compile and run it.

Returns the list of files written. `linear` and `nonlinear` set this solve's
solver settings over the `init_finch` defaults (`linear_solver`,
`nonlinear_solver`).
"""
solve(var::Variable; kw...) = solve(current_context(), var; kw...)
solve(ctx::FinchContext, var::Variable; linear = nothing, nonlinear = nothing) =
    _solve_impl(ctx, var, entry_options(linear, nonlinear, "solve(:$(var.name))"))

# ---- step schedules (multi-variable problems) ---------------------------

"""
    step_schedule(entries...)

The explicit order of one time step (or, without a time stepper, of the
whole solve) for a problem with several variables:

  - a `Variable`: solve its `weak_form`. Other variables it reads are
    known fields, held at their current values for this solve (staggered
    coupling). An equation with time levels solves the step from the
    variable's start-of-step value; one without is solved at each step's time.
  - `with(u; linear, nonlinear)`: the same, with its own solver settings.
  - `monolithic(u, p, …; linear, nonlinear)`: solve the members' equations
    together, one linear or Newton solve over all their unknowns.
  - `segregated(entries…; max_iter, tol, atol)`: repeat the entries in order
    until the fields they solve stop changing.
  - `update(f => "expr")`: overwrite field `f` node by node.
  - `monitor("name", "expr")`: record `∫ expr dx` per step in
    `results/monitors.csv`.

Expressions use the form-language names: variables, coefficients, `x`,
`y`, `z`, `t`, `dt`, `pow`, `ifelse`, …; a monitor may also use
`grad(f)`. Run the schedule with `solve()`.
"""
step_schedule(entries...) = step_schedule(current_context(), entries...)
function step_schedule(ctx::FinchContext, entries...)
    nodes = _schedule_nodes(entries, "step_schedule")
    isempty(solved_fields(nodes)) && error("step_schedule: no variable is solved")
    # Number the segregated groups, depth first: the number names their copies.
    count = Ref(0)
    number(n) = n isa Segregated ?
        Segregated(map(number, n.children), n.max_iter, n.tol, n.atol, count[] += 1) : n
    nodes = map(number, nodes)
    # The fields Finch keeps besides the variables: each group's unknown, and
    # the copies a checking segregated group compares a pass against.
    isempty(ctx.problem.schedule) || _warn_redeclared("step_schedule(…)")
    ctx.problem.internal = OrderedDict{Symbol,Int}(
        [[g.name => sum(g.components) for g in schedule_groups(nodes)];
         [prev_field(f, n) => field_components(ctx, f) for n in tree_nodes(nodes)
          if n isa Segregated && checks_change(n) for f in solved_fields(n)]])
    ctx.problem.schedule = nodes
    _vlog(ctx, "step_schedule: " * join(map(_describe, nodes), " → "))
    return nodes
end

# Entries as schedule nodes: a variable means solving its equation with the
# default settings.
function _schedule_nodes(entries, where::String)
    return ScheduleNode[e isa Variable ? SolveEntry(e.name, EntryOptions()) :
                        e isa ScheduleNode ? e :
                        error("$where: expected a variable, with(...), monolithic(...), " *
                              "segregated(...), update(...) or monitor(...), got $e") for e in entries]
end

_describe(n::SolveEntry) = isempty(n.options) ? ":$(n.var)" : "with(:$(n.var)$(_describe(n.options)))"
_describe(n::UpdateEntry) = "update(:$(n.var))"
_describe(n::MonitorEntry) = "monitor(:$(n.name))"
_describe(n::Monolithic) = "monolithic(" * join(n.vars, ", ") * _describe(n.options) * ")"
_describe(o::EntryOptions) =
    (isempty(o.linear) ? "" : "; linear = $(o.linear)") *
    (isempty(o.nonlinear) ? "" : (isempty(o.linear) ? "; " : ", ") * "nonlinear = $(o.nonlinear)")
_describe(n::Segregated) = "segregated(" * join(map(_describe, n.children), ", ") *
                           "; max_iter = $(n.max_iter)" * (n.tol > 0 ? ", tol = $(n.tol)" : "") *
                           (n.atol > 0 ? ", atol = $(n.atol)" : "") * ")"

"""
    with(u; linear = nothing, nonlinear = nothing)

Schedule entry: solve u's equation, like listing `u`, with its own solver
settings (`linear_solver(...)` / `nonlinear_solver(...)`, or a method Symbol)
over the `init_finch` defaults. A variable listed twice is two solves, each
with its own settings; `pc = with(p; …)` lists one entry in several places.
A group's settings go on `monolithic(…; linear, nonlinear)`.
"""
function with(u::Variable; linear = nothing, nonlinear = nothing)
    options = entry_options(linear, nonlinear, "with(:$(u.name))")
    isempty(options) && error("with(:$(u.name)): give linear = … and/or nonlinear = …; " *
                              "to solve with the defaults, list :$(u.name) alone")
    return SolveEntry(u.name, options)
end
with(g::Monolithic; kw...) =
    error("with: a group's settings go on the group itself: monolithic(" *
          join(g.vars, ", ") * "; linear = …, nonlinear = …)")
with(x; kw...) = error("with takes one variable, got " * (x isa ScheduleNode ? _describe(x) : repr(x)))

"""
    monolithic(u, p, …; linear = nothing, nonlinear = nothing)

Schedule entry: solve the equations of two or more variables together — one
unknown over all their components, one linear or Newton solve, the full
Jacobian with its coupling blocks. The variables share the function space.
Each equation keeps its own time terms: a scheme rewrites the ones with `Dt`
(treating every member as an unknown), and one without time levels is solved
at the new level (an algebraic equation). `Dt` of another member is allowed.
A saddle-point group (Stokes) needs stabilisation terms in its forms.
`linear` and `nonlinear` are the group's solver settings (see `with`); its
members have none of their own. A variable may be in several groups:
`segregated(monolithic(a, b), monolithic(b, c); …)` solves b with each partner
in turn.
"""
function monolithic(vars...; linear = nothing, nonlinear = nothing)
    for v in vars
        v isa SolveEntry && error("monolithic: :$(v.var) is solved as part of the group, " *
                                  "so its settings go on the group: monolithic(…; linear, nonlinear)")
        v isa Variable || error("monolithic takes variables, got " *
                                (v isa ScheduleNode ? _describe(v) : repr(v)))
    end
    length(vars) >= 2 || error("monolithic needs two or more variables; to solve one, list it alone")
    names = Symbol[v.name for v in vars]
    allunique(names) || error("monolithic: a variable is listed twice")
    return Monolithic(names, Int[v.components for v in vars], Symbol(join(names, "_"), "__group"),
                      entry_options(linear, nonlinear, "monolithic(" * join(names, ", ") * ")"))
end

"""
    segregated(entries…; max_iter, tol = 0, atol = 0)

Schedule entry: run the entries in order (variables, `monolithic` groups,
`update`s, nested `segregated` groups), then again, each pass reading the
latest values — block Gauss–Seidel. With only `max_iter` it makes exactly that
many passes. With `tol` or `atol` it stops earlier, once every variable solved
inside changed by at most max(atol, tol·‖f‖) over a pass (L² norms, a vector
field as one); if `max_iter` passes do not get there, the log says so and the
run goes on. The pass count is a column `passes_<fields>` of
`results/monitors.csv`.
"""
function segregated(entries...; max_iter::Union{Nothing,Integer} = nothing,
                    tol::Real = 0.0, atol::Real = 0.0)
    max_iter === nothing && error("segregated: give max_iter (and tol or atol to stop earlier)")
    max_iter >= 1 || error("segregated: max_iter must be ≥ 1")
    tol >= 0 && atol >= 0 || error("segregated: tol and atol must be ≥ 0")
    nodes = _schedule_nodes(entries, "segregated")
    any(n -> n isa MonitorEntry, nodes) &&
        error("segregated: a monitor records once per step; put it outside the group")
    isempty(solved_fields(nodes)) && error("segregated: no variable is solved inside")
    return Segregated(nodes, Int(max_iter), Float64(tol), Float64(atol), 0)
end

"""
    update(f => "expr")
    update(w => ("e1", "e2", …))     # a vector variable, one per component
    update(w[c] => "expr")           # one component; the others are kept

Schedule entry: overwrite field `f` with `expr` evaluated at every node.
"""
function update(p::Pair)
    target, val = p
    target isa Union{Variable,VariableComponent} ||
        error("update: expected `variable => \"expr\"` or `variable[c] => \"expr\"`")
    var = target isa Variable ? target : target.var
    D = var.components
    if target isa VariableComponent
        val isa AbstractString ||
            error("update: `$(var.name)[$(target.comp)]` takes one expression string")
        exprs = [k == target.comp ? String(val) : "$(var.name)[$k]" for k in 1:D]
    else
        vals = val isa AbstractString ? (val,) : val
        (vals isa Union{Tuple,AbstractVector} && length(vals) == D &&
         all(e -> e isa AbstractString, vals)) ||
            error("update: :$(var.name) has $D component(s) — give " *
                  (D == 1 ? "one expression string" :
                            "a tuple of $D strings, or update `$(var.name)[c]`"))
        exprs = String[e for e in vals]
    end
    return UpdateEntry(var.name, exprs)
end

"""
    monitor(name, "expr")

Schedule entry: record `∫ expr dx` every step (column `name` of
`results/monitors.csv`). A term carrying a boundary measure is integrated
over that boundary instead, and may read `normal`: `"p*normal[1]*ds(Airfoil)"`
is the pressure force on the airfoil in x; a bare `ds` means every boundary.
"""
monitor(name, expr::AbstractString) = MonitorEntry(Symbol(name), String(expr))

"""
    solve()

Run the declared `step_schedule`: emits one project whose driver solves
and updates the fields in that order every step.
"""
solve() = solve(current_context())
function solve(ctx::FinchContext)
    sched = @vstep ctx "solve: build schedule programs" build_schedule(ctx)
    return _solve_schedule_dispatch(ctx.target, ctx, sched)
end

function _solve_impl(ctx::FinchContext, var::Variable, options::EntryOptions)
    _vlog(ctx, "solve: starting for :$(var.name) (target = $(typeof(ctx.target).name.name))")

    weak = get(ctx.problem.weak_forms, var.name, nothing)
    weak === nothing && error("no weak_form registered for variable :$(var.name)")

    if ctx.config.verbose
        println("[Finch] ── L1 IR (WeakForm) ──")
        pretty_print(stdout, weak)
    end

    prog = @vstep ctx "solve: build FEM IR" build_fem_ir(ctx, weak; options)
    isempty(program_fields(prog)) || error(
        "solve(:$(var.name)): its equation reads $(join(program_fields(prog), ", ")) — " *
        "declare the order with step_schedule(...) and call solve()")

    if ctx.config.verbose
        println("[Finch] ── IR (with FEM IRSpecials) ──")
        pretty_print(stdout, prog)
    end

    ir = @vstep ctx "solve: lower FEM ops to primitives" lower_fem_to_linalg(prog, ctx)

    if ctx.config.verbose
        println("[Finch] ── IR (portable primitives only) ──")
        pretty_print(stdout, ir)
    end

    return _solve_dispatch(ctx.target, ctx, var, ir)
end

# Julia target — pure project emit. `solve()` writes the uniform
# project files to `target.out_dir` and returns. There is NO
# in-process kernel run; the user runs the emitted project via
# `bash <out_dir>/run.sh`. For tests / REPL convenience the
# `Finch.run_emitted_julia!(target, vars...)` helper (in
# `codegen/julia_target.jl`) does the run + read-results step
# explicitly.
function _solve_dispatch(target::JuliaCPUTarget, ctx::FinchContext, var::Variable, prog::IRProgram)
    preamble_exprs, fn_exprs = @vstep ctx "solve: codegen" generate(target, ctx, prog)
    if ctx.config.verbose
        println("[Finch] ── lowered Julia Expr (long literals abbreviated) ──")
        for (_, ex) in fn_exprs
            for line in eachsplit(string(_summarise_lowered_for_display(ex)), '\n')
                println("  ", line)
            end
        end
    end
    @vstep ctx "solve: emit data" export_mesh_data(ctx, joinpath(target.out_dir, "data"))
    paths = @vstep ctx "solve: emit code" _emit_julia_project(
        target, ctx, prog, var, fn_exprs, preamble_exprs)
    _vlog(ctx, "solve: done — emitted Julia project at $(target.out_dir); " *
               "run with `bash $(target.out_dir)/run.sh`")
    return paths
end

# Non-Julia targets — generate source files only.
function _solve_dispatch(target::AbstractCodeTarget, ctx::FinchContext, var::Variable, prog::IRProgram)
    paths = generate(target, ctx, prog)
    if ctx.config.verbose
        println("[Finch] ── emitted files (", typeof(target).name.name, ") ──")
        for p in paths
            println("  $p  (", filesize(p), " bytes)")
        end
    end
    _vlog(ctx, "solve: target $(typeof(target).name.name) wrote: $paths")
    return paths
end

