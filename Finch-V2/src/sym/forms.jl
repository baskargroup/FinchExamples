#==============================================================================
sym/forms.jl

Weak forms and pointwise expressions as Symbolics expressions over slots.

A `Slot` is one value an integrand or a pointwise expression reads at a
point: a component of the test function or of a variable (its value or a
first derivative, its time derivative, a past time level), a coordinate,
the time, the face normal, or the step size. Every slot has one Symbolics
variable. The form language is evaluated eagerly into Symbolics values —
vectors and matrices are Julia arrays of them — so `grad`, `Dt` and `old`
act on whole expressions (chain rule over the slots) and nothing is
expanded into monomials.

A weak form becomes, per integration measure, the pointwise integrand of
the residual (PETSc's f0/f1):

    F(u; v) = Σ_m ∫_m  f0_c · v_c + f1_{c,k} · ∂_k v_c

`f0`/`f1` are the derivatives of the integrand with respect to the test
slots — exact, since a weak form is linear in the test function. The
Jacobian is their derivative with respect to the unknown's slots
(`jacobian_entries`), so linear and nonlinear, field-dependent and
time-derivative terms are one representation, and "linear in u" is a
property of the result.
==============================================================================#

struct ParserError <: Exception
    msg::String
    expr::Any
end
Base.showerror(io::IO, e::ParserError) =
    print(io, "Finch form error: ", e.msg, "\n  in: ", e.expr)

# ── the names of the language ───────────────────────────────────────────────

const COORD_NAMES = (:x, :y, :z)
# Values a form can read by name, and the integration measures.
const _BUILTIN_VALUES = (COORD_NAMES..., :t, :dt, :pi, :hK, :metric, :normal)
const _MEASURES = (:dx, :ds)
# Cannot name a variable, a coefficient or the test function: they would be
# shadowed (`_eval`) or read as a measure (`_as_measure`).
const RESERVED_NAMES = (_BUILTIN_VALUES..., _MEASURES...)

# Named operators on whole expressions, with the argument counts each takes
# (`_eval_operator`), and the ones recognised but not implemented.
const _FORM_OPERATORS = (grad = 1:1, div = 1:1, lap = 1:1, laplacian = 1:1, Dt = 1:1,
                         old = 1:2, eye = 0:1, dot = 2:2, inner = 2:2,
                         transpose = 1:1, trace = 1:1)
const _UNIMPLEMENTED_OPERATORS = (:curl, :jump, :ave, :upwind)

# Functions of one value. Every backend supports all of them: Julia through
# Base, MLIR through `_mlir_unary_math!`.
const UNARY_MATH = (:sin, :cos, :tan, :exp, :log, :sqrt, :abs, :sinh, :cosh, :tanh, :atan)
# Everything applied to scalars; `pow` is `^`.
const _POINTWISE_FUNCTIONS = (UNARY_MATH..., :^, :pow, :/, :min, :max, :ifelse,
                              :<, :>, :<=, :>=, :(==), :&, :|, :!)

# The `Slot` kinds a pointwise expression can read (`pointwise_value`). A node
# has values only, so a variable is read there without derivatives. A monitor's
# quadrature points add derivatives and the cell size. `normal` needs a boundary
# integral.
const _NODE_SLOTS = (:var, :coord, :time, :dt)
const _MONITOR_SLOTS = (_NODE_SLOTS..., :h)

# A value read at a point.
#   kind  :test    the test function (`name` = the test symbol)
#         :var     a variable — the unknown or a field (`name` = variable)
#         :coord   a coordinate (`comp` = 1, 2, 3)
#         :time    the time
#         :normal  the outward unit normal (`comp` = direction; faces only)
#         :h       the cell size `hK` (constant per element)
#         :metric  the element metric G = J⁻ᵀJ⁻¹ (`comp` = (i-1)·dim + j, i ≤ j;
#                  volume quadrature points only)
#         :dt      the step size
#   comp  component; d: 0 = value, k = ∂/∂x_k, 10a + b = ∂²/∂x_a∂x_b (a ≤ b);
#         dt: 1 = ∂/∂t (variables);
#   level 0 = current, k = `old(·, k)` (variables and the time)
struct Slot
    kind::Symbol
    name::Symbol
    comp::Int
    d::Int
    dt::Int
    level::Int
end
Slot(kind::Symbol, name::Symbol, comp::Integer = 1) = Slot(kind, name, Int(comp), 0, 0, 0)
# The slot `s` with some of its derivative, rate and level fields replaced.
Slot(s::Slot; d = s.d, dt = s.dt, level = s.level) = Slot(s.kind, s.name, s.comp, d, dt, level)

const _VAR_OF_SLOT = Dict{Slot,Num}()
const _SLOT_OF_NAME = Dict{Symbol,Slot}()

function _slot_name(s::Slot)
    s.kind === :coord  && return COORD_NAMES[s.comp]
    s.kind === :time   && return s.level == 0 ? :t : Symbol("t__o", s.level)
    s.kind === :normal && return Symbol("__n", s.comp)
    s.kind === :h      && return :__h
    s.kind === :metric && return Symbol("__G", s.comp)
    s.kind === :dt     && return :__dt
    io = IOBuffer()
    s.kind === :test && print(io, "__")
    print(io, s.name)
    s.comp > 1 && print(io, "__", s.comp)
    s.d > 0 && print(io, "__", s.d < 10 ? "xyz"[s.d] : "xyz"[s.d ÷ 10] * "xyz"[s.d % 10])
    s.dt > 0 && print(io, "__t")
    s.level > 0 && print(io, "__o", s.level)
    return Symbol(String(take!(io)))
end

# The Symbolics variable of a slot (one per slot, process-wide: the name is
# a function of the slot).
function slot_var(s::Slot)
    v = get(_VAR_OF_SLOT, s, nothing)
    v === nothing || return v
    name = _slot_name(s)
    other = get(_SLOT_OF_NAME, name, nothing)
    other === nothing || other == s ||
        error("slot names collide: $other and $s are both `$name` (rename the variable)")
    v = Symbolics.variable(name)
    _VAR_OF_SLOT[s] = v
    _SLOT_OF_NAME[name] = s
    return v
end
slot_of(x) = _SLOT_OF_NAME[Symbolics.tosymbol(x)]

# The slots an expression reads, in a deterministic order.
function slots_of(e)
    _is_const(e) && return Slot[]
    out = Slot[slot_of(v) for v in Symbolics.get_variables(e)]
    return sort!(out; by = s -> String(_slot_name(s)))
end
slots_of(es::AbstractArray) = sort!(unique(Slot[s for e in es for s in slots_of(e)]);
                                    by = s -> String(_slot_name(s)))

# The value of a constant — a plain number or a symbolic constant node —
# or `nothing`. (A `Num` is a Number too, so test the unwrapped value.)
function _const_value(e)
    u = Symbolics.unwrap(e)
    u isa Number && return u
    return SymbolicUtils.isconst(u) ? SymbolicUtils.unwrap_const(u) : nothing
end
_is_const(e) = _const_value(e) !== nothing
_is_zero(e) = (c = _const_value(e); c !== nothing && iszero(c))
_num(e) = (c = _const_value(e); c === nothing ? nothing : Float64(c))

# A value as the plain Expr grammar scalar functions are emitted from (the
# same normalisation as traced coefficient bodies).
_sym_to_body(e) = _normalize_traced(SymbolicUtils.Code.toexpr(Symbolics.unwrap(e)))

# Simultaneous substitution of slots.
_subst(e, d::AbstractDict) = _is_const(e) || isempty(d) ? e : Symbolics.substitute(e, d)

# ── evaluation ──────────────────────────────────────────────────────────────

# What names mean while evaluating: the test symbol (weak forms only).
struct _Scope
    ctx::FinchContext
    test::Union{Nothing,Symbol}
    test_components::Int
end

_dim(sc::_Scope) = sc.ctx.config.dimension

_shaped(vals::Vector) = length(vals) == 1 ? vals[1] : vals

# `metric`: the element metric G_ij = Σ_k ∂ξ_k/∂x_i ∂ξ_k/∂x_j (ξ ∈ [-1, 1]^dim,
# the reference coordinates), a symmetric dim × dim matrix — the cell's size
# and shape per direction, as stabilisation parameters use it: on a square of
# side h it is (4/h²)·I, the isotropic 4/hK². One slot per entry i ≤ j.
_metric_matrix(dim::Int) =
    [slot_var(Slot(:metric, :metric, (min(i, j) - 1) * dim + max(i, j))) for i in 1:dim, j in 1:dim]

# Form-language syntax → a Symbolics value (a number, a Num, or an array).
function _eval(sc::_Scope, ex)
    rec(e) = _eval(sc, e)
    ex isa Number && return ex
    if ex isa Symbol
        ex === :pi && return π
        ex === :dt && return slot_var(Slot(:dt, :dt))
        ex === :hK && return slot_var(Slot(:h, :hK))
        ex === :metric && return _metric_matrix(_dim(sc))
        ex === :t && return slot_var(Slot(:time, :t))
        d = findfirst(==(ex), COORD_NAMES)
        d !== nothing && return d <= _dim(sc) ? slot_var(Slot(:coord, ex, d)) : 0
        if ex === sc.test
            return _shaped(Any[slot_var(Slot(:test, ex, c)) for c in 1:sc.test_components])
        end
        D = field_components(sc.ctx, ex)
        D > 0 && return _shaped(Any[slot_var(Slot(:var, ex, c)) for c in 1:D])
        c = get(sc.ctx.problem.coefficients, ex, nothing)
        c === nothing || return _shaped(Any[c.is_constant ? c.constant_value[k] : rec(c.body_expr[k])
                                            for k in 1:c.components])
        ex === :normal && return Any[slot_var(Slot(:normal, :normal, k)) for k in 1:_dim(sc)]
        throw(ParserError("unknown name `$ex`: not a variable, a coefficient, the test " *
                          "function or one of $(join(_BUILTIN_VALUES, ", "))", ex))
    end
    ex isa Expr || throw(ParserError("unsupported expression node $(typeof(ex))", ex))
    if ex.head === :ref
        return _index(rec(ex.args[1]), ex)
    end
    (ex.head === :call && ex.args[1] isa Symbol) ||
        throw(ParserError("unsupported expression `$ex`", ex))
    op = ex.args[1]
    nargs = length(ex.args) - 1
    op in _UNIMPLEMENTED_OPERATORS && throw(ParserError("`$op` is not implemented yet", ex))
    haskey(_FORM_OPERATORS, op) && return _eval_operator(sc, op, ex)
    args = Any[rec(a) for a in ex.args[2:end]]
    op === :+ && return reduce(_add, args)
    op === :- && return nargs == 1 ? _scale(-1, args[1]) : _add(args[1], _scale(-1, args[2]))
    op === :* && return reduce(_mul, args)
    op === :/ && nargs == 2 && args[2] isa Union{Number,Num} &&
        return _scale(1 / args[2], args[1])
    op === :pow && (op = :^)
    any(a -> a isa AbstractArray, args) &&
        throw(ParserError("`$op` applied to a vector or matrix — use dot, index it, or " *
                          "apply it per component", ex))
    f = op in _POINTWISE_FUNCTIONS ? getfield(Base, op) :
        throw(ParserError("unknown function `$op` (available: " *
                          "$(join((keys(_FORM_OPERATORS)..., _POINTWISE_FUNCTIONS...), ", ")))", ex))
    return f(args...)
end

function _eval_operator(sc::_Scope, op::Symbol, ex)
    dim = _dim(sc)
    arg(i) = _eval(sc, ex.args[i + 1])
    nargs = length(ex.args) - 1
    counts = _FORM_OPERATORS[op]
    nargs in counts ||
        throw(ParserError("`$op` takes $(join(counts, " or ")) argument(s), got $nargs", ex))
    if op === :eye
        n = nargs == 0 ? dim : ex.args[2]
        n isa Integer && n > 0 || throw(ParserError("eye(n) takes a positive integer literal", ex))
        return Any[i == j ? 1 : 0 for i in 1:n, j in 1:n]
    elseif op === :grad
        a = arg(1)
        a isa AbstractMatrix && throw(ParserError("grad of a matrix is not supported", ex))
        if a isa AbstractVector
            return Any[_dx(sc, a[c], k, ex) for c in eachindex(a), k in 1:dim]
        end
        g = Any[_dx(sc, a, k, ex) for k in 1:dim]
        return dim == 1 ? g[1] : g
    elseif op === :div
        a = arg(1)
        (a isa AbstractVector && length(a) == dim) ||
            throw(ParserError("div() needs a vector of length $dim", ex))
        return reduce(_add, Any[_dx(sc, a[k], k, ex) for k in 1:dim])
    elseif op === :lap || op === :laplacian
        a = arg(1)
        a isa AbstractArray && throw(ParserError("$op() of a vector is not supported", ex))
        return reduce(_add, Any[_dx(sc, _dx(sc, a, k, ex), k, ex) for k in 1:dim])
    elseif op === :Dt
        a = arg(1)
        return a isa AbstractArray ? map(e -> _ddt(sc, e, ex), a) : _ddt(sc, a, ex)
    elseif op === :old
        k = nargs == 2 ? ex.args[3] : 1
        k isa Integer && k >= 1 || throw(ParserError("old(expr, k): k must be an integer literal ≥ 1", ex))
        a = arg(1)
        return a isa AbstractArray ? map(e -> _old(e, k, ex), a) : _old(a, k, ex)
    elseif op === :dot || op === :inner
        return _contract(arg(1), arg(2), ex)
    elseif op === :transpose
        return _transpose(arg(1), ex)
    elseif op === :trace
        return _trace(arg(1), ex)
    end
    error("internal: `$op` is in _FORM_OPERATORS but has no case here")
end

# ∂/∂x_k of a scalar value, by the chain rule over the slots it reads.
function _dx(sc::_Scope, e, k::Int, ex)
    _is_const(e) && return 0
    acc = 0
    for s in slots_of(e)
        ds = if s.kind === :var || s.kind === :test
            s.d < 10 || throw(ParserError("third derivatives are not assembled", ex))
            slot_var(Slot(s; d = s.d == 0 ? k : 10min(s.d, k) + max(s.d, k)))
        elseif s.kind === :coord
            s.comp == k ? 1 : 0
        elseif s.kind === :normal
            throw(ParserError("the gradient of `normal` is not defined", ex))
        else
            0
        end
        _is_zero(ds) && continue
        acc += Symbolics.derivative(e, slot_var(s)) * ds
    end
    return acc
end

# ∂/∂t of a scalar value: variables' slots become their time derivatives,
# `t` differentiates the explicit time dependence. Which variables may carry
# one is the solve's business (`check_rates`): its unknowns.
function _ddt(sc::_Scope, e, ex)
    _is_const(e) && return 0
    acc = 0
    for s in slots_of(e)
        ds = if s.kind === :var
            s.dt == 0 || throw(ParserError("Dt(Dt(...)): second-order time derivatives are " *
                                           "not supported", ex))
            s.level == 0 || throw(ParserError("Dt of old(...) is not defined", ex))
            slot_var(Slot(s; dt = 1))
        elseif s.kind === :time
            s.level == 0 ? 1 : throw(ParserError("Dt of old(...) is not defined", ex))
        elseif s.kind === :test
            throw(ParserError("Dt of the test function is not defined", ex))
        else
            0
        end
        _is_zero(ds) && continue
        acc += Symbolics.derivative(e, slot_var(s)) * ds
    end
    return acc
end

# `old(e, k)`: e at the time level k steps back — variables and t shift.
function _old(e, k::Int, ex)
    _is_const(e) && return e
    sub = Dict{Num,Num}()
    for s in slots_of(e)
        if s.kind === :var
            s.dt == 0 || throw(ParserError("old(Dt(...)) is not available", ex))
            sub[slot_var(s)] = slot_var(Slot(s; level = s.level + k))
        elseif s.kind === :time
            sub[slot_var(s)] = slot_var(Slot(s; level = s.level + k))
        elseif s.kind === :test
            throw(ParserError("old() of the test function is not defined", ex))
        end
    end
    return _subst(e, sub)
end

# Finch's product: scalar × anything scales; two arrays of one shape contract
# fully (`grad(u)*grad(v)` is the dot product).
function _mul(a, b)
    a isa AbstractArray || return _scale(a, b)
    b isa AbstractArray || return _scale(b, a)
    size(a) == size(b) || throw(ParserError("incompatible shapes $(size(a)) and $(size(b)) " *
                                            "for `*` — use dot/inner", (a, b)))
    return reduce(+, a .* b)
end
_scale(s, a) = a isa AbstractArray ? map(x -> s * x, a) : s * a
function _add(a, b)
    (a isa AbstractArray) == (b isa AbstractArray) && (!(a isa AbstractArray) || size(a) == size(b)) ||
        throw(ParserError("shape mismatch in a sum: $(size(a)) vs $(size(b))", (a, b)))
    return a isa AbstractArray ? a .+ b : a + b
end
function _contract(a, b, ex)
    (a isa AbstractArray) == (b isa AbstractArray) ||
        throw(ParserError("dot/inner of a scalar and an array", ex))
    return _mul(a, b)
end
function _transpose(a, ex)
    a isa AbstractMatrix || throw(ParserError("transpose() needs a matrix", ex))
    return permutedims(a)
end
function _trace(a, ex)
    (a isa AbstractMatrix && size(a, 1) == size(a, 2)) ||
        throw(ParserError("trace() needs a square matrix", ex))
    return reduce(+, Any[a[i, i] for i in 1:size(a, 1)])
end

# `a[i]`, `A[i, j]`: integer literals; a scalar takes `[1]` (so `grad(u)[1]`
# also works in 1-D, where the gradient is a scalar).
function _index(a, ex)
    idx = ex.args[2:end]
    all(i -> i isa Integer, idx) || throw(ParserError("`$ex`: indices must be integer literals", ex))
    v = a isa AbstractArray ? a : Any[a]
    length(idx) == ndims(v) && all(k -> 1 <= idx[k] <= size(v, k), eachindex(idx)) ||
        throw(ParserError("`$ex`: index $(Tuple(idx)) out of range for size $(size(v))", ex))
    return v[idx...]
end

# ── pointwise expressions ───────────────────────────────────────────────────

"""
    pointwise_value(ctx, expr; nodal, boundary = false) -> Symbolics value

A pointwise expression — a String in the form language, or a traced
value body (an Expr over x, y, z, t, or a number) — at a node (`nodal`) or
at a monitor's quadrature point (on a boundary face with `boundary`, where
`normal` is defined too). What it may read is checked on its slots
(`_NODE_SLOTS`, `_MONITOR_SLOTS`), so it does not matter which operator
produced them.
"""
function pointwise_value(ctx::FinchContext, expr; nodal::Bool, boundary::Bool = false)
    ex = expr isa AbstractString ? Meta.parse(expr) : expr
    val = _eval(_Scope(ctx, nothing, 0), ex)
    kinds, place = nodal    ? (_NODE_SLOTS, "at a node") :
                   boundary ? ((_MONITOR_SLOTS..., :normal), "in a monitor") :
                              (_MONITOR_SLOTS, "in a volume monitor (`normal` needs a `ds`)")
    for s in slots_of(val)
        s.kind in kinds && !(nodal && s.d > 0) && continue
        what = s.kind === :var ? "a derivative of `$(s.name)`" : "`$(s.name)`"
        throw(ParserError("$what is not available $place", expr))
    end
    val isa AbstractArray && throw(ParserError("expected a scalar, got a $(size(val)) array", expr))
    return val
end

# ── weak forms ──────────────────────────────────────────────────────────────

# The pointwise integrands of a form, per measure.
function pretty_print(io::IO, w::WeakForm)
    println(io, "WeakForm :", w.var.name, "  \"", w.source, "\"")
    for I in w.integrals
        println(io, "  ", I.measure, ":")
        for c in eachindex(I.f0)
            _is_zero(I.f0[c]) || println(io, "    f0[$c]    = ", I.f0[c])
            for k in axes(I.f1, 2)
                _is_zero(I.f1[c, k]) || println(io, "    f1[$c, $k] = ", I.f1[c, k])
            end
        end
    end
end

form_slots(w::WeakForm) =
    slots_of(Any[e for I in w.integrals for e in Iterators.flatten((I.f0, I.f1))])

"""
    parse_weak_form(ctx, var, expr_str) -> WeakForm

Evaluate the form and split it by measure into pointwise integrands. Each
top-level summand must be linear in the test function.
"""
function parse_weak_form(ctx::FinchContext, var::Variable, expr_str::AbstractString)
    test = ctx.problem.test_symbol
    test === nothing && error("test symbol not set; call test_symbol(\"v\") first")
    D, dim = var.components, ctx.config.dimension
    sc = _Scope(ctx, test, D)
    tvars = [slot_var(Slot(:test, test, c, d, 0, 0)) for c in 1:D, d in 0:dim]
    tset = Set(Symbolics.unwrap.(vec(tvars)))
    reads_test(e) = !_is_const(e) && any(v -> v in tset, Symbolics.get_variables(e))
    order, sums = Measure[], Dict{Measure,Any}()
    for (sign, sub) in _split_into_signed_terms(Meta.parse(expr_str))
        meas0, body = _extract_measure(sub, ctx)
        val = _eval(sc, body)
        val isa AbstractArray &&
            throw(ParserError("a term must be a scalar; this one is a $(size(val)) array", sub))
        _is_zero(val) && continue                 # e.g. a zero coefficient
        reads_test(val) || throw(ParserError("term has no test function `$test`", sub))
        any(s -> s.kind === :test && s.d >= 10, slots_of(val)) &&
            throw(ParserError("second derivatives of the test function are not supported", sub))
        _is_zero(_subst(val, Dict(v => 0 for v in vec(tvars)))) ||
            throw(ParserError("term is not linear in the test function `$test` " *
                              "(part of it does not multiply `$test`)", sub))
        any(reads_test(Symbolics.derivative(val, tv)) for tv in tvars) &&
            throw(ParserError("term is not linear in the test function `$test`", sub))
        for meas in _expand_measure(ctx, meas0)
            haskey(sums, meas) || (push!(order, meas); sums[meas] = 0)
            sums[meas] += sign * val
        end
    end
    integrals = FormIntegral[]
    for meas in order
        I = sums[meas]
        f0 = Any[Symbolics.derivative(I, tvars[c, 1]) for c in 1:D]
        f1 = Any[Symbolics.derivative(I, tvars[c, k + 1]) for c in 1:D, k in 1:dim]
        all(_is_zero, f0) && all(_is_zero, f1) && continue
        is_surface_measure(meas) ||
            any(s -> s.kind === :normal, slots_of([f0; vec(f1)])) &&
            throw(ParserError("`normal` is only defined on a boundary measure — attach the " *
                              "term to `ds` or `ds(bid)`", expr_str))
        is_surface_measure(meas) &&
            any(s -> s.kind === :metric, slots_of([f0; vec(f1)])) &&
            throw(ParserError("`metric` is available in volume integrals only", expr_str))
        push!(integrals, FormIntegral(meas, f0, f1))
    end
    return WeakForm(var, String(expr_str), integrals)
end

# A monitor's integrands per site, as (bid, Expr): bid 0 for the terms
# without a measure (or with `dx`), a boundary id for those with `ds(b)`; a
# bare `ds` adds the term on every boundary.
function monitor_integrands(ctx, expr::AbstractString)
    sums = Dict{Int,Any}()
    for (sign, term) in _split_into_signed_terms(Meta.parse(expr))
        meas, integrand = _extract_measure(term, ctx)
        t = sign > 0 ? integrand : Expr(:call, :-, integrand)
        for m in _expand_measure(ctx, meas)
            sums[m.bid] = haskey(sums, m.bid) ? Expr(:call, :+, sums[m.bid], t) : t
        end
    end
    return sort!(collect(sums); by = first)
end
monitor_integrands(ctx, value) = [0 => value]          # a traced value: a volume integrand

# Peel the integration measure off one summand: a trailing factor `dx`,
# `ds` or `ds(<bid or name>)`. No measure means `dx`.
function _extract_measure(e, ctx)
    factors = _product_factors(e)
    meas, kept = nothing, Any[]
    for f in factors
        m = _as_measure(f, ctx)
        if m === nothing
            push!(kept, f)
        elseif meas === nothing
            meas = m
        else
            throw(ParserError("term carries more than one integration measure ($meas and $m)", e))
        end
    end
    meas === nothing && return (MEASURE_DX, e)
    isempty(kept) && throw(ParserError("measure `$meas` has no integrand — write e.g. `g*v*$meas`", e))
    return (meas, length(kept) == 1 ? kept[1] : Expr(:call, :*, kept...))
end

_product_factors(e) = e isa Expr && e.head === :call && e.args[1] === :* ?
    Any[f for a in e.args[2:end] for f in _product_factors(a)] : Any[e]

function _as_measure(f, ctx)
    f === :dx && return MEASURE_DX
    f === :ds && return Measure(:ds, 0)
    if f isa Expr && f.head === :call && f.args[1] === :ds
        b = length(f.args) == 2 ? f.args[2] : nothing
        b isa QuoteNode && (b = b.value)
        b isa Integer && b > 0 || b isa Symbol || throw(ParserError(
            "`ds` takes one boundary id or name, e.g. `ds(2)` or `ds(xmax)` " *
            "(bare `ds` means every boundary)", f))
        m = ctx.mesh
        m === nothing && return Measure(:ds, Int(b))
        bid = bdry_id(m, b)
        is_periodic_bid(m, bid) && throw(ParserError("`ds($b)`: :$(m.bdry_names[bid]) is " *
            "periodic, so it is interior and has no boundary integral", f))
        return Measure(:ds, bid)
    end
    return nothing
end

# Bare `ds` is one integral per boundary that has faces (periodic ones don't).
function _expand_measure(ctx, meas::Measure)
    (meas.kind === :ds && meas.bid == 0 && ctx.mesh !== nothing) || return (meas,)
    m = ctx.mesh
    return [Measure(:ds, b) for b in eachindex(m.bdry_faces)
            if !isempty(m.bdry_faces[b]) && !is_periodic_bid(m, b)]
end

# Outermost ± split into (sign, summand).
function _split_into_signed_terms(expr)
    out = Tuple{Int,Any}[]
    rec(e, sign) =
        if e isa Expr && e.head === :call && e.args[1] === :+
            foreach(a -> rec(a, sign), e.args[2:end])
        elseif e isa Expr && e.head === :call && e.args[1] === :- && length(e.args) == 3
            rec(e.args[2], sign); rec(e.args[3], -sign)
        elseif e isa Expr && e.head === :call && e.args[1] === :- && length(e.args) == 2
            rec(e.args[2], -sign)
        else
            push!(out, (sign, e))
        end
    rec(expr, 1)
    return out
end

# ── the residual and its Jacobian ───────────────────────────────────────────

# One term of an assembled integral: test basis `tk` (0 = value, k = ∂_k)
# of component `c`, times `coef`, times (bilinear) trial basis `trk` of
# component `trc`.
struct FormEntry
    c::Int
    tk::Int
    trc::Int
    trk::Int
    coef::Any
end

# The residual's terms: f0[c] (tk = 0) and f1[c, k] (tk = k).
function residual_entries(I::FormIntegral)
    out = FormEntry[]
    for c in eachindex(I.f0)
        _is_zero(I.f0[c]) || push!(out, FormEntry(c, 0, 0, 0, I.f0[c]))
        for k in axes(I.f1, 2)
            _is_zero(I.f1[c, k]) || push!(out, FormEntry(c, k, 0, 0, I.f1[c, k]))
        end
    end
    return out
end

# A slot of the unknown `u` at the current iterate (what Newton differentiates).
is_unknown_slot(s::Slot, u::Symbol) = s.kind === :var && s.name === u && s.level == 0 && s.dt == 0

# ∂F/∂u: one term per residual term and unknown slot it reads (value → trial
# basis value, ∂_k → trial basis ∂_k), coefficient by Symbolics.
function jacobian_entries(I::FormIntegral, u::Symbol)
    out = FormEntry[]
    for r in residual_entries(I), s in slots_of(r.coef)
        is_unknown_slot(s, u) || continue
        g = Symbolics.derivative(r.coef, slot_var(s))
        _is_zero(g) || push!(out, FormEntry(r.c, r.tk, s.comp, s.d, g))
    end
    return out
end

# The form with the unknown set to zero (the right-hand side of a linear form).
function at_zero(I::FormIntegral, u::Symbol)
    zero_u = Dict{Num,Int}(slot_var(s) => 0 for s in slots_of([I.f0; vec(I.f1)])
                           if is_unknown_slot(s, u))
    return FormIntegral(I.measure, Any[_subst(e, zero_u) for e in I.f0],
                        Any[_subst(e, zero_u) for e in I.f1])
end

# Apply `f` to every integrand of a form, or substitute slots in them.
map_form(f::Function, w::WeakForm) =
    WeakForm(w.var, w.source, [FormIntegral(I.measure, Any[f(e) for e in I.f0], Any[f(e) for e in I.f1])
                               for I in w.integrals])
map_form(w::WeakForm, sub::AbstractDict) = map_form(e -> _subst(e, sub), w)

# Does the form need a time loop: does it read Dt, old(...) or dt?
is_time_form(w::WeakForm) =
    any(s -> (s.kind === :var && (s.dt > 0 || s.level > 0)) || s.kind === :dt ||
             (s.kind === :time && s.level > 0), form_slots(w))

# The variables other than `u` a set of slots reads.
fields_of(slots, u::Symbol) = unique(Symbol[s.name for s in slots if s.kind === :var && s.name !== u])
