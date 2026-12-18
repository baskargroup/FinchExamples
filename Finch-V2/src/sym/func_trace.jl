#==============================================================================
sym/func_trace.jl

Symbolic tracing of user-provided value functions.

Coefficients, boundary-condition payloads, and initial conditions are all
declared as plain Julia functions with the fixed signature

    f(x, y, z, t) -> Real

(or as bare `Number` literals — see `api.jl`). At declaration time the
function is *traced*: it is called once with Symbolics variables in place
of `(x, y, z, t)`, which executes the body and yields a symbolic term.
Chained coefficients need no special machinery — a user function that
calls another user function inlines it simply by executing it.

The traced term gives us, exactly rather than heuristically:
  • the body as a plain Julia `Expr` over `x/y/z/t` (via `toexpr` + the
    normalisation below) — consumed verbatim by the Julia and MLIR
    backends;
  • constness — a term with no free variables folds to a `Float64`;
  • time dependence — `t` among the free variables.

Branching must use `ifelse(cond, a, b)` (plus `min`/`max`/`abs`, which
all trace). A literal `if`/`&&`/`||` on a traced argument throws
`TypeError` inside the user function; `trace_xyzt` catches it and
rethrows with a fix-it message.
==============================================================================#

# Trace variables. Created via `Symbolics.variable` (not `@variables`) so
# no `x`/`y`/`z`/`t` bindings leak into the Finch module namespace. The
# names matter: `toexpr` renders each variable as its name Symbol, so the
# resulting body `Expr` references `:x`, `:y`, `:z`, `:t` — exactly the
# argument names of the emitted `coef_*` helper functions.
const _TRACE_X = Symbolics.variable(:x)
const _TRACE_Y = Symbolics.variable(:y)
const _TRACE_Z = Symbolics.variable(:z)
const _TRACE_T = Symbolics.variable(:t)

struct TracedValue
    is_const::Bool
    const_value::Float64     # valid when is_const
    body_expr::Any           # normalised Expr / Symbol / Number; nothing when is_const
    time_dependent::Bool
end

"""
    trace_xyzt(f::Function; what = "value") -> TracedValue

Trace `f(x, y, z, t)` symbolically and return its normalised body plus
derived constness / time-dependence. `what` names the value in error
messages (e.g. `"coefficient :D"`).
"""
function trace_xyzt(f::Function; what::AbstractString = "value")
    traced = try
        f(_TRACE_X, _TRACE_Y, _TRACE_Z, _TRACE_T)
    catch err
        if err isa TypeError && err.expected === Bool
            error("$what: the function branches on a symbolic argument " *
                  "(`if` / `&&` / `||` / ternary). Value functions are traced " *
                  "symbolically at declaration — write branches as " *
                  "`ifelse(cond, a, b)` (with `min` / `max` / `abs` also available).")
        elseif err isa MethodError && err.f === f
            error("$what: the function must accept exactly 4 arguments " *
                  "(x, y, z, t). Unused arguments are fine: `(x, y, z, t) -> sin(pi*x)`.")
        else
            error("$what: the function could not be traced symbolically — " *
                  "$(sprint(showerror, err)). Value functions may use arithmetic, " *
                  "stdlib math calls, `ifelse`, and calls to other (x, y, z, t) " *
                  "functions; data lookups and other side effects are not supported.")
        end
    end
    traced isa Symbolics.Num || traced isa Real ||
        error("$what: the function must return a scalar; got $(typeof(traced))")
    term = Symbolics.unwrap(traced)
    if term isa Number
        return TracedValue(true, Float64(term), nothing, false)
    end
    body = _normalize_traced(SymbolicUtils.Code.toexpr(term))
    tdep = any(v -> isequal(v, Symbolics.unwrap(_TRACE_T)),
               Symbolics.get_variables(traced))
    return TracedValue(false, 0.0, body, tdep)
end

# `toexpr` output is close to, but not exactly, the Expr grammar the
# backends consume: call heads are function *objects* (`+`, `sin`, …)
# rather than Symbols, numeric literals may be `Rational` / `Irrational`,
# `identity(π)` wrappers appear, and `ifelse` renders as an `Expr(:if)`
# block. Normalise all of that here so the backends see plain
# `Expr(:call, ::Symbol, …)` trees with Float64/Int literals.
function _normalize_traced(node)
    if node isa Expr
        if node.head === :call
            f = node.args[1]
            op = f isa Symbol ? f : nameof(f)
            args = Any[_normalize_traced(a) for a in node.args[2:end]]
            op === :identity && length(args) == 1 && return args[1]
            return Expr(:call, op, args...)
        elseif node.head === :if || node.head === :elseif
            length(node.args) == 3 ||
                error("trace normalisation: unexpected $(length(node.args))-arg " *
                      ":$(node.head) node (expected cond/then/else)")
            return Expr(:call, :ifelse,
                        _normalize_traced(node.args[1]),
                        _normalize_traced(node.args[2]),
                        _normalize_traced(node.args[3]))
        elseif node.head === :block
            stmts = [a for a in node.args if !(a isa LineNumberNode)]
            length(stmts) == 1 && return _normalize_traced(stmts[1])
            error("trace normalisation: unexpected multi-statement block in traced body")
        else
            return Expr(node.head, Any[_normalize_traced(a) for a in node.args]...)
        end
    elseif node isa Integer || node isa Bool
        return node                       # keep Ints for the ^ fast path
    elseif node isa Number
        return Float64(node)              # Rational, Irrational, Float32, …
    else
        return node                       # Symbol leaves (:x, :y, :z, :t)
    end
end
