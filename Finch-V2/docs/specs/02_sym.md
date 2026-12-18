# Module: `sym` — the form language

Files: `src/sym/types.jl` (Variable, Coefficient, Measure, FormIntegral,
WeakForm), `src/sym/forms.jl` (slots, evaluation, integrands, Jacobian),
`src/sym/func_trace.jl` (tracing coefficient functions).

## Slots

Everything a form or a pointwise expression reads at a point is a **slot**,
with one Symbolics variable each (`slot_var`, `slot_of`):

| kind | meaning | variable name |
|---|---|---|
| `:test` | component `c` of the test function, value or `∂_k` | `__v`, `__v__2__x` |
| `:var` | a variable (the unknown or a field): value, `∂_k`, `Dt`, `old(·, k)` | `u`, `u__2`, `u__x`, `u__t`, `u__o1` |
| `:coord` | `x`, `y`, `z` | `x`, `y`, `z` |
| `:time` | `t`, or `t` at level k (`old(t, k)`) | `t`, `t__o1` |
| `:normal` | outward unit normal (boundary integrals) | `__n1` … |
| `:h` | the cell size `hK`, (element volume)^(1/dim) — on a face, its element's | `__h` |
| `:metric` | entry (i, j) of the element metric `metric` = J⁻ᵀJ⁻¹ (volume integrals; one slot per i ≤ j, `comp` = (i−1)·dim + j) | `__G1`, `__G2`, … |
| `:dt` | the step | `__dt` |

`Slot(kind, name, comp, d, dt, level)`: `d` = 0 value, k = ∂/∂x_k, 10a + b =
∂²/∂x_a∂x_b (a ≤ b; names `u__xy`); `dt` = 1
for `Dt`; `level` = 0 current, k = `old(·, k)`. The names are a function of
the slot, so one process-wide table serves every form.

## Evaluation

The form language is evaluated **eagerly** into Symbolics values — vectors
and matrices are Julia arrays of them (`_eval`). Nothing is distributed or
split into monomials: Symbolics keeps the expression as written (it cancels
`u*v - u*v` and folds numbers).

- **Names**: the test symbol, variables (a vector variable is a vector),
  coefficients (their traced bodies are inlined; constants are numbers),
  `x y z t dt pi`, `hK` (the cell size; not at nodes), `metric` (the
  element metric G_ij = Σ_k ∂ξ_k/∂x_i ∂ξ_k/∂x_j, a dim × dim matrix, in
  volume integrals; (4/h²)·I on a square of side h, so stabilisation
  parameters written with 4/hK² become directional on stretched cells:
  `metric*metric` is G:G, `metric[i,j]` an entry), and `normal` on
  boundaries. Those and the measures `dx ds` are reserved, and a name is
  declared once, as a variable, a coefficient or the test symbol (redeclaring
  one is an error). The lists are at the top of `sym/forms.jl`:
  `RESERVED_NAMES`, the operators, `UNARY_MATH`.
- **Arithmetic**: `+ - * / ^`. `*` scales by a scalar and fully contracts two
  arrays of one shape (`grad(u)*grad(v)` is the dot product); `dot`/`inner`
  are the same contraction. `a[i]`, `A[i, j]` index with integer literals (a
  scalar takes `[1]`).
- **Tensor algebra**: `transpose`, `trace`, `eye()` / `eye(n)` — enough for
  `σ = λ·tr(ε)·I + 2μ·ε`.
- **Functions**: `sin cos tan exp log sqrt abs sinh cosh tanh atan min max`,
  `pow(a, p)`, `ifelse(cond, a, b)` with comparisons.
- **`grad`, `div`** apply to whole expressions by the chain rule over the
  slots: `grad(k*u)` = k∇u + u∇k, `grad(f)` of a coefficient differentiates
  its traced body, and a vector variable's gradient is the D×dim matrix
  `[c, k] = ∂u_c/∂x_k` (a scalar's gradient is a scalar in 1-D). Second
  derivatives of variables are available in volume integrals (`lap(u)`,
  `grad(grad(u))`, strong residuals for stabilisation); third derivatives,
  second derivatives of the test function, and second derivatives on a
  boundary are errors. With order-1 elements the pure second derivatives
  vanish (`lap(u)` = 0): codegen warns and goes on.
- **`Dt(e)`**: chain rule in time — variables' slots become their `Dt`
  slots, explicit `t` dependence differentiates. Only the solve's unknowns may
  carry one (its own variable, or the members of a `monolithic` group); that is
  checked when the solve is built (`check_rates`), not when parsing.
- **`old(e)`, `old(e, k)`**: `e` k steps back — every variable and `t` read in
  `e` moves k levels (`old(f)` of a coefficient is f(x, t − dt)). The drivers
  keep as many past levels as the forms read (06_solvers.md).
- `lap(e)` = Σ_k ∂_k∂_k e. `curl`, `jump`, `ave`, `upwind` are recognised
  and rejected with a typed `ParserError`.

## Weak forms → pointwise integrands

`parse_weak_form(ctx, var, str)` splits the top-level sum into signed
summands, peels each summand's measure (`dx` by default, `ds(bid)`, `ds(name)`,
or bare `ds` = every non-periodic boundary), evaluates it, and checks it is
**linear in the test function**: it reads the test function, vanishes when
the test slots are zero, and its derivatives in them no longer read them.
Each measure's summands are added, and the integrand is reduced to its
coefficients in the test function (PETSc's f0/f1):

    F(u; v) = Σ_m ∫_m  f0_c · v_c + f1_{c,k} · ∂_k v_c

`f0[c]` and `f1[c, k]` are derivatives of the integrand in the test slots —
exact, since the integrand is linear in them. A `WeakForm` holds one
`FormIntegral(measure, f0, f1)` per measure; integrals over different
measures never combine.

## The Jacobian

`jacobian_entries(I, u)` differentiates every residual coefficient
(`residual_entries`: `f0[c]` with test basis value, `f1[c, k]` with ∂_k) in
each slot of the unknown at the current level (`is_unknown_slot`: value →
trial basis value, ∂_k → trial basis ∂_k). Each `FormEntry(c, tk, trc, trk,
coef)` is one term of the bilinear form: test component c and basis tk,
trial component trc and basis trk, pointwise coefficient `coef`.

- **Linear vs nonlinear** is a property of the result: the form is linear in
  u iff no Jacobian coefficient reads u. Fields, past levels, `t` and
  coefficients are inputs, so `T*u*v`, `ρ(T)·Dt(u)·v` and `k(old(u))∇u·∇v`
  are linear in u.
- The right-hand side of a linear form is −F at u = 0 (`at_zero`).
- Time levels and `Dt` are handled before this by the scheme rewrite
  (`discretize_in_time`, 04_fem_ir.md): the Jacobian is only ever taken in
  the new level's slots.

## Pointwise expressions

`pointwise_value(ctx, expr; nodal)` evaluates an `update`, `monitor`, initial
or Dirichlet value (a form-language string, or a traced body) to one
Symbolics value, and rejects a slot it cannot read (`_NODE_SLOTS`,
`_MONITOR_SLOTS`, top of `sym/forms.jl`). At nodes (`nodal = true`) that is
any derivative of a variable and `hK`; a monitor reads both; neither has
`normal`. The check is on slots, not operators, so a new operator needs no
entry, and the exact derivative of a coefficient is fine at a node. The IR
builders turn such values into scalar functions of the slots they read
(`ScalarFn`, 04_fem_ir.md).

## Coefficient tracing (`func_trace.jl`)

A coefficient, boundary or initial value given as a Julia function
`(x, y, z, t) -> value` is called once with Symbolics variables. The result
is its body (an `Expr` over x, y, z, t), whether it is constant, and whether
it reads `t` — exact, not heuristic. Branches must be `ifelse(cond, a, b)`
(and `min`/`max`/`abs`); an `if` on a traced argument errors with that fix.

## Errors

User errors in a form are `ParserError(msg, expr)`, naming the offending
term: no test function, not linear in it, unknown names or functions, shape
mismatches, second derivatives, `normal` in a volume integral, two measures
in one term.
