# Canonicalisation & kernel CSE

> **Status: design record, superseded (2026-11-02).** The monomial
> `Term`, canonicalisation of each measure's sum, per-scatter-block fusion
> and per-helper buffers described here are gone: a weak form is evaluated
> into pointwise integrands (f0/f1 per measure) and its Jacobian
> differentiated from them — 02_sym.md, 04_fem_ir.md "Pointwise assembly".

> Spec for the dual-axis optimisation pass that reduces redundant work
> in the assembly kernel by (a) algebraically canonicalising the
> user's weak-form expression before classification, and (b) grouping
> structurally-identical Terms at IR-build time.
>
> **Status.** Axis A (grouping) and Layer 1 of Axis B (`Symbolics.simplify`
> without fraction combining, `src/sym/canonicalize.jl`) are implemented.
> Layers 2–3 and the pluggable CAS interface of §5–6 were not built;
> Symbolics.jl is called directly.

## 1 · Goals

1. Drop the per-Term redundancy that the current symbolic-expansion
   pipeline introduces: one `Ke ← 0` fill, one coefficient eval, one
   `IRGenericLoop`, and one `scatter_block` per scalar product Term — even
   when many Terms share the same kernel signature.
2. Use the CAS backend to discover algebraic simplifications
   automatically (cancellation, like-term collection, factoring) so the
   pipeline doesn't depend on the user writing expressions in any
   particular form.
3. Keep all CAS access in one file (`src/sym/canonicalize.jl`).

## 2 · Two-axis architecture

The optimisation is split into two **independent** passes that run at
different stages of the pipeline and serve different purposes.

### Axis B — algebraic canonicalisation (parser-side)

Runs **after** the symbolic operator handlers have produced a scalar
`Expr` containing basis-atom placeholders, and **before** the
`_distribute_expr` polynomial expansion fragments that Expr into
per-summand product terms. Calls the CAS to:

- normalise the scalar expression to canonical form,
- collect like terms (`c·X + X → (c+1)·X` when `X` is the same
  atom-product),
- cancel (`u·v − u·v → 0`),
- numerically fold (`2 · 3 · grad(u)·v → 6 · grad(u)·v`).

Returns a (possibly simpler) scalar `Expr` to the rest of the parser.
The downstream `_classify_scalar_term` then produces fewer or
simpler `Term`s.

### Axis A — IR-level kernel grouping

Runs at `build_fem_ir` time, after Terms exist. Groups Terms by an
**einsum signature** that captures everything determining the assembly
kernel's shape:

```
signature(t::Term) = (
    target(t),                         # :K  | :M  | :b
    test_component(t),                 # scatter row offset
    trial_component(t),                # scatter col offset
    canonical_coef_signature(t),       # sorted (coef name, coef component) tuples + |scale|
    atom_shape(test_atom(t)),          # (op_tag class, length(deriv))
    atom_shape(trial_atom(t)),         # ditto
)
```

Within a group, all Terms differ only in the **index values** of the
deriv multi-indices (e.g., `grad_phys[1,…]` vs `[2,…]` vs `[3,…]`).
Each group lowers to **one** `Ke ← 0` fill and **one**
`IRGenericLoop` with the variation captured as an extra reduce
axis, and **one** `scatter_block`. The result is structurally
equivalent to v1's per-block summation pattern but pushed further
(into the einsum, not just the scatter).

### Why two passes, not one

Axis B reshapes the Term list (changes count, changes coefs). Axis A
takes whatever Term list it's given and groups it. They compose:
Axis B normalises coefficient expressions to a canonical form, so
Axis A's signature hash matches more aggressively across textually-
different but semantically-equivalent coef expressions.

Each axis is meaningful **alone** (Axis A still wins for `grad·grad`
even without Axis B; Axis B still simplifies even without grouping)
but the combination is strictly better than either.

## 3 · Pipeline locations (where each pass lives)

```
   weak_form(u, "...")
        │
        ▼
   parse_weak_form (sym/parser.jl)
        │
        ├── _split_into_signed_terms        (existing)
        ├── for each (sign, sub):
        │     _evaluate                     (existing)
        │     sym_get_scalar                (existing)
        │     _negate                       (existing)
        │     **canonicalize_scalar**       ◄── Axis B  (new, calls backend via abstract API)
        │     _distribute_expr              (existing)
        │     _flatten_sum                  (existing)
        │     _classify_scalar_term         (existing — but accepts compound coefs)
        ▼
   WeakForm.terms
        │
        ▼
   build_fem_ir (fem/build_ir.jl)
        │
        ├── _select_caching_policy          (existing)
        ├── _collect_qpt_helpers            ◄── Axis A (one entry per (coef_name, component) + per Newton prefactor)
        ├── _route_helpers                  (hoist to :geometry, or re-eval in the time / Newton loop)
        ├── one :compute_xq + one _build_helper_eval loop per helper (no scale folding)
        ├── **_group_terms_by_scatter_block** ◄── Axis A (group by (target, test_comp, trial_comp))
        ├── for each _BlockGroup:
        │     _emit_group_block!            (one fused (q, i, j) loop nest accumulating all Terms in the block)
        ▼
   IR
```

## 4 · Module layout

| File | Role |
|---|---|
| `src/sym/canonicalize.jl` | `canonicalize_term_expr`: Expr → Symbolics → `simplify(…; simplify_fractions = false)` → Expr, placeholders round-tripped by name. |
| `src/sym/parser.jl` | Invokes `canonicalize_term_expr` on each measure's summed integrand before splitting it into Terms. |
| `src/sym/types.jl` | Possibly: extend `Coefficient` with a `synthesised::Bool` flag for diagnostics. |
| `src/fem/build_ir.jl` | Implement `group_terms_by_signature` + `_emit_grouped_term!`. |

No new IR primitives. No CAS-specific code outside `src/sym/canonicalize.jl`.

## 5 · The canonicalisation interface (as designed)

The design called for one method on a pluggable CAS backend; what shipped
is the plain function `canonicalize_term_expr(scalar_expr, env)`.

```julia
"""
    canonicalize_scalar(backend, scalar_expr, env::ParseEnv) -> Expr

Apply algebraic simplification and canonical-form rewriting to the
scalar Expr. The env supplies (a) the placeholder Symbol → BasisAtom /
CoefAtom mapping used to decide which symbols are basis atoms vs
coefficients, and (b) the scratch space for the round-trip
translation. Returns a new scalar Expr in canonical form.

Backend implementations are free to apply built-in simplification
plus any custom rules they choose. The Finch pipeline only relies
on the contract that the returned Expr is algebraically equivalent
to the input.
"""
function canonicalize_scalar end
```

A backend's implementation typically:

1. Builds a CAS symbol table from `env.info` keys (one CAS symbol per
   placeholder Symbol; opaque from the CAS's perspective — neither
   coef metadata nor atom metadata is communicated to the CAS).
2. Translates the input Expr to CAS form via `to_symbolics`.
3. Applies built-in simplification + any backend-specific custom
   rules. The atom-vs-coef distinction is held by Finch in a side
   table; custom rules use that table via Finch-supplied predicates.
4. Translates back via `from_symbolics`.

## 6 · Rewriting rules (Layer 1 shipped)

Three rule layers are applied in order via `SymbolicUtils.Postwalk`:

### Layer 1 — built-in `Symbolics.simplify`

Free for the asking: cancellation, identity rules, numeric folding,
flat-associative collection, basic algebraic identities.

### Layer 2 — atom-product factor collection

Custom rule (atom-kind-aware):

```
~c1 * ~A + ~c2 * ~A   →   (~c1 + ~c2) * ~A    where A is an "atom product"
```

`A is an atom product` is checked via a Finch-supplied predicate that
walks the SymbolicUtils tree and confirms every leaf is in the
atom-kind side table with kind `:atom`. This is what closes
`(c + 1)·grad(u)·grad(v)` into a single Term with a synthesised
compound coef.

### Layer 3 — coefficient canonical ordering

For deterministic signature hashing on the Axis A side, coefficient-
only sub-expressions are normalised by sorting commutative-product
factors and collecting like sums. This is a thin wrapper over
`Symbolics.simplify` restricted to the coef-only parts of the tree.

The rule machinery is wrapped in `Fixpoint(Postwalk(Chain([...])))`
with a hard iteration cap to guarantee termination.

## 7 · The atom-kind side table

A `Dict{Symbol, Symbol}` produced from `ParseEnv` listing each
placeholder Symbol's role:

```
:atom            — BasisAtom placeholder (trial or test)
:coef            — CoefAtom placeholder
:test_atom       — BasisAtom, kind == :test  (refinement of :atom; for rules that care)
:trial_atom      — BasisAtom, kind == :trial (refinement of :atom; for rules that care)
```

Constructed once per `parse_weak_form` call, passed to the backend
via `canonicalize_scalar`. The backend's custom rule predicates use
this table to gate rewriting.

## 8 · Synthetic compound coefficients (Option α)

Axis B can produce Terms whose effective coefficient is **not** a
single named user-registered coefficient — e.g., the output of
`(c + 1) * grad(u) * grad(v)` collected back into one Term has
"compound coefficient `(c + 1)`".

Resolution: at classification time, if a Term's coef-side scalar is
not a single placeholder Symbol, **auto-register** a synthetic
`Coefficient` in `ctx.problem.coefficients`:

```
__synth_coef_<counter>
    body_expr           = the canonical compound Symbolics expression
                          (translated back to Julia Expr)
    expr                = compiled (x, y, z, t) → Float64 callable
                          (via the existing _compile_xyzt_expression
                          path)
    is_constant         = true if body_expr is a constant float
    constant_value      = corresponding literal
    time_dependent      = true if body_expr references :t (chained-coef
                          dependency machinery still applies)
    synthesised         = true  (new field — purely for diagnostics)
```

The Term then has `coef_names = [:__synth_coef_<counter>]`,
`coef_components = [1]`. Downstream IR / lowering paths see a normal
named coefficient and don't need to be aware that it came from
canonicalisation.

User-facing diagnostics (pretty-printer, error messages) suppress
`synthesised = true` coefs from "list of declared coefficients" views.

### Why option α over option β (inline coef expressions)

- Zero IR / lowering / codegen changes — the `IRCoefEval` paths
  evaluate `__synth_coef_*` exactly like any other coefficient.
- Backend-agnostic — the C++ / MATLAB targets see a regular named
  coefficient.
- Trivial to enable / disable: skip the synthesis to bypass the
  feature.

Trade-off: pollutes `ctx.problem.coefficients` with internal entries.
Mitigated by the `synthesised` flag.

## 9 · Axis A signature definition (precise)

**Goal:** maximally fuse Terms — every linear Term targeting the same
scatter block joins one group. Differences in coefficient sets and
basis derivative shapes are handled inside the group, not by splitting
groups.

```
signature(t::Term)::NTuple = (
    routing_target(t),                    # ∈ {:K, :M, :b}
    test_component(t),                    # 1 .. var.components
    trial_component(t),                   # ditto; 1 if source
    t.nonlinear,                          # nonlinear terms stay singletons
)
```

Two Terms are in the same group iff their signatures are equal.
Coefficients, scale, and atom-derivative shapes vary freely within a
group — all sharing one (i, j, q) loop nest.

### Coefficient deduplication (global)

Before grouping, the IR builder walks `weak.terms` and builds a helper
plan — one entry per **coefficient**, not per coefficient *product*:

```
helpers :: Vector{QptHelper}    # (coef_name, component) or Newton prefactor
```

Each helper gets one `(nel × Nq)` buffer — `_cq_<name>_<comp>` for a
coefficient, `<name>_q` for a Newton prefactor — filled by one
`IRGenericLoop` (`_build_helper_eval`), **without** folding the scale:
scale is per-Term and applied at the use site inside the kernel block.
A Term then multiplies in one buffer ref per coefficient factor.

So the coefficient-eval count drops from "one per Term" to "one per
distinct coefficient". For elasticity reading `λ, μ, f_1, f_2, f_3`:
30 Terms → 5 helper evals per element. Per-helper (rather than
per-product) buffering also means a coefficient shared by several
distinct products is evaluated once instead of once per product.

Helper evals no longer recompute `_xq` — a `:compute_xq` IRSpecial
fills it once per element.

### What gets emitted per group (fused kernel block)

For a bilinear group of `N` Terms (each with its own scale,
coef-buffer id, and basis-derivative shape):

```
IRFill                   Ke ← 0                            (once per group)
for q in 1:Nq:                                             (q-outer loop)
    wdetJ_q  = qweights[q] * detJ[q]                       (shared scalar)
    cqs_t_q  = scale_t * _cq_<id_t>[q]                     (per Term, shared across i,j)
        for each Term t in group
    for i in 1:Np:
        for j in 1:Np:
            __acc = 0.0
            for each Term t in group:
                # build basis_factor based on test_atom.deriv, trial_atom.deriv:
                if `t` is "matched-axes" (test.deriv == trial.deriv length-1 covering 1..dim):
                    __inner_t = 0.0
                    for k in 1:dim:
                        __inner_t += basis_test_t(k, i, q) * basis_trial_t(k, j, q)
                    __acc += cqs_t_q * __inner_t
                else:
                    __acc += cqs_t_q * basis_test_t(i, q) * basis_trial_t(j, q)
            Ke[i, j] += wdetJ_q * __acc
IRSpecial                :scatter_block                    (once per group)
```

For a source group, the loop is `(q, i)` instead of `(q, i, j)`, and
output is `be[i]`. Everything else is the same.

### Per-element savings (concrete)

Advection-diffusion `Dt(u)·v + D·grad(u)·grad(v) + Σ_k b_k·∂_k u·v - f·v`
in 3-D:

| Pattern | Before (per-Term) | After (fused per-block) |
|---|---|---|
| Ke fills | 7 | 2 (`:K` block + `:M` block + `:b` block = 3, with `:b` being `be` fill) |
| coefficient evals | 7 | 5 (helpers: `D`, `b_1`, `b_2`, `b_3`, `f`) |
| Inner accumulation kernels | 7 separate (i,j,q) nests | 1 fused per block |
| Scatter calls | 7 | 3 |
| `qweights[q]·detJ[q]` re-eval | 7 × Nq = 189 per element | 1 × Nq = 27 per element |
| `_xq` re-eval | 7 × Nq | 1 × Nq |

For elasticity with 30 Terms in ~10 distinct scatter blocks: 30 → 10
emitted kernel blocks per element, with a ~5–10× reduction in fill,
scatter, coefficient evals, and shared-scalar evaluations.

### How this is expressed in the IR (iter 2i.2 onward)

Iter 2i.1 emitted hand-rolled `IRLoop` + `IRAssign` + `IRAccum` for
fused blocks. Iter 2i.2 unified this with the previous per-product
`IRGenericLoop` into a single primitive — `IRGenericLoop` — modelled on
MLIR's `linalg.generic`. The same primitive now expresses:

- Single-product contractions (the old IRGenericLoop cases — geo_factors,
  phys_grad, compute_xq, face mass / source).
- Sum-of-products kernel blocks (the old hand-rolled fused loops).

The shape is `out[out_axes] (= | +=) Σ_{reduce_axes} body`, where
`body` is an arbitrary IR expression built from `IRRef`, `IRCall`,
`IRLit`, `IRSym`. See `docs/specs/09_primitive_lowering.md` for the
full definition. The same backend lowering (Julia + C++) handles both
shapes — backends just emit the body Expr inside the innermost loop.

### Nonlinear / scheduled / hessian terms

These bypass the kernel-block path. A nonlinear Term still emits as a
singleton block (preserving the existing iter-7 gate). Atoms with
`time_deriv_order ≥ 2` or `length(deriv) ≥ 2` still error in
`_validate_atom_supported` — unchanged.

## 10 · What we explicitly do NOT change

- **One IR primitive for all tensor iteration.** Axis A uses
  `IRGenericLoop`, `IRSparseAccumCOO`, `IRScatter`. The grouping is
  structural at the IR-builder level.
- **No backend-side rewriting code.** Each codegen target consumes the
  same L3.5 vocabulary as before.
- **No new lowering passes.** Axis A operates entirely at L2 (IR
  build); Axis B operates entirely at parse time.
- **No change to the `BasisAtom` shape.** Atom-kind side tables are
  built from the existing `kind` and `op_tag` fields.
- **No CSE on the coefficient-evaluation `cq` array (yet).** That's a
  separate cleanup pass we may add later; the wins here come from
  fewer einsums and fewer scatters, not from per-qpt coef sharing.

## 11 · Future-feature compatibility checklist

The design is required to interoperate cleanly with these planned
features. Each is verified by ensuring no architectural decision in
this iter forecloses the path:

| Future feature | How this iter accommodates it |
|---|---|
| **Wave equation / second-order time** (`Dt(Dt(u))`) | Signature includes `time_deriv_order` via `op_tag_class(:Dt)`; future routing to `:M_acc` enters as a new `routing_target` branch. |
| **Nonlinear PDEs** (iter 7) | Canonicalisation skips terms flagged `Term.nonlinear`; the nonlinear sub-expr stays in `Term.trial_expr` as today. Axis A treats nonlinear Terms as singletons (no grouping). |
| **Coupled multi-physics** (multiple variables in one weak form) | Signature already includes per-variable test/trial component; multi-variable systems just produce richer signature partitions. The grouping logic doesn't need to know whether the variables come from one or multiple PDEs. |
| **CUDA / MLIR backends** | Axis A emits standard `IRGenericLoop`s with extra reduce axes — every backend that supports reductions already handles them. No backend-specific case is added. |
| **Unstructured meshes** (tris / tets / GMSH) | Signature is mesh-agnostic; grouping operates on Term metadata only. |
| **More PDE operators** (`curl`, `sym_grad`, user-defined) | New operators produce atoms with their own `op_tag`; if the resulting atom is structurally similar to existing atoms (`deriv` arity matches), grouping works automatically. If structurally different (e.g., curl introduces a Levi-Civita pattern that doesn't fit "matched-axes" or "independent-axes"), grouping falls back to per-Term emission — the conservative path. |
| **Tensor-valued coefficients** (anisotropic diffusion, full `C_ijkl`) | Coefficient signature already includes component; tensor coefs add more components but the signature structure handles them. |
| **IMEX / operator-splitting** | An IMEX stepper would add a new `routing_target` (e.g., `:K_implicit`, `:K_explicit`) to distinguish Terms that go to the implicit vs explicit part of the solve. The signature accommodates the extra discriminator with one tuple-field addition. |
| **Alternative CAS** (SymEngine.jl, hand-rolled, …) | Canonicalisation calls live in `src/sym/canonicalize.jl`; swapping the engine touches that file. |

## 12 · Testing strategy

### Unit tests (canonicalisation)

- `2*u*v - u*v` → 1 Term (cancellation).
- `(c+1)*grad(u)*grad(v)` → 1 Term with a synthetic compound coef.
- `a*X + b*X` (where X is a basis-atom product) → 1 Term with synthetic
  coef `a + b`.
- Round-trip fidelity: `canonicalize(canonicalize(e)) == canonicalize(e)`
  (idempotent on canonical form).
- Float-exact-equality test: canonicalised result evaluates within
  acceptable ulp tolerance of the un-canonicalised form on
  manufactured-solution problems.

### Integration tests (build_ir + assembly)

- 3-D Poisson: confirm Axis A emits **1** IRGenericLoop for the stiffness
  group (down from 3).
- 3-D vector Poisson (D=3 components): confirm Axis A emits **3**
  diagonal-block stiffness einsums (down from 9).
- 3-D elasticity (full σ:∇v form): confirm IRGenericLoop count drops
  from 30 → expected reduced count (see Section 9 grouping rules).
- 3-D advection-diffusion: stiffness group reduces; convection terms
  with vector coefs stay un-grouped (first-pass conservatism — see
  §13).
- Manufactured-solution convergence: L²-errors before / after the
  optimisation must agree to floating-point tolerance.

### Regression tests

- All shipped examples (`elasticity_3d.jl`, `heat_*`, `advection_*`,
  `vector_poisson_2d.jl`, `cpp_poisson_2d.jl`) produce identical
  physics output before and after.

## 13 · Known limitations / follow-ups

These are explicit choices, not bugs. Each is independently
addressable in a follow-up iter.

1. **Vector-coefficient advection** (`Σ_k b_k · ∂_k u · v`) currently
   results in 3 Terms (one per `k`) reading 3 distinct coefficients
   (`b_1`, `b_2`, `b_3`). They fuse into one kernel block (since they
   target the same scatter block), so the (i,j,q) nest is shared, but
   each `b_k` still has its own `_cq_b_<k>` buffer + eval. A future
   "tensor coefficient" feature would let us synthesise `cq[q, k] =
   b_k(x_q)` and reduce that to one eval + one inner k-loop.
2. **`Symbolics`-level CSE for shared sub-expressions across coef
   bodies**. E.g., `sin(pi*x)*sin(pi*y)` appearing in two coefs is
   not extracted. Achievable via `Symbolics.cse` machinery; deferred
   until a real PDE needs it.
3. **In-group basis-factor CSE**. Two Terms in the same group with
   identical basis-factor pairs (e.g. two reaction terms with
   different coefs both having `Q[q,i]·Q[q,j]`) could share the basis
   product. We don't detect that today; would be a SymbolicUtils-rule
   pass over the per-group contributions.
4. **Single global `__acc` per (i, j)** today; for very wide groups
   the compiler may not pipeline the per-Term contributions optimally.
   A future pass could split into multiple sub-accumulators that the
   compiler can SIMD-vectorise independently.

The current design is **strictly non-regressing** — it never produces
fewer flops than it should, and physics correctness is preserved
exactly (per the manufactured-solution tests).

---

This spec is the authoritative reference during implementation. If any
implementation step is unclear, this document defines the intent.
