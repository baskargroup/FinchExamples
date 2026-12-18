#==============================================================================
examples/nonlinear_preview.jl

Three classes of nonlinearity in the trial variable, each SOLVED with the
in-program Newton loop (sym/linearize.jl differentiates the weak form with
Symbolics.jl at IR-build time — there is no hand-written Jacobian).

Every case is the same manufactured problem on Ω = (0, 1):

    −u'' + F(u) = f ,   u(0) = u(1) = 0 ,   u*(x) = sin(πx)

so `f` is whatever makes u* exact for that F:

  1. polynomial          F(u) = u³        f = π²sin(πx) + sin³(πx)
  2. transcendental      F(u) = sin(u)    f = π²sin(πx) + sin(sin(πx))
  3. mixed differential  F(u) = u·u'      f = π²sin(πx) + π·sin(πx)cos(πx)

Case 3 is the one a hand-rolled product rule gets wrong: ∂F/∂u and
∂F/∂(∂u) BOTH contribute Jacobian blocks. Symbolics produces both.

Run:  julia --project=. examples/nonlinear_preview.jl
==============================================================================#

using Finch
using Printf

function solve_nonlinear(label, form_string, f_body)
    ctx = init_finch("nlprev_$label"; verbose = false,
                     nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20))
    domain(1)
    mesh(MESH_LINE; elsperdim = 32)
    function_space(order = 2)
    u = variable("u"); test_symbol("v")
    boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
    coefficient("f", f_body)
    weak_form(u, form_string)

    solve(u)
    Finch.run_emitted_julia!(ctx.target, u)

    g = ctx.grid
    err = maximum(abs(u.values[1, n] - sin(pi * g.nodes[1, n]))
                  for n in 1:g.nnodes)
    @printf("  %-22s %-34s  L∞ err = %.3e\n", label, form_string, err)
    return err
end

println("=" ^ 78)
println("Nonlinear weak forms — Newton with Symbolics-derived Jacobians")
println("  manufactured solution u*(x) = sin(pi x) on (0,1), order 2, 32 elements")
println("=" ^ 78)

errs = Float64[]

push!(errs, solve_nonlinear("polynomial",
    "grad(u)*grad(v) + u*u*u*v - f*v",
    (x, y, z, t) -> pi^2 * sin(pi*x) + sin(pi*x)^3))

push!(errs, solve_nonlinear("transcendental",
    "grad(u)*grad(v) + sin(u)*v - f*v",
    (x, y, z, t) -> pi^2 * sin(pi*x) + sin(sin(pi*x))))

push!(errs, solve_nonlinear("mixed-differential",
    "grad(u)*grad(v) + u*grad(u)*v - f*v",
    (x, y, z, t) -> pi^2 * sin(pi*x) + pi * sin(pi*x) * cos(pi*x)))

println()
@printf("worst L∞ error across the three: %.3e\n", maximum(errs))
println("(discretisation-limited — order 2 on 32 elements)")
