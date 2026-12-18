#==============================================================================
examples/quasi_newton_2d.jl

Newton vs QUASI-NEWTON on the same nonlinear problem — the only example of
`NL_QUASI_NEWTON`.

    −∇·((1 + u²)∇u) = f      on Ω = (0, 1)²,  u = 0 on ∂Ω

with the manufactured solution u*(x, y) = sin(πx)·sin(πy), so both methods
have the same right answer to converge to.

The difference is how often the Jacobian is rebuilt:

  • NL_NEWTON            reassembles J every iteration — quadratic
                         convergence, few iterations, expensive each.
  • NL_QUASI_NEWTON      reuses J for `jacobian_every` iterations (a chord
                         / frozen-Jacobian method) — linear convergence, more
                         iterations, but most of them skip assembly entirely.

Assembling J means re-running the whole element loop, so on large problems
the trade is usually worth it. (This example is far too small to show that —
its wall time is dominated by codegen. It runs both and confirms they land
on the same solution — which is the real point: a wrong Jacobian still
converges under quasi-Newton (it only affects the RATE), so agreement
between the two is evidence the residual is right independently of J.)

Quasi-Newton is a Julia-backend feature today; `jacobian_every > 1` is
gated on the MLIR target (tensor-carried Jacobian slots + an `scf.if`
refresh are scheduled).

Run:  julia --project=. examples/quasi_newton_2d.jl
==============================================================================#

using Finch
using Printf

const ELS, ORD = 16, 2

manufactured(x, y) = sin(pi * x) * sin(pi * y)

function forcing(x, y, z, t)
    s  = manufactured(x, y)
    g2 = pi^2 * (cos(pi*x)^2 * sin(pi*y)^2 + sin(pi*x)^2 * cos(pi*y)^2)
    return (1 + s^2) * 2 * pi^2 * s - 2 * s * g2
end

function run_case(label, method; kwargs...)
    ctx = init_finch("qn_$label"; verbose = false, nonlinear = nonlinear_solver(; method, kwargs...))
    domain(2); mesh(MESH_QUAD; elsperdim = ELS); function_space(order = ORD)
    u = variable("u"); test_symbol("v")
    for bid in 1:4; boundary(u, bid, BC_DIRICHLET, 0.0); end
    coefficient("f", forcing)
    weak_form(u, "grad(u)*grad(v) + u*u*grad(u)*grad(v) - f*v")

    t0 = time()
    solve(u)
    Finch.run_emitted_julia!(ctx.target, u)
    elapsed = time() - t0

    g   = ctx.grid
    err = maximum(abs(u.values[1, n] - manufactured(g.nodes[1, n], g.nodes[2, n]))
                  for n in 1:g.nnodes)
    # NOTE: wall time here is dominated by codegen + JIT, not the solve, and
    # the second case benefits from the first having warmed the JIT. Treat it
    # as a rough signal only — it is NOT a fair benchmark of the two methods.
    @printf("  %-14s  L∞ err = %.4e   wall = %5.1fs (codegen-dominated)\n",
            label, err, elapsed)
    return copy(vec(u.values)), err
end

println("=" ^ 72)
println("Newton vs quasi-Newton — −∇·((1+u²)∇u) = f,  $(ELS)² quads, order $ORD")
println("=" ^ 72)

u_newton, e_newton = run_case("newton", NL_NEWTON;
                              rtol = 1e-10, max_iter = 20)
u_chord,  e_chord  = run_case("quasi-newton", NL_QUASI_NEWTON;
                              rtol = 1e-10, max_iter = 200, jacobian_every = 25)

agree = maximum(abs.(u_newton .- u_chord))
println()
@printf("max |newton − quasi| = %.3e\n", agree)
println(agree < 1e-6 ?
        "Both methods converged to the same solution — the residual is right\n" *
        "independently of how often the Jacobian was rebuilt." :
        "MISMATCH — the two methods disagree; suspect the residual assembly.")
