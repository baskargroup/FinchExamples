#==============================================================================
examples/poisson1d.jl

1-D Poisson on [0, 1] with Dirichlet u(0) = u(1) = 0.

Manufactured solution:  u_exact(x) = sin(10π x) sin(π x)
                       Δu = -100π² sin(10π x) sin(π x)
                            -    π² sin(10π x) sin(π x)
                            +  20π² cos(10π x) cos(π x)

Finch convention "weak form sums to zero":  -∇u·∇v - f·v = 0  with f = Δu.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "poisson1d")
mkpath(OUT_DIR)

ctx = init_finch("poisson1d"; verbose = true)

domain(1)
mesh(MESH_LINE; elsperdim = 40)
function_space(order = 3)

u = variable("u")
test_symbol("v")

boundary(u, 1, BC_DIRICHLET, 0.0)
boundary(u, 2, BC_DIRICHLET, 0.0)

coefficient("f",
    (x, y, z, t) -> -100*pi*pi*sin(10*pi*x)*sin(pi*x) -
                    pi*pi*sin(10*pi*x)*sin(pi*x) +
                    20*pi*pi*cos(10*pi*x)*cos(pi*x))

weak_form(u, "-grad(u)*grad(v) - f*v")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
output_values(u, joinpath(OUT_DIR, "poisson1d"); format = OUT_VTK)

function _check(ctx, u)
    exact(x) = sin(10*pi*x) * sin(pi*x)
    g = ctx.grid
    maxerr = 0.0
    for n in 1:g.nnodes
        x = g.nodes[1, n]
        maxerr = max(maxerr, abs(u.values[1, n] - exact(x)))
    end
    return maxerr
end

println("max error = ", _check(ctx, u))
