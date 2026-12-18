#==============================================================================
examples/poisson2d_quad.jl

2-D Poisson on (0, 1)^2 with homogeneous Dirichlet BCs.

Manufactured solution:   u_exact(x, y) = sin(π x) sin(π y)
Laplacian:               Δu = -2π² sin(π x) sin(π y)

Finch convention:        -∇u·∇v - f·v = 0  with  f = Δu.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "poisson2d_quad")
mkpath(OUT_DIR)

ctx = init_finch("poisson2d_quad"; verbose = true)

domain(2)
mesh(MESH_QUAD; elsperdim = 16)
function_space(order = 3)

u = variable("u")
test_symbol("v")

# Dirichlet u = 0 on all four sides.
for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

coefficient("f", (x, y, z, t) -> -2*pi*pi*sin(pi*x)*sin(pi*y))
weak_form(u, "-grad(u)*grad(v) - f*v")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
output_values(u, joinpath(OUT_DIR, "poisson2d_quad"); format = OUT_VTK)

function _check(ctx, u)
    exact(x, y) = sin(pi*x) * sin(pi*y)
    g = ctx.grid
    maxerr = 0.0
    for n in 1:g.nnodes
        x = g.nodes[1, n]; y = g.nodes[2, n]
        maxerr = max(maxerr, abs(u.values[1, n] - exact(x, y)))
    end
    return maxerr
end

println("max error = ", _check(ctx, u))
