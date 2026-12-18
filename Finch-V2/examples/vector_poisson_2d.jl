#==============================================================================
examples/vector_poisson_2d.jl

Vector Poisson problem on (0,1)² with Dirichlet u = 0 on ∂Ω.

For each component a ∈ {1, 2}:
    -Δu_a = f_a       on (0, 1)²
     u_a   = 0        on ∂(0, 1)²

with manufactured solutions

    u₁_exact(x, y) = sin(π x) sin(π y)              ⇒  f₁ = -2π² u₁_exact
    u₂_exact(x, y) = sin(2π x) sin(π y)             ⇒  f₂ = -5π² u₂_exact

Weak form (Finch convention "sums to 0"):

    -inner(grad(u), grad(v)) - dot(f, v) = 0

`u` and `v` are vector fields with `components = dim = 2`. The
parser's contraction rewrite turns `inner(grad(u), grad(v))` and
`dot(f, v)` into multiplications; the assembler dispatches on
`var.components > 1` to:

  * reuse the same scalar Ke template for both diagonal blocks of the
    global stiffness matrix (no inter-component coupling);
  * apply per-component sources from the vector coefficient `f`.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "vector_poisson_2d")
mkpath(OUT_DIR)

ctx = init_finch("vector_poisson_2d"; verbose = true)

domain(2)
mesh(MESH_QUAD; elsperdim = 16)
function_space(order = 3)

u = variable("u"; kind = VAR_VECTOR)        # 2 components in 2D
test_symbol("v")

# Dirichlet u = 0 on all 4 sides — one BC value broadcast to both components.
for bid in 1:4
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

# Vector forcing:
coefficient("f", [
    (x, y, z, t) -> -2 * pi*pi * sin(pi*x) * sin(pi*y),        # f_1 = Δu_1
    (x, y, z, t) -> -5 * pi*pi * sin(2*pi*x) * sin(pi*y),      # f_2 = Δu_2
])

weak_form(u, "-inner(grad(u), grad(v)) - dot(f, v)")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
output_values(u, joinpath(OUT_DIR, "vector_poisson_2d"); format = OUT_VTK)

function _check(ctx, u)
    g = ctx.grid
    exact_1(x, y) = sin(pi*x)   * sin(pi*y)
    exact_2(x, y) = sin(2*pi*x) * sin(pi*y)
    err1 = 0.0; err2 = 0.0
    for n in 1:g.nnodes
        x, y = g.nodes[1, n], g.nodes[2, n]
        err1 = max(err1, abs(u.values[1, n] - exact_1(x, y)))
        err2 = max(err2, abs(u.values[2, n] - exact_2(x, y)))
    end
    return err1, err2
end

err1, err2 = _check(ctx, u)
println("max error component 1 = ", err1)
println("max error component 2 = ", err2)
