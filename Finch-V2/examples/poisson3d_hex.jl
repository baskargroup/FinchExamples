#==============================================================================
examples/poisson3d_hex.jl

3-D Poisson on (0, 1)^3 with homogeneous Dirichlet BCs on all 6 faces.

Manufactured solution:   u_exact(x, y, z) = sin(π x) sin(π y) sin(π z)
Laplacian:               Δu = -3π² sin(π x) sin(π y) sin(π z)

Finch convention:        -∇u·∇v - f·v = 0  with  f = Δu.

The result is written twice: the default `:sub_cells` view (each order-N
element sub-tessellated into N^dim linear cells, so every LGL nodal value is
plotted) and the `:element` view (one VTK cell per FEM element, corner
samples only — for inspecting the mesh). Open both in ParaView side by side.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "poisson3d_hex")
mkpath(OUT_DIR)

ctx = init_finch("poisson3d_hex"; verbose = true, 
                 target = JuliaCPUTarget(out_dir = OUT_DIR, func_name = "poisson3d_hex"))

domain(3)
mesh(MESH_HEX; elsperdim = 6)
function_space(order = 2)

u = variable("u")
test_symbol("v")

for bid in 1:6
    boundary(u, bid, BC_DIRICHLET, 0.0)
end

coefficient("f", (x, y, z, t) -> -3*pi*pi*sin(pi*x)*sin(pi*y)*sin(pi*z))
weak_form(u, "-grad(u)*grad(v) - f*v")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
# Sub-tessellated (12³ = 1728 cells, 13³ = 2197 points) and element view
# (6³ = 216 cells, 7³ = 343 points).
for (name, mode) in (("poisson3d_hex", :sub_cells), ("poisson3d_hex_elements", :element))
    f = output_values(u, joinpath(OUT_DIR, name); format = OUT_VTK, viz_mode = mode)
    println("VTK ($mode): ", f[1])
end

function _check(ctx, u)
    exact(x, y, z) = sin(pi*x) * sin(pi*y) * sin(pi*z)
    g = ctx.grid
    maxerr = 0.0
    for n in 1:g.nnodes
        x = g.nodes[1, n]; y = g.nodes[2, n]; z = g.nodes[3, n]
        maxerr = max(maxerr, abs(u.values[1, n] - exact(x, y, z)))
    end
    return maxerr
end

println("max error = ", _check(ctx, u))
