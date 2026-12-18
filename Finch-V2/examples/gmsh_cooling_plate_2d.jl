#==============================================================================
examples/gmsh_cooling_plate_2d.jl

Transient heat conduction in a cooled plate on an unstructured Gmsh mesh.
The geometry is `meshes/cooling_plate.geo`: a 2 × 1 plate with three coolant
channels. `mesh(path)` hands the `.geo` to Gmsh, which meshes it with
triangles; its physical groups become Finch boundaries, by tag or by name
(spaces become underscores: "Heated Base" → `:Heated_Base`).

      ∂T/∂t  =  κ ΔT                                in the plate
      κ ∂T/∂n  =  q(x) = 1 + 4 exp(−30 (x − 1.4)²)  on the base (tag 1, heat in)
      −κ ∂T/∂n  =  hc (T − T_air)                   on the top  (tag 2, convection)
      ∂T/∂n  =  0                                   on the sides (tag 3, insulated)
      T  =  0                                       on the channels (tag 4, coolant)
      T(x, y, 0)  =  0

κ = 0.1, hc = 2, T_air = 0.2; BDF2 to t = 3 (≈ the diffusion time of the
plate), order-2 triangles. The base heats up most under the hot spot near
x = 1.4, between the second and third channel; open
`output/gmsh_cooling_plate_2d/cooling_plate.pvd` in ParaView.

Weak form (Finch's "sums to zero" convention): integrating −κΔT·v by parts
leaves −∮ κ ∂T/∂n v, which becomes −q v on the base and +hc (T − T_air) v on
the top.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "gmsh_cooling_plate_2d")
mkpath(OUT_DIR)

ctx = init_finch("cooling_plate"; verbose = true)

mesh(joinpath(@__DIR__, "meshes", "cooling_plate.geo"))
function_space(order = 2)

T = variable("T")
test_symbol("v")

boundary(T, :Channels, BC_DIRICHLET, 0.0)
initial(T, 0.0)
coefficient("kappa", 0.1)
coefficient("hc", 2.0)
coefficient("Tair", 0.2)
coefficient("q", (x, y, z, t) -> 1 + 4exp(-30(x - 1.4)^2))

weak_form(T, "Dt(T)*v + kappa*grad(T)*grad(v) - q*v*ds(Heated_Base) + hc*(T - Tair)*v*ds(Top)")

time_interval(3.0)
time_stepper(STEP_BDF2; dt = 0.02)

solve(T)
Finch.run_emitted_julia!(ctx.target, T)

base = ctx.grid.bdry_nodes[findfirst(==(:Heated_Base), ctx.mesh.bdry_names)]
hot = base[argmax(T.values[1, base])]
println("hottest point on the base: T = ", round(T.values[1, hot], digits = 4),
        " at x = ", round(ctx.grid.nodes[1, hot], digits = 3))
output_values(T, joinpath(OUT_DIR, "cooling_plate"))
