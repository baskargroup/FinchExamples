#==============================================================================
examples/heat_1d.jl

1-D heat equation on (0, 1) with homogeneous Dirichlet BCs.

    ∂u/∂t  =  ∂²u/∂x²     on  Ω = (0, 1),  t ∈ (0, T]
    u(0, t)  =  u(1, t)  =  0
    u(x, 0)  =  sin(π x)

Analytical solution:

    u_exact(x, t)  =  exp(−π² t) · sin(π x)

In Finch's "sums to zero" weak-form convention this is written

    weak_form(u, "Dt(u)*v + grad(u)*grad(v)")

After IBP on the gradient term (with v = 0 on Γ_D), the strong form
falls out: ∫ Dt(u)·v + ∫ ∇u·∇v = ∫ Dt(u)·v − ∫ Δu·v = 0 ⇒ Dt(u) = Δu.

This example demonstrates the Phase 2 time-stepping path:
  - `initial(u, (x, y, z, t) -> ...)`      — initial condition
  - `time_interval(T)`                      — integration window
  - `time_stepper(STEP_EULER_IMPLICIT; …)`  — Backward Euler recipe

Switch the stepper line to `STEP_EULER_EXPLICIT` (and shrink `dt` to
satisfy the parabolic CFL `dt ≲ h²/2`) to use Forward Euler instead.
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", "heat_1d")
mkpath(OUT_DIR)

ctx = init_finch("heat_1d"; verbose = true)

domain(1)
mesh(MESH_LINE; elsperdim = 40)
function_space(order = 2)

u = variable("u")
test_symbol("v")

boundary(u, 1, BC_DIRICHLET, 0.0)
boundary(u, 2, BC_DIRICHLET, 0.0)

initial(u, (x, y, z, t) -> sin(pi*x))

time_interval(0.1)
time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)   # 100 steps

weak_form(u, "Dt(u)*v + grad(u)*grad(v)")

solve(u)

Finch.run_emitted_julia!(ctx.target, u)
output_values(u, joinpath(OUT_DIR, "heat_1d"); format = OUT_VTK)

function _check(ctx, u, T)
    exact(x, t) = exp(-pi*pi*t) * sin(pi*x)
    g = ctx.grid
    maxerr = 0.0
    for n in 1:g.nnodes
        maxerr = max(maxerr, abs(u.values[1, n] - exact(g.nodes[1, n], T)))
    end
    return maxerr
end

println("max error at t=0.1 = ", _check(ctx, u, 0.1))
