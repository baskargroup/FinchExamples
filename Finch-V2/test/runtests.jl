using Finch
using JSON
using Test
using LinearAlgebra: norm, det

@testset "Finch v2" begin

    # ── Manufactured-solution harness ──────────────────────────────────
    #
    # One runner + one table replaces what used to be a dozen near-identical
    # testsets, each of which was: set up → solve → max|u − u*| → threshold.
    # Adding a case is now a row, not a 25-line copy-paste.
    #
    # Rows with `rate = true` are additionally solved at 2× resolution and
    # checked for order of accuracy. The bound is a LOWER bound on purpose
    # (`rate > order + 0.5`): nodal values superconverge for this problem
    # class — observed ≈3.7–4.3 for p=2 and ≈4.9–5.1 for p=3, against a
    # nominal p+1 — so pinning an exact rate would be wrong. Losing a whole
    # order, which is what a broken basis or quadrature rule causes, still
    # fails the check.
    @testset "manufactured solutions (accuracy + order)" begin
        function run_mms(c, nel; solver = :default, tag = "")
            ctx = init_finch("mms_$(c.name)_$(nel)$(tag)";
                             verbose = false, linear = solver)
            domain(c.dim); mesh(c.meshkind; elsperdim = nel, periodic = get(c, :periodic, nothing))
            function_space(order = c.order)
            u = variable("u"; kind = get(c, :vector, false) ? VAR_VECTOR : VAR_SCALAR)
            test_symbol("v")
            c.setup(u)
            weak_form(u, c.form)
            solve(u; nonlinear = get(c, :newton, nothing))
            Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid
            return maximum(1:g.nnodes) do n
                x = g.nodes[1, n]
                y = c.dim > 1 ? g.nodes[2, n] : 0.0
                z = c.dim > 2 ? g.nodes[3, n] : 0.0
                maximum(abs, u.values[:, n] .- c.exact(x, y, z))   # exact: a number or a tuple
            end
        end

        dirichlet_all!(u, nb) = for b in 1:nb; boundary(u, b, BC_DIRICHLET, 0.0); end
        sin1(x) = sin(pi*x)
        sin2(x, y) = sin(pi*x) * sin(pi*y)
        sin3(x, y, z) = sin(pi*x) * sin(pi*y) * sin(pi*z)

        cases = [
            # --- pure Poisson: the order-of-accuracy anchors -------------
            (name = "poisson_1d", dim = 1, meshkind = MESH_LINE, nel = 4, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 2)
                 coefficient("f", (x, y, z, t) -> -pi^2 * sin1(x))
             end,
             form = "-grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin1(x), tol = 1e-4, rate = true),

            (name = "poisson_2d", dim = 2, meshkind = MESH_QUAD, nel = 3, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("f", (x, y, z, t) -> -2pi^2 * sin2(x, y))
             end,
             form = "-grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-3, rate = true),

            (name = "poisson_3d", dim = 3, meshkind = MESH_HEX, nel = 2, order = 2,
             setup = u -> begin
                 dirichlet_all!(u, 6)
                 coefficient("f", (x, y, z, t) -> -3pi^2 * sin3(x, y, z))
             end,
             form = "-grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin3(x, y, z), tol = 1e-1, rate = true),

            # --- simplices: box cells cut into 2 triangles or 6 tets. Their
            # Jacobians are not diagonal, unlike every box cell's, so these
            # also guard the J⁻ᵀ indexing of the physical gradients.
            (name = "poisson_tri", dim = 2, meshkind = MESH_TRI, nel = 4, order = 2,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("f", (x, y, z, t) -> -2pi^2 * sin2(x, y))
             end,
             form = "-grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-2, rate = true),

            (name = "poisson_tet", dim = 3, meshkind = MESH_TET, nel = 2, order = 2,
             setup = u -> begin
                 dirichlet_all!(u, 6)
                 coefficient("f", (x, y, z, t) -> -3pi^2 * sin3(x, y, z))
             end,
             form = "-grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin3(x, y, z), tol = 2e-1, rate = true),

            # Neumann on x = 1, which the cut puts on the slanted face of half
            # the triangles and a third of the tets: u = x is in the space, so
            # the error is solver tolerance and checks the √2 / √3 face measure.
            (name = "ds_neumann_tri", dim = 2, meshkind = MESH_TRI, nel = 4, order = 2,
             setup = u -> (boundary(u, 1, BC_DIRICHLET, 0.0); coefficient("h", 1.0)),
             form = "-grad(u)*grad(v) + h*v*ds(2)",
             exact = (x, y, z) -> x, tol = 1e-8, rate = false),

            (name = "ds_neumann_tet", dim = 3, meshkind = MESH_TET, nel = 2, order = 2,
             setup = u -> (boundary(u, 1, BC_DIRICHLET, 0.0); coefficient("h", 1.0)),
             form = "-grad(u)*grad(v) + h*v*ds(2)",
             exact = (x, y, z) -> x, tol = 1e-8, rate = false),

            # --- second derivatives: a consistent strong-residual term,
            # weighted by hK² as stabilisation is, keeps the optimal order.
            (name = "strong_residual_2d", dim = 2, meshkind = MESH_QUAD, nel = 4, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("f", (x, y, z, t) -> -2pi^2 * sin2(x, y))
             end,
             form = "-grad(u)*grad(v) - f*v + 0.1*hK*hK*(lap(u) - f)*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-4, rate = true),

            # The same with the weight from the element metric (G:G)^(-1/2) —
            # h²/(4√2) on a square, directional on the triangles' sheared
            # cells; the metric must be J⁻ᵀJ⁻¹ for the order to survive.
            (name = "metric_residual_tri", dim = 2, meshkind = MESH_TRI, nel = 4, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("f", (x, y, z, t) -> -2pi^2 * sin2(x, y))
             end,
             form = "-grad(u)*grad(v) - f*v + (lap(u) - f)*v/sqrt(metric*metric)",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-3, rate = true),

            # --- reaction term routes to :K, not the temporal matrix -----
            (name = "helmholtz_2d", dim = 2, meshkind = MESH_QUAD, nel = 3, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("f", (x, y, z, t) -> (2pi^2 + 1) * sin2(x, y))
             end,
             form = "-grad(u)*grad(v) - u*v + f*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-3, rate = true),

            # --- coefficient plumbing -----------------------------------
            # One solve covering both coefficient paths: `f` is built through a
            # chain of named Julia functions, and two separate scalar
            # coefficients (a*b = 6) multiply the operator term.
            (name = "coef_algebra_2d", dim = 2, meshkind = MESH_QUAD, nel = 8, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 envelope(x, y, z, t) = sin2(x, y)
                 coefficient("a", 2.0); coefficient("b", 3.0)
                 coefficient("f", (x, y, z, t) -> -12pi^2 * envelope(x, y, z, t))
             end,
             form = "-a*b*grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-4, rate = false),

            # Anisotropic diffusion written with partial derivatives
            # (indexed gradients): -(kx u_xx + ky u_yy) = (kx + ky) π² u.
            (name = "anisotropic_2d", dim = 2, meshkind = MESH_QUAD, nel = 8, order = 3,
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("kx", 1.0); coefficient("ky", 4.0)
                 coefficient("f", (x, y, z, t) -> -5pi^2 * sin2(x, y))
             end,
             form = "-kx*grad(u)[1]*grad(v)[1] - ky*grad(u)[2]*grad(v)[2] - f*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-4, rate = false),

            # --- boundary conditions ------------------------------------
            # Neumann at one end, Robin at the other, no Dirichlet anywhere:
            # one solve covering both natural conditions. u = sin(pi x) has
            # u'(0) = pi and u'(1) = -pi, so with the outward normals
            # n = -1 / +1 both boundary data are -pi.
            #   bid 1: Neumann   du/dn = h            ⇒ +h*v*ds(1)
            #   bid 2: Robin     2u + du/dn = g       ⇒ -2u*v*ds(2) + g*v*ds(2)
            (name = "neumann_robin_1d", dim = 1, meshkind = MESH_LINE, nel = 40, order = 3,
             setup = u -> begin
                 coefficient("h", -pi); coefficient("g", -pi)
                 coefficient("f", (x, y, z, t) -> -pi^2 * sin1(x))
             end,
             form = "-grad(u)*grad(v) - f*v + h*v*ds(1)" *
                    " - 2.0*u*v*ds(2) + g*v*ds(2)",
             exact = (x, y, z) -> sin1(x), tol = 1e-8, rate = false),

            # All four BC kinds on one 2-D square, u = sin(pi x/2) cos(pi y/2):
            #   bid 1 (x=0) Dirichlet 0        (u vanishes there)
            #   bid 2 (x=1) Robin, function γ  (du/dn = 0 there ⇒ γ = α·u)
            #   bid 3 (y=0) NOTHING DECLARED   — that IS the no-flux condition
            #   bid 4 (y=1) Neumann, function h
            (name = "neumann_robin_2d", dim = 2, meshkind = MESH_QUAD, nel = 16, order = 3,
             setup = u -> begin
                 boundary(u, 1, BC_DIRICHLET, 0.0)
                 coefficient("g", (x, y, z, t) -> cos(pi*y/2))
                 coefficient("h", (x, y, z, t) -> -pi/2 * sin(pi*x/2))
                 coefficient("f", (x, y, z, t) ->
                     -(pi^2/2) * sin(pi*x/2) * cos(pi*y/2))
             end,
             form = "-grad(u)*grad(v) - f*v - u*v*ds(2) + g*v*ds(2) + h*v*ds(4)",
             exact = (x, y, z) -> sin(pi*x/2) * cos(pi*y/2), tol = 1e-6, rate = false),

            # Dirichlet + Neumann + Robin on one 3-D box
            (name = "mixed_bc_3d", dim = 3, meshkind = MESH_HEX, nel = 6, order = 2,
             setup = u -> begin
                 for b in (1, 3, 4, 5); boundary(u, b, BC_DIRICHLET, 0.0); end
                 # Bid 2 prescribes the flux VECTOR q = ∇u_exact and lets the
                 # boundary term take its normal component — the physically
                 # natural way to state a flux BC, and the reason `normal` is
                 # available inside a ds term. On bid 2 (x=1) the outward
                 # normal is (1,0,0), so dot(q, normal) = ∂u/∂n there.
                 coefficient("q", [
                     (x, y, z, t) ->  pi * cos(pi*x) * sin(pi*y) * sin(pi*z),
                     (x, y, z, t) ->  pi * sin(pi*x) * cos(pi*y) * sin(pi*z),
                     (x, y, z, t) ->  pi * sin(pi*x) * sin(pi*y) * cos(pi*z),
                 ])
                 coefficient("g", (x, y, z, t) -> -pi * sin(pi*x) * sin(pi*y))
                 coefficient("f", (x, y, z, t) -> -3pi^2 * sin3(x, y, z))
             end,
             form = "-grad(u)*grad(v) - f*v" *
                    " + dot(q, normal)*v*ds(2)" *
                    " - u*v*ds(6) + g*v*ds(6)",
             exact = (x, y, z) -> sin3(x, y, z), tol = 1e-2, rate = false),

            # 3-D Neumann via a boundary measure. u = x is linear, so it is in
            # the FE space exactly and the error is solver tolerance, not
            # discretisation — which makes this a sharp check on the 3-D face
            # metric (det J_s and the outward normal on a hex face).
            (name = "ds_neumann_3d", dim = 3, meshkind = MESH_HEX, nel = 4, order = 2,
             setup = u -> begin
                 boundary(u, 1, BC_DIRICHLET, 0.0)      # x = 0
                 coefficient("h", 1.0)                  # du/dn = 1 on x = 1
             end,
             form = "-grad(u)*grad(v) + h*v*ds(2)",
             exact = (x, y, z) -> x, tol = 1e-8, rate = false),

            # Nitsche (weak Dirichlet) in 3-D — the physical face gradient.
            # Both the consistency term (grad of the TRIAL function) and the
            # adjoint-consistency term (grad of the TEST function) live on the
            # boundary, so this is the only case that exercises
            # `grad_phys_face_bid_<b>` at all. u is shifted in x so that both
            # u and du/dn are non-zero on the Nitsche face; a wrong face
            # gradient shows up immediately rather than cancelling.
            # Checked by CONVERGENCE RATE, not just absolute error: a wrong
            # physical face gradient makes Nitsche inconsistent, which collapses
            # the rate while the coarse-mesh error can still look plausible.
            # gamma ~ C p^2/h is sized for the FINE mesh so it stays coercive
            # at both resolutions (setup does not see `nel`).
            (name = "nitsche_3d", dim = 3, meshkind = MESH_HEX, nel = 3, order = 2,
             setup = u -> begin
                 nit(x, y, z) = sin(pi*(x + 0.25)) * sin1(y) * sin1(z)
                 for b in 2:6
                     boundary(u, b, BC_DIRICHLET, (x, y, z, t) -> nit(x, y, z))
                 end
                 coefficient("f", (x, y, z, t) -> -3pi^2 * nit(x, y, z))
                 coefficient("g", (x, y, z, t) -> nit(x, y, z))
                 coefficient("gam", 40.0 * 4 * 8)
             end,
             form = "-grad(u)*grad(v) - f*v" *
                    " + dot(grad(u), normal)*v*ds(1)" *
                    " + u*dot(grad(v), normal)*ds(1)" *
                    " - g*dot(grad(v), normal)*ds(1)" *
                    " - gam*u*v*ds(1) + gam*g*v*ds(1)",
             exact = (x, y, z) -> sin(pi*(x + 0.25)) * sin(pi*y) * sin(pi*z),
             tol = 1e-2, rate = true),

            # --- periodic meshes (one DOF per identified node pair) --------
            # Fully periodic, no Dirichlet anywhere: the reaction term fixes
            # the constant.
            (name = "periodic_1d", dim = 1, meshkind = MESH_LINE, nel = 6, order = 3, periodic = :x,
             setup = u -> coefficient("f", (x, y, z, t) -> (4pi^2 + 1) * sin(2pi*x)),
             form = "-grad(u)*grad(v) - u*v + f*v",
             exact = (x, y, z) -> sin(2pi*x), tol = 1e-4, rate = false),

            # x-periodic with Robin (du/dn + u = g) on the y walls via a bare
            # `ds`, which must cover only the walls that are still boundaries.
            (name = "periodic_robin_2d", dim = 2, meshkind = MESH_QUAD, nel = 4, order = 3, periodic = :x,
             setup = u -> begin
                 coefficient("f", (x, y, z, t) -> sin(2pi*x) * (2 - 4pi^2 * (1 + y^2)))
                 coefficient("g", (x, y, z, t) -> sin(2pi*x) * (1 + 2y + y^2))
             end,
             form = "-grad(u)*grad(v) - f*v - u*v*ds + g*v*ds",
             exact = (x, y, z) -> sin(2pi*x) * (1 + y^2), tol = 1e-3, rate = true),

            # Periodic in x and y (edge nodes shared by both pairs), Dirichlet
            # on the z walls by name.
            (name = "periodic_3d", dim = 3, meshkind = MESH_HEX, nel = 4, order = 2, periodic = (:x, :y),
             setup = u -> begin
                 boundary(u, :zmin, BC_DIRICHLET, 0.0); boundary(u, :zmax, BC_DIRICHLET, 0.0)
                 coefficient("f", (x, y, z, t) -> -9pi^2 * sin(2pi*x) * cos(2pi*y) * sin(pi*z))
             end,
             form = "-grad(u)*grad(v) - f*v",
             exact = (x, y, z) -> sin(2pi*x) * cos(2pi*y) * sin(pi*z), tol = 5e-2, rate = false),

            # --- nonlinear in 3-D: Newton against hex geometry, a
            #     combination no example or other test exercises --------
            (name = "nl_poisson_3d", dim = 3, meshkind = MESH_HEX, nel = 3, order = 2,
             newton = nonlinear_solver(rtol = 1e-12, max_iter = 20),
             setup = u -> begin
                 dirichlet_all!(u, 6)
                 coefficient("f", (x, y, z, t) ->
                     3pi^2 * sin3(x, y, z) + sin3(x, y, z)^3)
             end,
             form = "grad(u)*grad(v) + u*u*u*v - f*v",
             exact = (x, y, z) -> sin3(x, y, z), tol = 1e-2, rate = false),

            # --- nonlinear, with a coefficient inside the nonlinear factor
            (name = "sin_kappa_2d", dim = 2, meshkind = MESH_QUAD, nel = 12, order = 2,
             newton = nonlinear_solver(rtol = 1e-12, max_iter = 12),
             setup = u -> begin
                 dirichlet_all!(u, 4)
                 coefficient("κ", 0.5)
                 coefficient("f", (x, y, z, t) ->
                     2pi^2 * sin2(x, y) + sin(0.5 * sin2(x, y)))
             end,
             form = "grad(u)*grad(v) + sin(κ*u)*v - f*v",
             exact = (x, y, z) -> sin2(x, y), tol = 1e-5, rate = false),

            # --- nonlinear vector unknown: coupled Jacobian blocks, Dirichlet
            #     per component, a nonlinear `ds` term reading another
            #     component's gradient. u1 is in the FE space, so its face
            #     gradient is exact and the rate check sees u2 alone.
            #       -Δu1 + u1 u2 = f1,  -Δu2 + u2³ = f2
            #       u1 = 0 on ∂Ω; u2 given on x = 0; on x = 1
            #       du2/dn = g − u2² − u2·∂u1/∂x; du2/dn = h on y = 1; free on y = 0
            (name = "nl_vector_ds_2d", dim = 2, meshkind = MESH_QUAD, nel = 6, order = 2,
             vector = true, newton = nonlinear_solver(rtol = 1e-12, max_iter = 20),
             setup = u -> begin
                 for b in 1:4; boundary(u[1], b, BC_DIRICHLET, 0.0); end
                 boundary(u[2], 1, BC_DIRICHLET, (x, y, z, t) -> (1 + x) * cos(pi*y/3))
                 p(x, y) = x*(1 - x)*y*(1 - y); q(x, y) = (1 + x) * cos(pi*y/3)
                 coefficient("f", [(x, y, z, t) -> 2y*(1 - y) + 2x*(1 - x) + p(x, y)*q(x, y),
                                   (x, y, z, t) -> (pi^2/9)*q(x, y) + q(x, y)^3])
                 coefficient("g", (x, y, z, t) -> (c = cos(pi*y/3); c + 4c^2 - 2c*y*(1 - y)))
                 coefficient("h", (x, y, z, t) -> -(1 + x) * (pi/3) * sin(pi/3))
             end,
             form = "grad(u)*grad(v) + u[1]*u[2]*v[1] + u[2]*u[2]*u[2]*v[2] - dot(f, v)" *
                    " + u[2]*u[2]*v[2]*ds(2) + u[2]*grad(u)[1,1]*v[2]*ds(2) - g*v[2]*ds(2)" *
                    " - h*v[2]*ds(4)",
             exact = (x, y, z) -> (x*(1 - x)*y*(1 - y), (1 + x) * cos(pi*y/3)),
             tol = 3e-5, rate = true),
        ]

        for c in cases
            err = run_mms(c, c.nel)
            @test err < c.tol
            if c.rate
                err2 = run_mms(c, 2 * c.nel)
                r = log2(err / err2)
                @info "MMS order" case=c.name coarse=err fine=err2 rate=r
                @test r > c.order + 0.5
            else
                @info "MMS error" case=c.name err
            end
        end

        # The table above runs on `:default` (direct LU), which is indifferent
        # to the operator's sign and needs no preconditioner. Most of these
        # forms are written `-grad(u)*grad(v) - f*v`, i.e. NEGATIVE definite,
        # so the iterative path — CG plus a Jacobi preconditioner built from
        # the assembled diagonal — is a genuinely different code path and used
        # to fail outright on exactly these problems. Sweep a representative
        # few rather than the whole table: 1-D/2-D/3-D, linear and nonlinear.
        # BiCGSTAB(ℓ) is Finch's own on the Julia target (`__finch_bicgstabl`).
        sweep_names = ("poisson_1d", "poisson_2d", "poisson_3d")
        for c in cases
            c.name in sweep_names || continue
            errs = [run_mms(c, c.nel; solver = alg, tag = "_$(alg)") for alg in (:cg, :bicgstab, :bicgstabl)]
            @info "MMS iterative (CG, BiCGSTAB, BiCGSTAB(4))" case=c.name errs
            @test all(<(c.tol), errs)
        end
    end

    @testset "form compiler: integrands, Jacobian, time levels, errors" begin
        # A weak form becomes, per measure, the coefficients f0 (of v) and f1
        # (of ∂v) — checked here numerically at fixed slot values — and its
        # Jacobian the derivatives of those in the unknown's slots.
        ctx = init_finch("forms"; verbose = false)
        domain(2); mesh(MESH_QUAD; elsperdim = 2); function_space(order = 1)
        u = variable("u"); T = variable("T"); w = variable("w"; kind = VAR_VECTOR)
        test_symbol("v")
        coefficient("k", 2.0); coefficient("f", (x, y, z, t) -> x + t)
        coefficient("bv", [1.0, 3.0]); coefficient("lambda", 0.5); coefficient("mu", 0.4)
        S(kind, name, c = 1, d = 0; dt = 0, level = 0) = Finch.slot_var(Finch.Slot(kind, name, c, d, dt, level))
        at = Dict(S(:var, :u) => 0.3, S(:var, :u, 1, 1) => 0.7, S(:var, :u, 1, 2) => -0.2,
                  S(:var, :T) => 1.5, S(:coord, :x, 1) => 0.25, S(:coord, :y, 2) => 0.5,
                  S(:time, :t) => 0.1, S(:var, :u; dt = 1) => 2.0)
        num(e) = Float64(eval(Finch._sym_to_body(Finch._subst(e, at))))
        I(form, var = u) = only(Finch.parse_weak_form(ctx, var, form).integrals)
        f0(form, var = u) = num.(I(form, var).f0)
        f1(form, var = u) = num.(I(form, var).f1)
        linear(form) = all(en -> Finch._when(en.coef, :u) !== :iter, Finch.jacobian_entries(I(form), :u))
        ux, uy = 0.7, -0.2
        for (form, F0, F1, lin) in (
                ("-k*grad(u)*grad(v) - f*v",          [-0.35], [-2ux -2uy],               true),
                ("(1 + u*u)*grad(u)*grad(v)",         [0.0],   1.09 .* [ux uy],           false),
                ("sin(k)*v + T*u*v",                  [sin(2) + 0.45], [0.0 0.0],         true),
                ("(1 + u*u)*Dt(u)*v",                 [1.09 * 2.0], [0.0 0.0],            false),
                ("u*v - u*v + 3*v",                   [3.0],   [0.0 0.0],                 true),
                ("dot(bv, grad(u))*v",                [ux + 3uy], [0.0 0.0],              true),
                ("grad(k*u)*grad(v) + grad(f)*grad(v)", [0.0], [2ux + 1  2uy],            true),
                ("grad(u)[1]*grad(v)[1] + u^2/2*v",   [0.045], [ux 0.0],                  false),
                ("ifelse(u > 0, u, 0)*v",             [0.3],   [0.0 0.0],                 false))
            @test f0(form) ≈ F0 && f1(form) ≈ F1 && linear(form) == lin
        end
        # Jacobian of (1+u²)∇u·∇v: ∂f1_k/∂u = 2u u_k and ∂f1_k/∂u_k = 1+u².
        J = sort([(e.tk, e.trk, num(e.coef)) for e in Finch.jacobian_entries(I("(1 + u*u)*grad(u)*grad(v)"), :u)])
        @test [j[1:2] for j in J] == [(1, 0), (1, 1), (2, 0), (2, 2)] &&
              last.(J) ≈ [0.6ux, 1.09, 0.6uy, 1.09]
        # Vectors: σ(w):∇v couples components (off-diagonal blocks), and
        # indexing spells the same form.
        σ = "(lambda*trace(grad(w))*eye(2) + mu*(grad(w) + transpose(grad(w))))*grad(v)"
        @test any(e -> e.c != e.trc, Finch.jacobian_entries(I(σ, w), :w))
        same(a, b) = all(isequal.(I(a, w).f1, I(b, w).f1))
        @test same("inner(grad(w), grad(v))", "grad(w)*grad(v)") &&
              same("grad(w)*grad(v)", join(("grad(w)[$c,$d]*grad(v)[$c,$d]" for c in 1:2, d in 1:2), " + "))
        # Measures stay apart, even with equal integrands.
        weak = Finch.parse_weak_form(ctx, u, "u*v - u*v*ds(2) + f*v*ds(3)")
        @test [string(J.measure) for J in weak.integrals] == ["dx", "ds(2)", "ds(3)"]
        # Errors are typed and point at the term.
        for bad in ("(v + 1)*(u + v)", "u*v + u", "v*v", "lap(v)*u", "Dt(Dt(u))*v",
                    "jump(u)*v", "u*v*ds(1)*ds(2)", "normal[1]*v", "foo(u)*v",
                    "lap(grad(u)[1])*v", "old(v)*u", "grad(u)[3]*v", "grad(u)*v",
                    "dot(grad(u, u), grad(v))", "old()*v", "eye(2, 3)[1, 1]*u*v",
                    "dot(u)*v", "trace(grad(u), u)*v")
            @test_throws Finch.ParserError Finch.parse_weak_form(ctx, u, bad)
        end
        @test_throws ErrorException Finch.parse_weak_form(ctx, u, "u*v*ds(99)")

        # Time levels: backward Euler via Dt equals the hand-written step, which
        # every scheme leaves as written. Forward Euler moves the new level of u
        # to the old one, while old(u) stays the start of the step (with a warning).
        time_interval(1.0)
        step(form) = only(Finch.discretize_in_time(ctx, Finch.parse_weak_form(ctx, u, form)).integrals)
        at[S(:var, :u; level = 1)] = 0.1; at[S(:var, :u, 1, 1; level = 1)] = 0.5
        at[S(:var, :u, 1, 2; level = 1)] = 0.0
        hand = "(u - old(u))*v/dt + (1 + u*u)*grad(u)*grad(v) - f*v"
        steps = map((STEP_EULER_IMPLICIT, STEP_CRANK_NICOLSON, STEP_EULER_EXPLICIT)) do st
            time_stepper(st; dt = 0.25)
            num.(step(hand).f0), num.(step(hand).f1)
        end
        time_stepper(STEP_EULER_IMPLICIT; dt = 0.25)
        a = step("Dt(u)*v + (1 + u*u)*grad(u)*grad(v) - f*v")
        @test allequal(steps) && num.(a.f0) ≈ steps[1][1] ≈ [(0.3 - 0.1) / 0.25 - 0.35] &&
              num.(a.f1) ≈ steps[1][2]
        @test num(only(step("old(f)*v").f0)) ≈ 0.25 + 0.1 - 0.25        # f at t − dt
        time_stepper(STEP_EULER_EXPLICIT; dt = 0.25)
        @test num.(step("Dt(u)*v + grad(u)*grad(v)").f1) ≈ [0.5 0.0]   # ∇u at the old level
        @test (@test_logs (:warn, r"both Dt") num(only(step("Dt(u)*v + u*old(u)*v").f0))) ≈
              (0.3 - 0.1) / 0.25 + 0.1 * 0.1

        # The cell size hK: (element volume)^(1/dim), in volume and face terms.
        ctxh = init_finch("forms_h"; verbose = false)
        domain(2); mesh(MESH_QUAD; elsperdim = (4, 8)); function_space(order = 2)
        uh = variable("u"); test_symbol("v")
        weak_form(uh, "u*v - hK*hK*v + (u - hK*hK)*v*ds(1)")
        solve(uh); Finch.run_emitted_julia!(ctxh.target, uh)
        @test all(x -> isapprox(x, 1/32; atol = 1e-14), uh.values)
        # Second derivatives of order-1 elements: a warning, and codegen goes on.
        ctx1 = init_finch("forms_p1"; verbose = false)
        domain(1); mesh(MESH_LINE; elsperdim = 2); function_space(order = 1)
        u1 = variable("u"); test_symbol("v")
        @test_logs (:warn, r"order-1 elements") match_mode = :any Finch.build_fem_ir(ctx1,
            weak_form(u1, "u*v + 0.1*lap(u)*v - v"))
    end

    @testset "Coefficient chaining" begin
        ctx = init_finch("coef_chain")

        # Chain substitution is checked at the AST level — that's what
        # codegen consumes. We materialise a callable per chained coef
        # via `Core.eval` in this test only; runtime Finch does not.
        eval_chain(body, x, y, z, t) = Base.invokelatest(
            Core.eval(Main,
                      Expr(:function,
                           Expr(:call, gensym(:test_cf), :x, :y, :z, :t),
                           Expr(:block, body))),
            x, y, z, t)

        # A function of only constants traces to a constant and folds.
        coefficient("a", 2.0)
        coefficient("b", 3.0)
        c = coefficient("c", (x, y, z, t) -> 2.0 * 3.0)
        @test c.is_constant
        @test c.constant_value[1] == 6.0

        # Chaining is plain composition — the trace inlines the callee.
        base_f(x, y, z, t) = sin(pi*x)
        coefficient("base", base_f)
        coefficient("scaled", (x, y, z, t) -> 2 * base_f(x, y, z, t) + 1)
        scaled_body = ctx.problem.coefficients[:scaled].body_expr[1]
        @test isapprox(eval_chain(scaled_body, 0.5, 0.0, 0.0, 0.0), 3.0; atol = 1e-12)
        @test isapprox(eval_chain(scaled_body, 0.0, 0.0, 0.0, 0.0), 1.0; atol = 1e-12)

        # Triple chain: alpha → amp → f
        alpha_f(x, y, z, t) = -2*pi*pi
        amp_f(x, y, z, t)   = alpha_f(x, y, z, t) * sin(pi*x)
        coefficient("f", (x, y, z, t) -> amp_f(x, y, z, t) * sin(pi*y))
        f_body = ctx.problem.coefficients[:f].body_expr[1]
        # f(0.5, 0.5) = -2π² · sin(π/2) · sin(π/2) = -2π²
        @test isapprox(eval_chain(f_body, 0.5, 0.5, 0.0, 0.0), -2*pi*pi; atol = 1e-12)

        # ifelse branches trace; real `if` errors with a fix-it message.
        coefficient("k_disc", (x, y, z, t) -> ifelse(x < 0.5, 1.0, 10.0))
        k_body = ctx.problem.coefficients[:k_disc].body_expr[1]
        @test eval_chain(k_body, 0.25, 0.0, 0.0, 0.0) == 1.0
        @test eval_chain(k_body, 0.75, 0.0, 0.0, 0.0) == 10.0
        @test_throws ErrorException coefficient("bad", (x, y, z, t) -> x > 0 ? 1.0 : 2.0)

        # Exact time-dependence detection from the traced body.
        coefficient("td", (x, y, z, t) -> exp(-t) * sin(pi*x))
        @test ctx.problem.coefficients[:td].time_dependent
        coefficient("ti", (x, y, z, t) -> sin(pi*x))
        @test !ctx.problem.coefficients[:ti].time_dependent

        # Name guard: reserved names, and a name is declared once, in any order
        taken(f) = try f(); false; catch; true; end
        @test all(n -> taken(() -> coefficient(n, 1.0)) && taken(() -> variable(n)) &&
                       taken(() -> test_symbol(n)),
                  ("x", "t", "dt", "pi", "hK", "normal", "dx", "ds"))
        variable("p")
        @test taken(() -> test_symbol("td")) && taken(() -> test_symbol("p")) &&
              taken(() -> coefficient("td", 2.0)) && taken(() -> variable("td")) &&
              taken(() -> variable("p")) && taken(() -> coefficient("p", 1.0))
        test_symbol("w")
        @test taken(() -> coefficient("w", 1.0)) && taken(() -> variable("w")) &&
              taken(() -> test_symbol("w")) && taken(() -> test_symbol("w2"))
    end

    @testset "periodic meshes: DOF identification, errors, output" begin
        function grid_of(kind, per; n = 4, p = 2)
            ctx = init_finch("periodic_grid"; verbose = false)
            mesh(kind; elsperdim = n, periodic = per); function_space(order = p)
            return ctx.grid
        end
        # (kind, periodic, DOFs, boundary-node counts) at 4 elements, order 2: a
        # periodic direction loses one node layer, its boundaries become interior,
        # and every other boundary keeps one copy of each seam node.
        cases = [(MESH_LINE, :x, 8, [0, 0]),
                 (MESH_QUAD, :x, 8 * 9, [0, 0, 8, 8]),
                 (MESH_QUAD, (:x, :y), 64, [0, 0, 0, 0]),
                 (MESH_HEX, (:x, :y), 8 * 8 * 9, [0, 0, 0, 0, 64, 64]),
                 (MESH_HEX, (:x, :y, :z), 512, zeros(Int, 6))]
        bad = filter(cases) do (kind, per, ndof, nb)
            g = grid_of(kind, per)
            !(g.nnodes == ndof && length.(g.bdry_nodes) == nb &&
              all(isempty, g.bdry_face_list[nb .== 0]) && sort(unique(g.loc2glb)) == 1:ndof)
        end
        @test isempty(bad)

        g = grid_of(MESH_QUAD, :x; p = 1)
        u = variable("u"); test_symbol("v")
        @test_throws ErrorException boundary(u, :xmin, BC_DIRICHLET, 0.0)
        @test_throws Finch.ParserError weak_form(u, "grad(u)*grad(v) + u*v*ds(xmax)")
        @test_throws ErrorException mesh(MESH_QUAD; elsperdim = 4, periodic = :xmin => :ymax)
        # Output is built on the geometric nodes: no cell wraps across the seam.
        pts, cells, pf = Finch._vtk_geometry(g, Finch.current_context().refels[1], :sub_cells)
        @test maximum(c -> -(reverse(extrema(pts[1, c.connectivity]))...), cells) < 0.3 &&
              maximum(pf) == g.nnodes
    end

    @testset "Gmsh meshes: formats, boundaries, orientation, skewed cells" begin
        # A trapezoid of transfinite quads (bilinear maps with a full Jacobian),
        # its curve loop clockwise so Gmsh meshes it clockwise; one group named
        # with a space, one unnamed, one curve in none.
        dir = mktempdir()
        geo(recombine) = (path = joinpath(dir, recombine ? "quad.geo" : "tri.geo"); write(path, """
            Point(1) = {0, 0, 0}; Point(2) = {1, 0, 0}; Point(3) = {0.8, 1, 0}; Point(4) = {0.1, 0.9, 0};
            Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
            Curve Loop(1) = {-4, -3, -2, -1};
            Plane Surface(1) = {1};
            Transfinite Curve{1:4} = 4; Transfinite Surface{1};
            $(recombine ? "Recombine Surface{1};" : "")
            Physical Curve("Bottom Wall", 7) = {1};
            Physical Curve(9) = {2, 3};
            Physical Surface("domain") = {1};
            """); path)
        quad = geo(true)
        gmsh = Finch.gmsh
        gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(quad); gmsh.model.mesh.generate(2)
        files = map((("v2", 2.2, 0), ("v4", 4.1, 0), ("v4_binary", 4.1, 1))) do (name, version, binary)
            gmsh.option.setNumber("Mesh.MshFileVersion", version); gmsh.option.setNumber("Mesh.Binary", binary)
            gmsh.write(joinpath(dir, name * ".msh"))
            joinpath(dir, name * ".msh")
        end
        gmsh.finalize()

        # The same mesh from MSH 2 / 4 / 4 binary and from the .geo itself.
        reads = [@test_logs((:warn, r":untagged"), Finch.read_gmsh(f)) for f in (files..., quad)]
        m, info = reads[1]
        faces(a) = [(f.element, f.local_face) for fs in a.bdry_faces for f in fs]
        @test all(r -> r[1].nodes ≈ m.nodes && r[1].elements == m.elements &&
                       r[1].bdry_tags == m.bdry_tags && faces(r[1]) == faces(m), reads)
        @test (m.elem_kind[1], m.nel, info.flipped, info.untagged) == (MESH_QUAD, 9, 9, 3)
        @test (m.bdry_tags, m.bdry_names) == ([7, 9, -1], [:Bottom_Wall, :tag9, :untagged])
        @test_throws ErrorException mesh(files[1]; periodic = :x)

        # u = x + 2y is in the space on skewed quads and on triangles: Dirichlet
        # by tag and by name, the flux by tag through the face normals.
        for path in (files[3], geo(false))
            ctx = init_finch("gmsh_linear"; verbose = false)
            @test_logs (:warn, r":untagged") mesh(path)
            function_space(order = 2)
            u = variable("u"); test_symbol("v")
            boundary(u, 7, BC_DIRICHLET, (x, y, z, t) -> x + 2y)
            boundary(u, :untagged, BC_DIRICHLET, (x, y, z, t) -> x + 2y)
            coefficient("q", [1.0, 2.0])
            weak_form(u, "grad(u)*grad(v) - dot(q, normal)*v*ds(9)")
            solve(u); Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid
            @test maximum(n -> abs(u.values[1, n] - g.nodes[1, n] - 2g.nodes[2, n]), 1:g.nnodes) < 1e-10
        end
    end

    @testset "1D refel sanity" begin
        r = Finch.build_line_refel(3)
        @test r.Np == 4
        @test r.Nq == 4
        @test isapprox(sum(r.qweights), 2.0; atol = 1e-12)
        @test all(q -> isapprox(sum(r.Q[q, :]), 1.0; atol = 1e-12), 1:r.Nq)
    end

    @testset "VTK output (1-D line; tet sub-cells)" begin
        ctx = init_finch("vtk_test")
        domain(1); mesh(MESH_LINE; elsperdim = 8); function_space(order = 2)
        u = variable("u")
        u.values .= [sin(pi*ctx.grid.nodes[1, n]) for c in 1:1, n in 1:ctx.grid.nnodes]

        path = joinpath(mktempdir(), "vtk_smoke")
        files = output_values(u, path; format = OUT_VTK)
        @test length(files) >= 1
        for f in files
            @test isfile(f)
            @test filesize(f) > 0
            head = read(f, String)
            @test occursin("<VTKFile", head)
            @test occursin("UnstructuredGrid", head)
        end
        # An order-3 tet splits into 27 positive sub-tets over its 20 nodes.
        ctx = init_finch("vtk_tet"); mesh(MESH_TET; elsperdim = 1); function_space(order = 3)
        pts, cells, _ = Finch._vtk_geometry(ctx.grid, ctx.refels[1], :sub_cells)
        vol(c) = (P = pts[:, c.connectivity]; det(hcat(P[:, 2] - P[:, 1], P[:, 3] - P[:, 1], P[:, 4] - P[:, 1])) / 6)
        @test length(cells) == 6 * 27 && all(c -> vol(c) > 0, cells) && sum(vol, cells) ≈ 1
    end

    @testset "Disk export round-trip (mesh + grid + refel)" begin
        ctx = init_finch("export_rt")
        domain(2); mesh(MESH_QUAD; elsperdim = 6, periodic = :x); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        boundary(u, :ymin, BC_DIRICHLET, 0.0); boundary(u, :ymax, BC_DIRICHLET, 0.0)
        coefficient("f", (x, y, z, t) -> -2*pi*pi*sin(pi*x)*sin(pi*y))
        weak_form(u, "-grad(u)*grad(v) - f*v")
        dir = mktempdir()
        Finch.export_mesh_data(ctx, dir)
        @test isfile(joinpath(dir, "manifest.json"))
        manifest, mesh2, grid2, refels2 = Finch.load_finch_data(dir)
        @test manifest["dim"] == 2
        @test mesh2.nodes == ctx.mesh.nodes
        @test mesh2.elements == ctx.mesh.elements
        @test grid2.loc2glb == ctx.grid.loc2glb
        @test grid2.nodes == ctx.grid.nodes
        @test grid2.bdry_nodes == ctx.grid.bdry_nodes
        @test (grid2.geo_nodes, grid2.loc2geo, grid2.geo2dof) ==
              (ctx.grid.geo_nodes, ctx.grid.loc2geo, ctx.grid.geo2dof)
        @test refels2[1].Q == ctx.refels[1].Q
        @test refels2[1].Qr == ctx.refels[1].Qr
        @test refels2[1].face_normal_ref == ctx.refels[1].face_normal_ref
    end

    @testset "code-target surface" begin
        # Exactly two targets ship — pin both directions so neither a
        # resurrection nor a deletion goes unnoticed.
        @test !isdefined(Finch, :CppTarget)
        @test !isdefined(Finch, :MATLABTarget)
        @test isdefined(Finch, :JuliaCPUTarget)
        @test isdefined(Finch, :MLIRTarget)
    end


    @testset "IR interpreter matches the Julia backend" begin
        # The reference interpreter (ir/interpret.jl) runs a lowered program —
        # every node's semantics written once, dense operators — and must
        # reproduce what the Julia backend's emitted code computes: static
        # with `ds` terms, vector with per-component Dirichlet, time stepping
        # with a t-dependent BC, and Newton.
        function agree(setup!)
            ctx = init_finch("interp"; verbose = false, linear = :lu,
                             nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20))
            u = setup!()
            prog = Finch.lower_fem_to_linalg(Finch.build_fem_ir(ctx, ctx.problem.weak_forms[u.name]), ctx)
            ui = reshape(Finch.interpret(prog, ctx)[:u_curr], ctx.grid.nnodes, u.components)'
            solve(u); Finch.run_emitted_julia!(ctx.target, u)
            return maximum(abs.(ui .- u.values))
        end
        cases = [
            () -> (domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 2);
                   u = variable("u"); test_symbol("v");
                   boundary(u, :xmin, BC_DIRICHLET, (x, y, z, t) -> sin(y));
                   boundary(u, :xmax, BC_DIRICHLET, 0.0);
                   coefficient("f", (x, y, z, t) -> x * y);
                   weak_form(u, "grad(u)*grad(v) - f*v + 2*u*v*ds(ymax) - 0.5*v*ds(ymin)"); u),
            () -> (domain(2); mesh(MESH_QUAD; elsperdim = 3); function_space(order = 2);
                   u = variable("u"; kind = VAR_VECTOR); test_symbol("v");
                   boundary(u[1], :xmin, BC_DIRICHLET, 0.0);
                   boundary(u[2], :ymin, BC_DIRICHLET, (x, y, z, t) -> x);
                   boundary(u, :xmax, BC_DIRICHLET, [0.1, 0.0]);
                   coefficient("fv", [1.0, (x, y, z, t) -> x]);
                   weak_form(u, "inner(grad(u), grad(v)) + 0.5*trace(grad(u))*trace(grad(v)) - dot(fv, v)"); u),
            () -> (domain(1); mesh(MESH_LINE; elsperdim = 8); function_space(order = 2);
                   u = variable("u"); test_symbol("v");
                   boundary(u, 1, BC_DIRICHLET, (x, y, z, t) -> exp(-t));
                   boundary(u, 2, BC_DIRICHLET, 0.0);
                   initial(u, (x, y, z, t) -> sin(pi * x));
                   coefficient("kappa", (x, y, z, t) -> 1 + 0.5 * t);
                   coefficient("f", (x, y, z, t) -> sin(pi * x));
                   time_interval(0.05); time_stepper(STEP_EULER_IMPLICIT; dt = 0.01);
                   weak_form(u, "Dt(u)*v + kappa*grad(u)*grad(v) - f*v"); u),
            () -> (domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 2);
                   u = variable("u"); test_symbol("v");
                   for b in 1:4; boundary(u, b, BC_DIRICHLET, (x, y, z, t) -> 1 + x); end;
                   weak_form(u, "(1 + u*u)*grad(u)*grad(v) - v"); u),
        ]
        @test all(agree(c) < 1e-12 for c in cases)
    end

    @testset "JuliaCPUTarget emits uniform standalone project" begin
        # `solve()` for JuliaCPUTarget is pure-emit. The emitted project
        # uses Finch's environment directly (no per-project Project.toml).
        # `Finch.run_emitted_julia!(ctx.target, u)` runs main.jl in a
        # fresh Module and populates `u.values` from `results/`.
        out = mktempdir()
        ctx = init_finch("julia_proj_smoke";
                         target = JuliaCPUTarget(out_dir = out, func_name = "poisson"))
        domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        for bid in 1:4; boundary(u, bid, BC_DIRICHLET, 0.0); end
        coefficient("f", (x, y, z, t) -> -2*pi^2*sin(pi*x)*sin(pi*y))
        weak_form(u, "-grad(u)*grad(v) - f*v")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        @test size(u.values) == (1, ctx.grid.nnodes)
        # Uniform project layout emitted; no per-project Project.toml (the
        # project uses Finch's environment).
        layout = ["manifest.json", "build.sh", "run.sh", "main.jl", "src/poisson.jl",
                  "src/preamble.jl", "helpers/loader.jl", "data/manifest.json",
                  "results/u_step0.bin", "results/manifest.json"]
        @test filter(f -> !isfile(joinpath(out, f)), layout) == String[] &&
              !isfile(joinpath(out, "Project.toml"))

        # Preamble has real Julia source: each scalar function takes the
        # slots it reads — the source term its coordinates, a Dirichlet value
        # nothing. Coordinates are read at the call sites.
        preamble = read(joinpath(out, "src", "preamble.jl"), String)
        @test occursin("function pw_1(x, y)", preamble)
        @test occursin("function pw_dirichlet_1_1()", preamble)
        @test !occursin("grid_nodes", preamble)
        # Kernel file holds the phase functions + solver callable.
        asm = read(joinpath(out, "src", "poisson.jl"), String)
        @test occursin("function assemble(", asm)
        @test occursin("function solve_A_op(", asm)
        # Every generated function carries its comment.
        @test occursin("# pw_1 = ", preamble) && occursin("# assemble: weak form of u", asm) &&
              occursin("# solve_A_op: solves A_op x = b for u", asm)
        # main.jl wires the pieces together. No invokelatest now — the
        # included sources are visible directly in the fresh module's scope.
        main_src = read(joinpath(out, "main.jl"), String)
        @test occursin("include(joinpath(@__DIR__, \"helpers\", \"loader.jl\"))", main_src)
        @test occursin("include(joinpath(@__DIR__, \"src\", \"preamble.jl\"))", main_src)
        @test occursin("u_curr = assemble(", main_src)
        # run.sh + build.sh wire to FINCH_PROJECT.
        run_sh = read(joinpath(out, "run.sh"), String)
        @test occursin("FINCH_PROJECT", run_sh)
        @test occursin("finch_export", run_sh)

        # Top-level manifest matches schema.
        top = JSON.parsefile(joinpath(out, "manifest.json"))
        @test top["problem"] == "poisson"
        @test top["target"]  == "julia"
        @test top["dim"]     == 2
        @test top["paths"]["main"] == "main.jl"

        # Re-emitting into the same directory must not hand back the previous
        # run's results.
        ctx2 = init_finch("julia_proj_reuse";
                          target = JuliaCPUTarget(out_dir = out, func_name = "poisson"))
        domain(2); mesh(MESH_QUAD; elsperdim = 6); function_space(order = 1)
        u2 = variable("u"); test_symbol("v")
        for bid in 1:4; boundary(u2, bid, BC_DIRICHLET, 0.0); end
        coefficient("f", 1.0); weak_form(u2, "-grad(u)*grad(v) + f*v")
        solve(u2); Finch.run_emitted_julia!(ctx2.target, u2)
        @test size(u2.values) == (1, ctx2.grid.nnodes)
    end

    @testset "finch_export round-trip (Julia → dump → VTU)" begin
        # End-to-end: emit project, exporter consumes the dump, produces
        # a .vtu the user can open in ParaView.
        out = mktempdir()
        ctx = init_finch("export_rt";
                         target = JuliaCPUTarget(out_dir = out, func_name = "poisson"))
        domain(1); mesh(MESH_LINE; elsperdim = 5); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        coefficient("f", (x, y, z, t) -> -pi*pi*sin(pi*x))
        weak_form(u, "-grad(u)*grad(v) - f*v")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        paths = finch_export(out; format = :vtu)
        @test length(paths) >= 1
        @test isfile(joinpath(out, "results", "poisson.vtu"))
    end

    @testset "nonlinear Poisson: Newton + quasi-Newton (Julia backend)" begin
        # −∇·((1+u²)∇u) = f with manufactured u* = sin(πx)sin(πy).
        function run_nl(method; kw...)
            ctx = init_finch("nl_poisson_t"; verbose = false, nonlinear = nonlinear_solver(; method, kw...))
            domain(2); mesh(MESH_QUAD; elsperdim = 12); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            for bid in 1:4; boundary(u, bid, BC_DIRICHLET, 0.0); end
            coefficient("f", (x, y, z, t) -> begin
                sxy = sin(pi*x)*sin(pi*y)
                g2 = pi^2 * (cos(pi*x)^2*sin(pi*y)^2 + sin(pi*x)^2*cos(pi*y)^2)
                (1 + sxy^2) * 2*pi^2 * sxy - 2*sxy*g2
            end)
            weak_form(u, "grad(u)*grad(v) + u*u*grad(u)*grad(v) - f*v")
            solve(u)
            Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid
            maximum(abs(u.values[1, n] - sin(pi*g.nodes[1, n])*sin(pi*g.nodes[2, n]))
                    for n in 1:g.nnodes)
        end
        # Full Newton: tight iteration budget — quadratic convergence
        # means a wrong Jacobian shows up as non-convergence here.
        err_newton = run_nl(NL_NEWTON; rtol = 1e-12, max_iter = 8)
        @info "nonlinear Poisson (Newton) max error" err_newton
        @test err_newton < 1e-5
        # Quasi-Newton with a frozen Jacobian (chord): more iterations,
        # same answer — validates the residual path independently of J.
        err_chord = run_nl(NL_QUASI_NEWTON; rtol = 1e-12, max_iter = 60,
                           jacobian_every = 50)
        @test err_chord < 1e-5
        @test isapprox(err_newton, err_chord; rtol = 1e-3)
    end

    @testset "nonlinear + time stepping (Newton inside backward Euler)" begin
        # The nonlinear TIME-STEPPING IR builders (backward Euler + Newton,
        # forward Euler) have no other coverage in the suite — the other
        # nonlinear tests are all static. Manufactured:  u_t − u_xx + u³ = f
        # on (0,1) with u*(x,t) = e^{−t}·sin(πx), so f is t-dependent too
        # (which also exercises a t-dep coefficient re-evaluated inside the
        # Newton loop). At x = 1 a nonlinear Robin condition du/dn = g − u³
        # replaces Dirichlet: a `ds` term in the Newton residual and Jacobian.
        function run_nl_ts(dt, nsteps; stepper = STEP_EULER_IMPLICIT)
            ctx = init_finch("nl_ts"; verbose = false, nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20))
            domain(1); mesh(MESH_LINE; elsperdim = 20); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            boundary(u, 1, BC_DIRICHLET, 0.0)
            initial(u, (x, y, z, t) -> sin(pi*x))
            time_interval(dt * nsteps); time_stepper(stepper; dt = dt)
            coefficient("f", (x, y, z, t) ->
                -exp(-t)*sin(pi*x) + pi^2*exp(-t)*sin(pi*x) + exp(-3t)*sin(pi*x)^3)
            coefficient("g", (x, y, z, t) -> -pi*exp(-t))
            weak_form(u, "Dt(u)*v + grad(u)*grad(v) + u*u*u*v - f*v" *
                         " + u*u*u*v*ds(2) - g*v*ds(2)")
            solve(u)
            Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid; T = dt * nsteps
            return maximum(abs(u.values[1, n] - exp(-T)*sin(pi*g.nodes[1, n]))
                           for n in 1:g.nnodes)
        end
        e_coarse = run_nl_ts(0.01,  10)
        e_fine   = run_nl_ts(0.005, 20)
        order = log2(e_coarse / e_fine)
        @info "nonlinear BE temporal order" e_coarse e_fine order
        @test e_fine < 1e-3
        # Backward Euler is first order in dt; a Jacobian or residual bug
        # shows up as a lost rate long before it breaks the threshold.
        @test 0.85 < order < 1.15
        # Forward Euler on the same nonlinear problem: no Newton, the spatial
        # residual at u_n, one mass solve (dt under the explicit limit).
        @test run_nl_ts(1e-5, 1000; stepper = STEP_EULER_EXPLICIT) < 1e-5
    end

    @testset "step schedules: staggered fields, update, monitor" begin
        # φ = 1 − x is solved every step; T is heated by |∇φ|² = 1 and cooled
        # through a Robin term on y = 1 whose coefficient is component 2 of a
        # vector field g = (x, 2), so it must match the single-variable problem
        # with source f = 1 and coefficient h = 2 to round-off.
        function heat(staggered::Bool)
            ctx = init_finch("sched"; verbose = false, linear = :lu)
            domain(2); mesh(MESH_QUAD; elsperdim = (8, 2)); function_space(order = 2)
            T = variable("T"); test_symbol("v")
            boundary(T, :xmin, BC_DIRICHLET, 0.0); boundary(T, :xmax, BC_DIRICHLET, 0.0)
            time_interval(0.5); time_stepper(STEP_EULER_IMPLICIT; dt = 0.05)
            staggered || (coefficient("f", 1.0); coefficient("h", 2.0);
                          weak_form(T, "Dt(T)*v + 0.1*grad(T)*grad(v) - f*v + h*T*v*ds(ymax)");
                          solve(T); Finch.run_emitted_julia!(ctx.target, T);
                          return ctx, T.values)
            phi = variable("phi"); Tmax = variable("Tmax"); g = variable("g"; kind = VAR_VECTOR)
            boundary(phi, :xmin, BC_DIRICHLET, 1.0); boundary(phi, :xmax, BC_DIRICHLET, 0.0)
            weak_form(phi, "grad(phi)*grad(v)")
            weak_form(T, "Dt(T)*v + 0.1*grad(T)*grad(v) - dot(grad(phi), grad(phi))*v" *
                         " + g[2]*T*v*ds(ymax)")
            step_schedule(phi, update(g => ("x", "2")), T,
                          update(Tmax => "ifelse(T > Tmax, T, Tmax)"),
                          monitor("power", "dot(grad(phi), grad(phi))"))
            solve(); Finch.run_emitted_julia!(ctx.target, T, phi, Tmax)
            mon = readlines(joinpath(ctx.target.out_dir, "results", "monitors.csv"))
            return ctx, T.values, phi.values, Tmax.values, mon
        end
        _, Tref = heat(false)
        ctx, T, phi, Tmax, mon = heat(true)
        X = ctx.grid.nodes
        @test maximum(abs, T .- Tref) < 1e-10
        # Monitor row 0 is the initial state (φ = 0); every step after reads ∫|∇φ|² = 1.
        @test maximum(abs(phi[1, n] - (1 - X[1, n])) for n in axes(X, 2)) < 1e-10 && Tmax == T &&
              mon[1] == "step,t,power" &&
              all(r -> abs(parse(Float64, split(r, ",")[3]) - 1) < 1e-10, mon[3:end])

        # Vector fields without a time stepper: both update forms, monitors
        # indexing a vector and its gradient, a Newton solve whose nonlinear
        # `ds` term reads a field component, and a Dirichlet value reading a
        # field. The initial guess selects the positive root; a repeated Newton
        # entry continues from the first solve, so one iteration is enough.
        #   w = (2y + 1, x);  −p'' = ∂w1/∂y + ∂w2/∂x = 3,  p(0) = w1 − 2y + 0.5 = 1.5,
        #   p'(1) = −w2·p(1)²  ⇒  p = −1.5x² + a·x + 1.5,  a² + a = 3
        # Boundary monitors: ∫ w1 n1 over x = 1 is 2, ∫ p over y = 0 is 1 + a/2,
        # ∮ w·n = ∫ div w = 0 (bare `ds`); ∫ ∂p/∂n over x = 1 is p'(1) = a − 3.
        ctx = init_finch("sched_vec"; verbose = false, linear = :lu)
        domain(2); mesh(MESH_QUAD; elsperdim = (8, 2)); function_space(order = 2)
        w = variable("w"; kind = VAR_VECTOR); p = variable("p"); test_symbol("v")
        boundary(p, :xmin, BC_DIRICHLET, "w[1] - 2*y + 0.5")
        initial(p, (x, y, z, t) -> 1.5 + 1.3x - 1.5x^2)
        weak_form(p, "grad(p)*grad(v) - (grad(w)[1,2] + grad(w)[2,1])*v + w[2]*p*p*v*ds(xmax)")
        step_schedule(update(w => ("2*y", "x")), update(w[1] => "w[1] + 1"),
                      with(p; nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20)),
                      with(p; nonlinear = nonlinear_solver(max_iter = 1)),
                      monitor("src", "grad(w)[1,2] + grad(w)[2,1]"), monitor("ww", "dot(w, w)"),
                      monitor("bdry", "w[1]*normal[1]*ds(xmax) + p*ds(ymin) + dot(w, normal)*ds"),
                      monitor("flux", "dot(grad(p), normal)*ds(2)"))
        solve(); Finch.run_emitted_julia!(ctx.target, w, p)
        X = ctx.grid.nodes; a = (sqrt(13) - 1) / 2
        mon = parse.(Float64, split(readlines(joinpath(ctx.target.out_dir, "results", "monitors.csv"))[2], ","))
        @test maximum(abs(p.values[1, n] - (a - 1.5X[1, n])*X[1, n] - 1.5) +
                      abs(w.values[1, n] - 2X[2, n] - 1) + abs(w.values[2, n] - X[1, n])
                      for n in axes(X, 2)) < 1e-10 &&
              isapprox(mon[3:6], [3, 14/3, 3 + a/2, a - 3]; atol = 1e-12)

        # Misuse fails at declaration or build time, with a pointer to the fix.
        throws(f) = try f(); false catch; true end
        ctx = init_finch("sched_err"; verbose = false)
        domain(2); mesh(MESH_QUAD; elsperdim = 2); function_space(order = 1)
        a = variable("a"); b = variable("b"); w = variable("w"; kind = VAR_VECTOR); test_symbol("v")
        coefficient("c", [(x, y, z, t) -> x, (x, y, z, t) -> y])
        at_node(e) = Finch.pointwise_value(ctx, e; nodal = true)
        cases = ["solve(a) reads b"      => () -> (weak_form(a, "a*v - b*v"); solve(a)),
                 "reserved name"         => () -> variable("x__y"),
                 "monolithic of one"     => () -> monolithic(a),
                 "listed twice"          => () -> monolithic(a, a),
                 "no max_iter"           => () -> segregated(a, b),
                 "monitor in a group"    => () -> segregated(a, monitor("m", "a"); max_iter = 2),
                 "with no settings"      => () -> with(a),
                 "with around a group"   => () -> with(monolithic(a, b)),
                 "settings on a member"  => () -> monolithic(with(a; linear = :cg), b),
                 "unknown method"        => () -> linear_solver(method = :ilu),
                 "ell below 1"           => () -> linear_solver(ell = 0),
                 "settings of the other kind" => () -> with(a; linear = nonlinear_solver(rtol = 1e-6)),
                 "damping above 1"       => () -> nonlinear_solver(damping = 2),
                 "vector needs a tuple"  => () -> update(w => "x"),
                 "component range"       => () -> update(w[3] => "x"),
                 [e => () -> at_node(e) for e in ("grad(b)[1]", "lap(b)", "div(w)", "hK", "normal[1]",
                                                  "ifelse(x > 0.5, div(w), 0.0)")]...,
                 "normal in a monitor"   => () -> Finch.pointwise_value(ctx, "normal[1]"; nodal = false),
                 "vector-valued monitor" => () -> Finch.pointwise_value(ctx, "grad(w)"; nodal = false)]
        @test filter(c -> !throws(last(c)), cases) == []
        # A coefficient's derivative is exact, so a node can read it; a monitor reads the rest.
        @test at_node("div(c)") == 2 &&
              !throws(() -> Finch.pointwise_value(ctx, "hK*div(w)"; nodal = false))
        # Declaring a weak form or a schedule again replaces it; without a time
        # loop, reading a field solved later gets its initial value; Newton
        # settings on a linear equation do nothing: warnings.
        weak_form(b, "b*v - 2*v"); step_schedule(b, a)
        @test_logs (:warn, r"weak_form\(:b, …\) is declared again") (:warn, r"step_schedule\(…\) is declared again") begin
            weak_form(b, "b*v - v"); step_schedule(a, with(b; nonlinear = nonlinear_solver(rtol = 1e-6)))
        end
        @test ctx.problem.weak_forms[:b].source == "b*v - v"
        @test_logs (:warn, r"later entry solves") (:warn, r"linear in its unknowns") match_mode = :any Finch.build_schedule(ctx)
    end

    @testset "coupled systems: monolithic and segregated" begin
        # A vector w and a scalar s coupled both ways, exact in Q2:
        #   −Δw₁ + s = f₁,  −Δw₂ − w₁ = f₂,  −Δs − w₂ = f₃,
        #   w = (x(1−x) + y, y(1−y) + x),  s = xy.
        # One monolithic solve (s at component offset 2), the same system as one
        # 3-component variable, Gauss–Seidel passes to tolerance (their count in
        # monitors.csv), and overlapping groups over three scalars, (a, b) then
        # (b, c), each with b's Dirichlet values at its own offset. Each solve
        # takes its own settings over the defaults (LU, max_iter 777): the group
        # BiCGSTAB; under segregated w by CG and s by GMRES, then s again by
        # BiCGSTAB.
        exact = ((x, y) -> x * (1 - x) + y, (x, y) -> y * (1 - y) + x, (x, y) -> x * y)
        rows(u, third) = "dot(grad($u[1]), grad(v[1])) + $third*v[1] - f1*v[1] + " *
                         "dot(grad($u[2]), grad(v[2])) - $u[1]*v[2] - f2*v[2]"
        function static(how)
            ctx = init_finch("coupled"; verbose = false, linear = linear_solver(method = :lu, max_iter = 777))
            domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 2)
            test_symbol("v")
            coefficient("f1", (x, y, z, t) -> 2 + x * y)
            coefficient("f2", (x, y, z, t) -> 2 - x * (1 - x) - y)
            coefficient("f3", (x, y, z, t) -> -(y * (1 - y) + x))
            ex(c) = (x, y, z, t) -> exact[c](x, y)
            if how === :vector
                u = variable("u"; kind = VAR_VECTOR, components = 3)
                foreach(k -> foreach(c -> boundary(u[c], k, BC_DIRICHLET, ex(c)), 1:3), 1:4)
                weak_form(u, rows("u", "u[3]") * " + dot(grad(u[3]), grad(v[3])) - u[2]*v[3] - f3*v[3]")
                step_schedule(u); solve(); Finch.run_emitted_julia!(ctx.target, u)
                return ctx, u.values
            elseif how === :overlap
                a, b, c = variable("a"), variable("b"), variable("c")
                foreach(k -> foreach(((f, e),) -> boundary(f, k, BC_DIRICHLET, ex(e)), zip((a, b, c), 1:3)), 1:4)
                weak_form(a, "dot(grad(a), grad(v)) + c*v - f1*v")
                weak_form(b, "dot(grad(b), grad(v)) - a*v - f2*v")
                weak_form(c, "dot(grad(c), grad(v)) - b*v - f3*v")
                step_schedule(segregated(monolithic(a, b), monolithic(b, c); max_iter = 100, tol = 1e-12))
                solve(); Finch.run_emitted_julia!(ctx.target, a, b, c)
                return ctx, [a.values; b.values; c.values]
            end
            w = variable("w"; kind = VAR_VECTOR); s = variable("s")
            foreach(k -> (foreach(c -> boundary(w[c], k, BC_DIRICHLET, ex(c)), 1:2);
                          boundary(s, k, BC_DIRICHLET, ex(3))), 1:4)
            weak_form(w, rows("w", "s"))
            weak_form(s, "dot(grad(s), grad(v)) - w[2]*v - f3*v")
            how === :mono ?
                step_schedule(monolithic(w, s; linear = linear_solver(method = :bicgstabl, ell = 2,
                                                                      tol = 1e-14, max_iter = 2000))) :
                step_schedule(segregated(with(w; linear = linear_solver(method = :cg, tol = 1e-14)),
                                         with(s; linear = linear_solver(method = :gmres, tol = 1e-13));
                                         max_iter = 100, tol = 1e-12),
                              with(s; linear = linear_solver(method = :bicgstab, tol = 1e-14)))
            solve(); Finch.run_emitted_julia!(ctx.target, w, s)
            return ctx, [w.values; s.values]
        end
        # The linear settings each solve was built with.
        settings(ctx) = [(it.name, only(unique(n.shape.config for n in Finch.program_nodes(it.prog)
                                               if n isa Finch.IRAssembleOperator)))
                         for it in Finch.build_schedule(ctx).items if it.kind in (:solve, :step)]
        L = Finch.LinearConfig
        ctx, mono = static(:mono)
        X = ctx.grid.nodes
        @test settings(ctx) == [(:w_s__group, L(method = :bicgstabl, ell = 2, tol = 1e-14, max_iter = 2000))]
        ctx, seg = static(:seg)
        @test settings(ctx) == [(:w, L(method = :cg, tol = 1e-14, max_iter = 777)),
                                (:s, L(method = :gmres, tol = 1e-13, max_iter = 777)),
                                (:s, L(method = :bicgstab, tol = 1e-14, max_iter = 777))]
        passes = parse(Float64, split(readlines(joinpath(ctx.target.out_dir, "results", "monitors.csv"))[2], ",")[3])
        @test maximum(abs, mono .- [f(X[1, n], X[2, n]) for f in exact, n in axes(X, 2)]) < 1e-12 &&
              maximum(abs, static(:vector)[2] .- mono) < 1e-12 && maximum(abs, seg .- mono) < 1e-10 &&
              1 < passes < 100 && maximum(abs, static(:overlap)[2] .- mono) < 1e-10

        # a' = −b, b = a under Crank–Nicolson: a = e^{−t}. Second order only if
        # the scheme moves b in a's equation too — in the group, and as a field
        # under segregated passes, which converge to the group's answer. With
        # only max_iter a group makes exactly that many passes. A coupled mass,
        # a' + b' = −2b, is the same step (b = a holds at the new level).
        function dae(N, group; a_form = "Dt(a)*v + b*v")
            ctx = init_finch("coupled_dae"; verbose = false, linear = :lu)
            domain(1); mesh(MESH_LINE; elsperdim = 2); function_space(order = 1)
            a = variable("a"); b = variable("b"); test_symbol("v")
            initial(a, 1.0); initial(b, 1.0)
            time_interval(1.0); time_stepper(STEP_CRANK_NICOLSON; Nsteps = N)
            weak_form(a, a_form); weak_form(b, "(b - a)*v")
            step_schedule(group(a, b)); solve(); Finch.run_emitted_julia!(ctx.target, a, b)
            csv = joinpath(ctx.target.out_dir, "results", "monitors.csv")    # a segregated group's passes
            return maximum(abs.(a.values .- exp(-1))), isfile(csv) ? readlines(csv) : String[]
        end
        (e10, _), (e20, _) = dae(10, monolithic), dae(20, monolithic)
        (s10, _), (_, fixed) = dae(10, (a, b) -> segregated(a, b; max_iter = 60, tol = 1e-14)),
                               dae(10, (a, b) -> segregated(a, b; max_iter = 3))
        (m10, _) = dae(10, monolithic; a_form = "Dt(a)*v + Dt(b)*v + 2*b*v")
        @test abs(log2(e10 / e20) - 2) < 0.02 && abs(s10 - e10) < 1e-12 &&
              all(r -> endswith(r, ",3.0"), fixed[3:end]) && abs(m10 - e10) < 1e-12

        # A time-stepping Newton group listed twice: the second solve starts from
        # the members as the first left them, so one iteration is enough and
        # changes nothing (a' = −b, b = a³, backward Euler).
        function cubic(twice::Bool)
            ctx = init_finch("coupled_cubic"; verbose = false, linear = :lu)
            domain(1); mesh(MESH_LINE; elsperdim = 2); function_space(order = 1)
            a = variable("a"); b = variable("b"); test_symbol("v")
            initial(a, 1.0); initial(b, 1.0)
            time_interval(1.0); time_stepper(STEP_EULER_IMPLICIT; Nsteps = 10)
            weak_form(a, "Dt(a)*v + b*v"); weak_form(b, "(b - a*a*a)*v")
            step_schedule(monolithic(a, b), (twice ? (monolithic(a, b; nonlinear = nonlinear_solver(max_iter = 1)),) : ())...)
            solve(); Finch.run_emitted_julia!(ctx.target, a, b)
            return [a.values; b.values]
        end
        @test maximum(abs, cubic(true) .- cubic(false)) < 1e-12
    end

    @testset "Newton: pow, line search, initial guess, failures, scaling" begin
        # Manufactured u* = A(1 + s), s = sin(πx)sin(πy); f solves ∇·(K∇u) + g = f.
        s(x, y)  = sin(pi*x) * sin(pi*y)
        g2(x, y) = pi^2 * (cos(pi*x)^2*sin(pi*y)^2 + sin(pi*x)^2*cos(pi*y)^2)
        function nl(form, f; A = 1.0, uex = (x, y) -> A * (1 + s(x, y)), ic = nothing,
                    nlkw = (;), solver = :lu, lin = (;), coefs = ())
            ctx = init_finch("nl_rob"; verbose = false, linear = linear_solver(; method = solver, lin...),
                             nonlinear = nonlinear_solver(; nlkw...))
            domain(2); mesh(MESH_QUAD; elsperdim = 8); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            for b in 1:4; boundary(u, b, BC_DIRICHLET, (x, y, z, t) -> uex(x, y)); end
            coefficient("f", (x, y, z, t) -> f(x, y))
            for (k, v) in coefs; coefficient(k, v); end
            ic === nothing || initial(u, ic)
            weak_form(u, form); solve(u); Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid
            maximum(abs(u.values[1, n] - uex(g.nodes[1, n], g.nodes[2, n])) for n in 1:g.nnodes)
        end
        errmsg(f) = try f(); "" catch e; sprint(showerror, e) end

        # pow: negative exponents (reciprocals) — Michaelis–Menten and κ = 1/(1+u²).
        @test nl("-grad(u)*grad(v) - 3*u*pow(0.5+u,-1)*v - f*v",
                 (x, y) -> -2pi^2*s(x, y) - 3(1 + s(x, y))/(1.5 + s(x, y))) < 1e-4
        κ(u) = 1/(1 + u^2); dκ(u) = -2u/(1 + u^2)^2
        @test nl("-pow(1+u*u,-1)*grad(u)*grad(v) - f*v",
                 (x, y) -> (u = 1 + s(x, y); -2pi^2*s(x, y)*κ(u) + dκ(u)*g2(x, y))) < 1e-4
        @test nl("-grad(u)*grad(v) - 3*u/(0.5+u)*v - f*v",
                 (x, y) -> -2pi^2*s(x, y) - 3(1 + s(x, y))/(1.5 + s(x, y))) < 1e-4

        # Line search: κ = e^{4u} diverges from the zero interior guess without it.
        fexp(x, y) = exp(4s(x, y)) * (-2pi^2*s(x, y) + 4g2(x, y))
        @test nl("-exp(4*u)*grad(u)*grad(v) - f*v", fexp; uex = s) < 1e-3
        @test occursin("diverged", errmsg(() -> nl("-exp(4*u)*grad(u)*grad(v) - f*v", fexp;
                                                   uex = s, nlkw = (linesearch = false,))))

        # Initial guess: log(u) is undefined at the zero interior guess.
        flog(x, y) = -2pi^2*s(x, y) + log(1 + s(x, y))
        @test occursin("non-finite at the initial guess",
                       errmsg(() -> nl("-grad(u)*grad(v) + log(u)*v - f*v", flog)))
        @test nl("-grad(u)*grad(v) + log(u)*v - f*v", flog; ic = 1.0) < 1e-4

        # Failure is an error, never a warning, for Newton and for Krylov.
        fκ(x, y) = (u = 1 + s(x, y); -2pi^2*s(x, y)*(1 + u^2) + 2u*g2(x, y))
        @test occursin("hit max_iter after 2",
                       errmsg(() -> nl("-(1+u*u)*grad(u)*grad(v) - f*v", fκ; nlkw = (max_iter = 2,))))
        # (BiCGSTAB(3) counts 3 iterations a cycle: 0, 3, 6 > 4.)
        starved(solver, lin) = errmsg(() -> nl("-grad(u)*grad(v) - f*v", (x, y) -> -2pi^2*s(x, y);
                                               solver, lin))
        @test occursin("did not converge", starved(:cg, (max_iter = 3,))) &&
              occursin("6 bicgstabl iterations", starved(:bicgstabl, (max_iter = 4, ell = 3)))

        # Scale invariance: u → εu, c → c/ε² scales R by ε exactly; the answer
        # must scale with it (an absolute floor anywhere breaks this).
        e1 = nl("-(1+c*u*u)*grad(u)*grad(v) - f*v", fκ; solver = :bicgstab, coefs = ("c" => 1.0,))
        for A in (1e6, 1e-12)
            eA = nl("-(1+c*u*u)*grad(u)*grad(v) - f*v", (x, y) -> A * fκ(x, y); A = A,
                    solver = :bicgstab, coefs = ("c" => 1/A^2,))
            @test isapprox(eA / A, e1; rtol = 1e-3)
        end
    end

    @testset "Newton Jacobian: Taylor test" begin
        # J is the exact derivative of F iff ‖F(u+εδ) − F(u) − εJδ‖ = O(ε²).
        function rates(form; zeroJ = false)
            ctx = init_finch("taylor"; verbose = false, linear = :lu)
            domain(2); mesh(MESH_QUAD; elsperdim = 5); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            for b in 1:4; boundary(u, b, BC_DIRICHLET, 1.0); end
            coefficient("f", 1.0); coefficient("k", 2.0); initial(u, 1.0)
            weak_form(u, form); solve(u)
            ops = Finch._newton_operators(ctx.target)
            X = ctx.grid.nodes
            u0 = [1 + 0.3sin(3X[1, n])*cos(2X[2, n]) for n in axes(X, 2)]
            δ  = sin.(1:length(u0)) .* ops.free
            F0 = ops.F(u0); Jδ = zeroJ ? zero(δ) : ops.J(u0) * δ
            r  = [norm((ops.F(u0 .+ ε .* δ) .- F0 .- ε .* Jδ)[ops.free]) for ε in 2.0 .^ -(3:8)]
            return log2.(r[1:end-1] ./ r[2:end])[end-2:end]   # asymptotic rates
        end
        for form in ("-(1+u*u)*grad(u)*grad(v) - f*v",
                     "-grad(u)*grad(v) + exp(u)*v + sin(k*u)*v - f*v",
                     "-pow(1+dot(grad(u),grad(u)),-0.5)*grad(u)*grad(v) - f*v",
                     "-grad(u)*grad(v) - 3*u*pow(0.5+u,-1)*v + log(u)*v - f*v")
            @test minimum(rates(form)) > 1.8
        end
        @test maximum(rates("-(1+u*u)*grad(u)*grad(v) - f*v"; zeroJ = true)) < 1.2
    end

    @testset "vector variable / coefficient construction" begin
        ctx = init_finch("vec_ctor")
        domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 1)
        u = variable("u"; kind = VAR_VECTOR)
        @test u.components == 2
        @test u.kind == VAR_VECTOR
        @test size(u.values) == (2, ctx.grid.nnodes)

        # Constant vector coef
        c1 = coefficient("c1", [1.0, 2.0])
        @test c1.components == 2
        @test c1.is_constant
        @test c1.constant_value == [1.0, 2.0]

        # Function vector coef — per-component traced bodies.
        c2 = coefficient("c2", [(x, y, z, t) -> sin(x), (x, y, z, t) -> cos(y)])
        @test c2.components == 2
        @test !c2.is_constant
        @test c2.body_expr[1] == :(sin(x))
        @test c2.body_expr[2] == :(cos(y))
    end

    @testset "vector Poisson convergence (2-D)" begin
        ctx = init_finch("vec_poisson")
        domain(2); mesh(MESH_QUAD; elsperdim = 8); function_space(order = 3)
        u = variable("u"; kind = VAR_VECTOR); test_symbol("v")
        for bid in 1:4; boundary(u, bid, BC_DIRICHLET, 0.0); end
        coefficient("f", [
            (x, y, z, t) -> -2 * pi*pi * sin(pi*x) * sin(pi*y),
            (x, y, z, t) -> -5 * pi*pi * sin(2*pi*x) * sin(pi*y),
        ])
        weak_form(u, "-inner(grad(u), grad(v)) - dot(f, v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        ex1(x, y) = sin(pi*x) * sin(pi*y)
        ex2(x, y) = sin(2*pi*x) * sin(pi*y)
        g = ctx.grid
        err1 = 0.0; err2 = 0.0
        for n in 1:g.nnodes
            x, y = g.nodes[1, n], g.nodes[2, n]
            err1 = max(err1, abs(u.values[1, n] - ex1(x, y)))
            err2 = max(err2, abs(u.values[2, n] - ex2(x, y)))
        end
        @info "Vector Poisson errors" err1 err2
        @test err1 < 1e-4
        @test err2 < 1e-3
    end

    @testset "3-D linear elasticity manufactured solution" begin
        # Manufactured displacement: u = (0, 0, sin(πx)·sin(πy)·sin(πz)).
        # All-Dirichlet u=0 boundary (since sin vanishes on ∂Ω). Lamé
        # parameters λ = μ = 1. The strong form −∇·σ = f gives:
        #   f_1 = −(λ+μ)π²·cos(πx)·sin(πy)·cos(πz) = −2π²·cos(πx)·sin(πy)·cos(πz)
        #   f_2 = −(λ+μ)π²·sin(πx)·cos(πy)·cos(πz) = −2π²·sin(πx)·cos(πy)·cos(πz)
        #   f_3 =  (λ+4μ)π²·sin(πx)·sin(πy)·sin(πz)  =  5π²·sin(πx)·sin(πy)·sin(πz)
        ctx = init_finch("elast_3d_test"; linear = :cg)
        domain(3); mesh(MESH_HEX; elsperdim = 6); function_space(order = 2)
        u = variable("u"; kind = VAR_VECTOR); test_symbol("v")
        for bid in 1:6
            boundary(u, bid, BC_DIRICHLET, [0.0, 0.0, 0.0])
        end
        coefficient("lambda", 1.0)
        coefficient("mu",     1.0)
        coefficient("f", [
            (x, y, z, t) -> -2 * pi*pi * cos(pi*x) * sin(pi*y) * cos(pi*z),
            (x, y, z, t) -> -2 * pi*pi * sin(pi*x) * cos(pi*y) * cos(pi*z),
            (x, y, z, t) ->  5 * pi*pi * sin(pi*x) * sin(pi*y) * sin(pi*z),
        ])
        # σ:∇v − f·v = 0, written engineering-style with eye/trace/transpose.
        weak_form(u, "-(lambda*trace(grad(u))*eye(3) + mu*(grad(u) + transpose(grad(u))))*grad(v) + dot(f, v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        ex_uz(x, y, z) = sin(pi*x) * sin(pi*y) * sin(pi*z)
        g = ctx.grid
        e_u1 = 0.0; e_u2 = 0.0; e_u3 = 0.0
        for n in 1:g.nnodes
            x, y, z = g.nodes[1, n], g.nodes[2, n], g.nodes[3, n]
            e_u1 = max(e_u1, abs(u.values[1, n] - 0.0))
            e_u2 = max(e_u2, abs(u.values[2, n] - 0.0))
            e_u3 = max(e_u3, abs(u.values[3, n] - ex_uz(x, y, z)))
        end
        @info "3-D elasticity errors" e_u1 e_u2 e_u3
        @test e_u1 < 1e-3
        @test e_u2 < 1e-3
        @test e_u3 < 1e-2
    end

    # ── Dirichlet elimination: sign-invariance + inhomogeneous lifting ──
    #
    # Finch's residual convention admits both `grad(u)*grad(v) - f*v` and its
    # exact negation. The negated spelling assembles a NEGATIVE-definite
    # operator, which is legitimate but used to break `:cg`: Dirichlet rows
    # were replaced with a hardcoded +1, making the matrix indefinite, and
    # Krylov's `cg!` then rejected the Jacobi preconditioner outright. These
    # pin the fix — symmetric elimination keeping the operator's own diagonal,
    # plus sign canonicalisation at assembly.
    @testset "Dirichlet elimination: negated form solves like the positive one" begin
        # −Δu = f, u = sin(πx)·sin(πy), f = 2π²·sin(πx)·sin(πy), u = 0 on ∂Ω.
        exact(x, y) = sin(pi * x) * sin(pi * y)
        function run_form(name, form, alg)
            ctx = init_finch(name; linear = alg)
            domain(2); mesh(MESH_QUAD; elsperdim = 12); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            for bid in 1:4
                boundary(u, bid, BC_DIRICHLET, 0.0)
            end
            coefficient("f", (x, y, z, t) -> 2 * pi * pi * sin(pi * x) * sin(pi * y))
            weak_form(u, form)
            solve(u)
            Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid
            err = maximum(abs(u.values[n] - exact(g.nodes[1, n], g.nodes[2, n]))
                          for n in 1:g.nnodes)
            return copy(vec(u.values)), err
        end
        # `-grad(u)*grad(v) + f*v` is the exact negation of
        # `grad(u)*grad(v) - f*v`: same PDE, negative-definite operator.
        pos_cg, e_pos = run_form("dir_pos_cg", "grad(u)*grad(v) - f*v", :cg)
        neg_cg, e_neg = run_form("dir_neg_cg", "-grad(u)*grad(v) + f*v", :cg)
        neg_lu, e_lu  = run_form("dir_neg_lu", "-grad(u)*grad(v) + f*v", :lu)
        @info "Dirichlet sign-invariance" e_pos e_neg e_lu
        @test e_pos < 1e-3                      # discretisation error
        @test e_neg < 1e-3                      # the negated form must work at all
        @test maximum(abs, pos_cg .- neg_cg) < 1e-8   # and agree with the positive one
        @test maximum(abs, neg_cg .- neg_lu) < 1e-8   # and with a direct solve
    end

    @testset "Dirichlet elimination: inhomogeneous BC lifting" begin
        # u = x² + y² lies IN the order-2 FE space, so the discrete solution is
        # exact to round-off. −Δu = −4, and u ≠ 0 on every wall, so this is a
        # sharp check on the RHS lifting that symmetric elimination requires:
        # any error in moving the eliminated columns into b shows up at once.
        exact(x, y) = x * x + y * y
        function run_inhom(name, form, alg)
            ctx = init_finch(name; linear = alg)
            domain(2); mesh(MESH_QUAD; elsperdim = 6); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            for bid in 1:4
                boundary(u, bid, BC_DIRICHLET, (x, y, z, t) -> x * x + y * y)
            end
            coefficient("f", -4.0)
            weak_form(u, form)
            solve(u)
            Finch.run_emitted_julia!(ctx.target, u)
            g = ctx.grid
            return maximum(abs(u.values[n] - exact(g.nodes[1, n], g.nodes[2, n]))
                           for n in 1:g.nnodes)
        end
        e_pos_lu = run_inhom("inh_pos_lu", "grad(u)*grad(v) - f*v", :lu)
        e_pos_cg = run_inhom("inh_pos_cg", "grad(u)*grad(v) - f*v", :cg)
        e_neg_cg = run_inhom("inh_neg_cg", "-grad(u)*grad(v) + f*v", :cg)
        e_neg_lu = run_inhom("inh_neg_lu", "-grad(u)*grad(v) + f*v", :lu)
        @info "inhomogeneous Dirichlet lifting" e_pos_lu e_pos_cg e_neg_cg e_neg_lu
        # u is representable exactly, so these are round-off, not discretisation.
        @test e_pos_lu < 1e-10
        @test e_pos_cg < 1e-8
        @test e_neg_cg < 1e-8
        @test e_neg_lu < 1e-10

        # Same idea on a VECTOR variable, where the eliminated DOFs are
        # component-major (flat = n + (c-1)·nnodes) and each component carries
        # its own boundary data. Nothing else exercises inhomogeneous BCs on a
        # vector variable — the elasticity case is all-zero — and it is exactly
        # the flattening the elimination and lifting have to agree on.
        ex1(x, y) = x * x + y * y
        ex2(x, y) = x * y
        ctx = init_finch("inh_vec_cg"; linear = :cg)
        domain(2); mesh(MESH_QUAD; elsperdim = 6); function_space(order = 2)
        uv = variable("uv"; kind = VAR_VECTOR); test_symbol("v")
        for bid in 1:4
            boundary(uv, bid, BC_DIRICHLET,
                     [(x, y, z, t) -> x * x + y * y, (x, y, z, t) -> x * y])
        end
        # Negated spelling, so f_user = -f_phys: -Delta u1 = -4 gives fv1 = +4.
        coefficient("fv", [(x, y, z, t) -> 4.0, (x, y, z, t) -> 0.0])
        weak_form(uv, "-inner(grad(uv), grad(v)) - dot(fv, v)")
        solve(uv)
        Finch.run_emitted_julia!(ctx.target, uv)
        gv = ctx.grid
        ev1 = maximum(abs(uv.values[1, n] - ex1(gv.nodes[1, n], gv.nodes[2, n]))
                      for n in 1:gv.nnodes)
        ev2 = maximum(abs(uv.values[2, n] - ex2(gv.nodes[1, n], gv.nodes[2, n]))
                      for n in 1:gv.nnodes)
        @info "vector inhomogeneous Dirichlet" ev1 ev2
        @test ev1 < 1e-8
        @test ev2 < 1e-8
    end

    @testset "traction: vector ds term on an elasticity operator" begin
        # u = (αx, 0) ⇒ σ = diag((λ+2μ)α, λα), constant, so f = 0 and every
        # boundary carries a known traction. Loading THREE faces at once, each
        # with a different component pattern, is what exercises the D·Np face
        # block form. u is linear ⇒ exactly representable, so the error is
        # round-off and any block-offset mistake shows up immediately.
        E, nu = 1.0, 0.3
        lam = E*nu/((1+nu)*(1-2nu)); mu = E/(2*(1+nu)); al = 0.01
        ctx = init_finch("traction2d"; linear = linear_solver(method = :cg, tol = 1e-14))
        domain(2); mesh(MESH_QUAD; elsperdim = 6); function_space(order = 2)
        u = variable("u"; kind = VAR_VECTOR); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, [0.0, 0.0])
        coefficient("lambda", lam); coefficient("mu", mu)
        coefficient("T2", [(lam + 2mu)*al, 0.0])   # x=1, n=( 1, 0)
        coefficient("T3", [0.0, -lam*al])          # y=0, n=( 0,-1)
        coefficient("T4", [0.0,  lam*al])          # y=1, n=( 0, 1)
        weak_form(u, "-(lambda*trace(grad(u))*eye(2) + mu*(grad(u) + transpose(grad(u))))*grad(v)" *
                     " + dot(T2, v)*ds(2) + dot(T3, v)*ds(3) + dot(T4, v)*ds(4)")
        solve(u); Finch.run_emitted_julia!(ctx.target, u)
        g = ctx.grid
        e1 = maximum(abs(u.values[1,n] - al*g.nodes[1,n]) for n in 1:g.nnodes)
        e2 = maximum(abs(u.values[2,n]) for n in 1:g.nnodes)
        @info "vector traction" e1 e2
        @test e1 < 1e-11 && e2 < 1e-11
    end

    @testset "vector BC: broadcast, per-component values, one component" begin
        throws(f) = try f(); false catch; true end
        ctx = init_finch("vec_bc")
        domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 1)
        u = variable("u"; kind = VAR_VECTOR); test_symbol("v")
        # Number broadcast
        boundary(u, 1, BC_DIRICHLET, 0.0)
        # Vector value
        boundary(u, 2, BC_DIRICHLET, [0.5, 1.0])
        # One component; vector value with wrong length / out-of-range
        # component errors. A vector BC is one condition per component.
        boundary(u[2], 3, BC_DIRICHLET, 0.0)
        @test [(bc.bid, bc.comp) for bc in ctx.problem.bcs] == [(1, 1), (1, 2), (2, 1), (2, 2), (3, 2)] &&
              throws(() -> boundary(u, 3, BC_DIRICHLET, [0.0])) && throws(() -> u[3])
    end

    @testset "time stepper: dt and step count, misuse" begin
        # `time_stepper` returns the step and the count it uses: from `Nsteps`,
        # or from `dt` rounded up to a whole number of steps.
        init_finch("ts_api"; verbose = false)
        domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
        variable("u"); test_symbol("v"); time_interval(1.0)
        @test time_stepper(STEP_EULER_IMPLICIT; dt = 0.3) == (0.25, 4) &&
              time_stepper(STEP_EULER_EXPLICIT; Nsteps = 100) == (0.01, 100)
        @test_throws ErrorException time_stepper(STEP_EULER_IMPLICIT; dt = 0.1, Nsteps = 10)
        @test_throws ErrorException time_stepper(STEP_EULER_IMPLICIT)
        # Each misuse is an error that names the fix.
        function fails(form, msg; stepper = nothing)
            init_finch("ts_misuse"; verbose = false)
            domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
            u = variable("u"); variable("T"); test_symbol("v")
            stepper === nothing || (time_interval(1.0); time_stepper(stepper; Nsteps = 4))
            weak_form(u, form)
            ex = try; solve(u); nothing; catch e; e; end
            return ex !== nothing && occursin(msg, sprint(showerror, ex))
        end
        @test fails("Dt(u)*v - v", "time_stepper") &&
              fails("-grad(u)*grad(v) - v", "Dt"; stepper = STEP_EULER_IMPLICIT) &&
              fails("T*Dt(u)*v + u*v", "mass term"; stepper = STEP_RK) &&
              fails("Dt(u)*v + Dt(T)*v", "monolithic"; stepper = STEP_EULER_IMPLICIT)
    end

    @testset "output dispatcher" begin
        ctx = init_finch("dispatch_test")
        domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
        u = variable("u")
        u.values .= 1.0
        dir = mktempdir()
        files_csv = output_values(u, joinpath(dir, "out.csv"); format = OUT_CSV)
        @test length(files_csv) == 1 && filesize(files_csv[1]) > 0
        files_vtk = output_values(u, joinpath(dir, "out_vtk"); format = OUT_VTK)
        @test all(isfile, files_vtk)
    end

    # ── Natural BCs are `ds` weak-form terms ───────────────────────────
    #
    # Replaces the old BC_ROBIN auto-routing / BC_FLUX alias / BC_SYMMETRIC
    # testsets: those kinds no longer exist. Neumann, Robin and no-flux are
    # ordinary terms under a boundary measure, so what needs pinning is the
    # measure machinery, not a kind enum.
    @testset "no ds term on a boundary IS the no-flux condition" begin
        # The old BC_SYMMETRIC was a declared no-op. Now the absence of a ds
        # term is the condition, so the two ways of writing "nothing happens
        # on bid 3" must agree bit-for-bit: leaving it out, versus adding a
        # ds term whose payload is zero.
        function solve_with(zero_term::Bool)
            ctx = init_finch("noflux_$zero_term")
            domain(2); mesh(MESH_QUAD; elsperdim = 8); function_space(order = 3)
            u = variable("u"); test_symbol("v")
            boundary(u, 1, BC_DIRICHLET, 0.0)
            boundary(u, 2, BC_DIRICHLET, 0.0)
            coefficient("h", (x, y, z, t) -> -pi/2 * sin(pi*x))
            coefficient("zh", 0.0)
            coefficient("f", (x, y, z, t) -> -(5*pi*pi/4) * sin(pi*x) * cos(pi*y/2))
            form = "-grad(u)*grad(v) - f*v + h*v*ds(4)"
            zero_term && (form *= " + zh*v*ds(3)")
            weak_form(u, form)
            solve(u); Finch.run_emitted_julia!(ctx.target, u)
            return copy(u.values)
        end
        @test maximum(abs.(solve_with(true) .- solve_with(false))) < 1e-12
    end


    @testset "Dirichlet corner conflict — later-declared BC wins" begin
        # Adjacent Dirichlet bids with DIFFERENT values share corner
        # nodes. Both backends must resolve the conflict the same way:
        # BCs are applied in declaration order, last write wins.
        ctx = init_finch("corner_conflict")
        domain(2); mesh(MESH_QUAD; elsperdim = 8); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 1.0)   # x = 0
        boundary(u, 2, BC_DIRICHLET, 1.0)   # x = 1
        boundary(u, 3, BC_DIRICHLET, 2.0)   # y = 0  (later — wins at corners)
        boundary(u, 4, BC_DIRICHLET, 2.0)   # y = 1
        coefficient("f", 0.0)
        weak_form(u, "-grad(u)*grad(v) - f*v")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        g = ctx.grid
        for (cx, cy) in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
            n = findfirst(k -> g.nodes[1, k] == cx && g.nodes[2, k] == cy,
                          1:g.nnodes)
            @test u.values[1, n] == 2.0
        end
    end

    @testset "MLIR Dirichlet scatters are per-BC unique" begin
        # The emitted kernel must apply Dirichlet via one
        # `unique_indices(true)` scatter per BC (parallelisable) — the
        # concatenated non-unique form is retired.
        out = mktempdir()
        ctx = init_finch("mlir_unique_scatter"; linear = :cg,
                         target = MLIRTarget(out_dir = out, func_name = "uq"))
        domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        for bid in 1:4; boundary(u, bid, BC_DIRICHLET, 0.0); end
        coefficient("f", (x, y, z, t) -> sin(pi*x))
        weak_form(u, "-grad(u)*grad(v) - f*v")
        solve(u)
        src = read(joinpath(out, "src", "uq.mlir"), String)
        @test count("unique_indices(true)", src) > 0
        @test count("unique_indices(false)", src) == 0
    end

    @testset "MLIR per-phase kernel split for t-dep problems" begin
        # A t-dep operator + t-dep Dirichlet problem assembles its operator
        # in @step (no @assemble), hoists geometry, and evaluates the t-dep
        # Dirichlet values every step.
        out = mktempdir()
        ctx = init_finch("mlir_tdep_phases"; linear = :cg,
                         target = MLIRTarget(out_dir = out, func_name = "tp", cpu_workers = 3))
        domain(1); mesh(MESH_LINE; elsperdim = 8); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, (x, y, z, t) -> exp(-t))
        boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        coefficient("kappa", (x, y, z, t) -> 1 + 0.5*t)
        coefficient("f", (x, y, z, t) -> sin(pi*x))
        time_interval(0.01); time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)
        weak_form(u, "Dt(u)*v + kappa*grad(u)*grad(v) - f*v")
        solve(u)
        src = read(joinpath(out, "src", "tp.mlir"), String)
        @test all(k -> occursin("@$k(", src), ("tp_init_solution", "tp_geometry", "tp_step", "tp_solve_A_op")) &&
              !occursin("@tp_assemble(", src)
        # Dirichlet values are IR buffers passed to the solver callable:
        # constant BC #2 is evaluated once in @geometry, t-dependent BC #1
        # in @step (at t_eval, before the solve).
        kernel_src(k) = (i = findfirst("func.func @$k(", src); src[i[1]:findnext("func.func", src, i[end])[1]])
        @test occursin("%arg_dirichlet_values_bc_1", src) && occursin("%arg_dirichlet_values_bc_2", src)
        @test occursin("@pw_dirichlet_2_1", kernel_src("tp_geometry")) &&
              !occursin("@pw_dirichlet_1_1", kernel_src("tp_geometry"))
        @test occursin("@pw_dirichlet_1_1", kernel_src("tp_step"))
        @test occursin("%t_scalar: f64", src)
        # Driver schedule: per-step kernels called at t_eval = t + shift,
        # buffers threaded by slot name, on the requested CPU workers.
        main_cpp = read(joinpath(out, "helpers", "main.cpp"), String)
        @test occursin("kTimeShift", main_cpp) && occursin("pop_into_slot", main_cpp) &&
              occursin("--task_topology_group_count=3\"", main_cpp) &&
              startswith(src, "// Auto-generated by Finch v2 (MLIRTarget): one program") &&
              occursin("for llvm-cpu", first(eachline(IOBuffer(src))))
        @test MLIRTarget().cpu_workers == parse(Int, readchomp(`nproc`))
    end

    @testset "MLIR emission covers nonlinear / 3-D / BiCGSTAB / pow paths" begin
        # Four emissions covering code paths nothing else in the suite
        # reaches (verified with --code-coverage): the state-coefficient
        # helper emitter, the 3-D det/inverse branch, the BiCGSTAB
        # emitter, and both `^` lowerings. Emission only — no
        # iree-compile — so the whole testset costs a few seconds.
        function emit_src(name, build; solver = :cg, device = :cpu, nonlinear = nothing)
            out = mktempdir()
            init_finch(name; verbose = false, linear = solver, nonlinear,
                       target = MLIRTarget(; out_dir = out, func_name = name, device, cuda_arch = "sm_80"))
            u = build()
            solve(u)
            return read(joinpath(out, "src", name * ".mlir"), String)
        end

        # (a) nonlinear: pointwise functions of the unknown's slots,
        #     Symbolics-derived cos(), and the Newton loop.
        nl = emit_src("emit_nl", function ()
            domain(2); mesh(MESH_QUAD; elsperdim = 3); function_space(order = 1)
            u = variable("u"); test_symbol("v")
            for b in 1:4; boundary(u, b, BC_DIRICHLET, 0.0); end
            coefficient("kap", 0.5)
            coefficient("f", (x, y, z, t) -> 1.0)
            weak_form(u, "grad(u)*grad(v) + sin(kap*u)*v + u*u*u*v - f*v")
            return u
        end; nonlinear = nonlinear_solver(rtol = 1e-10, max_iter = 5))
        @test Finch._mlir_usable_cuda_arch.(["sm_61", "sm_80", "sm_87", "sm_89", "sm_90", "sm_90a",
                                             "sm_100", "sm_120", "sm_121"]) ==
              ["sm_61", "sm_80", "sm_87", "sm_80", "sm_80", "sm_80", "sm_80", "sm_80", "sm_80"]
        @test occursin("func.func private @pw_", nl)
        @test occursin("// pw_1 = ", nl) && occursin(": weak form of u: the whole computation", nl)
        @test occursin("(%u: f64) -> f64", nl)    # a function of u at the iterate
        @test occursin("math.cos", nl)            # d/du sin(kap*u)
        @test occursin("scf.while", nl)           # in-kernel Newton loop

        # (b) 3-D: the dim-3 det/inverse branch + the third reference
        #     derivative operator (Qt exists only in 3-D). Built for CUDA,
        #     which changes only the header.
        d3 = emit_src("emit_3d", function ()
            domain(3); mesh(MESH_HEX; elsperdim = 2); function_space(order = 1)
            u = variable("u"); test_symbol("v")
            for b in 1:6; boundary(u, b, BC_DIRICHLET, 0.0); end
            coefficient("f", (x, y, z, t) -> 1.0)
            weak_form(u, "-grad(u)*grad(v) - f*v")
            return u
        end; device = :cuda)
        @test occursin("%Qt", d3) && count("x 3 x", d3) > 0 &&
              occursin("for CUDA (sm_80)", first(eachline(IOBuffer(d3))))

        # (c) non-symmetric operator ⇒ BiCGSTAB emitter.
        bi = emit_src("emit_bicg", function ()
            domain(2); mesh(MESH_QUAD; elsperdim = 3); function_space(order = 1)
            u = variable("u"); test_symbol("v")
            for b in 1:4; boundary(u, b, BC_DIRICHLET, 0.0); end
            coefficient("b", [1.0, 0.0])
            coefficient("f", (x, y, z, t) -> 1.0)
            weak_form(u, "grad(u)*grad(v) + dot(b, grad(u))*v - f*v")
            return u
        end; solver = :bicgstab)
        @test occursin("bicgstab", lowercase(bi))

        # (d) fractional exponent ⇒ math.powf (integer exponents take the
        #     inline-multiply fast path instead).
        pw = emit_src("emit_pow", function ()
            domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
            u = variable("u"); test_symbol("v")
            boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
            coefficient("kap", (x, y, z, t) -> (0.5 + x)^1.5)
            coefficient("f", (x, y, z, t) -> 1.0)
            weak_form(u, "-kap*grad(u)*grad(v) - f*v")
            return u
        end)
        @test occursin("math.powf", pw)

        # (e) a schedule: each kernel solves with its entry's settings — CG at
        #     tol 1e-11 for a, the default (`:default` = BiCGSTAB on MLIR) for b,
        #     both keeping the default max_iter — and its failure message says
        #     so. A method the target lacks is an error naming the entry.
        function emit_sched(a_entry)
            out = mktempdir()
            init_finch("emit_sched"; verbose = false, linear = linear_solver(max_iter = 77),
                       target = MLIRTarget(; out_dir = out, func_name = "es"))
            domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
            a = variable("a"); b = variable("b"); test_symbol("v")
            for k in 1:2; boundary(a, k, BC_DIRICHLET, 0.0); boundary(b, k, BC_DIRICHLET, 0.0); end
            weak_form(a, "grad(a)*grad(v) - v"); weak_form(b, "grad(b)*grad(v) - a*v")
            step_schedule(a_entry(a), b); solve()
            return read(joinpath(out, "src", "es.mlir"), String), read(joinpath(out, "helpers", "main.cpp"), String)
        end
        src, drv = emit_sched(a -> with(a; linear = linear_solver(method = :cg, tol = 1e-11)))
        @test occursin("CG solver", src) && occursin("BiCGSTAB", src) &&
              occursin("tol=1.0e-11; max_iter=77", src) && occursin("tol=1.0e-9; max_iter=77", src) &&
              occursin("\"cg, jacobi, tol 1.0e-11, max_iter 77\"", drv) &&
              occursin("\"bicgstab, jacobi, tol 1.0e-9, max_iter 77\"", drv)
        @test occursin("the solve of :a: linear method :gmres is not available on MLIRTarget",
                       try emit_sched(a -> with(a; linear = :gmres)); "" catch e; sprint(showerror, e) end)
    end

    @testset "time-dependent RHS / operator / Dirichlet (plan-driven)" begin
        # u(x,t) = sin(pi x) e^{-t};  f = u_t - u_xx = (pi^2-1) sin(pi x) e^{-t}
        ctx = init_finch("tdep_rhs_t")
        domain(1); mesh(MESH_LINE; elsperdim = 40); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        coefficient("f", (x, y, z, t) -> (pi^2 - 1) * sin(pi*x) * exp(-t))
        time_interval(0.1); time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v) - f*v")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        g = ctx.grid
        err = maximum(abs(u.values[1, n] - sin(pi*g.nodes[1, n])*exp(-0.1))
                      for n in 1:g.nnodes)
        @info "t-dep RHS max error" err
        @test err < 1e-3

        # Time-dependent OPERATOR: kappa(t) = 1 + t/2;
        # u = sin(pi x) e^{-t}; f = sin(pi x) e^{-t} (-1 + (1 + t/2) pi^2)
        ctx = init_finch("tdep_op_t")
        domain(1); mesh(MESH_LINE; elsperdim = 40); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        coefficient("kappa", (x, y, z, t) -> 1 + 0.5*t)
        coefficient("f", (x, y, z, t) -> sin(pi*x) * exp(-t) * (-1 + (1 + 0.5*t) * pi^2))
        time_interval(0.1); time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)
        weak_form(u, "Dt(u)*v + kappa*grad(u)*grad(v) - f*v")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        g = ctx.grid
        err = maximum(abs(u.values[1, n] - sin(pi*g.nodes[1, n])*exp(-0.1))
                      for n in 1:g.nnodes)
        @info "t-dep operator max error" err
        @test err < 1e-3

        # Time-dependent DIRICHLET: boundary rows must track g(t) exactly
        # (backward Euler evaluates at t_{n+1} via step_time_shift).
        ctx = init_finch("tdep_diri_t")
        domain(1); mesh(MESH_LINE; elsperdim = 20); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, (x, y, z, t) -> exp(-t))
        boundary(u, 2, BC_DIRICHLET, (x, y, z, t) -> exp(-t))
        initial(u, 1.0)
        coefficient("f", 0.0)
        time_interval(0.1); time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v) - f*v")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        @test isapprox(u.values[1, 1], exp(-0.1); atol = 1e-12)
    end

    @testset "1D heat eqn — Backward Euler" begin
        # ∂u/∂t = ∂²u/∂x²  on (0,1), Dirichlet u=0 at both ends.
        # IC u(x,0) = sin(πx).  Exact u(x,t) = exp(-π²t)·sin(πx).
        ctx = init_finch("heat_be")
        domain(1); mesh(MESH_LINE; elsperdim = 40); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        time_interval(0.1)
        time_stepper(STEP_EULER_IMPLICIT; dt = 0.001)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        exact(x, t) = exp(-pi*pi*t) * sin(pi*x)
        g = ctx.grid
        maxerr = 0.0
        for n in 1:g.nnodes
            maxerr = max(maxerr, abs(u.values[1, n] - exact(g.nodes[1, n], 0.1)))
        end
        @info "1D heat (BE) max error at t=0.1" maxerr
        # First-order in dt; dt=0.001 over t=0.1 gives O(1e-3) error.
        @test maxerr < 5e-3
    end

    @testset "1D heat eqn — trajectory streaming (every step)" begin
        # Trajectory streaming dumps per-step `<var>_step<k>.bin` files and
        # appends `results/manifest.json` (no WriteVTK at run time).
        # `finch_export` produces the .pvd / .vtu series afterwards.
        out = mktempdir()
        ctx = init_finch("heat_traj_stream";
                         target = JuliaCPUTarget(out_dir = out, func_name = "heat_stream"))
        domain(1); mesh(MESH_LINE; elsperdim = 20); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        time_interval(0.1)
        time_stepper(STEP_EULER_IMPLICIT; dt = 0.01, store_trajectory = true)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        # 10 steps + IC = 11 snapshots.
        @test length(u.trajectory_times) == 11
        @test u.trajectory_times[1] == 0.0
        @test isapprox(u.trajectory_times[end], 0.1; atol = 1e-12)
        @test u.trajectory_pvd == out
        @test isfile(joinpath(out, "results", "manifest.json"))
        @test isfile(joinpath(out, "results", "u_step0.bin"))   # IC frame
        @test isfile(joinpath(out, "results", "u_step10.bin"))  # final frame

        # Exporter produces .pvd + .vtu series from the dump.
        paths = finch_export(out)
        @test isfile(joinpath(out, "results", "heat_stream.pvd"))
    end

    @testset "Trajectory streaming with snapshot_every" begin
        # 20 steps, snapshot_every = 5  → IC + steps 5, 10, 15, 20 = 5 snapshots.
        out = mktempdir()
        ctx = init_finch("heat_stride";
                         target = JuliaCPUTarget(out_dir = out, func_name = "heat_stride"))
        domain(1); mesh(MESH_LINE; elsperdim = 10); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        time_interval(0.1)
        time_stepper(STEP_EULER_IMPLICIT; dt = 0.005,
                     store_trajectory = true, snapshot_every = 5)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        @test length(u.trajectory_times) == 5
        @test u.trajectory_times[1] == 0.0
        @test isapprox(u.trajectory_times[end], 0.1; atol = 1e-12)
        @test isfile(joinpath(out, "results", "manifest.json"))
        @test isfile(joinpath(out, "results", "u_step4.bin"))   # final snapshot
    end

    @testset "Trajectory: project-emit shape" begin
        # With the uniform workflow, no `trajectory_basename` is needed —
        # all snapshots land in `<target.out_dir>/results/`.
        out = mktempdir()
        ctx = init_finch("named_traj";
                         target = JuliaCPUTarget(out_dir = out, func_name = "named_traj"))
        domain(1); mesh(MESH_LINE; elsperdim = 5); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        time_interval(0.05)
        time_stepper(STEP_EULER_IMPLICIT; dt = 0.01, store_trajectory = true)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        @test u.trajectory_pvd == out
        @test isfile(joinpath(out, "results", "manifest.json"))
    end

    @testset "1D heat eqn — Forward Euler" begin
        # Same problem, Forward Euler. With the consistent mass, P1 is stable
        # for dt < h²/6 ≈ 4.2e-4 (h = 1/20); dt = 2e-4.
        ctx = init_finch("heat_fe")
        domain(1); mesh(MESH_LINE; elsperdim = 20); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        initial(u, (x, y, z, t) -> sin(pi*x))
        time_interval(0.05)
        time_stepper(STEP_EULER_EXPLICIT; dt = 0.0002)
        weak_form(u, "Dt(u)*v + grad(u)*grad(v)")
        solve(u)
        Finch.run_emitted_julia!(ctx.target, u)
        exact(x, t) = exp(-pi*pi*t) * sin(pi*x)
        g = ctx.grid
        maxerr = 0.0
        for n in 1:g.nnodes
            maxerr = max(maxerr, abs(u.values[1, n] - exact(g.nodes[1, n], 0.05)))
        end
        @info "1D heat (FE) max error at t=0.05" maxerr
        @test maxerr < 5e-3
    end

    @testset "time schemes: order, hand-written steps, past levels" begin
        # u = sin(πx) e^{-t}: the error at T = 0.5 for 20 and 40 steps (the
        # spatial error is far below the temporal one at order 4).
        function heat(stepper, N; form = "Dt(u)*v + grad(u)*grad(v) - f*v", theta = nothing)
            ctx = init_finch("ts_order"; verbose = false)
            domain(1); mesh(MESH_LINE; elsperdim = 16); function_space(order = 4)
            u = variable("u"); test_symbol("v")
            boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
            initial(u, (x, y, z, t) -> sin(pi*x))
            coefficient("f", (x, y, z, t) -> (pi^2 - 1) * sin(pi*x) * exp(-t))
            time_interval(0.5); time_stepper(stepper; Nsteps = N, theta = theta)
            weak_form(u, form); solve(u); Finch.run_emitted_julia!(ctx.target, u)
            return maximum(abs(u.values[1, n] - sin(pi*ctx.grid.nodes[1, n])*exp(-0.5)) for n in 1:ctx.grid.nnodes)
        end
        order(st; kw...) = log2(heat(st, 20; kw...) / heat(st, 40; kw...))
        @test abs(order(STEP_EULER_IMPLICIT) - 1) < 0.05 && abs(order(STEP_THETA; theta = 0.7) - 1) < 0.05 &&
              abs(order(STEP_CRANK_NICOLSON) - 2) < 0.05 && abs(order(STEP_BDF2) - 2) < 0.05
        # The step written by hand is the same form as the scheme's rewrite, and
        # the scheme leaves it as written.
        @test heat(STEP_CRANK_NICOLSON, 20; form = "(u - old(u))*v/dt + 0.5*grad(u + old(u))*grad(v)" *
                                                 " - 0.5*(f + old(f))*v") ≈ heat(STEP_CRANK_NICOLSON, 20) rtol = 1e-10
        # Explicit Runge–Kutta (stage scheme): u' = -u + sin(t) at every node.
        function ode(tab, N)
            ctx = init_finch("ts_rk"; verbose = false)
            domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 2)
            u = variable("u"); test_symbol("v")
            initial(u, 1.0); coefficient("f", (x, y, z, t) -> sin(t))
            time_interval(1.0); time_stepper(STEP_RK; Nsteps = N, tableau = tab)
            weak_form(u, "Dt(u)*v + u*v - f*v"); solve(u); Finch.run_emitted_julia!(ctx.target, u)
            return maximum(abs.(u.values .- (1.5exp(-1) + 0.5(sin(1) - cos(1)))))
        end
        @test abs(log2(ode(:ssprk3, 10) / ode(:ssprk3, 20)) - 3) < 0.2 &&
              abs(log2(ode(:rk4, 10) / ode(:rk4, 20)) - 4) < 0.2
        # Face terms: u = t + x² is exact in space and linear in time, so RK4 is
        # exact. A face can be in the mass alone, which is checked against CN.
        function rk_ds(form; stepper = STEP_RK, dt = 1e-4, N = 5)
            ctx = init_finch("ts_rk_ds"; verbose = false, linear = :lu)
            domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 2)
            T = variable("T"); u = variable("u"); test_symbol("v")
            initial(T, 2.0); initial(u, (x, y, z, t) -> x^2)
            time_interval(N * dt); time_stepper(stepper; dt = dt)
            weak_form(u, form); step_schedule(u); solve()
            Finch.run_emitted_julia!(ctx.target, u)
            return vec(u.values), [N * dt + ctx.grid.nodes[1, n]^2 for n in 1:ctx.grid.nnodes]
        end
        vol = "Dt(u)*v + grad(u)*grad(v) + v"
        @test all(f -> maximum(abs, -(rk_ds(f)...)) < 1e-12,
                  ("$vol - 2*v*ds(xmax)", "$vol - T*v*ds(xmax)", "$vol + u*v*ds(xmax) - (3 + t)*v*ds(xmax)"))
        mass_face = "Dt(u)*v + grad(u)*grad(v) + Dt(u)*v*ds(xmax)"
        @test maximum(abs, rk_ds(mass_face)[1] .-
                           rk_ds(mass_face; stepper = STEP_CRANK_NICOLSON, dt = 1e-5, N = 50)[1]) < 1e-8
        # Past levels in a schedule: w = old(T) (a form) and dT = T - old(T) (an
        # update) read T one step back. T's own old(T) is the start of the step,
        # so solving T a second time in a step re-solves that step.
        function sched(N; twice = false)
            init_finch("ts_old"; verbose = false)
            domain(2); mesh(MESH_QUAD; elsperdim = 4); function_space(order = 2)
            T = variable("T"); w = variable("w"); dT = variable("dT"); test_symbol("v")
            for b in 1:4; boundary(T, b, BC_DIRICHLET, 0.0); end
            initial(T, (x, y, z, t) -> sin(pi*x)*sin(pi*y))
            time_interval(0.01N); time_stepper(STEP_BDF2; Nsteps = N)
            weak_form(T, "Dt(T)*v + grad(T)*grad(v)"); weak_form(w, "w*v - old(T)*v")
            step_schedule((twice ? (T, T) : (T,))..., w, update(dT => "T - old(T)")); solve()
            Finch.run_emitted_julia!(Finch.current_context().target, T, w, dT)
            return copy(T.values), copy(w.values), copy(dT.values)
        end
        (T5, w5, dT5), T4 = sched(5), sched(4)[1]
        @test maximum(abs.(w5 .- T4)) < 1e-12 && maximum(abs.(dT5 .- (T5 .- T4))) < 1e-12 &&
              maximum(abs.(sched(5; twice = true)[1] .- T5)) < 1e-12
    end

    @testset "initial-condition API shapes" begin
        ctx = init_finch("ic_api")
        domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        # Number
        initial(u, 3.14)
        @test ctx.problem.initial[:u] == [3.14]
        # Function → traced Expr payload; declaring it again replaces the first,
        # with a warning.
        my_ic(x, y, z, t) = x^2
        @test_logs (:warn, r"initial\(:u, …\) is declared again") initial(u, my_ic)
        @test ctx.problem.initial[:u] == [:(x^2)]
        # Vector with wrong length → error
        @test_throws ErrorException initial(u, [1.0, 2.0])
        # Time-dependent IC → error (evaluated once at t = 0)
        @test_throws ErrorException initial(u, (x, y, z, t) -> t * x)
    end

    @testset "Function-valued coefficient and BC — traced at declaration" begin
        # Function payloads are traced symbolically at declaration into a
        # body Expr that both backends emit inline (see sym/func_trace.jl).
        ctx = init_finch("usercallable_decl")
        domain(1); mesh(MESH_LINE; elsperdim = 4); function_space(order = 1)
        u = variable("u"); test_symbol("v")
        f_fn = (x, y, z, t) -> -pi*pi*sin(pi*x)
        coefficient("f", f_fn)
        c = ctx.problem.coefficients[:f]
        @test c.name == :f
        @test !c.is_constant
        @test c.body_expr[1] isa Expr
        # Numerically identical to the original callable.
        f_traced = Core.eval(Main, Expr(:function,
                                        Expr(:call, gensym(:traced_f), :x, :y, :z, :t),
                                        Expr(:block, c.body_expr[1])))
        @test isapprox(Base.invokelatest(f_traced, 0.5, 0.0, 0.0, 0.0), -pi*pi; atol = 1e-12)
        # BC functions normalise the same way: a constant body folds to a
        # Float64, an expression body becomes a traced Expr.
        # Dirichlet payloads normalise the same way: a constant body folds to
        # a Float64, an expression body becomes a traced Expr.
        boundary(u, 2, BC_DIRICHLET, (x, y, z, t) -> -pi)
        @test last(ctx.problem.bcs).value == -Float64(pi)
        boundary(u, 1, BC_DIRICHLET, (x, y, z, t) -> sin(pi*y))
        @test last(ctx.problem.bcs).value isa Expr
        # Time-dependent Dirichlet is supported: the solver callable
        # evaluates the value helper at the current t every solve. Declaring
        # boundary 1 again replaces its condition, with a warning.
        @test_logs (:warn, r"boundary\(:u, 1\) is declared again") boundary(u, 1, BC_DIRICHLET, (x, y, z, t) -> sin(t))
        @test length(ctx.problem.bcs) == 2 && Finch._expr_references_t(last(ctx.problem.bcs).value)
    end

    @testset "Refel face arrays sanity" begin
        # 2D quad: 4 faces; each face has Nq_face = n1d 1D Gauss-Legendre points.
        r = Finch.build_quad_refel(2)
        @test r.nfaces == 4
        @test r.Nq_face == 3
        @test sum(r.face_qweights) ≈ 2.0  atol = 1e-12
        # 3D hex: 6 faces; each face has Nq_face = n1d² qpts.
        r3 = Finch.build_hex_refel(2)
        @test r3.nfaces == 6
        @test r3.Nq_face == 9
        @test sum(r3.face_qweights) ≈ 4.0  atol = 1e-12
        # Face normals: opposite faces should sum to zero
        for (f_minus, f_plus) in ((1, 3), (4, 2), (5, 6))
            @test r3.face_normal_ref[:, f_minus] .+ r3.face_normal_ref[:, f_plus] ≈ zeros(3)
        end
        # Triangle / tet (order 4): the basis, its gradient and Hessian are
        # exact on a degree-4 polynomial at the quadrature points; the rule
        # integrates degree 2N + 1 = 9; face weights × |n_ref| are the face
        # sizes (the slanted face √2 / √3 larger than its parameter face).
        for (kind, vol, areas) in ((MESH_TRI, 2.0, [2, 2sqrt(2), 2]), (MESH_TET, 4/3, [2, 2, 2sqrt(3), 2]))
            r = Finch.build_refel(kind, 4)
            p(x) = r.dim == 2 ? x[1]^3 * x[2] - x[2]^4 + 2x[1] : x[1]^2 * x[2] * x[3] - x[3]^4 + x[2]
            dp1(x) = r.dim == 2 ? 3x[1]^2 * x[2] + 2 : 2x[1] * x[2] * x[3]
            dp22(x) = r.dim == 2 ? -12x[2]^2 : 0.0
            P = [p(r.nodes[:, i]) for i in 1:r.Np]
            X = [r.qnodes[:, q] for q in 1:r.Nq]
            @test all(isapprox(A * P, f.(X); atol = 1e-11)
                      for (A, f) in ((r.Q, p), (r.Qr, dp1), (r.Qhess[2, 2, :, :], dp22)))
            @test sum(r.qweights .* [(1 + x[1])^9 for x in X]) ≈ vol * 2^9 * (r.dim == 2 ? 2 / 110 : 6 / 1320)
            @test [sum(r.face_qweights) * norm(r.face_normal_ref[:, f]) for f in 1:r.nfaces] ≈ areas
        end
    end

end
