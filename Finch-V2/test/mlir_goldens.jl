#==============================================================================
test/mlir_goldens.jl — opt-in MLIR numerical regression (NOT in runtests.jl)

    julia --project=. test/mlir_goldens.jl              # all checks
    julia --project=. test/mlir_goldens.jl poisson      # substring filter
    julia --project=. test/mlir_goldens.jl --skip-twin  # goldens only
    julia --project=. test/mlir_goldens.jl --twin-only  # twin only
    julia --project=. test/mlir_goldens.jl --cuda       # + CPU-vs-CUDA twin

Compiling is memory-hungry; if the machine is tight, run it in slices with
the substring filter rather than all at once.

Compiles and RUNS the SMALL, CANONICAL MLIR examples (iree-compile + cmake +
driver) and asserts recorded numbers. `test/runtests.jl` verifies MLIR
at the emission level only, because compiling takes minutes.

Deliberately EXCLUDES the big showcases (phase separation, orbiting source,
the 3-D droplet and plume): each is minutes of compile plus simulation and has
no closed form to pin. Those live in `test/showcases.jl`, which checks physics
invariants instead. Keeping this list small and canonical is what makes it
usable as a routine check after a codegen change.

Two layers:
  1. GOLDENS — recorded L∞ (rel 1e-5) or extrema (1e-4) per example. This
     checks the answer, not the bits: a change in rounding passes, so read
     the printed `rel` after changing the emitted arithmetic.
  2. CROSS-BACKEND TWIN — the identical problem solved on BOTH backends and
     compared node-by-node. The strongest check available: it needs no
     analytic solution, so it covers problems where none exists.

Requires a working `iree-compile` (see MLIRTarget defaults) and cmake.

Timing: ~18 min for the full set. Roughly 40% of that is `mlir_allen_cahn_2d`
alone (100x100, 700 nonlinear steps) — it stays because it is the only long
nonlinear time-stepping anchor with a recorded number. Everything else
is <=64 elements. To iterate quickly, filter:

    julia --project=. test/mlir_goldens.jl poisson heat   # ~4 min
==============================================================================#

using Finch
using Printf

const ROOT   = normpath(joinpath(@__DIR__, ".."))
const EX_DIR = joinpath(ROOT, "examples")
const OUT    = joinpath(ROOT, "output")

skip_twin = "--skip-twin" in ARGS
twin_only = "--twin-only" in ARGS
want_cuda = "--cuda" in ARGS
filters   = filter(a -> !startswith(a, "--"), ARGS)

# ── helpers ────────────────────────────────────────────────────────────────
readbin(p) = collect(reinterpret(Float64, read(p)))

function nodes_of(example)
    raw = readbin(joinpath(OUT, example, "data", "grid_nodes.bin"))
    return raw
end

function run_example(example)
    for (stage, cmd) in (("gen",   `julia --project=$ROOT $(joinpath(EX_DIR, example * ".jl"))`),
                         ("build", `bash $(joinpath(OUT, example, "build.sh"))`),
                         ("run",   `bash $(joinpath(OUT, example, "run.sh"))`))
        buf = IOBuffer()
        try
            run(pipeline(cmd; stdout = buf, stderr = buf))
        catch
            txt = String(take!(buf))
            tail = join(split(strip(txt), "\n")[max(1, end - 12):end], "\n")
            error("$example: $stage FAILED\n$tail")
        end
    end
end

# result field at the given step, plus (dim, nnodes)-shaped coords
function solution(example, step)
    u  = readbin(joinpath(OUT, example, "results", "u_step$(step).bin"))
    xy = nodes_of(example)
    dim = length(xy) ÷ length(u)
    return u, reshape(xy, dim, :)
end

linf(u, f, X) = maximum(abs(u[i] - f(view(X, :, i))) for i in eachindex(u))

# ── layer 1: recorded goldens ─────────────────────────────────────────────
sin2(p) = sin(pi * p[1]) * sin(pi * p[2])
# Exact solution of examples/mlir_periodic_advection_2d.jl (nearest image).
wrap(d) = ifelse(d > 0.5, d - 1, ifelse(d < -0.5, d + 1, d))
blob(p, t) = (s2 = 0.01 + 0.002t;
              0.01 / s2 * exp(-(wrap(p[1] - 0.75 - t)^2 + wrap(p[2] - 0.75 - 0.5t)^2) / (2s2)))

golden_cases = [
    (name = "mlir_poisson_2d", step = 0, kind = :linf,
     f = sin2, golden = 2.0711827029007424e-6,   # re-recorded: f64 dot always split (8bc238a)
     note = "2-D Poisson, order 2, CG"),

    (name = "mlir_heat_2d", step = 10, kind = :linf,
     f = p -> exp(-2 * 0.1 * pi^2 * 0.02) * sin2(p),
     golden = 7.477403077160716e-5,
     note = "backward Euler, 10 steps to t=0.02"),

    (name = "mlir_nonlinear_poisson_2d", step = 0, kind = :linf,
     f = sin2, golden = 4.048539514744931e-7,
     note = "static Newton, both Jacobian block types"),

    (name = "mlir_sin_kappa_u_2d", step = 0, kind = :linf,
     f = sin2, golden = 2.118633091408029e-6,
     note = "coefficient inside the nonlinear factor"),

    (name = "mlir_burgers_1d", step = 50, kind = :extrema,
     lo = 0.0, hi = 0.746539,
     note = "BE + Newton + BiCGSTAB (non-symmetric Jacobian)"),

    (name = "mlir_allen_cahn_2d", step = 700, kind = :extrema,
     lo = -1.0, hi = -0.997017,
     note = "stiff cubic reaction, 700 steps"),

    (name = "mlir_periodic_advection_2d", step = 500, kind = :linf,
     f = p -> blob(p, 0.5), golden = 0.02475614872012788,
     note = "doubly periodic advection–diffusion, crosses both seams (BE error)"),

    # --- explicit stepper: no Krylov loop in the emitted program ---------
    (name = "mlir_heat_1d", step = 500, kind = :linf,
     f = p -> exp(-0.1 * pi^2 * 0.01) * sin(pi * p[1]),
     golden = 2.0589776281720873e-6,
     note = "FORWARD Euler, 500 steps to t=0.01"),

    # --- physics predicates, for showcases with no closed form -----------
]

chosen = twin_only ? empty(golden_cases) :
         isempty(filters) ? golden_cases :
         filter(c -> any(occursin(p, c.name) for p in filters), golden_cases)

failures = String[]
function check(cond, msg)
    cond || push!(failures, msg)
    println(cond ? "    ok   $msg" : "    FAIL $msg")
end

println("=" ^ 74)
println("MLIR goldens — $(length(chosen)) example(s)")
println("=" ^ 74)

for c in chosen
    @printf("\n%-30s %s\n", c.name, c.note)
    run_example(c.name)
    u, X = solution(c.name, c.step)
    if c.kind === :linf
        err = linf(u, c.f, X)
        rel = abs(err - c.golden) / c.golden
        @printf("    L∞ = %.16g   golden %.16g   rel %.2e\n", err, c.golden, rel)
        check(rel < 1e-5, "$(c.name): L∞ matches golden")
    else
        lo, hi = minimum(u), maximum(u)
        @printf("    range [%.6g, %.6g]   golden [%.6g, %.6g]\n", lo, hi, c.lo, c.hi)
        check(isapprox(lo, c.lo; atol = 1e-4) && isapprox(hi, c.hi; atol = 1e-4),
              "$(c.name): extrema match golden")
    end
    check(all(isfinite, u), "$(c.name): all finite")
end

# ── layer 2: cross-backend twin ───────────────────────────────────────────
# Same problem, both backends, compared node-by-node. Needs no analytic
# solution — this is what covers problems that have none.
if !skip_twin && (isempty(filters) || twin_only)
    println("\n", "=" ^ 74)
    println("Cross-backend twin — nonlinear Poisson, Julia vs MLIR")
    println("=" ^ 74)

    # 24 els/dim at order 2 gives Nb = 2401, above the split threshold in
    # `_mlir_dot_chunk`, so the device twin actually exercises the CUDA
    # split-reduction path rather than the shared flat one.
    ELS, ORD = 24, 2
    fbody = (x, y, z, t) -> begin
        s  = sin(pi*x) * sin(pi*y)
        g2 = pi^2 * (cos(pi*x)^2*sin(pi*y)^2 + sin(pi*x)^2*cos(pi*y)^2)
        (1 + s^2) * 2*pi^2 * s - 2*s*g2
    end
    setup!(u) = begin
        for b in 1:4; boundary(u, b, BC_DIRICHLET, 0.0); end
        # The Jacobian of κ(u)∇u·∇v is non-symmetric, hence BiCGSTAB below.
        coefficient("f", fbody)
        weak_form(u, "grad(u)*grad(v) + u*u*grad(u)*grad(v) - f*v")
    end

    # Julia backend, in process
    nl = nonlinear_solver(rtol = 1e-10, max_iter = 30)
    ctx = init_finch("twin_julia"; verbose = false, linear = :bicgstab, nonlinear = nl)
    domain(2); mesh(MESH_QUAD; elsperdim = ELS); function_space(order = ORD)
    uj = variable("u"); test_symbol("v"); setup!(uj)
    solve(uj); Finch.run_emitted_julia!(ctx.target, uj)
    julia_vals = copy(vec(uj.values))

    # MLIR backend, compiled and run
    tdir = mktempdir()
    ctx2 = init_finch("twin_mlir"; verbose = false, linear = :bicgstab, nonlinear = nl,
                      target = MLIRTarget(out_dir = tdir, func_name = "twin"))
    domain(2); mesh(MESH_QUAD; elsperdim = ELS); function_space(order = ORD)
    um = variable("u"); test_symbol("v"); setup!(um)
    solve(um)
    for (stage, cmd) in (("build", `bash $(joinpath(tdir, "build.sh"))`),
                         ("run",   `bash $(joinpath(tdir, "run.sh"))`))
        buf = IOBuffer()
        try
            run(pipeline(cmd; stdout = buf, stderr = buf))
        catch
            tail = join(split(strip(String(take!(buf))), "\n")[max(1, end-12):end], "\n")
            error("twin: $stage FAILED\n$tail")
        end
    end
    mlir_vals = readbin(joinpath(tdir, "results", "u_step0.bin"))

    @printf("    nodes: julia %d, mlir %d\n", length(julia_vals), length(mlir_vals))
    check(length(julia_vals) == length(mlir_vals), "twin: node counts agree")
    if length(julia_vals) == length(mlir_vals)
        d = maximum(abs, julia_vals .- mlir_vals)
        rel = d / maximum(abs, julia_vals)
        @printf("    max |julia − mlir| = %.3e  (rel %.3e)\n", d, rel)
        # Both solve the same discrete system; they differ only in Krylov
        # arithmetic order, so agreement should be near solver tolerance.
        check(rel < 1e-8, "twin: backends agree node-by-node")
    end

    # ── layer 3: same MLIR, two devices ───────────────────────────────────
    # The .mlir emitted for :cuda is identical to the :cpu one, so this
    # isolates the HAL/driver layer: buffer residency, readback transfers,
    # and the CUDA executable. Opt-in (needs a GPU and an IREE CUDA build).
    if want_cuda
        println("\n", "=" ^ 74)
        println("Device twin — the same MLIR program on CPU and CUDA")
        println("=" ^ 74)
        has_gpu = success(pipeline(`nvidia-smi -L`; stdout = devnull, stderr = devnull))
        if !has_gpu
            println("    no NVIDIA GPU — skipped")
        else
            cdir = mktempdir()
            ctx3 = init_finch("twin_cuda"; verbose = false, linear = :bicgstab, nonlinear = nl,
                              target = MLIRTarget(out_dir = cdir, func_name = "twin",
                                                  device = :cuda))
            domain(2); mesh(MESH_QUAD; elsperdim = ELS); function_space(order = ORD)
            uc = variable("u"); test_symbol("v"); setup!(uc)
            solve(uc)
            # Krylov reductions carry a split-reduction request, because IREE
            # will not distribute an f64 reduction-to-scalar by itself (see
            # docs/specs/14_mlir_batched_linalg.md). Assert the request is
            # there -- without it the dot collapses to one GPU thread -- and
            # otherwise compare the solution rather than the text.
            cuda_src = read(joinpath(cdir, "src", "twin.mlir"), String)
            check(occursin("iree_linalg_ext.split_reduction", cuda_src),
                  "device twin: Krylov dots ask IREE to split the reduction")
            for (stage, cmd) in (("build", `bash $(joinpath(cdir, "build.sh"))`),
                                 ("run",   `bash $(joinpath(cdir, "run.sh"))`))
                buf = IOBuffer()
                try
                    run(pipeline(cmd; stdout = buf, stderr = buf))
                catch
                    tail = join(split(strip(String(take!(buf))), "\n")[max(1, end-12):end], "\n")
                    error("device twin: $stage FAILED\n$tail")
                end
            end
            cuda_vals = readbin(joinpath(cdir, "results", "u_step0.bin"))
            check(length(cuda_vals) == length(mlir_vals), "device twin: node counts agree")
            if length(cuda_vals) == length(mlir_vals)
                d = maximum(abs, cuda_vals .- mlir_vals)
                rel = d / maximum(abs, mlir_vals)
                @printf("    max |cpu − cuda| = %.3e  (rel %.3e)\n", d, rel)
                # CUDA sums the dot products in tree order rather than
                # sequentially, so this is not required to be bit-exact --
                # but it measures 2.8e-16, so keep the bound tight enough to
                # catch a real divergence.
                check(rel < 1e-12, "device twin: CPU and CUDA agree node-by-node")
            end
        end
    end
end

println()
println("=" ^ 74)
println("`ds` surface terms — Julia vs MLIR, both devices")
println("=" ^ 74)

# Nothing else checks `ds` terms against a compiled backend: the goldens
# deliberately exclude the Robin/Neumann showcases, so the face path had no
# numeric coverage on MLIR at all. Each case uses a FREE boundary (the ds bid
# carries no Dirichlet) so the face contribution survives into the answer
# instead of being eliminated, and an exactly-representable solution so the
# residual error is solver tolerance rather than discretisation.
#
# One table, five shapes: 2-D scalar, 3-D scalar (exercises the hex face
# metric), 2-D vector (the D*Np face block form that traction needs), 3-D
# Nitsche (the physical face gradient, i.e. derivative atoms under `ds`) and
# a nonlinear vector unknown (Newton with per-component Dirichlet and a `ds`
# term reading the state and another component's gradient at face qpts).
# Meshes are deliberately small — each row costs two MLIR builds.
let cases = [
        (name = "2-D scalar",  dim = 2, kind = MESH_QUAD, els = 6, ord = 3, shape = :scalar),
        (name = "3-D scalar",  dim = 3, kind = MESH_HEX,  els = 3, ord = 2, shape = :scalar),
        (name = "2-D vector",  dim = 2, kind = MESH_QUAD, els = 4, ord = 2, shape = :vector),
        (name = "3-D nitsche", dim = 3, kind = MESH_HEX,  els = 3, ord = 2, shape = :nitsche),
        (name = "2-D vec Newton", dim = 2, kind = MESH_QUAD, els = 6, ord = 2, shape = :nlvector),
    ]
    E, nu = 1.0, 0.3
    lam = E*nu/((1+nu)*(1-2nu)); mu = E/(2*(1+nu))
    al  = 0.01

    for c in cases
        function build_ds(dev, out)
            ctx = init_finch("gds_$(c.name)_$(dev)"; verbose = false,
                             linear = c.shape === :nlvector ? :bicgstab : :cg,
                             nonlinear = nonlinear_solver(rtol = 1e-12, max_iter = 20),
                             target = dev === :julia ? JuliaCPUTarget() :
                                      MLIRTarget(out_dir = out, func_name = "gds", device = dev))
            domain(c.dim); mesh(c.kind; elsperdim = c.els); function_space(order = c.ord)
            if c.shape === :nlvector
                # The `nl_vector_ds_2d` MMS row of test/runtests.jl.
                u = variable("u"; kind = VAR_VECTOR); test_symbol("v")
                for b in 1:4; boundary(u[1], b, BC_DIRICHLET, 0.0); end
                boundary(u[2], 1, BC_DIRICHLET, (x, y, z, t) -> (1 + x) * cos(pi*y/3))
                p(x, y) = x*(1 - x)*y*(1 - y); q(x, y) = (1 + x) * cos(pi*y/3)
                coefficient("f", [(x, y, z, t) -> 2y*(1 - y) + 2x*(1 - x) + p(x, y)*q(x, y),
                                  (x, y, z, t) -> (pi^2/9)*q(x, y) + q(x, y)^3])
                coefficient("g", (x, y, z, t) -> (cc = cos(pi*y/3); cc + 4cc^2 - 2cc*y*(1 - y)))
                coefficient("h", (x, y, z, t) -> -(1 + x) * (pi/3) * sin(pi/3))
                weak_form(u, "grad(u)*grad(v) + u[1]*u[2]*v[1] + u[2]*u[2]*u[2]*v[2] - dot(f, v)" *
                             " + u[2]*u[2]*v[2]*ds(2) + u[2]*grad(u)[1,1]*v[2]*ds(2) - g*v[2]*ds(2)" *
                             " - h*v[2]*ds(4)")
                return ctx, u
            elseif c.shape === :vector
                u = variable("u"; kind = VAR_VECTOR); test_symbol("v")
                boundary(u, 1, BC_DIRICHLET, [0.0, 0.0])
                coefficient("lambda", lam); coefficient("mu", mu)
                coefficient("T2", [(lam + 2mu)*al, 0.0])   # x=1, n=( 1, 0)
                coefficient("T3", [0.0, -lam*al])          # y=0, n=( 0,-1)
                coefficient("T4", [0.0,  lam*al])          # y=1, n=( 0, 1)
                weak_form(u, "-(lambda*trace(grad(u))*eye(2) + mu*(grad(u) + transpose(grad(u))))*grad(v)" *
                             " + dot(T2, v)*ds(2) + dot(T3, v)*ds(3) + dot(T4, v)*ds(4)")
                return ctx, u
            elseif c.shape === :nitsche
                # Weak (Nitsche) Dirichlet on bid 1, strong Dirichlet elsewhere.
                # u = x + 2y + 3z is linear ⇒ exactly representable, and both u
                # and du/dn are non-zero on the Nitsche face, so the consistency
                # and adjoint-consistency terms (which are the ONLY readers of
                # the physical face gradient) genuinely carry load.
                nit(x, y, z) = x + 2y + 3z
                u = variable("u"); test_symbol("v")
                for b in 2:6
                    boundary(u, b, BC_DIRICHLET, (x, y, z, t) -> nit(x, y, z))
                end
                coefficient("g", (x, y, z, t) -> nit(x, y, z))
                coefficient("gam", 40.0 * c.ord^2 * c.els)
                weak_form(u, "-grad(u)*grad(v)" *
                             " + dot(grad(u), normal)*v*ds(1)" *
                             " + u*dot(grad(v), normal)*ds(1)" *
                             " - g*dot(grad(v), normal)*ds(1)" *
                             " - gam*u*v*ds(1) + gam*g*v*ds(1)")
                return ctx, u
            else
                u = variable("u"); test_symbol("v")
                boundary(u, 1, BC_DIRICHLET, 0.0)      # x = 0
                coefficient("h", 1.0)                  # du/dn = 1 on x = 1 ⇒ u = x
                weak_form(u, "-grad(u)*grad(v) + h*v*ds(2)")
                return ctx, u
            end
        end

        ctxj, uj = build_ds(:julia, "")
        solve(uj); Finch.run_emitted_julia!(ctxj.target, uj)
        # MLIR dumps component-major; `vec` on a (D, nnodes) matrix interleaves.
        jv = vec(permutedims(uj.values))
        @printf("    %-10s julia: %d dofs, max = %.8f\n", c.name, length(jv), maximum(abs, jv))

        for dev in (:cpu, :cuda)
            out = mktempdir()
            ctxm, um = build_ds(dev, out)
            solve(um)
            ok = true
            for stage in ("build", "run")
                try
                    run(pipeline(`bash $(joinpath(out, "$stage.sh"))`; stdout = devnull, stderr = devnull))
                catch
                    check(false, "ds twin ($(c.name), $dev): $stage failed"); ok = false; break
                end
            end
            ok || continue
            f = last(sort(filter(p -> occursin("u_", p),
                                 readdir(joinpath(out, "results"); join = true))))
            mv = collect(reinterpret(Float64, read(f)))
            rel = maximum(abs, jv .- mv) / maximum(abs, jv)
            @printf("    %-10s julia vs mlir-%-4s  rel = %.3e\n", c.name, dev, rel)
            check(rel < 1e-9, "ds twin ($(c.name)): julia and mlir-$dev agree on face integrals")
        end
    end
end

println()
println("=" ^ 74)
println("CG on CUDA — rank-0 dot regression (Nb = 625, free boundaries)")
println("=" ^ 74)

# Regression for a silent, NONDETERMINISTIC wrong answer on CUDA: CG's `pAp`
# rank-0 dot was the one of its three that lacked `util.optimization_barrier`,
# and IREE's CUDA path fused it into its producer and raced. Same binary, four
# runs, four answers (sums 519.7 / 442.6 / 795.6 / ...).
#
# The configuration matters and is easy to lose: it needs Nb BELOW the old
# split-reduction threshold (so the dot took the flat path) and only TWO
# OPPOSITE Dirichlet boundaries (disjoint DOF sets, so CG runs long enough to
# corrupt). Nb = 625 at 2-D order 3, Dirichlet on bids 1 and 2 only. With four
# Dirichlet sides, or at Nb = 2401 like the twin above, it does NOT reproduce.
let ELS = 8, ORD = 3
    function build_cg(dev, out)
        ctx = init_finch("gcg_$(dev)"; verbose = false, linear = :cg,
                         target = dev === :julia ? JuliaCPUTarget() :
                                  MLIRTarget(out_dir = out, func_name = "gcg", device = dev))
        domain(2); mesh(MESH_QUAD; elsperdim = ELS); function_space(order = ORD)
        u = variable("u"); test_symbol("v")
        boundary(u, 1, BC_DIRICHLET, 0.0); boundary(u, 2, BC_DIRICHLET, 0.0)
        coefficient("f", (x, y, z, t) -> -(5*pi*pi/4) * sin(pi*x) * cos(pi*y/2))
        weak_form(u, "-grad(u)*grad(v) - f*v")
        return ctx, u
    end

    ctxj, uj = build_cg(:julia, "")
    solve(uj); Finch.run_emitted_julia!(ctxj.target, uj)
    jv = copy(vec(uj.values))
    @printf("    julia: %d nodes, max = %.8f\n", length(jv), maximum(jv))

    out = mktempdir()
    ctxm, um = build_cg(:cuda, out)
    solve(um)
    ok = true
    for stage in ("build", "run")
        try
            run(pipeline(`bash $(joinpath(out, "$stage.sh"))`; stdout = devnull, stderr = devnull))
        catch
            check(false, "cg cuda regression: $stage failed"); ok = false; break
        end
    end
    if ok
        readu() = collect(reinterpret(Float64,
            read(last(sort(filter(p -> occursin("u_", p),
                                  readdir(joinpath(out, "results"); join = true)))))))
        v1 = readu()
        rel = maximum(abs, jv .- v1) / maximum(abs, jv)
        @printf("    julia vs mlir-cuda  rel = %.3e\n", rel)
        check(rel < 1e-12, "CG/CUDA rank-0 dot: agrees with the Julia backend")
        # Determinism is the real signature — a correct-looking single run can
        # still be racy, so re-run the SAME binary.
        sums = Float64[sum(v1)]
        for _ in 1:2
            run(pipeline(`bash $(joinpath(out, "run.sh"))`; stdout = devnull, stderr = devnull))
            push!(sums, sum(readu()))
        end
        @printf("    repeat-run sums: %s\n", join((@sprintf("%.10f", s) for s in sums), "  "))
        check(maximum(sums) - minimum(sums) < 1e-9,
              "CG/CUDA rank-0 dot: repeated runs are deterministic")
    end
end

# ── Newton and Krylov on MLIR: outcome reporting, line search, guess, pow ─
# Each case compiles and runs a small project. `expect` is the driver's exit
# status: 0, 2 (linear solve failed) or 3 (Newton failed), each with its
# message on stdout. Twins compare against the Julia backend node by node.
println("\n", "=" ^ 74)
println("Newton / Krylov on MLIR — outcomes, line search, initial guess, pow, periodic")
println("=" ^ 74)
let devs = want_cuda ? (:cpu, :cuda) : (:cpu,)
    function prob(dev, out; form, solver = :bicgstab, nl = (;), lin = (;), ic = nothing,
                  bc = 1.0, coefs = ("f" => 2.0,), ts = false, periodic = nothing,
                  walls = 1:4, stepper = STEP_EULER_IMPLICIT, T = 0.03, dts = 0.01)
        ctx = init_finch("gnl"; verbose = false, linear = linear_solver(; method = solver, lin...),
                         nonlinear = nonlinear_solver(; nl...),
                         target = dev === :julia ? JuliaCPUTarget() :
                                  MLIRTarget(out_dir = out, func_name = "gnl", device = dev))
        domain(2); mesh(MESH_QUAD; elsperdim = 6, periodic = periodic); function_space(order = 2)
        u = variable("u"); test_symbol("v")
        for b in walls; boundary(u, b, BC_DIRICHLET, bc); end
        for (k, v) in coefs; coefficient(k, v); end
        ic === nothing || initial(u, ic)
        ts && (time_interval(0.0, T); time_stepper(stepper; dt = dts))
        weak_form(u, form)
        return ctx, u
    end
    function run_mlir(dev; kw...)
        out = mktempdir(); _, u = prob(dev, out; kw...); solve(u)
        run(pipeline(`bash $(joinpath(out, "build.sh"))`; stdout = devnull, stderr = devnull))
        buf = IOBuffer()
        p = run(pipeline(ignorestatus(`bash $(joinpath(out, "run.sh"))`); stdout = buf, stderr = buf))
        res = sort(filter(f -> startswith(basename(f), "u_step"),
                          readdir(joinpath(out, "results"); join = true));
                   by = f -> parse(Int, match(r"u_step(\d+)", basename(f))[1]))
        return p.exitcode, String(take!(buf)), isempty(res) ? Float64[] : readbin(last(res))
    end
    julia_vals(; kw...) = (ctx_u = prob(:julia, ""; kw...); solve(ctx_u[2]);
                           Finch.run_emitted_julia!(ctx_u[1].target, ctx_u[2]);
                           vec(copy(ctx_u[2].values)))
    kappa = "-(1+u*u)*grad(u)*grad(v) - f*v"
    cases = [
        (name = "starved Newton → exit 3", expect = 3, msg = "Newton did not converge",
         kw = (form = kappa, nl = (max_iter = 2,))),
        # BiCGSTAB(3) counts 3 iterations a cycle (0, 3, 6 > 4): the count it
        # reports must still exceed max_iter.
        (name = "starved BiCGSTAB(3) → exit 2", expect = 2, msg = "linear solve did not converge",
         kw = (form = "-grad(u)*grad(v) - f*v", solver = :bicgstabl, lin = (max_iter = 4, ell = 3))),
        (name = "zero RHS stays zero (no 0/0)", expect = 0, zero = true,
         kw = (form = "Dt(u)*v + grad(u)*grad(v)", solver = :cg, bc = 0.0, coefs = (), ic = 0.0, ts = true)),
        (name = "Dirichlet-only BiCGSTAB converges", expect = 0, twin = true,
         kw = (form = "-grad(u)*grad(v)", bc = 1.0, coefs = ())),
        (name = "line search + guess + pow, BiCGSTAB(4)", expect = 0, twin = true,
         kw = (form = "-pow(1+dot(grad(u),grad(u)),-0.5)*grad(u)*grad(v) - f*v", ic = 1.0,
               solver = :bicgstabl)),
        (name = "magnitude 1e6 converges", expect = 0, twin = true,
         kw = (form = "-(1+c*u*u)*grad(u)*grad(v) - f*v", bc = 1e6, coefs = ("f" => 2e6, "c" => 1e-12))),
        (name = "periodic x, Newton, Dirichlet on y walls", expect = 0, twin = true,
         kw = (form = kappa, periodic = :x, walls = (:ymin, :ymax),
               coefs = ("f" => (x, y, z, t) -> 2 + sin(2pi*x),))),
        (name = "BDF2 + Newton (past levels)", expect = 0, twin = true,
         kw = (form = "Dt(u)*v + (1+u*u)*grad(u)*grad(v) - f*v", ts = true, stepper = STEP_BDF2, ic = 0.0)),
        (name = "Crank–Nicolson, linear", expect = 0, twin = true,
         kw = (form = "Dt(u)*v + grad(u)*grad(v) - f*v", solver = :cg, ts = true,
               stepper = STEP_CRANK_NICOLSON, ic = 0.0)),
        (name = "RK4: stage Dirichlet values, IC off the BC", expect = 0, twin = true,
         kw = (form = "Dt(u)*v + grad(u)*grad(v) - f*v", solver = :cg, ts = true,
               stepper = STEP_RK, ic = 0.0, T = 0.002, dts = 1e-5, lin = (tol = 1e-13,))),
        (name = "RK4: one face in the mass, one in S", expect = 0, twin = true,
         kw = (form = "Dt(u)*v + grad(u)*grad(v) - f*v + Dt(u)*v*ds(xmax) + u*v*ds(ymax)", solver = :cg,
               ts = true, stepper = STEP_RK, ic = 0.0, walls = (:xmin, :ymin), T = 0.002, dts = 1e-5,
               lin = (tol = 1e-13,))),
        (name = "hK²-weighted lap, BiCGSTAB(2)", expect = 0, twin = true,
         kw = (form = "-grad(u)*grad(v) - f*v + 0.1*hK*hK*(lap(u) - f)*v", solver = :bicgstabl,
               lin = (tol = 1e-13, ell = 2))),
        (name = "magnitude 1e-12 not stopped early", expect = 0, twin = true,
         kw = (form = "-(1+c*u*u)*grad(u)*grad(v) - f*v", bc = 1e-12, coefs = ("f" => 2e-12, "c" => 1e24))),
    ]
    for c in cases, dev in devs
        code, log, vals = run_mlir(dev; c.kw...)
        ok = code == c.expect && (!haskey(c, :msg) || occursin(c.msg, log))
        if ok && get(c, :zero, false)
            ok = all(isfinite, vals) && maximum(abs, vals) == 0
        end
        if ok && get(c, :twin, false)
            jv = julia_vals(; c.kw...)
            rel = maximum(abs, jv .- vals) / maximum(abs, jv)
            @printf("    %-36s %-5s julia vs mlir rel = %.3e\n", c.name, dev, rel)
            ok = rel < 1e-8
        end
        check(ok, "$(c.name) [$dev]" * (ok ? "" : " (exit $code)"))
    end
end

# ── step schedules on MLIR: staggered fields, update, monitor ────────────
# Each case is one schedule project; twins compare every field and the
# monitor column against the Julia backend.
println("\n", "=" ^ 74)
println("Step schedules on MLIR — staggered fields, update, monitor, FE nonlinear, vector fields")
println("=" ^ 74)
let devs = want_cuda ? (:cpu, :cuda) : (:cpu,)
    joule(tgt) = begin
        init_finch("gsj"; verbose = false, linear = :cg, target = tgt)
        domain(2); mesh(MESH_QUAD; elsperdim = (16, 2)); function_space(order = 2)
        phi = variable("phi"); T = variable("T"); Tmax = variable("Tmax"); test_symbol("v")
        boundary(phi, :xmin, BC_DIRICHLET, 1.0); boundary(phi, :xmax, BC_DIRICHLET, 0.0)
        boundary(T, :xmin, BC_DIRICHLET, 0.0);   boundary(T, :xmax, BC_DIRICHLET, 0.0)
        coefficient("s0", 1.0); coefficient("a", 1.0); coefficient("k", 0.1)
        time_interval(0.5); time_stepper(STEP_BDF2; dt = 0.05)
        weak_form(phi, "s0*pow(1 + a*old(T), -1)*grad(phi)*grad(v)")   # lagged: T's past level
        weak_form(T, "Dt(T)*v + k*grad(T)*grad(v) - s0*pow(1 + a*T, -1)*dot(grad(phi), grad(phi))*v")
        step_schedule(phi, T, update(Tmax => "ifelse(T > Tmax, T, Tmax)"),
                      monitor("power", "s0*pow(1 + a*T, -1)*dot(grad(phi), grad(phi))"),
                      monitor("current", "s0*pow(1 + a*T, -1)*dot(grad(phi), normal)*ds(xmax)"),
                      monitor("heat_out", "k*dot(grad(T), normal)*ds + T"))
        solve(); (phi, T, Tmax)
    end
    cdi(tgt) = begin
        init_finch("gsc"; verbose = false, linear = :cg, target = tgt)
        domain(2); mesh(MESH_QUAD; elsperdim = 20, periodic = :x); function_space(order = 1)
        phi = variable("phi"); test_symbol("v")
        initial(phi, (x, y, z, t) -> 0.5 * (1 - tanh((sqrt((x - 0.5)^2 + (y - 0.5)^2) - 0.2) / 0.1)))
        coefficient("u", [1.0, 0.0]); coefficient("ge", 0.05); coefficient("delta", 1e-12)
        time_interval(0.05); time_stepper(STEP_EULER_EXPLICIT; dt = 0.001)
        weak_form(phi, "Dt(phi)*v - phi*dot(u, grad(v)) + ge*dot(grad(phi), grad(v))" *
                       " - (phi - phi*phi)*pow(dot(grad(phi), grad(phi)) + delta, -0.5)*dot(grad(phi), grad(v))")
        step_schedule(phi, monitor("mass", "phi"))
        solve(); (phi,)
    end
    # Vector fields: a nonlinear vector unknown (backward Euler + Newton) with
    # Dirichlet per component (one t-dependent) and a `ds` term reading the
    # field T; T with a nonlinear radiation `ds` term reading the vector
    # field w; a vector running maximum updated by tuple and by component;
    # monitors over a vector and its gradient.
    vecfields(tgt) = begin
        init_finch("gsv"; verbose = false, linear = :bicgstab,
                   nonlinear = nonlinear_solver(rtol = 1e-11, max_iter = 20), target = tgt)
        domain(2); mesh(MESH_QUAD; elsperdim = (8, 4)); function_space(order = 2)
        w = variable("w"; kind = VAR_VECTOR); T = variable("T")
        wmax = variable("wmax"; kind = VAR_VECTOR); test_symbol("v")
        boundary(w[1], :xmin, BC_DIRICHLET, 1.0); boundary(w, :xmax, BC_DIRICHLET, 0.0)
        boundary(w[2], :ymin, BC_DIRICHLET, (x, y, z, t) -> 2*x*t)
        boundary(T, :xmin, BC_DIRICHLET, 1.0)
        initial(w, [(x, y, z, t) -> 1 - x, 0.0]); initial(T, 0.5)
        coefficient("k", 0.1)
        time_interval(0.2); time_stepper(STEP_EULER_IMPLICIT; dt = 0.02)
        weak_form(w, "Dt(w)*v + k*grad(w)*grad(v) + w[1]*w[2]*v[1] + pow(w[2], 3)*v[2] - T*v[2]" *
                     " + T*w[2]*v[2]*ds(ymax)")
        weak_form(T, "Dt(T)*v + k*grad(T)*grad(v) - 0.5*dot(w, w)*v + 0.1*(pow(T, 4) - 0.5)*v*ds(xmax)")
        step_schedule(w, T,
                      update(wmax => ("ifelse(w[1] > wmax[1], w[1], wmax[1])", "wmax[2]")),
                      update(wmax[2] => "ifelse(w[2] > wmax[2], w[2], wmax[2])"),
                      monitor("ke", "dot(w, w)"), monitor("dw", "grad(w)[1,1] + grad(w)[2,2]"))
        solve(); (w, T, wmax)
    end
    # A past level read only in the right-hand side, so not by the operator's assembly.
    lagged(tgt) = begin
        init_finch("gsl"; verbose = false, linear = :cg, target = tgt)
        domain(2); mesh(MESH_QUAD; elsperdim = 8); function_space(order = 2)
        T = variable("T"); q = variable("q"); test_symbol("v")
        initial(T, (x, y, z, t) -> x^2 + y); initial(q, 0.0)
        time_interval(0.02); time_stepper(STEP_EULER_IMPLICIT; dt = 0.005)
        weak_form(q, "Dt(q)*v + grad(q)*grad(v) - old(T)*v - old(T, 2)*v*ds(xmax)")
        step_schedule(update(T => "T + t"), q, monitor("m", "q"))
        solve(); (T, q)
    end
    # A monolithic group solved by Newton: Cahn–Hilliard, c by BDF2 and μ
    # algebraic, periodic in x and y; the solver settings are the group's own
    # (BiCGSTAB(4), the method a coupled group needs).
    chgroup(tgt) = begin
        init_finch("gsm"; verbose = false, linear = :cg, target = tgt)
        domain(2); mesh(MESH_QUAD; elsperdim = 12, periodic = (:x, :y)); function_space(order = 1)
        c = variable("c"); mu = variable("mu"); test_symbol("v")
        initial(c, (x, y, z, t) -> 0.2 * cos(2pi * x) * cos(4pi * y))
        time_interval(0.01); time_stepper(STEP_BDF2; Nsteps = 10)
        weak_form(c, "Dt(c)*v + 0.01*dot(grad(mu), grad(v))")
        weak_form(mu, "mu*v - (pow(c, 3) - c)*v - 0.001*dot(grad(c), grad(v))")
        step_schedule(monolithic(c, mu; linear = linear_solver(method = :bicgstabl, tol = 1e-12),
                                 nonlinear = nonlinear_solver(rtol = 1e-11, max_iter = 20)),
                      monitor("mass", "c"), monitor("ch2", "c*c"))
        solve(); (c, mu)
    end
    # Two-way coupled Joule heating, iterated to tolerance every Crank–Nicolson
    # step: σ(T) in φ's equation, φ in T's source (read at both levels); φ by
    # BiCGSTAB (its own settings), T by the default CG.
    jouleseg(tgt) = begin
        init_finch("gss"; verbose = false, linear = :cg, target = tgt)
        domain(2); mesh(MESH_QUAD; elsperdim = (16, 2)); function_space(order = 2)
        phi = variable("phi"); T = variable("T"); test_symbol("v")
        boundary(phi, :xmin, BC_DIRICHLET, 1.0); boundary(phi, :xmax, BC_DIRICHLET, 0.0)
        boundary(T, :xmin, BC_DIRICHLET, 0.0);   boundary(T, :xmax, BC_DIRICHLET, 0.0)
        coefficient("k", 0.1)
        time_interval(0.5); time_stepper(STEP_CRANK_NICOLSON; Nsteps = 10)
        weak_form(phi, "pow(1 + T, -1)*grad(phi)*grad(v)")
        weak_form(T, "Dt(T)*v + k*grad(T)*grad(v) - pow(1 + T, -1)*dot(grad(phi), grad(phi))*v")
        step_schedule(segregated(with(phi; linear = linear_solver(method = :bicgstab, tol = 1e-12)), T;
                                 max_iter = 30, tol = 1e-9),
                      monitor("power", "pow(1 + T, -1)*dot(grad(phi), grad(phi))"))
        solve(); (phi, T)
    end
    lastrow(dir) = parse.(Float64, split(readlines(joinpath(dir, "results", "monitors.csv"))[end], ","))
    for (name, build, nsteps) in (("staggered Joule heating", joule, 10), ("CDI, x-periodic", cdi, 50),
                                  ("vector fields, BE Newton", vecfields, 10),
                                  ("past levels in the right-hand side", lagged, 4),
                                  ("monolithic Cahn–Hilliard", chgroup, 10),
                                  ("segregated Joule heating", jouleseg, 10))
        jdir = mktempdir(); vs = build(JuliaCPUTarget(out_dir = jdir))
        Finch.run_emitted_julia!(Finch.current_context().target, vs...)
        for dev in devs
            dir = mktempdir(); build(MLIRTarget(out_dir = dir, func_name = "gs", device = dev))
            ok = all(st -> success(pipeline(`bash $(joinpath(dir, "$st.sh"))`;
                                            stdout = devnull, stderr = devnull)), ("build", "run"))
            if ok
                rel = maximum(maximum(abs, vec(permutedims(v.values)) .- readbin(joinpath(dir, "results",
                              "$(v.name)_step$nsteps.bin"))) / maximum(abs, v.values) for v in vs)
                mrel = maximum(abs, lastrow(dir) .- lastrow(jdir)) / maximum(abs, lastrow(jdir))
                @printf("    %-26s %-5s fields rel = %.3e  monitor rel = %.3e\n", name, dev, rel, mrel)
                ok = rel < 1e-7 && mrel < 1e-7
            end
            check(ok, "schedule twin: $name [$dev]")
        end
    end
end

println("\n", "=" ^ 74)
if isempty(failures)
    println("ALL CHECKS PASSED")
else
    println("$(length(failures)) FAILURE(S):")
    for f in failures; println("  - ", f); end
    exit(1)
end
