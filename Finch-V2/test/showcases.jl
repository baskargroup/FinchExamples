#==============================================================================
test/showcases.jl — opt-in physics checks for the big showcase examples

    julia --project=. test/showcases.jl              # all
    julia --project=. test/showcases.jl plume        # substring filter

The showcases are the large, visually interesting runs — spinodal
decomposition, the orbiting source, the 3-D droplet and plume. They have no
closed-form solution, so instead of a recorded L∞ each asserts a PHYSICS
INVARIANT: a maximum principle, a conserved quantity, a curvature law, a
transport contrast. Those hold regardless of mesh or step count, so they
survive retuning the example in a way a pinned number would not.

Kept SEPARATE from `test/mlir_goldens.jl` on purpose. Goldens are small and
canonical, with recorded numbers, and cheap enough to run after any codegen
change. These are minutes of iree-compile plus simulation each — worth running
before a release or after touching the nonlinear path, not routinely.

Requires `iree-compile` and cmake.
==============================================================================#

using Printf

const ROOT   = normpath(joinpath(@__DIR__, ".."))
const EX_DIR = joinpath(ROOT, "examples")
const OUT    = joinpath(ROOT, "output")

filters = filter(a -> !startswith(a, "--"), ARGS)

readbin(p) = collect(reinterpret(Float64, read(p)))

function run_example(example)
    for (stage, cmd) in (("gen",   `julia --project=$ROOT $(joinpath(EX_DIR, example * ".jl"))`),
                         ("build", `bash $(joinpath(OUT, example, "build.sh"))`),
                         ("run",   `bash $(joinpath(OUT, example, "run.sh"))`))
        buf = IOBuffer()
        try
            run(pipeline(cmd; stdout = buf, stderr = buf))
        catch
            tail = join(split(strip(String(take!(buf))), "\n")[max(1, end-12):end], "\n")
            error("$example: $stage FAILED\n$tail")
        end
    end
end

# `step = :last` takes the latest snapshot on disk.
function solution(example, step; field = "u")
    dir = joinpath(OUT, example, "results")
    step === :last && (step = maximum(parse(Int, m[1]) for f in readdir(dir)
                       for m in (match(Regex("^$(field)_step(\\d+)\\.bin\$"), f),) if m !== nothing))
    u  = readbin(joinpath(dir, "$(field)_step$(step).bin"))
    xy = readbin(joinpath(OUT, example, "data", "grid_nodes.bin"))
    return u, reshape(xy, length(xy) ÷ length(u), :)
end

# Fresh results every run: a stale snapshot from an interrupted run is worse than
# no snapshot, because it looks like data.
purge(example) = rm(joinpath(OUT, example, "results"); recursive = true, force = true)

cases = [
    (name = "mlir_heat_2d_checkerboard", step = 20, kind = :custom,
     note = "discontinuous checkerboard kappa — maximum principle",
     check = (u, X) -> begin
         # No source and homogeneous Dirichlet: a discontinuous coefficient
         # must not break the discrete maximum principle. IC peak is 1.
         lo, hi = minimum(u), maximum(u)
         (lo > -1e-9 && hi < 1.0 && hi > 0.5,
          "0 <= u < 1 (got [$(round(lo; sigdigits=3)), $(round(hi; digits=5))])")
     end),

    (name = "mlir_phase_separation_2d", step = 500, kind = :custom,
     note = "spinodal decomposition — separates to the +/-1 wells",
     check = (u, X) -> begin
         # Starts as a near-uniform mixture (|u| < 0.2) and must end up
         # saturated in BOTH wells, without overshooting them.
         lo, hi = minimum(u), maximum(u)
         (lo > -1.0001 && hi < 1.0001 && lo < -0.9 && hi > 0.9,
          "separated into both wells within [-1,1] " *
          "(got [$(round(lo; digits=5)), $(round(hi; digits=5))])")
     end),

    (name = "mlir_orbiting_source_2d", step = 200, kind = :custom,
     note = "orbiting source, t-dep ifelse conductivity",
     check = (u, X) -> begin
         # Positive source into a plate held at 0: the field must heat up
         # and stay non-negative.
         lo, hi = minimum(u), maximum(u)
         (lo > -1e-6 && hi > 0.5 && hi < 5.0,
          "heated and non-negative (got [$(round(lo; sigdigits=3)), $(round(hi; digits=4))])")
     end),

    (name = "mlir_porous_plume_3d", step = 200, kind = :custom,
     note = "3-D degenerate nonlinear diffusion through permeability channels",
     check = (u, X) -> begin
         n = size(X, 2)
         # Sealed faces + a conservative Galerkin discretisation ⇒ total mass
         # is exactly conserved. Trapezoidal weights on the uniform hex grid
         # (boundary nodes carry 1/2 per on-boundary coordinate) give the true
         # integral; a plain nodal mean does NOT and drifts several percent.
         onb(v) = abs(v) < 1e-9 || abs(v - 1) < 1e-9
         w  = [0.5^(onb(X[1,i]) + onb(X[2,i]) + onb(X[3,i])) for i in 1:n]
         m  = sum(w[i] * u[i] for i in 1:n)
         m0 = sum(w[i] * 2.0 * exp(-60 * ((X[1,i]-0.15)^2 + (X[2,i]-0.5)^2 +
                                          (X[3,i]-0.5)^2)) for i in 1:n)
         mass_ok = abs(m - m0) / m0 < 1e-6
         # Downstream of the source, the high-permeability channels must hold
         # markedly more tracer than the tight rock between them.
         far  = [i for i in 1:n if X[1,i] > 0.35]
         chan = [i for i in far if sin(4pi*X[2,i]) * sin(4pi*X[3,i]) > 0]
         tight= [i for i in far if sin(4pi*X[2,i]) * sin(4pi*X[3,i]) <= 0]
         contrast = (sum(u[chan]) / length(chan)) / (sum(u[tight]) / length(tight))
         # Galerkin undershoot at a degenerate front: bounded, no limiter.
         under_ok = minimum(u) > -0.08 * maximum(u)
         (mass_ok && contrast > 2.5 && under_ok,
          "mass conserved (rel $(round(abs(m-m0)/m0; sigdigits=2))), " *
          "channel contrast $(round(contrast; digits=2))x, " *
          "undershoot $(round(minimum(u); digits=4)) vs peak $(round(maximum(u); digits=4))")
     end),

    (name = "mlir_allen_cahn_3d", step = 300, kind = :custom,
     note = "3-D droplet: Newton x hex geometry, curvature-driven shrinkage",
     check = (u, X) -> begin
         # |u| <= 1, and the droplet (the u > 0 region) must have SHRUNK
         # relative to its initial volume — that is mean-curvature flow.
         lo, hi = minimum(u), maximum(u)
         frac   = count(>(0.0), u) / length(u)
         bounded = lo > -1.0001 && hi < 1.0001
         (bounded && 0.045 < frac < 0.060,
          "|u| <= 1 and droplet shrank to frac=$(round(frac; digits=5)) " *
          "from 0.0938 (got [$(round(lo; digits=4)), $(round(hi; digits=4))])")
     end),

    # --- step schedules (multi-variable / post-step entries) -------------
    (name = "mlir_cdi_periodic_2d", step = :last, field = "phi", kind = :custom,
     note = "CDI slotted disk, one solid-body turn (FE, nonlinear sharpening)",
     check = (u, X) -> begin
         u0, _ = solution("mlir_cdi_periodic_2d", 0; field = "phi")
         mass = [parse(Float64, split(r, ",")[3])
                 for r in readlines(joinpath(OUT, "mlir_cdi_periodic_2d", "results", "monitors.csv"))[2:end]]
         drift = maximum(abs, mass .- mass[1]) / mass[1]
         # Shape change after one turn is reported, not asserted: it depends
         # on the initial shape (sharp corners change most).
         back  = maximum(abs, u .- u0)
         (drift < 1e-5 && -0.01 < minimum(u) && maximum(u) < 1.01,
          "mass drift $(round(drift; sigdigits=2)), phi in [$(round(minimum(u); digits=4)), " *
          "$(round(maximum(u); digits=4))], max|phi - phi0| after one turn $(round(back; digits=3))")
     end),

    (name = "mlir_rf_ablation_2d", step = 120, field = "T", kind = :custom,
     note = "RF ablation: φ / bioheat T / Arrhenius damage, staggered",
     check = (u, X) -> begin
         d = joinpath(OUT, "mlir_rf_ablation_2d", "results")
         tmax = readbin(joinpath(d, "Tmax_step120.bin"))
         rows = [parse.(Float64, split(r, ",")) for r in readlines(joinpath(d, "monitors.csv"))[2:end]]
         power, lesion = getindex.(rows, 3), getindex.(rows, 4)
         peak = maximum(u) - 273.15
         ok = 55 < peak < 80 && all(tmax .>= u .- 1e-12) && all(diff(lesion) .>= 0) &&
              lesion[end] > 1e-5 && power[end] < power[2]
         (ok, "peak $(round(peak; digits=1)) C, lesion $(round(1e6*lesion[end]; digits=1)) mm^2, " *
              "power $(round(power[2]; digits=1)) -> $(round(power[end]; digits=1)) W/m")
     end),

    (name = "mlir_cahn_hilliard_2d", step = :last, field = "c", kind = :custom,
     note = "Cahn–Hilliard as one monolithic (c, μ) group, BDF2 + Newton + BiCGSTAB(4)",
     check = (c, X) -> begin
         rows = [parse.(Float64, split(r, ",")) for r in
                 readlines(joinpath(OUT, "mlir_cahn_hilliard_2d", "results", "monitors.csv"))[2:end]]
         mass, energy = getindex.(rows, 3), getindex.(rows, 4)
         # The mean of c is conserved; the free energy falls every step; the
         # phases separate to ±1 without leaving that range by much.
         drift = maximum(abs, mass .- mass[1])
         ok = drift < 1e-10 && energy[end] < 0.7 * energy[1] && all(diff(energy) .< 0) &&
              maximum(abs, c) < 1.1 && maximum(c) > 0.9 && minimum(c) < -0.9
         (ok, "mass drift $(round(drift; sigdigits=2)), energy $(round(energy[1]; sigdigits=4)) -> " *
              "$(round(energy[end]; sigdigits=4)), c in [$(round(minimum(c); digits=3)), $(round(maximum(c); digits=3))]")
     end),

    (name = "mlir_joule_heating_2d", step = :last, field = "T", kind = :custom,
     note = "two-way Joule heating, segregated(phi, T) to tolerance every CN step",
     check = (T, X) -> begin
         d = joinpath(OUT, "mlir_joule_heating_2d", "results")
         rows = [parse.(Float64, split(r, ",")) for r in readlines(joinpath(d, "monitors.csv"))[2:end]]
         power, passes = getindex.(rows, 3)[2:end], getindex.(rows, 5)[2:end]
         peak = readbin(joinpath(d, "Tpeak_step50.bin"))
         # Every step converges before max_iter; heating only (T ≥ 0); the
         # metal's rising resistance lowers the power at fixed voltage.
         ok = all(1 .< passes .< 25) && minimum(T) > -1e-9 && all(peak .>= T .- 1e-12) &&
              power[end] < 0.8 * power[1]
         (ok, "passes $(Int(minimum(passes)))-$(Int(maximum(passes))), power " *
              "$(round(power[1]; digits=3)) -> $(round(power[end]; digits=3)), max T $(round(maximum(T); digits=3))")
     end),

    (name = "mlir_thermoelastic_plate_2d", step = 50, field = "T", kind = :custom,
     note = "laser-heated plate: T with radiation, vector u on rollers + nonlinear spring",
     check = (T, X) -> begin
         d = joinpath(OUT, "mlir_thermoelastic_plate_2d", "results")
         rd(f) = readbin(joinpath(d, "$(f)_step50.bin"))
         u, umax, Tpeak = rd("u"), rd("umax"), rd("Tpeak")      # blocked by component
         rows = [parse.(Float64, split(r, ",")) for r in readlines(joinpath(d, "monitors.csv"))[2:end]]
         heat, dil = getindex.(rows, 3), getindex.(rows, 4)
         # A heat source and radiation to 0 keep T positive; the running
         # maxima bound the fields; the laser only adds heat; the plate expands.
         ok = 0 < minimum(T) && maximum(T) < 2 && all(Tpeak .>= T .- 1e-12) &&
              all(umax .>= abs.(u) .- 1e-12) && all(diff(heat) .> 0) && dil[end] > 0
         (ok, "T in [$(round(minimum(T); sigdigits=3)), $(round(maximum(T); digits=3))], " *
              "heat $(round(heat[end]; digits=4)), dilatation $(round(dil[end]; sigdigits=3)), " *
              "max|u| $(round(maximum(abs, u); sigdigits=3))")
     end),
]

chosen = isempty(filters) ? cases :
         filter(c -> any(occursin(p, c.name) for p in filters), cases)

failures = String[]
println("=" ^ 74)
println("Showcase physics checks — $(length(chosen)) example(s)")
println("=" ^ 74)

for c in chosen
    @printf("\n%-30s %s\n", c.name, c.note)
    purge(c.name)
    run_example(c.name)
    u, X = solution(c.name, c.step; field = get(c, :field, "u"))
    ok, msg = c.check(u, X)
    println("    ", msg)
    for (cond, label) in ((ok, "$(c.name): $msg"),
                          (all(isfinite, u), "$(c.name): all finite"))
        cond || push!(failures, label)
        println(cond ? "    ok   $label" : "    FAIL $label")
    end
end

println("\n", "=" ^ 74)
if isempty(failures)
    println("ALL SHOWCASE CHECKS PASSED")
else
    println("$(length(failures)) FAILURE(S):")
    for f in failures; println("  - ", f); end
    exit(1)
end
