#==============================================================================#
# 1D unsteady convection-diffusion with variational multiscale stabilization:
# quasi-static and time-dependent (dynamic) fine scales at small time steps.
#
#   u_t + a u_x = nu u_xx  on [0, 1],  u(0) = 1, u(1) = 0, u = 0 at t = 0
#
# The steady state has a boundary layer at x = 1. CG, linear elements, BDF2 (BDF1 on the
# first step). Finch V2; run with ./run.sh.
#
# Fine scale u' = -tau R, R = (b0 u + b1 uo + b2 uoo)/dt + a u_x (nu u_xx = 0 on P1).
#   CD_METHOD=galerkin  no stabilization
#   CD_METHOD=qs        quasi-static fine scale, tau = (alpha^2 + (2a/h)^2 + C_I (4nu/h^2)^2)^-1/2,
#                       alpha = b0/dt. tau -> dt/b0 as dt -> 0: the stabilization vanishes.
#   CD_METHOD=dss       time-dependent fine scale (Codina et al. 2007), stored as a nodal field:
#                       tau_s = ((2a/h)^2 + C_I (4nu/h^2)^2)^-1/2, tau_d = (alpha + 1/tau_s)^-1,
#                       T' = (b1 up^o + b2 up^oo)/dt, u' = -tau_d (R + T'),
#                       stored by the L2 projection (up, v) = (u', v) (Finch has no per-element
#                       or integration-point fields). reference_gauss.jl stores u' at the
#                       Gauss points instead.
#   CD_METHOD=oss       orthogonal subscales (Codina 2000): u' = -tau_s (R - P(R)) = -tau_s (a u_x - pr),
#                       pr = P(a u_x), the L2 projection onto the nodes, from the previous step
#                       (the time derivative is in the finite element space and drops out).
# CD_CASE=pulse: periodic [0, 1], no boundary; a square pulse on [0.2, 0.4] carried once around
#   (defaults NEL 100, nu 5e-4: cell Peclet 10; T = 1). Exact: the pulse shifted by a t and
#   smoothed by diffusion, 0.5 (erf((x - 0.2 - t)/sqrt(4 nu t)) - erf((x - 0.4 - t)/sqrt(4 nu t))).
# Options (environment): CD_CASE (layer, pulse), CD_METHOD, CD_DT (default 0.01), CD_NEL (50; pulse 100),
#   CD_NU (1e-3; pulse 5e-4), CD_T (2; pulse 1), CDI_OUTDIR (output folder).
#==============================================================================#

include(joinpath(@__DIR__, "..", "..", "common.jl"))

envf(k, d) = parse(Float64, get(ENV, k, string(d)))
envi(k, d) = parse(Int, get(ENV, k, string(d)))

const METHOD = lowercase(get(ENV, "CD_METHOD", "dss"))
METHOD in ("galerkin", "qs", "dss", "oss") || error("CD_METHOD must be galerkin, qs, dss or oss")
const CASE  = lowercase(get(ENV, "CD_CASE", "layer"))
CASE in ("layer", "pulse") || error("CD_CASE must be layer or pulse")
const PULSE = CASE == "pulse"
const NEL   = envi("CD_NEL", PULSE ? 100 : 50)
const NU    = envf("CD_NU", PULSE ? 5e-4 : 1e-3)
const AVEL  = 1.0
const CI    = 36.0
const T_END = envf("CD_T", PULSE ? 1.0 : 2.0)
const NSTEPS = ceil(Int, T_END / envf("CD_DT", 0.01) - 1e-9)
const DT    = T_END / NSTEPS

const OUT_DIR  = joinpath(@__DIR__, get(ENV, "CDI_OUTDIR", joinpath("output", METHOD)))
const PROJ_DIR = joinpath(OUT_DIR, "finch")
mkpath(PROJ_DIR)

ctx = init_finch("cdss1d"; verbose = false, finch_solver_kwargs(:bicgstab; tol = 1e-12, max_iter = 2000)...,
                 target = finch_target("cdss1d", PROJ_DIR))
domain(1)
PULSE ? mesh(MESH_LINE; elsperdim = NEL, periodic = :x) : mesh(MESH_LINE; elsperdim = NEL)
function_space(order = 1)

u    = variable("u")
uo   = variable("uo")
uoo  = variable("uoo")
up   = variable("up")      # stored fine scale u'
upo  = variable("upo")
upoo = variable("upoo")
pr   = variable("pr")      # oss: projection of a u_x
test_symbol("v")

if PULSE
    # 1 inside (0.2, 0.4), 0.5 at the two edge nodes, 0 outside
    pulse0(x) = ifelse(x > 0.2 + 1e-9, 1.0, 0.0) * ifelse(x < 0.4 - 1e-9, 1.0, 0.0) +
                ifelse(abs(x - 0.2) < 1e-9, 0.5, 0.0) + ifelse(abs(x - 0.4) < 1e-9, 0.5, 0.0)
    for w in (u, uo, uoo); initial(w, (x, y, z, t) -> pulse0(x)); end
else
    boundary(u, 1, BC_DIRICHLET, 1.0)
    boundary(u, 2, BC_DIRICHLET, 0.0)
end

coefficient("nu", NU); coefficient("a", AVEL); coefficient("ci", CI); coefficient("idt", 1.0 / DT)
stepcoef(lo, hi) = (x, y, z, t) -> ifelse(t < 1.5 * DT, lo, hi)
coefficient("b0", stepcoef( 1.0,  1.5))
coefficient("b1", stepcoef(-1.0, -2.0))
coefficient("b2", stepcoef( 0.0,  0.5))

const ALPHA = "(b0*idt)"
const STAT  = "((2*a/hK)*(2*a/hK) + ci*(4*nu/(hK*hK))*(4*nu/(hK*hK)))"   # 1/tau_s^2
const TAUQ  = "pow($ALPHA*$ALPHA + $STAT, -0.5)"
const TAUS  = "pow($STAT, -0.5)"
const TAUD  = "(1/($ALPHA + pow($STAT, 0.5)))"
resid(w) = "(idt*(b0*$w + b1*uo + b2*uoo) + a*grad($w))"
const TP    = "(idt*(b1*upo + b2*upoo))"

galerkin = "idt*(b0*u + b1*uo + b2*uoo)*v + a*grad(u)*v + nu*grad(u)*grad(v)"
f_u = METHOD == "galerkin" ? galerkin :
      METHOD == "qs"       ? galerkin * " + $TAUQ*$(resid("u"))*a*grad(v)" :
      METHOD == "oss"      ? galerkin * " + $TAUS*(a*grad(u) - pr)*a*grad(v)" :
      galerkin * " + $TAUD*($(resid("u")) + $TP)*a*grad(v)" *
                 " - $ALPHA*$TAUD*$(resid("u"))*v + ($TAUD/$TAUS)*$TP*v"
weak_form(u, f_u)
# fine-scale update, after u: (up, v) = -(tau_d (R(u) + T'), v)
weak_form(up, "up*v + $TAUD*($(resid("u")) + $TP)*v")
# oss: projection of the convective term, after u (used in the next step)
weak_form(pr, "pr*v - a*grad(u)*v")

sol(m) = linear_solver(method = m, preconditioner = :jacobi, tol = 1e-12, max_iter = 2000)
time_interval(T_END)
time_stepper(STEP_EULER_IMPLICIT; Nsteps = NSTEPS, store_trajectory = true,
             snapshot_every = max(1, NSTEPS ÷ 20))
step_schedule(update(uoo => "uo"), update(uo => "u"),
              update(upoo => "upo"), update(upo => "up"),
              with(u; linear = sol(:bicgstab)),
              (METHOD == "dss" ? (with(up; linear = sol(:cg)),) : ())...,
              (METHOD == "oss" ? (with(pr; linear = sol(:cg)),) : ())...)

println("case $CASE, method $METHOD: NEL = $NEL, nu = $NU, cell Peclet = $(AVEL / NEL / (2NU)), dt = $DT, steps = $NSTEPS, Courant = $(AVEL * DT * NEL)")
t0 = time()
solve()
finch_run!(ctx, u, up)
println("run time = ", round(time() - t0, digits = 1), " s")

x = ctx.grid.nodes[1, :]
times, fields = read_snapshots(PROJ_DIR)
check_final_time(times, T_END)
uf = final_values(fields, "u"); upf = final_values(fields, "up")
p = sortperm(x)
writedlm(joinpath(OUT_DIR, "solution.csv"), [x[p] uf[p] upf[p]], ',')
println("min u = $(minimum(uf)), max u = $(maximum(uf))")
