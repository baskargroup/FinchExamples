#==============================================================================#
# 2D incompressible Navier-Stokes: projection method with a linearized
# convective term, variational multiscale (VMS) stabilization and weak
# (Nitsche) Dirichlet conditions.
#
#
# Continuity:  theta11 div(u) = 0
# Momentum:    theta21 du/dt + s theta22 div(u a) + (1 - s) theta22 a.grad(u)
#                                          - theta23 lap(u) + theta24 grad(p) = 0
#
#
#   a = gam1 u^o + gam2 u^oo        the convecting velocity, known
#
#   s = 0 advective, 1/2 skew symmetric, 1 conservative form
#
#
# Where the code differs from the note (Finch V2 limits):
#   - h_b of the Nitsche penalty is hK (hx, hy on a graded mesh): the element
#     metric tensor of Finch (`metric`, used for tau) is not available in
#     surface integrals.
#   - Finch has no tensor-vector product: the surface terms are written per
#     component.
#   - Linear elements: the second derivatives of the basis are zero, so the
#     viscous term of R would be missing and R would not vanish for the exact
#     solution (in Poiseuille flow the pressure gradient then comes out as
#     exact*(1 - beta_o tau/dt)). It is recovered from the convecting
#     velocity: ga_i = L2 projection of grad(a_i), lap(u_i) ~ div(ga_i)
#     (NS_VISCR=proj, default; none leaves the term out). At order 2 R has
#     lap(ut) itself.
#   - A pressure with no Dirichlet boundary (cavity) is fixed up to a constant:
#     the term preg*phat*q, NS_PREG times the Poisson diagonal, pins it.
#
# Cases (CDI_CASE, as in the other examples):
#   cavity  lid-driven cavity on the unit square, lid u = (1, 0), Re = 100,
#           from rest to the steady state; the centreline velocities are written
#           to centerline_u.csv and centerline_v.csv (the plot scripts compare them
#           with Ghia, Ghia and Shin, JCP 48 (1982) 387).
#   channel plane Poiseuille flow in [0, 4] x [0, 1], Re = 100: parabolic
#           inflow u = (4y(1 - y), 0) and no-slip walls by Nitsche; outlet
#           with zero normal velocity gradient (Neumann form of g_ut) and
#           phat = 0 by Nitsche. Exact: the inflow profile everywhere and
#           dp/dx = -8/Re.
#   tgv     Taylor-Green vortex in the periodic unit square, Re = 100:
#           u = (sin(2 pi x) cos(2 pi y), -cos(2 pi x) sin(2 pi y)) F(t),
#           p = (cos(4 pi x) + cos(4 pi y)) F^2/4, F = exp(-8 pi^2 t/Re).
#           No boundary terms; velocity and pressure errors at the end.
#   decay   no-slip decay in a box (the energy test of the linearized Navier-
#           Stokes paper): unit square, walls at rest, u0 from the stream
#           function sin^2(pi x) sin^2(pi y), Re = 1000, 32 x 32, t in [0, 35].
#           The kinetic energy must decay monotonically; compared for
#           s = 0, 1/2, 1 at Courant numbers C = max|u0| dt/h = 1 and 5
#           (NS_DTFAC = 2 C, since dt = NS_DTFAC * 0.5 h/pi here).
#   tgv3d   3D Taylor-Green vortex in the periodic unit cube (hexahedra):
#           u = (sin kx cos ky cos kz, -cos kx sin ky cos kz, 0), k = 2 pi.
#           NS_RE is the usual Reynolds number U L/nu with L = 1/k (default
#           100), so theta23 = 1/(k Re); NS_T is in units of L/U (default 10).
#           No exact solution: kinetic energy and dissipation rate in time.
#           Krylov solvers by default (NS_LINEAR=krylov).
#
# Options (environment): NS_RE, NS_NEL, NS_T, NS_DTFAC (dt = NS_DTFAC * 0.5 dx/U),
#   NS_DT (the time step itself, instead of NS_DTFAC),
#   NS_S (0.5), NS_BDF (2; the first step is BDF1), NS_EXTRAP (2; first step 1),
#   NS_ORDER (1; 2 = biquadratic, with lap(ut) in R), NS_VMS (1; 0 is plain Galerkin), NS_CI (36; 60 at order 2), NS_CB (Nitsche penalty, 4),
#   NS_PREG (1e-6), NS_BC (nitsche; strong is for debugging only),
#   NS_CONVBC (inflow; all puts u^D in the convective wall term on outflow too),
#   NS_LINEAR (lu, or krylov: BiCGSTAB for ut, CG for phat and u), NS_FRAMES,
#   NS_SOLVERS (default; split = BiCGSTAB(l) for ut, CG for phat, u and the
#   gradient projections, on any target),
#   NS_GRADE (0; beta > 0 grades the cavity or channel mesh toward the walls with
#   the map x = (1 + tanh(beta (2 xi - 1))/tanh(beta))/2; the Nitsche penalty
#   then uses the element size normal to the wall, hx or hy, in place of the
#   single size hK; NS_GRADEH=hK keeps hK, a diagnostic).
# Run with ./run.sh; FINCH_TARGET picks the Julia or the MLIR target (../common.jl).
#==============================================================================#

include(joinpath(@__DIR__, "..", "common.jl"))   # Finch, FINCH_TARGET switch, helpers

const CASE = lowercase(get(ENV, "CDI_CASE", "cavity"))
CASE in ("cavity", "channel", "tgv", "tgv3d", "decay") || error("CDI_CASE must be cavity, channel, tgv, tgv3d or decay")
const D = CASE == "tgv3d" ? 3 : 2            # space dimension

const OUT_DIR  = joinpath(@__DIR__, get(ENV, "CDI_OUTDIR", joinpath("output", CASE)))
const PROJ_DIR = joinpath(OUT_DIR, "finch")
mkpath(PROJ_DIR)

envf(k, d) = parse(Float64, get(ENV, k, string(d)))
envi(k, d) = parse(Int, get(ENV, k, string(d)))

# ---- case parameters -----------------------------------------------------------
# BIDS: the boundaries (1 xmin, 2 xmax, 3 ymin, 4 ymax; none when periodic).
# UD[b]: Dirichlet velocity on boundary b, two functions of (x, y), or nothing
# for the Neumann condition (zero normal gradient). PD[b]: Dirichlet value of
# the pressure correction, or nothing for zero normal gradient. U0, P0: initial
# velocity and pressure. LX: domain length (height 1); NEL: elements per unit length.
zerof(x, y, z = 0.0) = 0.0
const NOSLIP = (zerof, zerof)
if CASE == "cavity"
    const RE    = envf("NS_RE", 100.0)
    const NEL   = envi("NS_NEL", 64)
    const T_END = envf("NS_T", 30.0)
    const LX, UREF, PERIODIC = 1.0, 1.0, false
    const BIDS = [1, 2, 3, 4]
    const UD = Dict{Int, Any}(1 => NOSLIP, 2 => NOSLIP, 3 => NOSLIP, 4 => ((x, y, z = 0.0) -> 1.0, zerof))
    const PD = Dict{Int, Any}(b => nothing for b in 1:4)
    const U0 = NOSLIP
    const P0 = zerof
elseif CASE == "channel"
    const RE    = envf("NS_RE", 100.0)
    const NEL   = envi("NS_NEL", 32)
    const T_END = envf("NS_T", 10.0)
    const LX, UREF, PERIODIC = 4.0, 1.0, false
    const BIDS = [1, 2, 3, 4]
    poiseuille(x, y, z = 0.0) = 4 * y * (1 - y)
    const UD = Dict{Int, Any}(1 => (poiseuille, zerof), 2 => nothing, 3 => NOSLIP, 4 => NOSLIP)
    const PD = Dict{Int, Any}(1 => nothing, 2 => 0.0, 3 => nothing, 4 => nothing)
    const U0 = NOSLIP                         # from rest
    const P0 = zerof
elseif CASE == "tgv"
    const RE    = envf("NS_RE", 100.0)
    const NEL   = envi("NS_NEL", 32)
    const T_END = envf("NS_T", 1.0)
    const LX, UREF, PERIODIC = 1.0, 1.0, true
    const BIDS = Int[]
    const UD = Dict{Int, Any}()
    const PD = Dict{Int, Any}()
    tgv_F(t) = exp(-8 * pi^2 * t / RE)
    const U0 = ((x, y, z = 0.0) -> sin(2pi * x) * cos(2pi * y), (x, y, z = 0.0) -> -cos(2pi * x) * sin(2pi * y))
    const P0 = (x, y, z = 0.0) -> 0.25 * (cos(4pi * x) + cos(4pi * y))
end
if CASE == "decay"
    const RE    = envf("NS_RE", 1000.0)
    const NEL   = envi("NS_NEL", 32)
    const T_END = envf("NS_T", 35.0)
    const LX, UREF, PERIODIC = 1.0, pi, false          # max |u0| = pi
    const BIDS = [1, 2, 3, 4]
    const UD = Dict{Int, Any}(b => NOSLIP for b in 1:4)
    const PD = Dict{Int, Any}(b => nothing for b in 1:4)
    const U0 = ((x, y, z = 0.0) -> pi * sin(pi * x)^2 * sin(2pi * y), (x, y, z = 0.0) -> -pi * sin(2pi * x) * sin(pi * y)^2)
    const P0 = zerof
end
if CASE == "tgv3d"
    const RE_TGV = envf("NS_RE", 100.0)       # U L/nu with L = 1/(2 pi)
    const RE    = 2pi * RE_TGV                # 1/nu on the unit cube
    const NEL   = envi("NS_NEL", 16)
    const T_END = envf("NS_T", 10.0) / (2pi)  # NS_T in units of L/U
    const LX, UREF, PERIODIC = 1.0, 1.0, true
    const BIDS = Int[]
    const UD = Dict{Int, Any}()
    const PD = Dict{Int, Any}()
    const U0 = ((x, y, z) -> sin(2pi * x) * cos(2pi * y) * cos(2pi * z),
                (x, y, z) -> -cos(2pi * x) * sin(2pi * y) * cos(2pi * z), zerof)
    const P0 = (x, y, z) -> (cos(4pi * x) + cos(4pi * y)) * (cos(4pi * z) + 2) / 16
end

const DX     = 1.0 / NEL
# Mesh grading toward the walls (cavity: x and y; channel: y). The element size of a
# graded direction is the derivative of the map times the uniform size, a smooth
# function of the position: h(x) = beta (1 - ((2x - 1) tanh(beta))^2) / (n tanh(beta)).
const GRADE  = envf("NS_GRADE", 0.0)
GRADE == 0 || CASE in ("cavity", "channel") || error("NS_GRADE is for the cavity and channel cases")
grade_map(xi)  = 0.5 * (1 + tanh(GRADE * (2xi - 1)) / tanh(GRADE))
grade_size(x)  = GRADE * (1 - ((2x - 1) * tanh(GRADE))^2) / (NEL * tanh(GRADE))
const S_CONV = envf("NS_S", 0.5)
const BDF    = envi("NS_BDF", 2);    BDF in (1, 2)    || error("NS_BDF must be 1 or 2")
const EXTRAP = envi("NS_EXTRAP", 2); EXTRAP in (1, 2) || error("NS_EXTRAP must be 1 or 2")
const VMS    = envf("NS_VMS", 1.0)
const ORDER  = envi("NS_ORDER", 1)                # element order; 2 keeps lap(ut) in R
const CI     = envf("NS_CI", ORDER == 1 ? 36.0 : 60.0)
const CB     = envf("NS_CB", 4.0)
const PREG_REL = envf("NS_PREG", 1e-6)
const BCKIND = get(ENV, "NS_BC", "nitsche"); BCKIND in ("nitsche", "strong") || error("NS_BC must be nitsche or strong")
# convective surface term on a Dirichlet boundary: "inflow" puts u^D in it only where a.n < 0
# (the note, section Boundary Conditions); "all" puts u^D everywhere, which leaves
# -1/2 (a.n ut, ut) on the wall and is stable only for C_b theta23/h_b > |a.n|/2
const VISCR  = ORDER >= 2 ? "lap" : get(ENV, "NS_VISCR", "proj")   # viscous term of R
VISCR in ("lap", "proj", "none") || error("NS_VISCR must be proj or none")
const CONVBC = get(ENV, "NS_CONVBC", "inflow"); CONVBC in ("inflow", "all") || error("NS_CONVBC must be inflow or all")
const PPEBC  = get(ENV, "NS_PPEBC", "ut"); PPEBC in ("ut", "uD") || error("NS_PPEBC must be ut or uD")
const LINEAR = get(ENV, "NS_LINEAR", D == 3 ? "krylov" : "lu");  LINEAR in ("lu", "krylov")      || error("NS_LINEAR must be lu or krylov")
# time step: NS_DT when given (tgv3d: in units of L/U, as NS_T), else NS_DTFAC * 0.5 dx/U
const DT_ASK = haskey(ENV, "NS_DT") ? envf("NS_DT", 0.0) / (CASE == "tgv3d" ? 2pi : 1.0) :
                                      envf("NS_DTFAC", 1.0) * 0.5 * DX / UREF
const NSTEPS = ceil(Int, T_END / DT_ASK - 1e-9)
const DT     = T_END / NSTEPS
const PINNED = all(b -> PD[b] === nothing, BIDS)      # no pressure Dirichlet boundary

# ---- Finch set-up ----------------------------------------------------------------
ctx = init_finch("nsproj2d"; verbose = false,
                 finch_solver_kwargs(LINEAR == "lu" ? :lu : :bicgstab; tol = 1e-10, max_iter = envi("NS_MAXIT", 5000))...,
                 target = finch_target("nsproj", PROJ_DIR))

domain(D)
if D == 3
    mesh(MESH_HEX; elsperdim = NEL, periodic = (:x, :y, :z))
elseif PERIODIC
    mesh(MESH_QUAD; elsperdim = NEL, periodic = (:x, :y))
else
    m = mesh(MESH_QUAD; elsperdim = (round(Int, LX * NEL), NEL))
    if GRADE > 0
        CASE == "cavity" && (m.nodes[1, :] .= grade_map.(m.nodes[1, :]))
        m.nodes[2, :] .= grade_map.(m.nodes[2, :])
    end
    m.nodes[1, :] .*= LX       # the built-in mesh is the unit square: stretch it
end
function_space(order = ORDER)

u    = variable("u";   kind = VAR_VECTOR)     # velocity
uo   = variable("uo";  kind = VAR_VECTOR)     # u^o
uoo  = variable("uoo"; kind = VAR_VECTOR)     # u^oo
a    = variable("a";   kind = VAR_VECTOR)     # convecting velocity
ut   = variable("ut";  kind = VAR_VECTOR)     # predicted velocity u~
GA   = [variable("ga$i"; kind = VAR_VECTOR) for i in 1:D]   # ga_i: projected grad(a_i)
phat = variable("phat")                       # pressure correction
p    = variable("p")                          # pressure (p~ of the next step)
test_symbol("v")

for w in (u, uo, uoo, a, ut)
    initial(w, [(x, y, z, t) -> U0[i](x, y, z) for i in 1:D])
end
initial(p, (x, y, z, t) -> P0(x, y, z))

const DIRICHLET = [b for b in BIDS if UD[b] !== nothing]
if BCKIND == "strong"
    for b in DIRICHLET, w in (ut, u), i in 1:D
        boundary(w[i], b, BC_DIRICHLET, (x, y, z, t) -> UD[b][i](x, y, z))
    end
end

# theta coefficients, non-dimensional form
coefficient("th11", 1.0); coefficient("th21", 1.0); coefficient("th22", 1.0)
coefficient("th23", 1.0 / RE); coefficient("th24", 1.0)
coefficient("s", S_CONV); coefficient("idt", 1.0 / DT)
coefficient("vms", VMS); coefficient("ci", CI); coefficient("cb", CB)
# NS_FSCORR=0 (diagnostic): the fine scale u~' = -tau R only in the predictor, not in the
# pressure Poisson equation (the note keeps it there: 1)
coefficient("fsc", envf("NS_FSCORR", 1.0))
# NS_FSU: the fine scale in the corrected velocity. 0 (default): the note's form,
# u = ut - grad(phat)/alpha; the fine scale acts in the predictor and in the pressure
# Poisson equation (where it stabilizes the pressure) and is not added to the corrected
# velocity. 1: the earlier version of the note (its Appendix A), u = ut - grad(phat)/alpha
# - tau R; the fine scale then comes back through the time derivative, and in
# under-resolved flows (box decay, 3D Taylor-Green at Re = 1600) the results depend on
# the time step. The Nova runs up to 2026-12-05 used 1.
coefficient("fsu", envf("NS_FSU", 0.0))
coefficient("preg", PINNED ? PREG_REL * DT / DX^2 : 0.0)
# BDF and extrapolation coefficients: first order on the first step (the solves
# of step n see t = n*dt), the chosen order after
# (lo: the first-order value, hi: the value of the chosen order)
stepcoef(lo, hi, second) = second ? ((x, y, z, t) -> ifelse(t < 1.5 * DT, lo, hi)) : lo
coefficient("b0", stepcoef( 1.0,  1.5, BDF == 2))
coefficient("b1", stepcoef(-1.0, -2.0, BDF == 2))
coefficient("b2", stepcoef( 0.0,  0.5, BDF == 2))
coefficient("gam1", stepcoef(1.0,  2.0, EXTRAP == 2))
coefficient("gam2", stepcoef(0.0, -1.0, EXTRAP == 2))
for b in DIRICHLET
    coefficient("uD$b", [(x, y, z, t) -> UD[b][i](x, y, z) for i in 1:D])
end

time_interval(T_END)
const NFRAMES = envi("NS_FRAMES", D == 3 ? 4 : 30)
time_stepper(STEP_EULER_IMPLICIT; Nsteps = NSTEPS, store_trajectory = true,
             snapshot_every = max(1, NSTEPS ÷ NFRAMES))

# ---- weak forms ------------------------------------------------------------------
# Index convention: grad(w)[i, j] = d w_i / d x_j
IJ = [(i, j) for i in 1:D for j in 1:D]
sumij(f) = "(" * join((f(i, j) for (i, j) in IJ), " + ") * ")"
sumi(f)  = "(" * join((f(i) for i in 1:D), " + ") * ")"
comps(f) = Tuple(f(i) for i in 1:D)

const DIVV = sumi(j -> "grad(v)[$j, $j]")
const DIVA = sumi(j -> "grad(a)[$j, $j]")
const ALPHA  = "(th21*b0*idt)"                # alpha of the note
const IALPHA = "(th24/$ALPHA)"                # theta24/alpha
# tau of the note with Finch's element metric, `metric` = G_ij = d(xi_k)/d(x_i) d(xi_k)/d(x_j)
# (xi in [-1, 1]; (2/h)^2 I on a square of side h): a.G.a and G:G from the element geometry,
# on any mesh.
const AGA = join(["a[$i]*metric[$i,$j]*a[$j]" for i in 1:D for j in 1:D], " + ")
const TAU = "(vms*pow($ALPHA*$ALPHA + th22*th22*($AGA) + ci*th23*th23*(metric*metric), -0.5))"
# h_b of the Nitsche penalty (`metric` is not available in surface integrals): hK on a
# uniform mesh; on a graded mesh the element size normal to the wall (hx on xmin, xmax;
# hy on ymin, ymax). NS_GRADEH=hK (diagnostic): keep hK on the graded mesh.
const GRADEH = GRADE > 0 && get(ENV, "NS_GRADEH", "hxhy") != "hK"
if GRADEH
    coefficient("hx", CASE == "cavity" ? ((x, y, z, t) -> grade_size(x)) : DX)
    coefficient("hy", (x, y, z, t) -> grade_size(y))
end
hb(b) = GRADEH ? (b in (1, 2) ? "hx" : "hy") : "hK"     # h_b of the Nitsche penalty on boundary b
# R_i: strong residual of the momentum predictor for the predicted velocity w
# (the unknown in the predictor, the solved field after it); p is p~ = p^o
resid(i, w) = "(th21*idt*(b0*$w[$i] + b1*uo[$i] + b2*uoo[$i])" *
              " + s*th22*" * sumi(j -> "grad($w[$i]*a[$j])[$j]") *
              " + (1 - s)*th22*" * sumi(j -> "a[$j]*grad($w)[$i, $j]") *
              (VISCR == "lap"  ? " - th23*lap($w[$i])" :
               VISCR == "proj" ? " - th23*" * sumi(j -> "grad(ga$i)[$j, $j]") : "") *
              " + th24*grad(p)[$i])"
const ADOTN = sumi(j -> "a[$j]*normal[$j]")
ndot(w) = sumi(j -> "$w[$j]*normal[$j]")
nitsche = BCKIND == "nitsche"

# 1b. projected gradient of the convecting velocity (viscous term of R at order 1)
for i in 1:D
    weak_form(GA[i], "dot(ga$i, v) - " * sumi(j -> "grad(a)[$i, $j]*v[$j]"))
end

# 2. momentum predictor (stabilized form of the note)
f_ut = "th21*idt*(b0*dot(ut, v) + b1*dot(uo, v) + b2*dot(uoo, v))" *
       " - s*th22*" * sumij((i, j) -> "ut[$i]*a[$j]*grad(v)[$i, $j]") *
       " - (1 - s)*th22*" * sumij((i, j) -> "ut[$i]*a[$j]*grad(v)[$i, $j]") *
       " - (1 - s)*th22*$DIVA*dot(ut, v)" *
       " + s*th22*$TAU*" * sumij((i, j) -> resid(i, "ut") * "*a[$j]*grad(v)[$i, $j]") *
       " + (1 - s)*th22*$TAU*" * sumij((i, j) -> resid(i, "ut") * "*a[$j]*grad(v)[$i, $j]") *
       " + (1 - s)*th22*$TAU*$DIVA*" * sumi(i -> resid(i, "ut") * "*v[$i]") *
       " + th23*" * sumij((i, j) -> "grad(ut)[$i, $j]*grad(v)[$i, $j]") *
       " - th24*p*$DIVV"
# g_ut: Dirichlet (Nitsche) or Neumann (zero normal gradient) on each boundary
for b in BIDS
    if UD[b] === nothing
        global f_ut *= " + th22*$ADOTN*dot(ut, v)*ds($b) + th24*p*" * ndot("v") * "*ds($b)"
    elseif nitsche
        # convection: uD where the flow enters (a.n < 0), ut where it leaves
        conv = CONVBC == "inflow" ? "(min($ADOTN, 0)*dot(uD$b, v) + max($ADOTN, 0)*dot(ut, v))" :
                                    "$ADOTN*dot(uD$b, v)"
        global f_ut *= " + th22*$conv*ds($b)" *
            " - th23*" * sumij((i, j) -> "grad(ut)[$i, $j]*normal[$j]*v[$i]") * "*ds($b)" *
            " - th23*" * sumij((i, j) -> "grad(v)[$i, $j]*normal[$j]*(ut[$i] - uD$b[$i])") * "*ds($b)" *
            " + cb*th23/$(hb(b))*(dot(ut, v) - dot(uD$b, v))*ds($b)" *
            " + th24*p*" * ndot("v") * "*ds($b)"
    end                                        # strong: v = 0 there, no surface term
end
weak_form(ut, f_ut)

# 3. pressure Poisson for the correction
f_ph = "th11*$IALPHA*dot(grad(phat), grad(v)) - th11*dot(ut, grad(v))" *
       " + fsc*th11*$TAU*" * sumi(i -> resid(i, "ut") * "*grad(v)[$i]") *
       " + preg*phat*v"
for b in BIDS
    # normal velocity in the surface term: the predicted velocity (the note, NS_PPEBC=ut) or,
    # on a Dirichlet boundary, the prescribed one (NS_PPEBC=uD): the correction then takes
    # u.n to u^D.n instead of leaving the wall-normal flow of ut in u
    wn = (PPEBC == "uD" && UD[b] !== nothing && nitsche) ? "uD$b" : "ut"
    global f_ph *= " + th11*" * ndot(wn) * "*v*ds($b)"
    if PD[b] !== nothing                       # Nitsche for phat = PD[b]
        global f_ph *= " - th11*$IALPHA*dot(grad(phat), normal)*v*ds($b)" *
            " - th11*$IALPHA*dot(grad(v), normal)*(phat - $(PD[b]))*ds($b)" *
            " + cb*th11*$IALPHA/$(hb(b))*(phat - $(PD[b]))*v*ds($b)"
    end
end
weak_form(phat, f_ph)

# 4. velocity correction
f_u = "dot(u, v) - dot(ut, v) + fsc*fsu*$TAU*" * sumi(i -> resid(i, "ut") * "*v[$i]") *
      " - $IALPHA*phat*$DIVV"
for b in BIDS
    (BCKIND == "strong" && UD[b] !== nothing) && continue
    global f_u *= " + $IALPHA*phat*" * ndot("v") * "*ds($b)"
end
weak_form(u, f_u)

# NS_SOLVERS=split (any target): a solver for each equation, all with Jacobi:
# BiCGSTAB(l) for the predictor (non-symmetric), CG for the pressure Poisson equation,
# the velocity correction and the gradient projections (symmetric positive definite).
# Default: the target's own default for every solve (LU or NS_LINEAR on Julia,
# BiCGSTAB + Jacobi on MLIR), which stalls on a graded mesh on the GPU.
const SOLVERS = get(ENV, "NS_SOLVERS", "default"); SOLVERS in ("default", "split") || error("NS_SOLVERS must be default or split")
gas = VISCR == "proj" ? Tuple(GA) : ()
if SOLVERS == "split"
    spl(m) = linear_solver(method = m, preconditioner = :jacobi, tol = 1e-10, max_iter = envi("NS_MAXIT", 5000))
    solves = (with(ut; linear = spl(:bicgstabl)), with(phat; linear = spl(:cg)), with(u; linear = spl(:cg)))
    gas = Tuple(with(g; linear = spl(:cg)) for g in gas)
elseif LINEAR == "krylov" && FINCH_TARGET == "julia"
    kry(m) = linear_solver(method = m, tol = 1e-10, max_iter = envi("NS_MAXIT", 5000))
    solves = (ut, with(phat; linear = kry(:cg)), with(u; linear = kry(:cg)))   # ut: BiCGSTAB, the default
else
    solves = (ut, phat, u)
end
step_schedule(update(uoo => comps(i -> "uo[$i]")), update(uo => comps(i -> "u[$i]")),
              update(a => comps(i -> "gam1*uo[$i] + gam2*uoo[$i]")),
              gas...,
              solves...,
              update(p => "p + phat"),
              monitor("kinetic", "0.5*dot(u, u)"),
              monitor("div2",    sumi(j -> "grad(u)[$j, $j]") * "*" * sumi(j -> "grad(u)[$j, $j]")),
              monitor("du2",     sumi(i -> "(u[$i] - uo[$i])*(u[$i] - uo[$i])")),
              monitor("enstrophy", "0.5*" * sumij((i, j) -> "grad(u)[$i, $j]*(grad(u)[$i, $j] - grad(u)[$j, $i])")))

println("case $CASE: Re = $RE, NEL = $NEL, order = $ORDER, grade = $GRADE (h_b $(GRADEH ? "hx, hy" : "hK")), LX = $LX, dt = $DT, steps = $NSTEPS, s = $S_CONV, BDF$BDF, extrapolation order $EXTRAP, " *
        "vms = $VMS, C_I = $CI, C_b = $CB, bc = $BCKIND, convbc = $CONVBC, ppebc = $PPEBC, viscous term of R = $VISCR, fine scale in Poisson/correction = $(envf("NS_FSCORR", 1.0))/$(envf("NS_FSU", 0.0)), linear = $LINEAR, solvers = $SOLVERS")
t0 = time()
solve()
finch_run!(ctx, u, p)
println("run time = ", round(time() - t0, digits = 1), " s")

# ---- output ---------------------------------------------------------------------
x = ctx.grid.nodes[1, :]; y = ctx.grid.nodes[2, :]; N = length(x)
# One field of one snapshot is read at a time (reading every field of every snapshot at once
# needs more memory than a node has for a 3D run with many snapshots). Only u and p are used.
results = joinpath(PROJ_DIR, "results")
_, snaps = Finch.read_results_manifest(results)
times = [Float64(s["t"]) for s in snaps]
# the MLIR driver writes the snapshot time with six digits: compare at that level
abs(times[end] - T_END) <= 1e-5 * T_END || error("the last snapshot is at t = $(times[end]), not the final time T = $T_END")
snapfield(k, name) = collect(reinterpret(Float64, read(joinpath(results, snaps[k]["files"][name]))))
comp(v, i) = v[(i-1)*N+1:i*N]                        # vector fields are component-blocked
UE = [comp(snapfield(length(snaps), "u"), i) for i in 1:D]   # velocity at the end
if D == 2                                            # 3D: only the histories are written
    UX = Matrix{Float64}(undef, N, length(snaps)); UY = similar(UX); P = similar(UX)
    for k in eachindex(snaps)
        v = snapfield(k, "u")
        UX[:, k] = comp(v, 1); UY[:, k] = comp(v, 2); P[:, k] = snapfield(k, "p")
    end
    write_timeseries(OUT_DIR, "ux", [x y], UX)
    write_timeseries(OUT_DIR, "uy", [x y], UY)
    write_timeseries(OUT_DIR, "p", [x y], P)
end
write_snapshot_times(OUT_DIR, times)
if D == 3
    # fields3d.bin for the iso-surface plots: Int32 N, nsnap; Float32 x, y, z (N each);
    # then for every snapshot Float32 u, v, w (N each). Times are in snapshot_times.csv.
    zc = ctx.grid.nodes[3, :]
    open(joinpath(OUT_DIR, "fields3d.bin"), "w") do io
        write(io, Int32(N), Int32(length(times)))
        write(io, Float32.(x), Float32.(y), Float32.(zc))
        for k in eachindex(snaps)
            write(io, Float32.(snapfield(k, "u")))
        end
    end
end

# history.csv: t, kinetic energy, ||div u||_2, ||u - u^o||_2 / dt
mon = readdlm(joinpath(PROJ_DIR, "results", "monitors.csv"), ',', skipstart = 1)
t_m = mon[:, 2]
ke, div2, du2, ens = mon[:, 3], mon[:, 4], mon[:, 5], mon[:, 6]
# history.csv columns: t, kinetic energy, ||div u||_2, ||u - u^o||_2/dt, enstrophy (1/2 int |curl u|^2)
writedlm(joinpath(OUT_DIR, "history.csv"), [t_m ke sqrt.(div2) sqrt.(du2) ./ DT ens], ',')
println("kinetic energy at the end = ", ke[end])
println("||div u||_2 at the end = ", sqrt(div2[end]))
println("||du/dt||_2 at the end = ", sqrt(du2[end]) / DT)
println("max |u| at the end = ", maximum(sqrt.(sum(U .^ 2 for U in UE))))

if CASE == "cavity"
    # centreline profiles (nodes on x = 0.5 and y = 0.5; NEL even)
    function line(sel, s, f)
        k = findall(sel); o = sortperm(s[k])
        return s[k][o], f[k][o]
    end
    yl, ul = line(abs.(x .- 0.5) .< 1e-9, y, UX[:, end])
    xl, vl = line(abs.(y .- 0.5) .< 1e-9, x, UY[:, end])
    isempty(yl) && error("no nodes on the centrelines: NS_NEL must be even")
    writedlm(joinpath(OUT_DIR, "centerline_u.csv"), [yl ul], ',')
    writedlm(joinpath(OUT_DIR, "centerline_v.csv"), [xl vl], ',')
    println("min u on x = 0.5: ", minimum(ul), "; min, max v on y = 0.5: ", minimum(vl), ", ", maximum(vl))
end
if CASE == "channel"
    # profile at x = 3 against 4y(1 - y); pressure along y = 0.5 against the slope -8/Re
    k = findall(abs.(x .- 3.0) .< 1e-9); o = sortperm(y[k]); yp = y[k][o]; up = UX[k, end][o]
    k = findall(abs.(y .- 0.5) .< 1e-9); o = sortperm(x[k]); xc = x[k][o]; pc = P[k, end][o]
    (isempty(yp) || isempty(xc)) && error("no nodes on x = 3 or y = 0.5: NS_NEL must be even")
    writedlm(joinpath(OUT_DIR, "profile_x3.csv"), [yp up 4 .* yp .* (1 .- yp)], ',')
    writedlm(joinpath(OUT_DIR, "pressure_centerline.csv"), [xc pc (-8 / RE) .* (xc .- LX)], ',')
    mid = findall(1.0 .<= xc .<= 3.0)                     # least-squares slope away from the ends
    xm = xc[mid] .- sum(xc[mid]) / length(mid)
    slope = sum(xm .* pc[mid]) / sum(xm .^ 2)
    println("max |u - 4y(1-y)| at x = 3: ", maximum(abs.(up .- 4 .* yp .* (1 .- yp))))
    println("max |v| at the end: ", maximum(abs.(UY[:, end])))
    println("pressure gradient on y = 0.5, 1 <= x <= 3: ", slope, " (exact ", -8 / RE, ", relative error ", abs(slope + 8 / RE) / (8 / RE), ")")
elseif CASE == "tgv"
    F = tgv_F(T_END)
    uex = U0[1].(x, y) .* F; vex = U0[2].(x, y) .* F; pex = P0.(x, y) .* F^2
    pn = P[:, end] .- sum(P[:, end]) / N .+ sum(pex) / N    # the pressure is fixed up to a constant
    eu = sqrt(sum((UX[:, end] .- uex) .^ 2 .+ (UY[:, end] .- vex) .^ 2) / N)   # nodal L2 (uniform mesh)
    ep = sqrt(sum((pn .- pex) .^ 2) / N)
    writedlm(joinpath(OUT_DIR, "error.csv"), [NEL DT eu ep], ',')
    println("decay factor F(T) = ", F, "; kinetic energy / exact = ", ke[end] / (0.25 * F^2))
    println("velocity error (L2) = ", eu, ", relative ", eu / (F / sqrt(2)))
    println("velocity error (max) = ", max(maximum(abs.(UX[:, end] .- uex)), maximum(abs.(UY[:, end] .- vex))))
    println("pressure error (L2) = ", ep)
end
if CASE == "decay"
    rise = diff(ke)
    println("Courant number max|u0| dt/h = ", pi * DT / DX, ", s = ", S_CONV)
    println("kinetic energy: ", ke[1], " -> ", ke[end], "; steps where it rises: ", count(>(1e-14), rise), " of ", length(rise),
            "; largest rise ", max(maximum(rise), 0.0), "; maximum ", maximum(ke))
end
if CASE == "tgv3d"
    # tgv3d.csv: t* = t U/L, kinetic energy / initial, dissipation rate -dE/dt* / E0 (central
    # differences), and 2 nu enstrophy / E0 in the same units (equal for a resolved flow)
    k = 2pi; ts = t_m .* k; e = ke ./ ke[1]
    de = similar(e); de[1] = (e[2] - e[1]) / (ts[2] - ts[1]); de[end] = (e[end] - e[end-1]) / (ts[end] - ts[end-1])
    for n in 2:length(e)-1; de[n] = (e[n+1] - e[n-1]) / (ts[n+1] - ts[n-1]); end
    eps_w = 2 .* ens ./ RE ./ ke[1] ./ k
    writedlm(joinpath(OUT_DIR, "tgv3d.csv"), [ts e -de eps_w], ',')
    n = argmax(-de)
    println("Re = ", RE_TGV, ": kinetic energy / initial at t* = ", ts[end], ": ", e[end])
    println("peak dissipation rate -dE/dt* / E0 = ", -de[n], " at t* = ", ts[n], "; from the enstrophy: ", maximum(eps_w))
end
println(length(times), " snapshots written")
