#==============================================================================#
# Example 24: flow past a cylinder with the shifted boundary method (SBM) on the
# surface of the cylinder, on a structured grid of rectangles (or a Gmsh triangle mesh).
#
# The scheme of the note P1_ProjectionWithSBM: projection method, linearized convective
# term with the blend s, BDF, VMS stabilization (sections "Stabilized Weak Form with
# Residual Based Closure" and "Shifted Boundary Method", Appendix "Solution Algorithm",
# Appendix "Problem Setup for the Flow Past a Circular Cylinder", Appendix "Differences
# in the Implementation"). Linear elements.
#
# Case (Appendix "Flow Past a Circular Cylinder"): channel [0, 20] x [0, 5], TRUE cylinder
# of diameter d = 1 (NS_DTRUE) with centre (3, 2.5) (blockage d/H = 0.2), density 1.
# Structured grid (meshes/make_grid.jl, the default): the element sizes of the note's octree
# mesh along x and y, 20/2048 at the cylinder; the elements inside the cylinder are left out
# (2 x 2 Gauss point rule of the note) and the surrogate boundary is the staircase around them.
# Triangle mesh (NS_MESH, meshes/make_mesh.jl): the hole is a circle of diameter NS_DSUR.
#   inlet     u = r(t) g(y), g = 4 uc y (H - y)/H^2, r = t^2 (3 - 2t) for t < 1, then 1;
#             v = 0.05 sin(pi (t - 2)/2) g(y) for 2 < t < 4, else 0          strong (nodes)
#   walls     u = 0                                                          strong (nodes)
#   cylinder  u = 0 on the true circle: shifted Dirichlet form for the predicted velocity
#             (eq:gu_sbm_D), shifted Neumann form (zero normal gradient on the true circle)
#             for the pressure correction (eq:gp_sbm_N)
#   outlet    zero normal gradient of the velocity, pressure correction 0   strong (nodes);
#             where the flow enters, ut = 0 by a penalty (NS_OUTPEN; the note: on the nodes)
#   Re = uc d/nu (100), d the true diameter
# The shifted, weakly imposed form is used only on the cylinder. On the inlet and the walls
# the strong values are set on the predicted AND on the corrected velocity. The note leaves
# the corrected velocity without boundary values (an L2 projection, surface term on the
# whole boundary); in that form this case blows up within 40 steps (Re 20, hc = 0.05,
# dt = 0.025: max |u| = 178 at t = 1, against 1.12 with the strong values).
#
# One time step, in the order of the note (Appendix "Solution Algorithm"):
#   1  convecting velocity   a = gam1 (u^o + w^o) + gam2 (u^oo + w^oo)
#   2  momentum predictor    ut, with tau^u R^u; pressure p^o of the previous step
#   3  projected fine scale  (w, v) + (tau^u R^u, v) = 0
#   4  pressure correction   phat, with (th11 tau^u R^u, grad q)
#      projected gradient    (gph, v) = (grad(phat), v), for the second derivatives of phat
#   5, 6  velocity correction and update, one solve:
#      (u, v) - (ut, v) - (th24/alpha phat, div v) + (th24/alpha tau^p R^p, div v)
#      + (th24/alpha phat n, v) on the outlet and the cylinder = 0
#   7  pressure update       pbar = pbar^o + phat   (coarse pressure)
#   8  pressure for the predictor   (p, q) - (pbar, q) + (tau^p R^p, q) = 0
#   R^u: residual of the momentum predictor. Its viscous term is taken from the L2-projected
#        gradient of the convecting velocity a (NS_VISC=0: left out).
#   The tau^p R^p terms of steps 5 and 8 are off by default as in the runs of the note
#   (NS_TAUP=1: on); then p = pbar.
#   R^p = -th11 th24/alpha div(gph) + th11 div(ut)
#   tau^u = (alpha^2 + th22^2 a.G.a + C_I th23^2 G:G)^(-1/2)
#   tau^p = (C_I (th11 th24/alpha)^2 G:G)^(-1/2),   alpha = th21 beta_o/dt
#
# Two passes per time step (NS_PASSES, default 2; more are possible). Steps 2 to 6 are repeated
# from the same old time levels (u^o, u^oo, p^o, pbar^o); steps 7 and 8 once, after the last
# pass. In each pass the pressure correction is solved twice, the second time with the
# projected gradient of the first. A later pass differs in two places:
#   - the convecting velocity is the full velocity of the pass before, a = u + w, in place
#     of the extrapolation from the old time levels;
#   - the second-derivative term of the shifted Neumann condition, which is explicit, is
#     taken from the projected gradient gph of the pass before (in the first pass: from
#     the previous time step).
#
# Shifted boundary terms on the cylinder (surrogate normal n, distance vector d from the
# surrogate point to the closest point of the true circle, normal n^p of the true circle
# out of the fluid, i.e. towards the centre c of the cylinder):
#   d   = (R/r - 1) (x - c),   n^p = -(x - c)/r,   r = |x - c|, R the true radius
#   momentum predictor, uS = ut + grad(ut) d - uD (the value at the true circle minus uD):
#     th22 ((a.n)^- (uD - grad(ut) d), v) + th22 ((a.n)^+ ut, v) - th23 (grad(ut) n, v)
#     - th23 (grad(v) n, uS) + (C_b th23/h_b uS, v) + th24 (p^o n, v)
#   pressure correction, zero normal gradient along n^p:
#     + th11 th24/alpha ((n.n^p) d(gph_i)/dx_k d_k n^p_i, q)        explicit, from gph
#     - th11 th24/alpha (grad(phat).(n - (n.n^p) n^p), q) + th11 (ut.n, q)
#   NS_SBM=0: d = 0 and n^p = n, Nitsche's method on the surrogate circle (a cylinder of
#   diameter NS_DSUR), for comparison.
#
# Mesh: meshes/cylinder.geo, meshed by Gmsh inside Finch (linear triangles).
# Its physical curves are the boundaries, used here by their tags:
#   1 Inlet, 2 Outlet, 3 Walls, 4 Cylinder (the surrogate circle).
#
# Output: drag and lift coefficients c = 2 F/(uc^2 d) against time (force integrated on the
# surrogate circle, d the true diameter), the Strouhal number f d/uc, the base pressure
# coefficient 2 (p_b - p_inf)/uc^2 (p_b at the rear point of the surrogate circle, p_inf at
# the centre of the inlet, both means over the second half of the run), and the fields.
# The divergence is recorded in two ways (history.csv, every step): strong, ||div u||_2 with
# div u of the corrected velocity taken inside the elements, and weak, ||dw||_2 with
# (dw, q) = (div U, q), U the full velocity ut + ut' + uhat, for the test functions q of the
# pressure equation. dw is also written at the snapshots (divw_timeseries.csv).
#
# Environment variables:
#   NS_RE      Reynolds number uc d/nu (100)
#   NS_DTRUE   diameter of the true cylinder (1);  NS_DSUR  of the surrogate circle (1.1)
#   NS_SBM     1 (default): shifted boundary terms on the cylinder | 0: no shift
#   NS_PASSES  passes per time step, 1 or more (2)
#   NS_HC      element size at the cylinder on the structured grid (20/2048)
#   NS_T       final time (150);  NS_DT  time step (0.01)
#   NS_RAMP    time over which the inflow rises from 0 (1; 0: from the first step)
#   NS_PERT    cross flow at the inlet for 2 < t < 4 (0.05)
#   NS_TAUP, NS_VISC, NS_OUTPEN   see above
#   NS_S       blend of the convective term (0.5);  NS_BDF 1 or 2 (2)
#   NS_CI, NS_CB, NS_VMS, NS_FRAMES
#   NS_TOL     relative tolerance of the linear solvers (1e-10)
#   NS_MESH    a .msh file in meshes/ (or a full path), e.g. a triangle mesh of
#              meshes/make_mesh.jl made with the NS_DSUR of the run (default: the structured grid)
#   NS_SOLVERS split (default): BiCGSTAB(l) + Jacobi for the predictor (and for the pressure
#              correction with the shift), CG + Jacobi for the others | note: as split, but
#              the pressure correction with a direct solver (LU), as in the note | default:
#              the target's own (LU on Julia)
#==============================================================================#

include(joinpath(@__DIR__, "..", "common.jl"))   # Finch, FINCH_TARGET switch, helpers

const D = 2
const OUT_DIR  = joinpath(@__DIR__, get(ENV, "CDI_OUTDIR", joinpath("output", "cylinder")))
const PROJ_DIR = joinpath(OUT_DIR, "finch")
mkpath(PROJ_DIR)

envf(k, d) = parse(Float64, get(ENV, k, string(d)))
envi(k, d) = parse(Int, get(ENV, k, string(d)))

# ---- case parameters -----------------------------------------------------------
# LREF, UB: the length and velocity of the Reynolds number and of the force coefficients.
# Boundaries by Gmsh tag. UD[b]: Dirichlet velocity (two functions of x, y, t) or nothing
# for zero normal gradient. PD[b]: Dirichlet value of the pressure correction or nothing.
const RAMP  = envf("NS_RAMP", 1.0)
const PERT  = envf("NS_PERT", 0.05)               # cross flow at the inlet for 2 < t < 4, to start the shedding
# (Finch traces the functions symbolically: ifelse, not a branch on t)
ramp(t) = RAMP > 0 ? ifelse(t < RAMP, (t / RAMP)^2 * (3 - 2 * t / RAMP), 1.0) : 1.0
zerof(x, y, t) = 0.0
const BIDS = [1, 2, 3, 4]
const BODY = 4
# true diameter (the length of Re and of the coefficients), maximum inflow velocity 1,
# channel [0, 20] x [0, 5], centre of the cylinder (3, 2.5)
const LREF  = envf("NS_DTRUE", 1.0)
const DSUR  = envf("NS_DSUR", 1.1)                # surrogate circle of a triangle mesh (NS_MESH); not used on the structured grid
const RTRUE, RSUR = LREF / 2, DSUR / 2
RSUR >= RTRUE || error("NS_DSUR must not be smaller than NS_DTRUE (the surrogate circle is in the fluid)")
const SBM   = envi("NS_SBM", 1) == 1
const UB, HCH = 1.0, 5.0
const CX, CY = 3.0, 2.5                           # centre of the cylinder
const RE    = envf("NS_RE", 100.0)
const NU    = UB * LREF / RE
const HC    = envf("NS_HC", 20 / 2048)            # element size at the cylinder (level 11 of the note)
const T_END = envf("NS_T", 150.0)
const XIN, XREAR = 0.0, CX + RTRUE               # inlet, rear point of the cylinder (both at y = CY)
profile(y) = 4 * UB * y * (HCH - y) / HCH^2      # gamma(y) of the note
inflow(x, y, t) = ramp(t) * profile(y)
cross(x, y, t)  = PERT * ifelse(t > 2, ifelse(t < 4, sin(0.5pi * (t - 2)), 0.0), 0.0) * profile(y)
const BNAME = Dict(1 => "Inlet", 2 => "Outlet", 3 => "Walls", 4 => "Cylinder")
const UD = Dict{Int, Any}(1 => (inflow, cross), 2 => nothing, 3 => (zerof, zerof), 4 => (zerof, zerof))
const PD = Dict{Int, Any}(1 => nothing, 2 => 0.0, 3 => nothing, 4 => nothing)
const STRONG = [1, 3]                            # strong velocity: inlet and walls; the cylinder is weak (SBM)

const S_CONV = envf("NS_S", 0.5)
const BDF    = envi("NS_BDF", 2);    BDF in (1, 2)    || error("NS_BDF must be 1 or 2")
const EXTRAP = envi("NS_EXTRAP", 2); EXTRAP in (1, 2) || error("NS_EXTRAP must be 1 or 2")
const VMS    = envf("NS_VMS", 1.0)
const TAUP_ON = envi("NS_TAUP", 0) == 1   # the tau^p R^p terms of steps 5 and 8 (the runs of the note: without)
const VISC   = envi("NS_VISC", 1) == 1    # viscous term of R^u from the projected gradient of a
const OUTPEN = envf("NS_OUTPEN", 1e3)     # penalty that sets ut = 0 where the flow enters through the outlet
const CI     = envf("NS_CI", 36.0)
const TOL    = envf("NS_TOL", 1e-10)  # relative tolerance of the linear solvers
const CB     = envf("NS_CB", 20.0)   # penalty constant (20 in the note)
const PASSES = envi("NS_PASSES", 2); PASSES >= 1 || error("NS_PASSES must be 1 or more")
const DT_ASK = envf("NS_DT", 0.01)
const NSTEPS = ceil(Int, T_END / DT_ASK - 1e-9)
const DT     = T_END / NSTEPS

# ---- Finch set-up ----------------------------------------------------------------
ctx = init_finch("nssbm2d"; verbose = false,
                 finch_solver_kwargs(:lu; tol = TOL, max_iter = envi("NS_MAXIT", 5000))...,
                 target = finch_target("nssbm", PROJ_DIR))

# the mesh: the structured grid of the note's element sizes (meshes/make_grid.jl), or a .msh
# file made beforehand (NS_MESH: a triangle mesh of meshes/make_mesh.jl, or any other)
const MESHFILE = get(ENV, "NS_MESH", "")
if isempty(MESHFILE)
    include(joinpath(@__DIR__, "meshes", "make_grid.jl"))
    const GEO = joinpath(OUT_DIR, "grid.msh")
    make_grid(HC, GEO; L = 20.0, H = HCH, cx = CX, cy = CY, R = RTRUE)
else
    const GEO = isabspath(MESHFILE) ? MESHFILE : joinpath(@__DIR__, "meshes", MESHFILE)
end
mesh(GEO)
function_space(order = 1)

u    = variable("u";   kind = VAR_VECTOR)     # corrected velocity (coarse scale)
uo   = variable("uo";  kind = VAR_VECTOR)     # u^o
uoo  = variable("uoo"; kind = VAR_VECTOR)     # u^oo
w    = variable("w";   kind = VAR_VECTOR)     # projected fine scale of the predicted velocity
wo   = variable("wo";  kind = VAR_VECTOR)     # w^o
woo  = variable("woo"; kind = VAR_VECTOR)     # w^oo
a    = variable("a";   kind = VAR_VECTOR)     # convecting velocity
ut   = variable("ut";  kind = VAR_VECTOR)     # predicted velocity u~
phat = variable("phat")                       # pressure correction
gph  = variable("gph"; kind = VAR_VECTOR)     # projected gradient of the pressure correction
ga   = [variable("ga$i"; kind = VAR_VECTOR) for i in 1:D]   # projected gradient of a: ga_i[j] = d a_i / d x_j
pbar = variable("pbar")                       # coarse pressure
pbo  = variable("pbo")                        # coarse pressure of the previous time step
p    = variable("p")                          # pressure, coarse + fine scale
po   = variable("po")                         # p of the previous time step (momentum predictor)
dw   = variable("dw")                         # weak divergence of the full velocity (output only)
test_symbol("v")

for f in (u, uo, uoo, w, wo, woo, a, ut, gph, ga...)
    initial(f, [0.0 for i in 1:D])            # from rest
end
for f in (phat, pbar, pbo, p, po, dw)
    initial(f, 0.0)
end

const DIRICHLET = [b for b in BIDS if UD[b] !== nothing]
# strong Dirichlet velocity on the nodes of the predicted and of the corrected velocity
# (inlet, walls). Without the values on the corrected velocity the run blows up (see header).
for b in STRONG, f in (ut, u), i in 1:D
    boundary(f[i], b, BC_DIRICHLET, (x, y, z, t) -> UD[b][i](x, y, t))
end
# strong Dirichlet value of the pressure correction (outlet)
for b in BIDS
    PD[b] === nothing || boundary(phat, b, BC_DIRICHLET, PD[b])
    PD[b] === nothing || boundary(dw, b, BC_DIRICHLET, 0.0)     # the test functions of the pressure equation
end

# theta coefficients (dimensional form: density 1, viscosity nu)
coefficient("th11", 1.0); coefficient("th21", 1.0); coefficient("th22", 1.0)
coefficient("th23", NU); coefficient("th24", 1.0)
coefficient("s", S_CONV); coefficient("idt", 1.0 / DT)
coefficient("vms", VMS); coefficient("ci", CI); coefficient("cb", CB)
coefficient("vmsp", TAUP_ON ? VMS : 0.0); coefficient("outpen", OUTPEN)
# BDF and extrapolation coefficients: first order on the first step, the chosen order after
stepcoef(lo, hi, second) = second ? ((x, y, z, t) -> ifelse(t < 1.5 * DT, lo, hi)) : lo
coefficient("b0", stepcoef( 1.0,  1.5, BDF == 2))
coefficient("b1", stepcoef(-1.0, -2.0, BDF == 2))
coefficient("b2", stepcoef( 0.0,  0.5, BDF == 2))
coefficient("gam1", stepcoef(1.0,  2.0, EXTRAP == 2))
coefficient("gam2", stepcoef(0.0, -1.0, EXTRAP == 2))
for b in DIRICHLET
    coefficient("uD$b", [(x, y, z, t) -> UD[b][i](x, y, t) for i in 1:D])
end
# geometry of the shifted boundary (used only in the surface integrals of the cylinder):
# dsb = d, the distance vector to the closest point of the true circle; npb = n^p
if SBM
    rc(x, y) = sqrt((x - CX)^2 + (y - CY)^2)   # distance from the centre of the cylinder
    coefficient("dsb", [(x, y, z, t) -> (RTRUE / rc(x, y) - 1) * (x - CX),
                        (x, y, z, t) -> (RTRUE / rc(x, y) - 1) * (y - CY)])
    coefficient("npb", [(x, y, z, t) -> -(x - CX) / rc(x, y),
                        (x, y, z, t) -> -(y - CY) / rc(x, y)])
    coefficient("rrb", (x, y, z, t) -> RTRUE / rc(x, y))     # true radius over the radius of the surrogate point
end

time_interval(T_END)
const NFRAMES = envi("NS_FRAMES", 300)
time_stepper(STEP_EULER_IMPLICIT; Nsteps = NSTEPS, store_trajectory = true,
             snapshot_every = max(1, NSTEPS ÷ NFRAMES))

# ---- weak forms ------------------------------------------------------------------
# Index convention: grad(w)[i, j] = d w_i / d x_j
IJ = [(i, j) for i in 1:D for j in 1:D]
sumij(f) = "(" * join((f(i, j) for (i, j) in IJ), " + ") * ")"
sumi(f)  = "(" * join((f(i) for i in 1:D), " + ") * ")"
comps(f) = Tuple(f(i) for i in 1:D)

const DIVV  = sumi(j -> "grad(v)[$j, $j]")
const DIVA  = sumi(j -> "grad(a)[$j, $j]")
const DIVUT = sumi(j -> "grad(ut)[$j, $j]")
const ALPHA  = "(th21*b0*idt)"                # alpha of the note
const IALPHA = "(th24/$ALPHA)"                # theta24/alpha
# tau^u and tau^p of the note with Finch's element metric, `metric` = G_ij = d(xi_k)/d(x_i) d(xi_k)/d(x_j)
const AGA = join(["a[$i]*metric[$i,$j]*a[$j]" for i in 1:D for j in 1:D], " + ")
const TAU  = "(vms*pow($ALPHA*$ALPHA + th22*th22*($AGA) + ci*th23*th23*(metric*metric), -0.5))"
const TAUP = "(vmsp*pow(ci*th11*$IALPHA*th11*$IALPHA*(metric*metric), -0.5))"
const HB  = "hK"                              # h_b of the penalty (`metric` is not available in surface integrals)
# R^u_i: strong residual of the momentum predictor for the predicted velocity f. The viscous
# term is taken from the L2-projected gradient of the convecting velocity a (a known field).
resid(i, f) = "(th21*idt*(b0*$f[$i] + b1*uo[$i] + b2*uoo[$i])" *
              " + s*th22*" * sumi(j -> "grad($f[$i]*a[$j])[$j]") *
              " + (1 - s)*th22*" * sumi(j -> "a[$j]*grad($f)[$i, $j]") *
              (VISC ? " - th23*" * sumi(j -> "grad(ga$i)[$j, $j]") : "") *
              " + th24*grad(po)[$i])"
# R^p: residual of the pressure Poisson equation, the second derivative of phat from the
# projected gradient gph
const RP = "(th11*$DIVUT - th11*$IALPHA*" * sumi(i -> "grad(gph)[$i, $i]") * ")"
const ADOTN = sumi(j -> "a[$j]*normal[$j]")
ndot(f) = sumi(j -> "$f[$j]*normal[$j]")
# shift of component i of the predicted velocity: d(ut_i)/d(x_k) d_k (zero without the shift)
shift(i) = SBM ? sumi(k -> "grad(ut)[$i, $k]*dsb[$k]") : "0"
# ut_i + d(ut_i)/d(x_k) d_k - uD_i: the predicted velocity at the true boundary minus the prescribed one
ushift(i, b) = SBM ? "(ut[$i] + " * shift(i) * " - uD$b[$i])" : "(ut[$i] - uD$b[$i])"
# uD_i - d(ut_i)/d(x_k) d_k: the Dirichlet value on the surrogate boundary
usur(i, b) = SBM ? "(uD$b[$i] - " * shift(i) * ")" : "uD$b[$i]"

# step 2: momentum predictor
f_ut = "th21*idt*(b0*dot(ut, v) + b1*dot(uo, v) + b2*dot(uoo, v))" *
       " - th22*" * sumij((i, j) -> "ut[$i]*a[$j]*grad(v)[$i, $j]") *
       " - (1 - s)*th22*$DIVA*dot(ut, v)" *
       " + th22*$TAU*" * sumij((i, j) -> resid(i, "ut") * "*a[$j]*grad(v)[$i, $j]") *
       " + (1 - s)*th22*$TAU*$DIVA*" * sumi(i -> resid(i, "ut") * "*v[$i]") *
       " + th23*" * sumij((i, j) -> "grad(ut)[$i, $j]*grad(v)[$i, $j]") *
       " - th24*po*$DIVV"
for b in BIDS
    if UD[b] === nothing                       # zero normal gradient (outlet), eq:gu_strong_N
        # where the flow enters (a.n < 0) the note sets ut = 0 on the nodes; here by a penalty
        global f_ut *= " + th22*$ADOTN*dot(ut, v)*ds($b) + outpen*ifelse($ADOTN < 0, 1, 0)*dot(ut, v)*ds($b)" *
            " + th24*po*" * ndot("v") * "*ds($b)"
    elseif !(b in STRONG)                      # cylinder: shifted Dirichlet form, eq:gu_sbm_D (strong: v = 0 there, no surface term)
        global f_ut *= " + th22*min($ADOTN, 0)*" * sumi(i -> usur(i, b) * "*v[$i]") * "*ds($b)" *
            " + th22*max($ADOTN, 0)*dot(ut, v)*ds($b)" *
            " - th23*" * sumij((i, j) -> "grad(ut)[$i, $j]*normal[$j]*v[$i]") * "*ds($b)" *
            " - th23*" * sumij((i, j) -> "grad(v)[$i, $j]*normal[$j]*" * ushift(i, b)) * "*ds($b)" *
            " + cb*th23/$HB*" * sumi(i -> ushift(i, b) * "*v[$i]") * "*ds($b)" *
            " + th24*po*" * ndot("v") * "*ds($b)"
    end
end
weak_form(ut, f_ut)

# step 3: projected fine scale of the predicted velocity
weak_form(w, "dot(w, v) + $TAU*" * sumi(i -> resid(i, "ut") * "*v[$i]"))

# step 4: pressure Poisson for the correction. Dirichlet part (outlet): strong, q = 0 there.
# Neumann part: (ut.n, q), and zero prescribed normal gradient. On the cylinder (eq:gp_sbm_N)
# the gradient is zero along n^p at the true circle: the part of grad(phat).n along
# n - (n.n^p) n^p stays, and the part along n^p is the second-derivative term, explicit
# from the projected gradient gph of the previous pass.
const NSNP = SBM ? sumi(l -> "normal[$l]*npb[$l]") : "1"
f_ph = "th11*$IALPHA*dot(grad(phat), grad(v)) - th11*dot(ut, grad(v))" *
       " + th11*$TAU*" * sumi(i -> resid(i, "ut") * "*grad(v)[$i]")
for b in BIDS
    PD[b] === nothing || continue
    global f_ph *= " + th11*" * ndot("ut") * "*v*ds($b)"
    if SBM && b == BODY
        global f_ph *= " + th11*$IALPHA*$NSNP*" * sumij((i, k) -> "grad(gph)[$i, $k]*dsb[$k]*npb[$i]") * "*v*ds($b)" *
            " - th11*$IALPHA*" * sumi(i -> "grad(phat)[$i]*(normal[$i] - $NSNP*npb[$i])") * "*v*ds($b)"
    end
end
weak_form(phat, f_ph)

# projected gradient of the convecting velocity, for the viscous term of R^u
for i in 1:D
    weak_form(ga[i], "dot(ga$i, v) - " * sumi(j -> "grad(a)[$i, $j]*v[$j]"))
end

# projected gradient of the pressure correction
weak_form(gph, "dot(gph, v) - " * sumi(j -> "grad(phat)[$j]*v[$j]"))

# steps 5 and 6: velocity correction and velocity update in one solve, u = ut + uhat. An L2
# projection, with the surface term on the outlet and the cylinder; on the inlet and the walls
# the corrected velocity is set strongly (v = 0 there, no surface term).
f_u = "dot(u, v) - dot(ut, v) - $IALPHA*phat*$DIVV + $IALPHA*$TAUP*$RP*$DIVV"
for b in BIDS
    b in STRONG && continue
    global f_u *= " + $IALPHA*phat*" * ndot("v") * "*ds($b)"
end
weak_form(u, f_u)

# step 8: pressure for the momentum predictor, coarse pressure plus the fine scale -tau^p R^p
weak_form(p, "p*v - pbar*v + $TAUP*$RP*v")

# weak divergence of the full velocity U = ut + ut' + uhat (ut' = -tau^u R^u, uhat = -th24/alpha
# grad(phat)), for the output: (dw, q) = th11 (div U, q) for every test function q of the
# pressure equation (q = 0 at the outlet). grad(phat) and tau^u R^u are discontinuous between
# the elements, so the inner product is taken in the integrated form, -(U, grad q) plus the
# surface terms: the left-hand side of the pressure equation with the computed phat. It is
# zero up to the tolerance of the linear solver.
f_dw = "dw*v - th11*$IALPHA*dot(grad(phat), grad(v)) + th11*dot(ut, grad(v))" *
       " - th11*$TAU*" * sumi(i -> resid(i, "ut") * "*grad(v)[$i]")
for b in BIDS
    PD[b] === nothing || continue
    global f_dw *= " - th11*" * ndot("ut") * "*v*ds($b)"
    if SBM && b == BODY
        global f_dw *= " - th11*$IALPHA*$NSNP*" * sumij((i, k) -> "grad(gph)[$i, $k]*dsb[$k]*npb[$i]") * "*v*ds($b)" *
            " + th11*$IALPHA*" * sumi(i -> "grad(phat)[$i]*(normal[$i] - $NSNP*npb[$i])") * "*v*ds($b)"
    end
end
weak_form(dw, f_dw)

const SOLVERS = get(ENV, "NS_SOLVERS", "split"); SOLVERS in ("default", "split", "note") || error("NS_SOLVERS must be default, split or note")
if SOLVERS in ("split", "note")
    # the shifted terms make the pressure matrix unsymmetric: BiCGSTAB(l) for phat with the shift
    spl(m) = linear_solver(method = m, preconditioner = :jacobi, tol = TOL, max_iter = envi("NS_MAXIT", 5000))
    s_ut, s_w, s_ph = with(ut; linear = spl(:bicgstabl)), with(w; linear = spl(:cg)), with(phat; linear = SOLVERS == "note" ? linear_solver(method = :lu) : spl(SBM ? :bicgstabl : :cg))
    s_gph, s_u, s_p = with(gph; linear = spl(:cg)), with(u; linear = spl(:cg)), with(p; linear = spl(:cg))
    s_dw = with(dw; linear = spl(:cg))
    s_ga = Tuple(with(g; linear = spl(:cg)) for g in ga)
else
    s_ut, s_w, s_ph, s_gph, s_u, s_p, s_dw = ut, w, phat, gph, u, p, dw
    s_ga = Tuple(ga)
end
# steps 2 to 6 of the note: one pass. The pressure correction is solved twice, the second time
# with the projected gradient of the first in the second-derivative term of the shifted Neumann
# condition. In the last pass the weak divergence is taken right after the last pressure
# correction, with the fields that equation was solved with.
proj_a = VISC ? s_ga : ()
pass(last = false) = (proj_a..., s_ut, s_w, s_ph, s_gph, s_ph, (last ? (s_dw,) : ())..., s_gph, s_u)
# force of the fluid on the cylinder: F_i = -int (sigma n)_i ds, sigma = -p I + nu (grad u + grad u^T).
# With the shift: on the faces of the surrogate boundary, with the normal n^p of the true circle,
# the pressure at the closest point x + d of the true circle (p + grad(p).d) and the factor
# J = (R/r) |n.n^p| that turns the length of the face into the length on the true circle.
# Without the shift: on the surrogate boundary with its own normal.
const PF = SBM ? "(p + " * sumi(k -> "grad(p)[$k]*dsb[$k]") * ")" : "p"
nf(i) = SBM ? "npb[$i]" : "normal[$i]"
const JF = SBM ? "rrb*max($NSNP, -($NSNP))" : "1"
force(i) = "-(-$PF*" * nf(i) * " + th23*" * sumi(j -> "(grad(u)[$i, $j] + grad(u)[$j, $i])*" * nf(j)) * ")*$JF*ds($BODY)"
# second pass: the convecting velocity is the full velocity of the first pass
later(k) = (update(a => comps(i -> "u[$i] + w[$i]")), pass(k == PASSES)...)
second = Tuple(e for k in 2:PASSES for e in later(k))
step_schedule(update(uoo => comps(i -> "uo[$i]")), update(uo => comps(i -> "u[$i]")),
              update(woo => comps(i -> "wo[$i]")), update(wo => comps(i -> "w[$i]")),
              update(pbo => "pbar"), update(po => "p"),
              update(a => comps(i -> "gam1*(uo[$i] + wo[$i]) + gam2*(uoo[$i] + woo[$i])")),   # step 1
              pass(PASSES == 1)...,
              second...,
              update(pbar => "pbo + phat"),                               # step 7, once after the last pass
              (TAUP_ON ? s_p : update(p => "pbar")),                      # step 8
              monitor("kinetic", "0.5*dot(u, u)"),
              monitor("div2",    sumi(j -> "grad(u)[$j, $j]") * "*" * sumi(j -> "grad(u)[$j, $j]")),
              monitor("du2",     sumi(i -> "(u[$i] - uo[$i])*(u[$i] - uo[$i])")),
              monitor("fx", force(1)),
              monitor("fy", force(2)),
              monitor("divw2",   "dw*dw"))

const NPE = size(ctx.grid.loc2glb, 1)            # nodes per element: 4 (rectangles) or 3 (triangles)
println("cylinder: Re = $RE, Ub = $UB, nu = $NU, true diameter = $LREF, surrogate diameter = $DSUR, centre = ($CX, $CY), " *
        "cylinder: $(SBM ? "shifted boundary method" : "Nitsche on the surrogate circle (no shift)"), " *
        "mesh = $(isempty(MESHFILE) ? "structured grid, h = $HC at the cylinder" : MESHFILE), nodes = $(ctx.grid.nnodes), elements = $(ctx.grid.nel) ($NPE nodes each), " *
        "dt = $DT, steps = $NSTEPS, T = $T_END, ramp = $RAMP, cross flow at the inlet = $PERT, s = $S_CONV, BDF$BDF, extrapolation order $EXTRAP, " *
        "vms = $VMS, tau^p R^p terms = $TAUP_ON, viscous term in R^u = $VISC, C_I = $CI, C_b = $CB, passes per time step = $PASSES (pressure correction twice in each), strong predicted and corrected velocity on $(join((BNAME[b] for b in STRONG), ", ")), strong pressure correction at the outlet, solvers = $SOLVERS, tol = $TOL")
t0 = time()
solve()
finch_run!(ctx, u, p)
println("run time = ", round(time() - t0, digits = 1), " s")

# ---- output ---------------------------------------------------------------------
x = ctx.grid.nodes[1, :]; y = ctx.grid.nodes[2, :]; N = length(x)
times, fields = read_snapshots(PROJ_DIR)
abs(times[end] - T_END) <= 1e-5 * T_END || error("the last snapshot is at t = $(times[end]), not the final time T = $T_END")
UX = fields["u"][1:N, :]; UY = fields["u"][N+1:2N, :]     # vector fields are component-blocked
P  = fields["p"]
write_timeseries(OUT_DIR, "ux", [x y], UX)
write_timeseries(OUT_DIR, "uy", [x y], UY)
write_timeseries(OUT_DIR, "p", [x y], P)
write_timeseries(OUT_DIR, "divw", [x y], fields["dw"])    # weak divergence, nodal field
write_snapshot_times(OUT_DIR, times)
# elements.csv: the node numbers of each element, in order around the element
around(e) = sort(collect(e); by = k -> atan(y[k] - sum(y[e]) / length(e), x[k] - sum(x[e]) / length(e)))
writedlm(joinpath(OUT_DIR, "elements.csv"), permutedims(reduce(hcat, [around(ctx.grid.loc2glb[:, e]) for e in 1:ctx.grid.nel])), ',')

# forces.csv: t, drag coefficient, lift coefficient (c = 2 F/(U^2 L))
# history.csv: t, kinetic energy, ||div u||_2 (strong: div u inside the elements), ||u - u^o||_2/dt,
#              ||dw||_2 (weak divergence of the full velocity, the nodal field dw)
mon = readdlm(joinpath(PROJ_DIR, "results", "monitors.csv"), ',', skipstart = 1)
t_m = mon[:, 2]
ke, div2, du2, fx, fy, divw2 = (mon[:, k] for k in 3:8)
cd_ = 2 .* fx ./ (UB^2 * LREF); cl = 2 .* fy ./ (UB^2 * LREF)
writedlm(joinpath(OUT_DIR, "forces.csv"), [t_m cd_ cl], ',')
writedlm(joinpath(OUT_DIR, "history.csv"), [t_m ke sqrt.(div2) sqrt.(du2) ./ DT sqrt.(divw2)], ',')
node_at(xp, yp) = argmin((x .- xp) .^ 2 .+ (y .- yp) .^ 2)
println("kinetic energy at the end = ", ke[end])
println("strong divergence ||div u||_2 at the end = ", sqrt(div2[end]), "; weak divergence of the full velocity ||dw||_2 at the end = ", sqrt(divw2[end]))
println("second half of the run: largest strong divergence = ", maximum(sqrt.(div2[t_m .>= 0.5 * T_END])), ", largest weak divergence = ", maximum(sqrt.(divw2[t_m .>= 0.5 * T_END])))
println("||du/dt||_2 at the end = ", sqrt(du2[end]) / DT)
println("max |u| at the end = ", maximum(sqrt.(UX[:, end] .^ 2 .+ UY[:, end] .^ 2)))
# velocity on the nodes next to the true circle (within one element): not zero with the shift
onsur = findall(abs.(sqrt.((x .- CX) .^ 2 .+ (y .- CY) .^ 2) .- RTRUE) .< HC)
println("max |u| on the nodes within $HC of the true circle at the end = ", maximum(sqrt.(UX[onsur, end] .^ 2 .+ UY[onsur, end] .^ 2)), " (", length(onsur), " nodes)")
println("drag coefficient at the end = ", cd_[end], "; lift coefficient at the end = ", cl[end])
# statistics: 100 <= t <= T as in the note (a shorter run: its second half)
const T_STAT = T_END > 100 ? 100.0 : 0.5 * T_END
half = findall(t_m .>= T_STAT)
println("t >= $T_STAT: mean drag coefficient = ", sum(cd_[half]) / length(half), ", mean lift coefficient = ", sum(cl[half]) / length(half))
println("t >= $T_STAT: drag coefficient min, max = ", minimum(cd_[half]), ", ", maximum(cd_[half]),
        "; lift coefficient min, max = ", minimum(cl[half]), ", ", maximum(cl[half]))
println("t >= $T_STAT: rms of the lift coefficient about its mean = ", sqrt(sum(abs2, cl[half] .- sum(cl[half]) / length(half)) / length(half)))
# base pressure coefficient: node nearest the rear point of the cylinder against the centre of the
# inlet, mean over the snapshots of the window
sh = findall(times .>= T_STAT)
pmean(k) = sum(P[k, sh]) / length(sh)
println("t >= $T_STAT: base pressure coefficient = ", 2 * (pmean(node_at(XREAR, CY)) - pmean(node_at(XIN, CY))) / UB^2)
# Strouhal number and drag coefficient as in the note: the lift coefficient goes from negative to
# positive at the times `up`; St = L/(U * mean time between them), C_d = mean over those whole periods
clh = cl[half]; th = t_m[half]
up = [th[k] - clh[k] * (th[k+1] - th[k]) / (clh[k+1] - clh[k]) for k in 1:length(th)-1 if clh[k] < 0 && clh[k+1] >= 0]
if length(up) >= 3 && maximum(abs.(clh)) > 1e-3
    whole = findall(up[1] .<= th .<= up[end])
    println("Strouhal number = ", LREF * (length(up) - 1) / (up[end] - up[1]) / UB, " (", length(up) - 1, " periods); ",
            "drag coefficient, mean over these periods = ", sum(cd_[half][whole]) / length(whole))
end
println(length(times), " snapshots written")
