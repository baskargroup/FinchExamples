#==============================================================================#
# Example 23: flow past a cylinder or an airfoil on an unstructured Gmsh mesh.
#
# The method of Example 22 (projection method, linearized convective term with
# the blend s, BDF, VMS stabilization) on a triangle mesh that Finch imports
# from Gmsh. The Dirichlet velocity is imposed on the nodes (strong) by default;
# Nitsche's method is an option, for all or for some of the boundaries.
#
# Case: cylinder between parallel walls, the channel of Kanaris, Grigoriadis and Kassinos,
# Phys. Fluids 23, 064106 (2011). Cylinder of diameter D = 1 at the origin, on the centreline
# of the channel [-12.5, 35.5] x [-2.5, 2.5] (blockage D/H = 0.2), density 1.
#   inlet     u = Uc (1 - (2 y/H)^2), v = 0; centreline velocity Uc = 1
#   walls, cylinder   u = 0
#   outlet    zero normal gradient of the velocity, pressure correction 0
#   Re = Uc D/nu (100); vortex shedding above Re = 69.5
# Output: drag and lift coefficients c = 2 F/(Uc^2 D) against time, the Strouhal number f D/Uc,
# the base pressure coefficient 2 (p_b - p_inf)/Uc^2 (p_b at the rear point (0.5, 0), p_inf at
# the centre of the inlet, both means over the second half of the run), and the fields.
#
# Second case, CDI_CASE=airfoil: NACA 0012, chord 1, at the angle of attack NS_ALPHA (10 deg),
# Re = U c/nu (1000), uniform inflow U = 1 on the inlet and on the top and bottom of the domain
# [-5, 10] x [-5, 5], u = 0 on the airfoil, the outlet as above. Mesh: meshes/naca0012.geo
# (boundaries 1 Inlet, 2 Outlet, 3 FarField, 4 Airfoil).
#
# Mesh: meshes/cylinder.geo, meshed by Gmsh inside Finch (linear triangles).
# Its physical curves are the boundaries, used here by their tags:
#   1 Inlet, 2 Outlet, 3 Walls, 4 Cylinder.
#
# Scheme (the P2 note; see main.jl of Example 22 for the details):
#   - velocity correction u = ut - (theta24/alpha) grad(phat), no fine scale
#     (NS_FSU=1: the earlier version with the fine scale, Appendix A of the note)
#   - tau from the element metric tensor of Finch (`metric`), valid on triangles
#   - viscous term of the residual from the L2-projected gradients (NS_VISCR=proj)
#   - h_b of the Nitsche penalty is hK (`metric` is not available in surface integrals)
#
# Status (2026-12-06), on the earlier channel of this case (the benchmark of Schaefer and Turek,
# 5721 nodes, Re = 100 on the mean velocity):
#   - strong velocity on inlet, walls and cylinder, Nitsche for phat = 0 at the outlet (the
#     default): drag maximum 3.128, lift maximum 0.948, Strouhal number 0.301
#   - Nitsche on all three (NS_BC=nitsche): C_b = 4 oscillates at the cylinder and grows;
#     C_b = 16 is stable there, but the flow slips along the walls in the coarse part of the
#     mesh and the pressure drifts. Not a valid result yet.
#
# Environment variables:
#   CDI_CASE   cylinder (default) | airfoil;  NS_ALPHA angle of attack in degrees (airfoil, 10)
#   NS_RE      Reynolds number Uc D/nu (100; airfoil: U c/nu, 1000)
#   NS_HC      element size on the cylinder (0.015);  NS_HF  far from it (0.25)
#   NS_T       final time (100; airfoil 15);  NS_DT  time step (default 0.5 hc/U)
#   NS_RAMP    time over which the inflow rises from 0 (0: from the first step)
#   NS_S       blend of the convective term (0.5);  NS_BDF 1 or 2 (2)
#   NS_CI, NS_CB, NS_VMS, NS_FSU, NS_VISCR (proj | none), NS_FRAMES
#   NS_BC      strong (default): Dirichlet velocity on the nodes of ut and u | nitsche
#   NS_STRONG  the boundaries with the strong form, the others get Nitsche; overrides NS_BC
#              (NS_STRONG=Inlet,Walls: Nitsche on the cylinder only)
#   NS_PBC     phat = 0 at the outlet: nitsche (cylinder default) | strong, on the nodes (airfoil
#              default: Nitsche went wrong there on the coarse outlet cells, size 0.5)
#   NS_OUTBACK 1 (default): at the outlet the convective surface term acts only where the flow
#              leaves (a.n > 0); 0: everywhere (Example 22). Whether it is needed is not tested.
#   NS_TOL     relative tolerance of the linear solvers (1e-10)
#   NS_MESH    a .msh file in meshes/ (or a full path) made with meshes/make_mesh.jl; it must be
#              made with the same NS_HC, NS_HF, NS_ALPHA as the run (they name and describe it)
#   NS_SOLVERS split (default): BiCGSTAB(l) + Jacobi for the predictor, CG + Jacobi for the
#              others, the setting of the Example 22 runs | default: the target's own (LU on Julia)
#==============================================================================#

include(joinpath(@__DIR__, "..", "common.jl"))   # Finch, FINCH_TARGET switch, helpers

const CASE = lowercase(get(ENV, "CDI_CASE", "cylinder"))
CASE in ("cylinder", "airfoil") || error("CDI_CASE must be cylinder or airfoil")
const D = 2
const OUT_DIR  = joinpath(@__DIR__, get(ENV, "CDI_OUTDIR", joinpath("output", CASE)))
const PROJ_DIR = joinpath(OUT_DIR, "finch")
mkpath(PROJ_DIR)

envf(k, d) = parse(Float64, get(ENV, k, string(d)))
envi(k, d) = parse(Int, get(ENV, k, string(d)))

# ---- case parameters -----------------------------------------------------------
# LREF, UB: the length and velocity of the Reynolds number and of the force coefficients.
# Boundaries by Gmsh tag. UD[b]: Dirichlet velocity (two functions of x, y, t) or nothing
# for zero normal gradient. PD[b]: Dirichlet value of the pressure correction or nothing.
const RAMP  = envf("NS_RAMP", 0.0)
# (Finch traces the functions symbolically: ifelse, not a branch on t)
ramp(t) = RAMP > 0 ? ifelse(t < RAMP, sin(0.5pi * t / RAMP)^2, 1.0) : 1.0
zerof(x, y, t) = 0.0
const BIDS = [1, 2, 3, 4]
const BODY = 4
if CASE == "cylinder"
    # diameter 1, centreline inflow velocity 1 (the velocity of Re and of the coefficients),
    # channel height 5, the cylinder at the origin
    const LREF, UB, HCH = 1.0, 1.0, 5.0
    const RE    = envf("NS_RE", 100.0)
    const NU    = UB * LREF / RE
    const HC    = envf("NS_HC", 0.015)
    const HF    = envf("NS_HF", 0.25)
    const T_END = envf("NS_T", 100.0)
    const XIN, XREAR = -12.5, 0.5                # inlet, rear point of the cylinder (both at y = 0)
    inflow(x, y, t) = ramp(t) * UB * (1 - (2 * y / HCH)^2)
    const BNAME = Dict(1 => "Inlet", 2 => "Outlet", 3 => "Walls", 4 => "Cylinder")
    const UD = Dict{Int, Any}(1 => (inflow, zerof), 2 => nothing, 3 => (zerof, zerof), 4 => (zerof, zerof))
    const GEOSUB = Pair{Regex, String}[]
else
    # NACA 0012, chord 1, uniform inflow 1 along x, the airfoil rotated by the angle of attack;
    # the inflow velocity also on the top and bottom of the domain (far field)
    const LREF, UB = 1.0, 1.0
    const RE    = envf("NS_RE", 1000.0)
    const NU    = UB * LREF / RE
    const ALPHA_DEG = envf("NS_ALPHA", 10.0)
    const HC    = envf("NS_HC", 0.01)
    const HF    = envf("NS_HF", 0.5)
    const T_END = envf("NS_T", 15.0)
    inflow(x, y, t) = ramp(t) * UB
    const BNAME = Dict(1 => "Inlet", 2 => "Outlet", 3 => "FarField", 4 => "Airfoil")
    const UD = Dict{Int, Any}(1 => (inflow, zerof), 2 => nothing, 3 => (inflow, zerof), 4 => (zerof, zerof))
    const GEOSUB = [r"^alpha = [^;]*;"m => "alpha = $ALPHA_DEG;"]
end
const GEOFILE = CASE == "cylinder" ? "cylinder.geo" : "naca0012.geo"
const PD = Dict{Int, Any}(1 => nothing, 2 => 0.0, 3 => nothing, 4 => nothing)

const S_CONV = envf("NS_S", 0.5)
const BDF    = envi("NS_BDF", 2);    BDF in (1, 2)    || error("NS_BDF must be 1 or 2")
const EXTRAP = envi("NS_EXTRAP", 2); EXTRAP in (1, 2) || error("NS_EXTRAP must be 1 or 2")
const VMS    = envf("NS_VMS", 1.0)
const CI     = envf("NS_CI", 36.0)
const TOL    = envf("NS_TOL", 1e-10)  # relative tolerance of the linear solvers
const CB     = envf("NS_CB", 16.0)   # Nitsche constant; 4 (Example 22) oscillates at the cylinder at Re = 100
const VISCR  = get(ENV, "NS_VISCR", "proj"); VISCR in ("proj", "none") || error("NS_VISCR must be proj or none")
const OUTBACK = envi("NS_OUTBACK", 1) == 1   # outlet: convective surface term only where the flow leaves
const DT_ASK = envf("NS_DT", 0.5 * HC / UB)
const NSTEPS = ceil(Int, T_END / DT_ASK - 1e-9)
const DT     = T_END / NSTEPS

# ---- Finch set-up ----------------------------------------------------------------
ctx = init_finch("nscyl2d"; verbose = false,
                 finch_solver_kwargs(:lu; tol = TOL, max_iter = envi("NS_MAXIT", 5000))...,
                 target = finch_target("nscyl", PROJ_DIR))

# the mesh: a .msh file made beforehand (NS_MESH, see meshes/make_mesh.jl), or the geometry
# file with the element sizes of this run, which Gmsh meshes here
const MESHFILE = get(ENV, "NS_MESH", "")
if isempty(MESHFILE)
    geo = read(joinpath(@__DIR__, "meshes", GEOFILE), String)
    geo = replace(geo, r"^hc = [^;]*;"m => "hc = $HC;", r"^hf = [^;]*;"m => "hf = $HF;", GEOSUB...)
    const GEO = joinpath(OUT_DIR, GEOFILE)
    write(GEO, geo)
    mesh(GEO)
else
    const GEO = isabspath(MESHFILE) ? MESHFILE : joinpath(@__DIR__, "meshes", MESHFILE)
    mesh(GEO)
end
function_space(order = 1)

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
    initial(w, [0.0 for i in 1:D])            # from rest
end
initial(p, 0.0)

const DIRICHLET = [b for b in BIDS if UD[b] !== nothing]
# Dirichlet velocity: imposed on the nodes of ut and u (strong, the default) or Nitsche's method.
# NS_BC=nitsche: Nitsche on every Dirichlet boundary. NS_STRONG: the boundaries with the strong
# form, by name, the others get Nitsche (NS_STRONG=Inlet,Walls: Nitsche on the cylinder only).
const BCKIND = get(ENV, "NS_BC", "strong"); BCKIND in ("nitsche", "strong") || error("NS_BC must be nitsche or strong")
const STRONG = haskey(ENV, "NS_STRONG") ? [b for b in DIRICHLET if BNAME[b] in strip.(split(ENV["NS_STRONG"], ","))] :
               BCKIND == "strong" ? copy(DIRICHLET) : Int[]
for n in strip.(split(get(ENV, "NS_STRONG", ""), ","))
    (n == "" || n in (BNAME[b] for b in DIRICHLET)) || error("NS_STRONG: $n is not a Dirichlet boundary (Inlet, Walls, Cylinder)")
end
for b in STRONG, w in (ut, u), i in 1:D
    boundary(w[i], b, BC_DIRICHLET, (x, y, z, t) -> UD[b][i](x, y, t))
end

# NS_PBC=strong: the Dirichlet value of the pressure correction (outlet) imposed on the nodes
# instead of Nitsche's method
const PBCKIND = get(ENV, "NS_PBC", CASE == "airfoil" ? "strong" : "nitsche"); PBCKIND in ("nitsche", "strong") || error("NS_PBC must be nitsche or strong")
if PBCKIND == "strong"
    for b in BIDS
        PD[b] === nothing || boundary(phat, b, BC_DIRICHLET, PD[b])
    end
end

# theta coefficients (dimensional form: density 1, viscosity nu)
coefficient("th11", 1.0); coefficient("th21", 1.0); coefficient("th22", 1.0)
coefficient("th23", NU); coefficient("th24", 1.0)
coefficient("s", S_CONV); coefficient("idt", 1.0 / DT)
coefficient("vms", VMS); coefficient("ci", CI); coefficient("cb", CB)
coefficient("fsu", envf("NS_FSU", 0.0))       # 1: fine scale in the corrected velocity (earlier version)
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

time_interval(T_END)
const NFRAMES = envi("NS_FRAMES", 40)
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
const AGA = join(["a[$i]*metric[$i,$j]*a[$j]" for i in 1:D for j in 1:D], " + ")
const TAU = "(vms*pow($ALPHA*$ALPHA + th22*th22*($AGA) + ci*th23*th23*(metric*metric), -0.5))"
const HB  = "hK"                              # h_b of the Nitsche penalty
# R_i: strong residual of the momentum predictor for the predicted velocity w
resid(i, w) = "(th21*idt*(b0*$w[$i] + b1*uo[$i] + b2*uoo[$i])" *
              " + s*th22*" * sumi(j -> "grad($w[$i]*a[$j])[$j]") *
              " + (1 - s)*th22*" * sumi(j -> "a[$j]*grad($w)[$i, $j]") *
              (VISCR == "proj" ? " - th23*" * sumi(j -> "grad(ga$i)[$j, $j]") : "") *
              " + th24*grad(p)[$i])"
const ADOTN = sumi(j -> "a[$j]*normal[$j]")
ndot(w) = sumi(j -> "$w[$j]*normal[$j]")

# 1. projected gradient of the convecting velocity (viscous term of R)
for i in 1:D
    weak_form(GA[i], "dot(ga$i, v) - " * sumi(j -> "grad(a)[$i, $j]*v[$j]"))
end

# 2. momentum predictor (stabilized form of the note)
f_ut = "th21*idt*(b0*dot(ut, v) + b1*dot(uo, v) + b2*dot(uoo, v))" *
       " - th22*" * sumij((i, j) -> "ut[$i]*a[$j]*grad(v)[$i, $j]") *
       " - (1 - s)*th22*$DIVA*dot(ut, v)" *
       " + th22*$TAU*" * sumij((i, j) -> resid(i, "ut") * "*a[$j]*grad(v)[$i, $j]") *
       " + (1 - s)*th22*$TAU*$DIVA*" * sumi(i -> resid(i, "ut") * "*v[$i]") *
       " + th23*" * sumij((i, j) -> "grad(ut)[$i, $j]*grad(v)[$i, $j]") *
       " - th24*p*$DIVV"
for b in BIDS
    if UD[b] === nothing                       # zero normal gradient
        # convective term: a.n where the flow leaves; NS_OUTBACK=1 (default) drops it where the
        # flow enters through the outlet (a.n < 0), where it adds energy: -1/2 |a.n| |ut|^2 becomes
        # +1/2 |a.n| |ut|^2 in the energy balance. NS_OUTBACK=0 keeps a.n everywhere (Example 22).
        an = OUTBACK ? "max($ADOTN, 0)" : ADOTN
        global f_ut *= " + th22*$an*dot(ut, v)*ds($b) + th24*p*" * ndot("v") * "*ds($b)"
    elseif !(b in STRONG)                      # Nitsche (strong: v = 0 there, no surface term); convection: uD where a.n < 0, ut where a.n > 0
        global f_ut *= " + th22*(min($ADOTN, 0)*dot(uD$b, v) + max($ADOTN, 0)*dot(ut, v))*ds($b)" *
            " - th23*" * sumij((i, j) -> "grad(ut)[$i, $j]*normal[$j]*v[$i]") * "*ds($b)" *
            " - th23*" * sumij((i, j) -> "grad(v)[$i, $j]*normal[$j]*(ut[$i] - uD$b[$i])") * "*ds($b)" *
            " + cb*th23/$HB*(dot(ut, v) - dot(uD$b, v))*ds($b)" *
            " + th24*p*" * ndot("v") * "*ds($b)"
    end
end
weak_form(ut, f_ut)

# 3. pressure Poisson for the correction
f_ph = "th11*$IALPHA*dot(grad(phat), grad(v)) - th11*dot(ut, grad(v))" *
       " + th11*$TAU*" * sumi(i -> resid(i, "ut") * "*grad(v)[$i]")
for b in BIDS
    global f_ph *= " + th11*" * ndot("ut") * "*v*ds($b)"
    if PD[b] !== nothing && PBCKIND == "nitsche"   # Nitsche for phat = PD[b] (strong: q = 0 there)
        global f_ph *= " - th11*$IALPHA*dot(grad(phat), normal)*v*ds($b)" *
            " - th11*$IALPHA*dot(grad(v), normal)*(phat - $(PD[b]))*ds($b)" *
            " + cb*th11*$IALPHA/$HB*(phat - $(PD[b]))*v*ds($b)"
    end
end
weak_form(phat, f_ph)

# 4. velocity correction
f_u = "dot(u, v) - dot(ut, v) + fsu*$TAU*" * sumi(i -> resid(i, "ut") * "*v[$i]") *
      " - $IALPHA*phat*$DIVV"
for b in BIDS
    b in STRONG && continue
    global f_u *= " + $IALPHA*phat*" * ndot("v") * "*ds($b)"
end
weak_form(u, f_u)

const SOLVERS = get(ENV, "NS_SOLVERS", "split"); SOLVERS in ("default", "split") || error("NS_SOLVERS must be default or split")
gas = VISCR == "proj" ? Tuple(GA) : ()
if SOLVERS == "split"
    spl(m) = linear_solver(method = m, preconditioner = :jacobi, tol = TOL, max_iter = envi("NS_MAXIT", 5000))
    solves = (with(ut; linear = spl(:bicgstabl)), with(phat; linear = spl(:cg)), with(u; linear = spl(:cg)))
    gas = Tuple(with(g; linear = spl(:cg)) for g in gas)
else
    solves = (ut, phat, u)
end
# force of the fluid on the cylinder: F_i = -int (sigma n)_i ds, sigma = -p I + nu (grad u + grad u^T),
# n the outward normal of the fluid domain (into the cylinder)
force(i) = "-(-p*normal[$i] + th23*" * sumi(j -> "(grad(u)[$i, $j] + grad(u)[$j, $i])*normal[$j]") * ")*ds($BODY)"
step_schedule(update(uoo => comps(i -> "uo[$i]")), update(uo => comps(i -> "u[$i]")),
              update(a => comps(i -> "gam1*uo[$i] + gam2*uoo[$i]")),
              gas...,
              solves...,
              update(p => "p + phat"),
              monitor("kinetic", "0.5*dot(u, u)"),
              monitor("div2",    sumi(j -> "grad(u)[$j, $j]") * "*" * sumi(j -> "grad(u)[$j, $j]")),
              monitor("du2",     sumi(i -> "(u[$i] - uo[$i])*(u[$i] - uo[$i])")),
              monitor("fx", force(1)),
              monitor("fy", force(2)))

println("case $CASE: Re = $RE, Ub = $UB, nu = $NU," * (CASE == "airfoil" ? " angle of attack = $ALPHA_DEG deg," : "") *
        " hc = $HC, hf = $HF, nodes = $(ctx.grid.nnodes), triangles = $(ctx.grid.nel), " *
        "dt = $DT, steps = $NSTEPS, T = $T_END, ramp = $RAMP, s = $S_CONV, BDF$BDF, extrapolation order $EXTRAP, " *
        "vms = $VMS, C_I = $CI, C_b = $CB, strong velocity on $(isempty(STRONG) ? "none" : join((BNAME[b] for b in STRONG), ", ")), Nitsche on $(length(STRONG) == length(DIRICHLET) ? "none" : join((BNAME[b] for b in DIRICHLET if !(b in STRONG)), ", ")), pressure bc = $PBCKIND, outlet backflow term = $(OUTBACK ? "off" : "on"), viscous term of R = $VISCR, fine scale in the corrected velocity = $(envf("NS_FSU", 0.0)), solvers = $SOLVERS, tol = $TOL")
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
write_snapshot_times(OUT_DIR, times)
writedlm(joinpath(OUT_DIR, "elements.csv"), permutedims(ctx.grid.loc2glb), ',')   # triangles: three node numbers per row

# forces.csv: t, drag coefficient, lift coefficient (c = 2 F/(U^2 L))
# history.csv: t, kinetic energy, ||div u||_2, ||u - u^o||_2/dt
mon = readdlm(joinpath(PROJ_DIR, "results", "monitors.csv"), ',', skipstart = 1)
t_m = mon[:, 2]
ke, div2, du2, fx, fy = (mon[:, k] for k in 3:7)
cd_ = 2 .* fx ./ (UB^2 * LREF); cl = 2 .* fy ./ (UB^2 * LREF)
writedlm(joinpath(OUT_DIR, "forces.csv"), [t_m cd_ cl], ',')
writedlm(joinpath(OUT_DIR, "history.csv"), [t_m ke sqrt.(div2) sqrt.(du2) ./ DT], ',')
node_at(xp, yp) = argmin((x .- xp) .^ 2 .+ (y .- yp) .^ 2)
println("kinetic energy at the end = ", ke[end])
println("||div u||_2 at the end = ", sqrt(div2[end]))
println("||du/dt||_2 at the end = ", sqrt(du2[end]) / DT)
println("max |u| at the end = ", maximum(sqrt.(UX[:, end] .^ 2 .+ UY[:, end] .^ 2)))
println("drag coefficient at the end = ", cd_[end], "; lift coefficient at the end = ", cl[end])
half = findall(t_m .>= 0.5 * T_END)
println("second half of the run: mean drag coefficient = ", sum(cd_[half]) / length(half), ", mean lift coefficient = ", sum(cl[half]) / length(half))
println("second half of the run: drag coefficient min, max = ", minimum(cd_[half]), ", ", maximum(cd_[half]),
        "; lift coefficient min, max = ", minimum(cl[half]), ", ", maximum(cl[half]))
println("second half of the run: rms of the lift coefficient about its mean = ", sqrt(sum(abs2, cl[half] .- sum(cl[half]) / length(half)) / length(half)))
if CASE == "cylinder"
    # base pressure coefficient: rear point of the cylinder against the centre of the inlet,
    # mean over the snapshots of the second half of the run
    sh = findall(times .>= 0.5 * T_END)
    pmean(k) = sum(P[k, sh]) / length(sh)
    println("second half of the run: base pressure coefficient = ", 2 * (pmean(node_at(XREAR, 0.0)) - pmean(node_at(XIN, 0.0))) / UB^2)
end
# Strouhal number L f/U from the upward zero crossings of the lift coefficient about its mean
clm = cl[half] .- sum(cl[half]) / length(half); th = t_m[half]
up = [th[k] - clm[k] * (th[k+1] - th[k]) / (clm[k+1] - clm[k]) for k in 1:length(th)-1 if clm[k] < 0 && clm[k+1] >= 0]
if length(up) >= 3 && maximum(abs.(clm)) > 1e-3
    println("Strouhal number = ", LREF * (length(up) - 1) / (up[end] - up[1]) / UB, " (", length(up) - 1, " periods)")
end
println(length(times), " snapshots written")
