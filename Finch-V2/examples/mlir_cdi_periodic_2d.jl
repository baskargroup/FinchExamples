#==============================================================================
examples/mlir_cdi_periodic_2d.jl

Conservative Diffuse Interface (CDI) model on Zalesak's slotted disk, set up
as in Mirjalili, Ivey & Mani, "A conservative diffuse interface method for
two-phase flows with provable boundedness properties", JCP 401 (2020)
109006, §4.3.2:

    φ_t + ∇·(u φ) = ∇·( γ (ε ∇φ − φ(1 − φ) n̂) ),     n̂ = ∇φ / |∇φ|

  • box [0, 100]², disk of radius 15 centred at (50, 75)
  • slot of width 5 and length 25, cut from the bottom of the disk (y = 60)
    up to y = 85 — it opens toward the rotation centre
  • solid-body rotation about the BOX centre (50, 50), not the disk centre:
        u = ( π(50 − y)/314,  π(x − 50)/314 ),   one turn at t = 628
    so at t = 628 the exact solution is the initial condition again
  • ε = 0.7 Δx,  γ = 2.5 |u|max  (|u|max: the fastest speed in the box)
  • the paper runs 200² and 400² (central differences, RK4, Δt = Δx/4)

Deviation: γ = |u|max here, not 2.5 |u|max. The paper's boundedness
argument is specific to its central-difference stencil. In this Galerkin
discretisation (Q1, consistent mass) a two-cell zigzag grows on interfaces
oblique to the grid when the sharpening dominates — with the same pattern
at a 4× smaller Δt and on Q2 elements, so it is spatial, and γ is the
trigger. γ = |u|max is one of the paper's own (ε, γ) pairs (its Fig. 12).
Measured after one turn, 200² nodes, CUDA (change: L1 against the start;
slot: largest φ inside it at t = 628, 0 = open):

    ε/Δx  γ/|u|max  elements / scheme             change   slot   time
    0.7   2.5       Q1 / forward Euler            69.5 %   0.99   162 s   paper's pair
    0.7   1.0       Q1 / forward Euler             6.1 %   0.02    66 s   ← default
    1.0   1.0       Q1 / forward Euler             8.1 %   0.33    95 s
    1.5   0.5       Q1 / forward Euler            11.3 %   0.52    71 s
    0.7   1.0       Q1 / linear implicit, Δx/4     7.0 %   0.35    20 s
    0.7   1.0       Q2 (100² elements) / Euler    11.9 %   0.12    57 s
    0.7   2.5       Q2 (100² elements) / Euler    59.2 %   0.80   154 s

Q2 at the same node count is noisier, not better: its mass matrix is less
monotone still. Mass is conserved to ~1e-6 or better in every case.

The disk never comes near the walls (φ ≈ 0 there), so the boundaries carry
no terms.

Time stepping (SCHEME). The paper uses RK4 with Δt = Δx/4:
  :euler            forward Euler: one mass-matrix solve per step, CG.
                    Δt = Δx/4 is not stable for it here — Q1 elements with
                    a consistent mass matrix are ~3× stiffer in the
                    diffusive term than the paper's central differences
                    (largest eigenvalue 24/Δx² vs 8/Δx²) — so it runs at
                    its own limit, 0.6 · 2/λmax.
  :implicit         backward Euler on the full nonlinear form: Newton every
                    step (BiCGSTAB, the Jacobian is non-symmetric), Δt = Δx/32.
                    The sharpening term is compressive, so its linearisation
                    subtracts from M in the Jacobian M + Δt·J: at larger Δt
                    Newton reaches states where that matrix is nearly
                    singular (cond 34 → 4e6 within one step) and stalls —
                    seen at Δx/4 and Δx/8 on 100², at Δx/16 on 400².
  :linear_implicit  backward Euler with the sharpening flux lagged except
                    for its leading φ (a `phiprev` field), so each step is
                    one linear solve (BiCGSTAB), Δt = Δx/4.

Resolution: with ε = 0.7Δx the interface — φ from 0.1 to 0.9, a width of
4.4ε — spans about 3 elements on any mesh; what refinement buys is more
elements across the geometry. The slot (width 5) is 5 elements wide at
100², 10 at 200² and 20 at 400², i.e. 1.6, 3.2 and 6.5 interface widths.

The scheme, mesh and output directory can be set from the environment:
    CDI_SCHEME=implicit CDI_NEL=400 CDI_OUT=cdi_implicit_400 \
        julia --project=. examples/mlir_cdi_periodic_2d.jl

    julia --project=. examples/mlir_cdi_periodic_2d.jl
    bash output/mlir_cdi_periodic_2d/build.sh
    bash output/mlir_cdi_periodic_2d/run.sh   # results/monitors.csv: mass
==============================================================================#

using Finch

const OUT_DIR = joinpath(@__DIR__, "..", "output", get(ENV, "CDI_OUT", "mlir_cdi_periodic_2d"))
mkpath(OUT_DIR)

const SCHEME = Symbol(get(ENV, "CDI_SCHEME", "euler"))   # :euler | :implicit | :linear_implicit

const L      = 100.0                # box [0, L]²
const ORDER  = 1                    # Q1 or Q2 elements (see header)
const NEL    = parse(Int, get(ENV, "CDI_NEL", "200"))   # elements per side
const DX     = L / (ORDER * NEL)    # node spacing (paper: 200², 400² grids)
const EPS    = 0.7 * DX             # ε/Δx = 0.7
const XC, YC, R = 50.0, 75.0, 15.0  # disk
const SLOT_W, SLOT_L = 5.0, 25.0    # slot, upward from the bottom of the disk
const OMEGA  = pi / 314             # rotation rate about (50, 50)
const UMAX   = OMEGA * hypot(L / 2, L / 2)   # fastest speed in the box
const GAM    = 1.0 * UMAX           # paper: 2.5 * UMAX (see header)
const T_END  = 628.0                # one turn

# Largest eigenvalue of M⁻¹K for the diffusion term, consistent mass:
# 2·12/Δx² (Q1) or 2·15/Δx² (Q2) in 2-D, Δx the node spacing.
const LAM_MAX = 2 * (ORDER == 1 ? 12 : 15) * GAM * EPS / DX^2
const DT_MAX  = SCHEME === :euler    ? 0.6 * 2.0 / LAM_MAX :   # forward Euler: 2/λ
                SCHEME === :implicit ? DX / 32 :               # see header
                DX / 4                                         # the paper's step
const NSTEPS = ceil(Int, T_END / DT_MAX - 1e-9)
const DT     = T_END / NSTEPS

ctx = init_finch("mlir_cdi_periodic_2d"; verbose = true,
                 linear = SCHEME === :euler ? :cg : :bicgstab,
                 target = MLIRTarget(out_dir = OUT_DIR, func_name = "cdi", device = :cuda))

domain(2)
mesh(MESH_QUAD; elsperdim = NEL, interval = (0.0, L))
function_space(order = ORDER)

# Slotted disk as a signed distance (negative inside): the disk minus the
# slot rectangle, d = max(d_disk, −d_slot). The rectangle starts well below
# the rim so the cut is clean.
function zalesak_distance(x, y)
    d_disk = sqrt((x - XC)^2 + (y - YC)^2) - R
    y0, y1 = YC - 2R, YC - R + SLOT_L
    qx = abs(x - XC) - SLOT_W / 2
    qy = abs(y - (y0 + y1) / 2) - (y1 - y0) / 2
    d_slot = sqrt(max(qx, 0.0)^2 + max(qy, 0.0)^2) + min(max(qx, qy), 0.0)
    return max(d_disk, -d_slot)
end
phi0(x, y, z, t) = 0.5 * (1 - tanh(zalesak_distance(x, y) / (2 * EPS)))

coefficient("u", [(x, y, z, t) -> OMEGA * (50 - y), (x, y, z, t) -> OMEGA * (x - 50)])
coefficient("gam", GAM)
coefficient("eps", EPS)
# n̂ = ∇φ / √(|∇φ|² + δ): δ regularises n̂ where |∇φ| is below 3 % of the
# interface gradient 1/(4ε). Much smaller (e.g. 1e-12) leaves n̂ kinked where
# ∇φ passes through zero while φ(1 − φ) is not small — across an
# under-resolved slot, at its corners — and Newton (:implicit) stalls there.
# coefficient("delta", (0.03 / (4 * EPS))^2)
# Explicit runs never differentiate n̂, so δ only has to avoid 0/0.
coefficient("delta", 1e-8)

time_interval(T_END)
time_stepper(SCHEME === :euler ? STEP_EULER_EXPLICIT : STEP_EULER_IMPLICIT;
             dt = DT, store_trajectory = true,
             snapshot_every = max(1, NSTEPS ÷ 100))    # ~100 frames

phi = variable("phi")
test_symbol("v")
initial(phi, phi0)

if SCHEME === :euler || SCHEME === :implicit
    # The stepper decides: forward Euler, or backward Euler with Newton.
    weak_form(phi, "Dt(phi)*v - phi*dot(u, grad(v)) + gam*eps*dot(grad(phi), grad(v))" *
                   " - gam*(phi - phi*phi)*pow(dot(grad(phi), grad(phi)) + delta, -0.5)" *
                   "*dot(grad(phi), grad(v))")
    step_schedule(phi, monitor("mass", "phi"))

elseif SCHEME === :linear_implicit
    # γ φ(1 − φ) n̂(φ)  →  γ φⁿ⁺¹ (1 − φⁿ) n̂(φⁿ):  linear in φⁿ⁺¹
    phiprev = variable("phiprev")
    initial(phiprev, phi0)
    weak_form(phi, "Dt(phi)*v - phi*dot(u, grad(v)) + gam*eps*dot(grad(phi), grad(v))" *
                   " - gam*phi*(1 - phiprev)*pow(dot(grad(phiprev), grad(phiprev)) + delta, -0.5)" *
                   "*dot(grad(phiprev), grad(v))")
    step_schedule(phi, update(phiprev => "phi"), monitor("mass", "phi"))

else
    error("CDI_SCHEME must be euler, implicit or linear_implicit (got $SCHEME)")
end

paths = solve()

println("\n=== emitted ===")
foreach(p -> println("  ", p), paths)
println("\nNext:  bash $OUT_DIR/build.sh && bash $OUT_DIR/run.sh")
