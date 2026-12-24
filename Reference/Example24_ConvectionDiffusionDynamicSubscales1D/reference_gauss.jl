#==============================================================================#
# The problems of main.jl in plain Julia (no Finch), so that the fine scale can be stored at
# the Gauss points, as in Codina et al. (2007). Same mesh, BDF2, tau, weak forms as main.jl.
#   galerkin, qs, dss_nodal, oss: as main.jl (cross-check of the Finch runs)
#   oss: orthogonal subscales, u' = -tau_s (a u_x - pr), pr = P(a u_x) from the previous step
#        (layer case, CD_OSSBC=zero: pr = 0 on the boundary, the projection onto V_h0)
#   qs_nodt: quasi-static fine scale u' = -tau_s R with tau_s without dt (R still has u_t)
#   dss_gauss: u' = -tau_d (R + T') stored at the 2 Gauss points of each element
#             (R is linear in an element on P1, so 2 points integrate every term exactly)
# CD_CASE: layer (default; u(0) = 1, u(1) = 0, boundary layer at the outflow), pulse
#   (periodic, a square pulse on [0.2, 0.4] carried once around the domain, no boundary),
#   source (u_t + u_x = nu u_xx + 1, u(0) = u(1) = 0: ramp u ~ x and a layer at the outflow), or
#   interior (a(x) = -2 (x - 0.5), u(0) = 1, u(1) = -1: flow from both ends to the centre, an
#   interior layer at x = 0.5, steady u = -erf((x - 0.5)/sqrt(nu))/erf(0.5/sqrt(nu)); default nu 1e-4, T 5).
# The residual is R = u_t + a u_x - f; tau uses a at the Gauss point; oss projects a u_x - f.
# CD_TAU=opt: tau_s = h/(2a) (coth Pe - 1/Pe) with the local a, the steady 1D tau; default: the algebraic tau.
# CD_MESH=refined: h = 0.02, and CD_HFINE (0.005) on [0.4, 0.6].
# Usage: julia reference_gauss.jl <method> <dt> [outdir]; CD_NEL, CD_NU, CD_T as main.jl.
# Writes <outdir>/solution.csv: x, u, u' (nodal value; for dss_gauss the average of the
# Gauss values of the elements next to the node). Sparse direct solves.
#==============================================================================#
using LinearAlgebra, SparseArrays, DelimitedFiles

envf(k, d) = parse(Float64, get(ENV, k, string(d)))
envi(k, d) = parse(Int, get(ENV, k, string(d)))
const CASE = get(ENV, "CD_CASE", "layer")
CASE in ("layer", "pulse", "source", "interior") || error("CD_CASE must be layer, pulse, source or interior")
const PULSE = CASE == "pulse"

pulse0(x) = (abs(x - 0.2) < 1e-9 || abs(x - 0.4) < 1e-9) ? 0.5 : (0.2 < x < 0.4) ? 1.0 : 0.0

function run(method::String, dtask::Float64)
    nel = envi("CD_NEL", PULSE ? 100 : 50)
    nu = envf("CD_NU", PULSE ? 5e-4 : CASE == "interior" ? 1e-4 : 1e-3)
    ci = 36.0; T = envf("CD_T", PULSE ? 1.0 : CASE == "interior" ? 5.0 : 2.0)
    afun(x) = CASE == "interior" ? -2 * (x - 0.5) : 1.0
    ffun(x) = CASE == "source" ? 1.0 : 0.0
    bcl, bcr = CASE == "layer" ? (1.0, 0.0) : CASE == "interior" ? (1.0, -1.0) : (0.0, 0.0)
    nst = ceil(Int, T / dtask - 1e-9); dt = T / nst
    # CD_MESH=refined (non-periodic cases): h = 0.02 outside [0.4, 0.6] and CD_HFINE (0.005) inside,
    # so that the interior layer (width sqrt(nu) = 0.01) spans about two elements
    if get(ENV, "CD_MESH", "uniform") == "refined" && !PULSE
        hf = envf("CD_HFINE", 0.005)
        x = vcat(collect(0:0.02:0.4)[1:end-1], collect(range(0.4, 0.6, length = round(Int, 0.2 / hf) + 1))[1:end-1],
                 collect(0.6:0.02:1.0))
        nel = length(x) - 1
    else
        x = collect(range(0, 1, length = nel + 1))
    end
    h = 1.0 / nel                                                  # uniform mesh; he(e) in general
    he(e) = x[e+1] - x[e]
    nn = PULSE ? nel : nel + 1                                     # unknowns (periodic: x = 1 is x = 0)
    gid(e, i) = PULSE ? mod1(e + i - 1, nel) : e + i - 1           # global node of local node i
    gq = (-1 / sqrt(3), 1 / sqrt(3)); w = h / 2; dN = (-1 / h, 1 / h)   # reset per element below
    N(ξ) = ((1 - ξ) / 2, (1 + ξ) / 2)
    statf(a, hh) = (2a / hh)^2 + ci * (4nu / hh^2)^2
    function tausf(a, hh)                # CD_TAU=opt: the coth tau with the local a
        get(ENV, "CD_TAU", "alg") == "opt" || return statf(a, hh)^-0.5
        pe = a * hh / (2nu); return hh / (2a) * (coth(pe) - 1 / pe)
    end
    xg(e, ξ) = x[e] + (1 + ξ) * he(e) / 2
    u = PULSE ? pulse0.(x[1:nn]) : zeros(nn); uo = copy(u); uoo = copy(u)
    up = zeros(nn); upo = zeros(nn); upoo = zeros(nn)
    pr = zeros(nn)
    G = zeros(nel, 2); Go = zeros(nel, 2); Goo = zeros(nel, 2)
    dyn = method in ("dss_gauss", "dss_nodal")
    interp(v, e, Nq) = Nq[1] * v[gid(e, 1)] + Nq[2] * v[gid(e, 2)]
    # mass matrix (projections)
    I = Int[]; J = Int[]; V = Float64[]
    for e in 1:nel, ξ in gq, i in 1:2, j in 1:2
        Nq = N(ξ); w = he(e) / 2; push!(I, gid(e, i)); push!(J, gid(e, j)); push!(V, w * Nq[i] * Nq[j])
    end
    M = sparse(I, J, V, nn, nn)
    if !PULSE && get(ENV, "CD_OSSBC", "free") == "zero"
        for k in (1, nn); M[k, :] .= 0; M[k, k] = 1; end
    end
    Mf = lu(M)
    for n in 1:nst
        b0, b1, b2 = n == 1 ? (1.0, -1.0, 0.0) : (1.5, -2.0, 0.5)
        uoo, uo = uo, copy(u); upoo, upo = upo, copy(up); Goo, Go = Go, copy(G)
        α = b0 / dt
        I = Int[]; J = Int[]; V = Float64[]; rhs = zeros(nn)
        tp(e, q, Nq) = method == "dss_gauss" ? (b1 * Go[e, q] + b2 * Goo[e, q]) / dt :
                       (b1 * interp(upo, e, Nq) + b2 * interp(upoo, e, Nq)) / dt
        for e in 1:nel, (q, ξ) in enumerate(gq)
            Nq = N(ξ); xq = xg(e, ξ); a = afun(xq); fq = ffun(xq)
            hh = he(e); w = hh / 2; dN = (-1 / hh, 1 / hh)
            taus = tausf(a, hh); tauq = (α^2 + taus^-2)^-0.5; taud = 1 / (α + 1 / taus)
            c = method == "qs" ? tauq : method == "qs_nodt" ? taus : dyn ? taud : 0.0
            r0 = (b1 * interp(uo, e, Nq) + b2 * interp(uoo, e, Nq)) / dt - fq   # R = Lj u_j + r0

            Tp = dyn ? tp(e, q, Nq) : 0.0
            prq = interp(pr, e, Nq)
            for i in 1:2
                gi = gid(e, i); vi, vx = Nq[i], dN[i]
                rhs[gi] -= w * r0 * vi                                       # Galerkin, old levels, source
                rhs[gi] -= w * c * (r0 + Tp) * a * vx                        # tau (R + T') a v_x
                dyn && (rhs[gi] -= w * (-α * taud * r0 * vi + taud / taus * Tp * vi))
                method == "oss" && (rhs[gi] += w * taus * (fq + prq) * a * vx)   # tau_s (a u_x - f - pr) a v_x
                for j in 1:2
                    Lj = b0 / dt * Nq[j] + a * dN[j]                         # R = Lj u_j + r0
                    v = w * (b0 / dt * Nq[j] * vi + a * dN[j] * vi + nu * dN[j] * vx) + w * c * Lj * a * vx
                    dyn && (v -= w * α * taud * Lj * vi)
                    method == "oss" && (v += w * taus * a * dN[j] * a * vx)
                    push!(I, gi); push!(J, gid(e, j)); push!(V, v)
                end
            end
        end
        A = sparse(I, J, V, nn, nn)
        if !PULSE                                                            # Dirichlet rows
            for (k, val) in ((1, bcl), (nn, bcr)); A[k, :] .= 0; A[k, k] = 1; rhs[k] = val; end
        end
        u = A \ rhs
        # fine-scale update and projection
        f = zeros(nn)
        for e in 1:nel, (q, ξ) in enumerate(gq)
            hh = he(e); w = hh / 2
            Nq = N(ξ); ux = (u[gid(e, 2)] - u[gid(e, 1)]) / hh
            xq = xg(e, ξ); a = afun(xq); fq = ffun(xq); taud = 1 / (α + 1 / tausf(a, hh))
            R = (b0 * interp(u, e, Nq) + b1 * interp(uo, e, Nq) + b2 * interp(uoo, e, Nq)) / dt + a * ux - fq
            s = method == "oss" ? a * ux - fq : dyn ? -taud * (R + tp(e, q, Nq)) : 0.0
            method == "dss_gauss" && (G[e, q] = s)
            for i in 1:2; f[gid(e, i)] += w * s * Nq[i]; end
        end
        if !PULSE && get(ENV, "CD_OSSBC", "free") == "zero"; f[1] = 0; f[nn] = 0; end
        method == "oss" && (pr = Mf \ f)
        method == "dss_nodal" && (up = Mf \ f)
    end
    upn = method == "dss_gauss" ? [nodal_mean(G, k, nel) for k in 1:nn] : up
    return x[1:nn], u, upn, dt, nst
end
nodal_mean(G, k, nel) = PULSE ? (sum(G[mod1(k - 1, nel), :]) + sum(G[k, :])) / 4 :
                        k == 1 ? sum(G[1, :]) / 2 : k == nel + 1 ? sum(G[nel, :]) / 2 :
                        (sum(G[k-1, :]) + sum(G[k, :])) / 4

method = ARGS[1]; dtask = parse(Float64, ARGS[2])
method in ("galerkin", "qs", "qs_nodt", "oss", "dss_nodal", "dss_gauss") ||
    error("method: galerkin, qs, qs_nodt, oss, dss_nodal or dss_gauss")
outdir = length(ARGS) > 2 ? ARGS[3] : joinpath(@__DIR__, "output", "reference", method)
mkpath(outdir)
t0 = time()
x, u, upn, dt, nst = run(method, dtask)
writedlm(joinpath(outdir, "solution.csv"), [x u upn], ',')
println("$CASE $method dt = $dt ($nst steps): min u = $(minimum(u)), max u = $(maximum(u)), $(round(time() - t0, digits = 2)) s")
