# EXPLORATORY (envelope_refining.md): Theorem 1 constants as published, corrected, and refined.
# Prints c_{r,0}, c_{r,1}, c_{r,2}, c1, c2 and the radius r_LS (relative to ‖θ⋆‖_ρ) for each
# variant, plus the empirical LS radius when the basin data of gen_basins_ls.jl is available.
#
#   julia --project=scripts -t auto scripts/explore_theorem1_constants.jl
#
# Variants (each includes the previous ones):
#   V0 published    c_{r,1} = max(σ0/(σ2‖y‖+σ1), 1/‖y‖), c_{r,2} = max((σ3‖y‖+2σ2)/(σ2‖y‖+σ1), 2σ2/‖y‖)
#   V1 corrected    c_{r,1} = max(σ1‖y‖/(σ2‖y‖+σ1), σ0/σ1), c_{r,2} = max((σ3‖y‖+2σ2)/(σ2‖y‖+σ1), σ2/σ1)
#   V2 sphere       ‖J⋆‖ ≤ √(σ1²‖y‖²+σ0²); c_{r,0} = (a+√(a²+4b²))/2 (a = σ2‖y‖, b = σ1);
#                   x-entry of c_{r,2}: (σ3‖y‖ + √(σ3²‖y‖² + 4σ2²)) / (2(σ2‖y‖+σ1))
#   V3 exact ‖J(θ⋆)‖ (a ground-truth quantity, like λ_min(H(θ⋆)))
#   V4 y-weighted   σ_k‖y⋆‖ → σ_k(y⋆) = sup_x sup_{‖h‖=1} ‖D^kA(x)[h,…,h] y⋆‖ inside c_{r,0}, ρ1, ρ2
#                   (the metric ρ itself is unchanged)
#   V5 noise proj.  ‖w‖ → ‖P_S w‖ in c1, S = span of the vectors D²(Ay⋆)[·,·] sees (at x⋆; estimate)
using Printf
include("setup.jl")

cfg = (settings = [(name = "current kernel, LS figure", kernel = :current, N = 1000, Δ = 5e-3,
                    pq = [(2, 1), (2, 5), (5, 1), (5, 5)], snrs = [Inf, 0.0]),
                   (name = "normalized kernel", kernel = :normalized, N = 10_000, Δ = 5e-3, pq = [(2, 1), (5, 5)], snrs = [10.0]),
                   (name = "normalized kernel", kernel = :normalized, N = 10_000, Δ = 2e-2, pq = [(2, 1), (5, 5)], snrs = [10.0])],
       u = 2.0, nx = 100, seed = 31)

function kernel(k, N)
    k == :current ? UnitSpeedLaplaceKernel(cfg.u, WMIN) : NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(2T / (N - 1)))
end

# y-weighted constants for the PSF model: σ_k(y) for k = 2, 3 is maxᵢ sup ‖∂ₖAᵢ yᵢ‖ (exact: the map
# t ↦ ‖Σᵢ tᵢ vᵢ‖ is convex on the simplex); σ_1(y) ≤ √(Σᵢ sup ‖∂Aᵢ yᵢ‖²) (upper bound)
function yweighted(P, y)
    xs = range(P.xmin, P.xmax, length = cfg.nx)
    s(k) =[maximum(norm(block(P, i, x, k) * y[blockranges(P)[i]]) for x in xs) for i in 1:nblocks(P)]
    return (σ1y = sqrt(sum(abs2, s(1))), σ2y = maximum(s(2)), σ3y = maximum(s(3)))
end

sphere(a, b) = (a + sqrt(a^2 + 4b^2)) / 2
radius(c1, c2, λ) = (sqrt(c1^2 + 4c2 * max(λ, 0)) - c1) / (2c2)

function analyse(set, p, q, snr)
    P = paper_problem(; u = cfg.u, p, q, N = set.N, Δ = set.Δ, kernel = kernel(set.kernel, set.N))
    xs, ys = ground_truth(P)
    z, w = observe(seeded_rng(cfg.seed, p, q, isinf(snr) ? 0 : 1), P, xs, ys, snr)
    S = spectral_constants(P; nx = cfg.nx); Y = yweighted(P, ys)
    yn, wn = norm(ys), norm(w)
    λ = eigmin(Symmetric(hessian(P, xs, ys, z)))
    ρw = S.σ2 * yn + S.σ1                       # weight of ‖Δx‖ in ρ
    θn = ρw * norm(xs) + S.σ1 * yn              # ‖θ⋆‖_ρ
    out = NamedTuple[]
    function variant(name; Jn, cr0, cr1, cr2, wterm)
        c1 = 2Jn + cr0 * cr1 + wterm * cr2
        c2 = 1 + cr1 * cr2
        push!(out, (; setting = set.name, Δ = set.Δ, p, q, snr, variant = name, cr0, cr1, cr2, c1, c2,
                      r_rel = radius(c1, c2, λ) / θn))
    end
    # V0 published
    variant("V0 published"; Jn = S.σ1 * yn + S.σ0, cr0 = S.σ2 * yn + 2S.σ1,
            cr1 = max(S.σ0 / ρw, 1 / yn), cr2 = max((S.σ3 * yn + 2S.σ2) / ρw, 2S.σ2 / yn), wterm = wn)
    # V1 corrected
    cr1 = max(S.σ1 * yn / ρw, S.σ0 / S.σ1)
    cr2 = max((S.σ3 * yn + 2S.σ2) / ρw, S.σ2 / S.σ1)
    variant("V1 corrected"; Jn = S.σ1 * yn + S.σ0, cr0 = S.σ2 * yn + 2S.σ1, cr1, cr2, wterm = wn)
    # V2 sphere
    cr0s = sphere(S.σ2 * yn, S.σ1)
    cr2s = max(sphere(S.σ3 * yn, S.σ2) / ρw, S.σ2 / S.σ1)
    variant("V2 + sphere"; Jn = sqrt((S.σ1 * yn)^2 + S.σ0^2), cr0 = cr0s, cr1, cr2 = cr2s, wterm = wn)
    # V3 exact ‖J(θ⋆)‖
    Jex = opnorm(jacobian(P, xs, ys))
    variant("V3 + exact ‖J(θ⋆)‖"; Jn = Jex, cr0 = cr0s, cr1, cr2 = cr2s, wterm = wn)
    # V4 y-weighted constants (metric ρ unchanged)
    cr0y = sphere(Y.σ2y, S.σ1)
    cr1y = max(Y.σ1y / ρw, S.σ0 / S.σ1)
    cr2y = max(sphere(Y.σ3y, S.σ2) / ρw, S.σ2 / S.σ1)
    variant("V4 + y-weighted σ_k(y⋆)"; Jn = Jex, cr0 = cr0y, cr1 = cr1y, cr2 = cr2y, wterm = wn)
    # V5 noise projected on the span seen by the second-order term (at x⋆)
    _, A1, A2 = atoms(P, xs, Val(2))
    Sspan = hcat([A2[:, J] * ys[J] for J in blockranges(P)]..., A1)
    ω = norm(Matrix(qr(Sspan).Q)' * w)
    variant("V5 + projected noise"; Jn = Jex, cr0 = cr0y, cr1 = cr1y, cr2 = cr2y, wterm = ω)
    return (rows = out, info = (; setting = set.name, Δ = set.Δ, p, q, snr, S..., yn, Y..., wn, ω, Jex, λ))
end

jobs = [(set, p, q, snr) for set in cfg.settings for (p, q) in set.pq for snr in set.snrs]
res = tmap(j -> analyse(j...), jobs; label = "configs")

# empirical LS radius (ρ / ‖θ⋆‖_ρ) from gen_basins_ls.jl output, if present (current kernel only)
function empirical(p, q, snr)
    path = results_path("basins_ls_snr=$(snr).csv")
    isfile(path) || return NaN
    B = select(load_table(path)[1]; p, q)
    isempty(B.x) && return NaN
    j = findfirst(<(0), B.min_eig_mean)
    return j === nothing ? B.x[end] : j == 1 ? NaN : B.x[j-1]
end

for r in res
    i = r.info
    @printf("\n%s, Δ = %g, (p,q) = (%d,%d), SNR = %s: σ0..3 = %.3g %.3g %.3g %.3g, ‖y⋆‖ = %.3g, σ1(y) = %.3g, σ2(y) = %.3g, σ3(y) = %.3g, ‖w‖ = %.3g, ‖P_S w‖ = %.3g, ‖J⋆‖ = %.3g, λ = %.3g\n",
            i.setting, i.Δ, i.p, i.q, string(i.snr), i.σ0, i.σ1, i.σ2, i.σ3, i.yn, i.σ1y, i.σ2y, i.σ3y, i.wn, i.ω, i.Jex, i.λ)
    emp = i.setting == "current kernel, LS figure" ? empirical(i.p, i.q, i.snr) : NaN
    isfinite(emp) && @printf("  empirical LS radius (ρ/‖θ⋆‖_ρ) = %.3g\n", emp)
    for v in r.rows
        @printf("  %-28s c_r0 = %-9.3g c_r1 = %-9.3g c_r2 = %-9.3g c1 = %-9.3g c2 = %-9.3g r_LS/‖θ⋆‖_ρ = %-9.3g%s\n",
                v.variant, v.cr0, v.cr1, v.cr2, v.c1, v.c2, v.r_rel, isfinite(emp) ? @sprintf("  (gap %.3g)", emp / v.r_rel) : "")
    end
end
save_table(results_path("explore_theorem1_constants.csv"), reduce(vcat, [r.rows for r in res]); meta = cfg)
