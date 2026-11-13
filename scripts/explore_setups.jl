# EXPLORATORY (envelope_refining.md): which experimental setup makes the bounds sharp?
# For each setup (kernel normalization, position of x⋆ in Ω, separation Δ, (p, q)) at a given SNR:
#   LS  empirical radius (ρ-perturbations around θ⋆), Weyl floor (sampled ‖ΔH‖), and the revised
#       Theorem 1 radius with corrected constants and with the exact first-order residual term;
#   VP  empirical lifted radius, Lemma 2′ floor (sampled), and the draft Theorem 2′ radius with the
#       same two constant sets at θ̄ = θ(x⋆);
# all as gaps = empirical / bound (1 = sharp), plus K(x⋆) and k_vp to judge non-triviality.
#
#   julia --project=scripts -t auto scripts/explore_setups.jl
using Printf
include("setup.jl")

cfg = (kernels = [:normalized, :unnormalized], fracs = [0.2, 0.5, 0.8], Δs = [5e-3, 1e-2, 2e-2],
       pq = [(2, 1), (5, 5)], snr_db = 10.0, u = 2.0, N = 10_000,
       ls_rel = logrange(1e-6, 2.0, 36), vp_rel = logrange(1e-6, 1.0, 30), trials = 25, seed = 51)
QUICK && (cfg = merge(cfg, (kernels = [:normalized], fracs = [0.5], Δs = [5e-3], pq = [(2, 1)], N = 1000,
                            ls_rel = logrange(1e-6, 2.0, 8), vp_rel = logrange(1e-6, 1.0, 8), trials = 3)))

crossing(x, y) = (j = findfirst(v -> !(v > 0), y); j === nothing ? x[end] : j == 1 ? NaN :
                  !isfinite(y[j]) ? x[j-1] : exp(log(x[j-1]) + y[j-1] / (y[j-1] - y[j]) * (log(x[j]) - log(x[j-1]))))
radius(c, λ) = (sqrt(c.c1^2 + 4c.c2 * max(λ, 0)) - c.c1) / (2c.c2)

function setup(kind, frac, Δ, p, q)
    K = kind == :normalized ? NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(2T / (cfg.N - 1))) : UnitSpeedLaplaceKernel(cfg.u, WMIN)
    P = paper_problem(; u = cfg.u, p, q, N = cfg.N, Δ, kernel = K)
    xs, ys = fill(P.xmin + frac * (P.xmax - P.xmin), p), ones(ncoef(P))
    rng = seeded_rng(cfg.seed, kind == :normalized ? 1 : 2, round(Int, 100frac), round(Int, 1e4Δ), p, q)
    z, w = observe(rng, P, xs, ys, cfg.snr_db)
    S = spectral_constants(P)
    # ---- LS (Theorem 1 at θ⋆)
    θn = rho_norm(S, xs, ys)
    sw = sweep_ls(rng, P, z, xs, ys, S, cfg.ls_rel .* θn; trials = cfg.trials)
    ls_emp, ls_weyl = crossing(cfg.ls_rel, sw.λmin), crossing(cfg.ls_rel, sw.λstar .- sw.env)
    Jn = opnorm(jacobian(P, xs, ys))
    c_corr = theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn)
    c_ref = theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn, γr = residual_first_order(P, S, xs, ys))
    # ---- VP (Theorem 2′ at θ̄, lifted topology)
    b = vp_base_point(P, xs, ys, z, w); ȳ = yhat(P, xs, z)
    a = S.σ2 * b.yhat_norm + S.σ1; θ̄n = a * norm(xs) + S.σ1 * b.yhat_norm
    recs = probe_vp(rng, P, z, xs, cfg.vp_rel .* norm(xs); trials = cfg.trials)
    o = sortperm([a * s.dx + S.σ1 * s.dy for s in recs])
    ρs = [(a * recs[i].dx + S.σ1 * recs[i].dy) / θ̄n for i in o]
    βs = coupling_beta(P, xs, z)
    vp_emp = crossing(ρs, accumulate(min, [recs[i].λmin for i in o]))
    vp_lemma = crossing(ρs, accumulate(min, [b.λvp - (1 + recs[i].β) * (1 + βs) * recs[i].env_lift for i in o]))
    Jb = opnorm(jacobian(P, xs, ȳ))
    cb_corr = theorem1_coefficients(S, b.yhat_norm, b.r_norm; Jnorm = Jb)
    cb_ref = theorem1_coefficients(S, b.yhat_norm, b.r_norm; Jnorm = Jb, γr = residual_first_order(P, S, xs, ȳ))
    grid = collect(logrange(1e-8, 2.0, 600))
    vprad(c) = crossing(grid, [vp_certified_envelope_lifted(g * θ̄n, S, b, c) for g in grid])
    width_star = P.kernel isa NormalizedLaplaceKernel || P.kernel isa UnitSpeedLaplaceKernel ? width(P.kernel, xs[1]) : NaN
    return (; kernel = string(kind), frac, w_star = width_star, Δ, p, q, K = (1 + βs)^2, k_vp = b.λvp / b.λ,
            ls_emp, ls_floor = ls_emp / ls_weyl, ls_corr = ls_emp / (radius(c_corr, sw.λstar) / θn),
            ls_ref = ls_emp / (radius(c_ref, sw.λstar) / θn),
            vp_emp, vp_floor = vp_emp / vp_lemma, vp_corr = vp_emp / vprad(cb_corr), vp_ref = vp_emp / vprad(cb_ref))
end

jobs = [(k, f, Δ, p, q) for k in cfg.kernels for f in cfg.fracs for Δ in cfg.Δs for (p, q) in cfg.pq]
res = tmap(j -> setup(j...), jobs; label = "setups")
println("\nGaps = empirical radius / bound radius (1 = sharp); SNR = $(cfg.snr_db) dB")
println("| kernel | x⋆ frac (width) | Δ | (p,q) | K | k_vp | LS: floor / corrected / refined | VP: floor / corrected / refined |")
println("|---|---|---|---|---|---|---|---|")
for r in res
    @printf("| %s | %.1f (%.1e) | %g | (%d,%d) | %.2g | %.2g | %.2g / %.2g / %.2g | %.2g / %.2g / %.2g |\n",
            r.kernel, r.frac, r.w_star, r.Δ, r.p, r.q, r.K, r.k_vp, r.ls_floor, r.ls_corr, r.ls_ref, r.vp_floor, r.vp_corr, r.vp_ref)
end
save_table(results_path("explore_setups.csv"), res; meta = cfg)
