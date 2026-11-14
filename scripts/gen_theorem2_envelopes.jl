# PRELIMINARY data for the revised Theorems 1 and 2 (envelope_refining.md, theorem_two_proposal.md),
# normalized kernel, for a list of setups (position of x⋆ in Ω, separation Δ).
#
# VP, lifted topology: distances ρ̄(θ(x), θ̄), θ̄ = θ(x⋆); running extremes over the sampled points
#   min_eig, weyl (Weyl envelope of H_vp), lemma (Lemma 2′ with sampled ΔH),
#   thm_corr / thm_ref: draft Theorem 2′ with the corrected Theorem 1 constants / with the exact
#   first-order residual term (K from the envelope bound on β).
# LS, ρ topology around θ⋆: min_eig, weyl, thm_corr / thm_ref (revised Theorem 1).
#
#   julia --project=scripts -t auto scripts/gen_theorem2_envelopes.jl
#
# Output: results/theorem2_envelopes_lifted.csv (VP) and results/theorem1_envelopes.csv (LS).
include("setup.jl")

cfg = (u = 2.0, N = 10_000, pq = [(2, 1), (5, 5)],
       setups = [(frac = 0.5, Δ = 5e-3), (frac = 0.2, Δ = 1e-2)],   # x⋆ = xmin + frac (xmax − xmin)
       runs = [(snr_db = Inf, realizations = 1), (snr_db = 10.0, realizations = 10)],
       eps_rel = logrange(1e-6, 1.0, 48), trials = 50,              # VP samples (‖x − x⋆‖/‖x⋆‖)
       rho_rel = logrange(1e-7, 2.0, 120),                           # VP output grid (ρ̄/‖θ̄‖)
       ls_rel = logrange(1e-6, 2.0, 60), ls_trials = 30,             # LS distances (ρ/‖θ⋆‖_ρ)
       seed = 12)
QUICK && (cfg = merge(cfg, (N = 1000, setups = cfg.setups[1:1], eps_rel = logrange(1e-6, 1.0, 10), trials = 3,
                            rho_rel = logrange(1e-7, 2.0, 30), ls_rel = logrange(1e-6, 2.0, 10), ls_trials = 3,
                            runs = [(snr_db = Inf, realizations = 1), (snr_db = 10.0, realizations = 2)])))

function problem(s, p, q)
    P = paper_problem(; u = cfg.u, p, q, N = cfg.N, Δ = s.Δ,
                      kernel = NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(2T / (cfg.N - 1))))
    return P, fill(P.xmin + s.frac * (P.xmax - P.xmin), p), ones(p * q)
end

# running extreme of vals over samples sorted by ρ, read off on the grid (start value at ρ = 0)
function running(ρs, vals, grid, start, op)
    o = sortperm(ρs); out = similar(grid); acc = start; k = 1
    for (g, ρg) in enumerate(grid)
        while k <= length(o) && ρs[o[k]] <= ρg
            acc = op(acc, vals[o[k]]); k += 1
        end
        out[g] = acc
    end
    return out
end

function realization(P, xs, ys, S, is, snr_db, r)
    p = nblocks(P)
    rng = seeded_rng(cfg.seed, is, p, ncoef(P), isinf(snr_db) ? 0 : 1, r)
    z, w = observe(rng, P, xs, ys, snr_db)
    # ---- VP, lifted topology, base θ̄
    b = vp_base_point(P, xs, ys, z, w); ȳ = yhat(P, xs, z)
    a = S.σ2 * b.yhat_norm + S.σ1; θ̄n = a * norm(xs) + S.σ1 * b.yhat_norm
    recs = probe_vp(rng, P, z, xs, cfg.eps_rel .* norm(xs); trials = cfg.trials)
    ρs = [a * s.dx + S.σ1 * s.dy for s in recs]
    βs = coupling_beta(P, xs, z)
    grid = cfg.rho_rel .* θ̄n
    Jb = opnorm(jacobian(P, xs, ȳ))
    cb_corr = theorem1_coefficients(S, b.yhat_norm, b.r_norm; Jnorm = Jb)
    cb_ref = theorem1_coefficients(S, b.yhat_norm, b.r_norm; Jnorm = Jb, γr = residual_first_order(P, S, xs, ȳ))
    vp = (lambda_star = b.λvp, K_star = (1 + βs)^2, k_vp = b.λvp / b.λ,
          min_eig = running(ρs, [s.λmin for s in recs], grid, b.λvp, min),
          weyl = b.λvp .- running(ρs, [s.env_vp for s in recs], grid, 0.0, max),
          lemma = running(ρs, [b.λvp - (1 + s.β) * (1 + βs) * s.env_lift for s in recs], grid, b.λvp, min),
          thm_corr = [vp_certified_envelope_lifted(ρ, S, b, cb_corr) for ρ in grid],
          thm_ref = [vp_certified_envelope_lifted(ρ, S, b, cb_ref) for ρ in grid])
    # ---- LS, ρ topology, base θ⋆
    θn = rho_norm(S, xs, ys); εs = cfg.ls_rel .* θn
    sw = sweep_ls(rng, P, z, xs, ys, S, εs; trials = cfg.ls_trials)
    Jn = opnorm(jacobian(P, xs, ys))
    c_corr = theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn)
    c_ref = theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn, γr = residual_first_order(P, S, xs, ys))
    ls = (lambda_star = sw.λstar, min_eig = sw.λmin, weyl = sw.λstar .- sw.env,
          thm_corr = sw.λstar .- ls_envelope.(Ref(c_corr), εs), thm_ref = sw.λstar .- ls_envelope.(Ref(c_ref), εs))
    return (; vp, ls)
end

keys_ = [(is, s, p, q) for (is, s) in enumerate(cfg.setups) for (p, q) in cfg.pq]
problems = Dict((is, p, q) => problem(s, p, q) for (is, s, p, q) in keys_)
consts = Dict(k => spectral_constants(P[1]) for (k, P) in problems)
jobs = [(is, p, q, run.snr_db, r) for (is, s, p, q) in keys_ for run in cfg.runs for r in 1:run.realizations]
res = tmap(((is, p, q, snr, r),) -> realization(problems[(is, p, q)]..., consts[(is, p, q)], is, snr, r), jobs;
           label = "realizations")

vp_rows, ls_rows = NamedTuple[], NamedTuple[]
ms(st, f, j, i) = (Symbol(f, :_mean) => st[f][1][i], Symbol(f, :_std) => st[f][2][i])
for (is, s, p, q) in keys_, run in cfg.runs
    R = res[[j[1:4] == (is, p, q, run.snr_db) for j in jobs]]
    sv, sl = summarize([r.vp for r in R]), summarize([r.ls for r in R])
    for (i, x) in enumerate(cfg.rho_rel)
        push!(vp_rows, (; frac = s.frac, Δ = s.Δ, p, q, snr_db = run.snr_db, x,
                          lambda_star_mean = sv.lambda_star[1], K_star_mean = sv.K_star[1], k_vp_mean = sv.k_vp[1],
                          (kv for f in (:min_eig, :weyl, :lemma, :thm_corr, :thm_ref) for kv in ms(sv, f, 0, i))...))
    end
    for (i, x) in enumerate(cfg.ls_rel)
        push!(ls_rows, (; frac = s.frac, Δ = s.Δ, p, q, snr_db = run.snr_db, x, lambda_star_mean = sl.lambda_star[1],
                          (kv for f in (:min_eig, :weyl, :thm_corr, :thm_ref) for kv in ms(sl, f, 0, i))...))
    end
end
save_table(results_path("theorem2_envelopes_lifted.csv"), vp_rows; meta = cfg)
save_table(results_path("theorem1_envelopes.csv"), ls_rows; meta = cfg)
