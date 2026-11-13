# PRELIMINARY data for the revised Theorem 2 (theorem_two_proposal.md), in the LIFTED topology:
# distances are ρ̄(θ(x), θ̄), the unmixing metric between the lifted points θ(x) = (x, ŷ(x)) and
# θ̄ = θ(x⋆), so analytic and empirical quantities are compared in the same topology (no c_vp).
#
# Per lifted radius ρ (cumulative over the sampled points with ρ̄ ≤ ρ):
#   min_eig   smallest sampled λ_min(H_vp(x))
#   weyl      λ_min(H_vp(x⋆)) − largest ‖H_vp(x) − H_vp(x⋆)‖
#   lemma     smallest λ_min(H_vp(x⋆)) − (1 + β(x))(1 + β(x⋆)) ‖H(θ(x)) − H(θ̄)‖   (Lemma 2′, sampled ΔH)
#   thm       Theorem 2′ analytic, global σ_k, K from the envelope bound on β
#   thm_unif  Theorem 2′ analytic, global σ_k, uniform K_Ω = (1 + sup_Ω β)²  (sup sampled over Ω)
#
#   julia --project=scripts -t auto scripts/gen_theorem2_envelopes.jl
#
# Output: results/theorem2_envelopes_lifted.csv, one row per (Δ, p, q, SNR, ρ).
include("setup.jl")

cfg = (u = 2.0, Δs = [5e-3, 2e-2], N = 10_000, pq = [(2, 1), (5, 5)],
       runs = [(snr_db = Inf, realizations = 1), (snr_db = 10.0, realizations = 10)],
       eps_rel = logrange(1e-6, 1.0, 48),   # sampled ‖x − x⋆‖ / ‖x⋆‖
       trials = 50,                         # samples per distance
       rho_rel = logrange(1e-7, 2.0, 120),  # output grid for ρ̄ / ‖θ̄‖_ρ̄
       nΩ = 200,                            # random points of Ω for sup_Ω β
       seed = 12)
QUICK && (cfg = merge(cfg, (N = 1000, Δs = [5e-3], eps_rel = logrange(1e-6, 1.0, 10), trials = 3, nΩ = 10,
                            rho_rel = logrange(1e-7, 2.0, 30),
                            runs = [(snr_db = Inf, realizations = 1), (snr_db = 10.0, realizations = 2)])))

problem(Δ, p, q) = paper_problem(; u = cfg.u, p, q, N = cfg.N, Δ,
                                 kernel = NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(2T / (cfg.N - 1))))

# running extreme of f over samples sorted by ρ, read off on the grid (start value at ρ = 0)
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

function realization(P, S, iΔ, snr_db, r)
    xs, ys = ground_truth(P); p = nblocks(P)
    rng = seeded_rng(cfg.seed, iΔ, p, ncoef(P), isinf(snr_db) ? 0 : 1, r)
    z, w = observe(rng, P, xs, ys, snr_db)
    b = vp_base_point(P, xs, ys, z, w)
    a = S.σ2 * b.yhat_norm + S.σ1                              # weight of ‖Δx‖ in ρ̄
    θnorm = a * norm(xs) + S.σ1 * b.yhat_norm                  # ‖θ̄‖_ρ̄ = ρ̄(θ̄, 0)
    recs = probe_vp(rng, P, z, xs, cfg.eps_rel .* norm(xs); trials = cfg.trials)
    ρs = [a * s.dx + S.σ1 * s.dy for s in recs]
    βs = coupling_beta(P, xs, z)
    βΩ = maximum(coupling_beta(P, P.xmin .+ (P.xmax - P.xmin) .* rand(rng, p), z) for _ in 1:cfg.nΩ)
    grid = cfg.rho_rel .* θnorm
    return (lambda_star = b.λvp, K_star = (1 + βs)^2, beta_Omega = βΩ,
            min_eig = running(ρs, [s.λmin for s in recs], grid, b.λvp, min),
            weyl = b.λvp .- running(ρs, [s.env_vp for s in recs], grid, 0.0, max),
            lemma = running(ρs, [b.λvp - (1 + s.β) * (1 + βs) * s.env_lift for s in recs], grid, b.λvp, min),
            thm = [vp_certified_envelope_lifted(ρ, S, b) for ρ in grid],
            thm_unif = [vp_certified_envelope_lifted(ρ, S, b; βΩ) for ρ in grid])
end

setups = [(iΔ, Δ, p, q) for (iΔ, Δ) in enumerate(cfg.Δs) for (p, q) in cfg.pq]
problems = Dict((Δ, p, q) => problem(Δ, p, q) for (_, Δ, p, q) in setups)
consts = Dict(k => spectral_constants(P) for (k, P) in problems)
jobs = [(iΔ, Δ, p, q, run.snr_db, r) for (iΔ, Δ, p, q) in setups for run in cfg.runs for r in 1:run.realizations]
res = tmap(((iΔ, Δ, p, q, snr, r),) -> realization(problems[(Δ, p, q)], consts[(Δ, p, q)], iΔ, snr, r), jobs;
           label = "realizations")

rows = NamedTuple[]
for (iΔ, Δ, p, q) in setups, run in cfg.runs
    st = summarize(res[[j[2:5] == (Δ, p, q, run.snr_db) for j in jobs]])
    for (i, ρr) in enumerate(cfg.rho_rel)
        push!(rows, (; Δ, p, q, snr_db = run.snr_db, x = ρr,
                       lambda_star_mean = st.lambda_star[1], K_star_mean = st.K_star[1], beta_Omega_mean = st.beta_Omega[1],
                       (Symbol(f, s) => st[f][j][i] for f in (:min_eig, :weyl, :lemma, :thm, :thm_unif)
                                                     for (j, s) in ((1, :_mean), (2, :_std)))...))
    end
end
save_table(results_path("theorem2_envelopes_lifted.csv"), rows; meta = cfg)
