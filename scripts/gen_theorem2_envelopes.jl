# PRELIMINARY data for the revised Theorem 2 (theorem_two_proposal.md): projected-landscape
# envelopes versus ‖x − x⋆‖, in the style of Figs. vp-envelopes / varpro-noisy-envelopes.
# Per ε: sampled λ_min(H_vp), Weyl envelope of H_vp, two-point Lemma 2′ with the sampled
# ‖H(θ(x)) − H(θ̄)‖, and the analytic Theorem 2′ envelope with constants local to B(x⋆, ε)
# (fixed-point form) or global over Ω.
#
#   julia --project=scripts -t auto scripts/gen_theorem2_envelopes.jl
#
# Output: results/theorem2_envelopes.csv, one row per (kernel, p, q, SNR, ε).
include("setup.jl")

cfg = (kernels = [:normalized, :current], u = 2.0, Δ = 5e-3, N = 10_000, pq = [(2, 1), (5, 5)],
       runs = [(snr_db = Inf, realizations = 1), (snr_db = 10.0, realizations = 10)],
       eps_rel = logrange(1e-9, 2.0, 56),   # ε / ‖x⋆‖
       trials = 50,                         # perturbations per ε
       nx_local = 21,                       # grid points per coordinate for the local σ_k on B(x⋆, ε)
       seed = 11)
QUICK && (cfg = merge(cfg, (N = 1000, eps_rel = logrange(1e-9, 2.0, 14), trials = 3, nx_local = 5,
                            runs = [(snr_db = Inf, realizations = 1), (snr_db = 10.0, realizations = 2)])))

function problem(kernel, p, q)
    K = kernel == :current ? UnitSpeedLaplaceKernel(cfg.u, WMIN) :
        NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(2T / (cfg.N - 1)))
    return paper_problem(; u = cfg.u, p, q, N = cfg.N, Δ = cfg.Δ, kernel = K)
end

# local spectral constants on B(x⋆, ε) for every ε (NaN once the ball leaves Ω coordinatewise);
# the running max makes them nondecreasing in ε, as sups over nested balls are
function local_constants(P, εs)
    xs = ground_truth(P)[1]
    cap = (P.xmax - P.xmin) / 2
    S = tmap(ε -> ε <= cap ? spectral_constants(P; nx = cfg.nx_local, center = xs, radius = ε) : nothing, εs)
    for i in 2:length(S)
        S[i] === nothing || S[i-1] === nothing || (S[i] = map(max, S[i], S[i-1]))
    end
    return S
end

function realization(P, Sloc, Sglob, ik, snr_db, r)
    xs, ys = ground_truth(P)
    εs = cfg.eps_rel .* norm(xs)
    rng = seeded_rng(cfg.seed, ik, nblocks(P), ncoef(P), isinf(snr_db) ? 0 : round(Int, snr_db), r)
    z, w = observe(rng, P, xs, ys, snr_db)
    b = vp_base_point(P, xs, ys, z, w)
    sw = sweep_vp(rng, P, z, xs, εs; trials = cfg.trials)
    return (lambda_star = sw.λstar, K_star = (1 + sw.βstar)^2, min_eig = sw.λmin,
            lower_weyl = sw.λstar .- sw.env_vp, lemma = sw.lemma,
            analytic_local = [S === nothing ? NaN : vp_certified_envelope(ε, S, b) for (ε, S) in zip(εs, Sloc)],
            analytic_global = [vp_certified_envelope(ε, Sglob, b) for ε in εs])
end

setups = [(ik, k, p, q) for (ik, k) in enumerate(cfg.kernels) for (p, q) in cfg.pq]
problems = Dict((k, p, q) => problem(k, p, q) for (_, k, p, q) in setups)
Sloc = Dict(key => local_constants(P, cfg.eps_rel .* norm(ground_truth(P)[1])) for (key, P) in problems)
Sglob = Dict(key => spectral_constants(P) for (key, P) in problems)

jobs = [(ik, k, p, q, run.snr_db, r) for (ik, k, p, q) in setups for run in cfg.runs for r in 1:run.realizations]
res = tmap(((ik, k, p, q, snr, r),) -> realization(problems[(k, p, q)], Sloc[(k, p, q)], Sglob[(k, p, q)], ik, snr, r),
           jobs; label = "realizations")

rows = NamedTuple[]
for (ik, k, p, q) in setups, run in cfg.runs
    st = summarize(res[[j[2:5] == (k, p, q, run.snr_db) for j in jobs]])
    for (i, xr) in enumerate(cfg.eps_rel)
        push!(rows, (; kernel = string(k), p, q, snr_db = run.snr_db, x = xr,
                       lambda_star_mean = st.lambda_star[1], K_star_mean = st.K_star[1],
                       (Symbol(f, s) => st[f][j][i] for f in (:min_eig, :lower_weyl, :lemma, :analytic_local, :analytic_global)
                                                     for (j, s) in ((1, :_mean), (2, :_std)))...))
    end
end
save_table(results_path("theorem2_envelopes.csv"), rows; meta = cfg)
