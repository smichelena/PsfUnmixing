# Data for Fig. vp-envelopes (noiseless) and Fig. varpro-noisy-envelopes (0 dB): Monte Carlo
# probe of the projected landscape around x⋆ (min eigenvalue of H_vp, Weyl envelope of H_vp,
# lifted envelope ‖H(θ(x)) − H(θ(x⋆))‖ of Lemma thm:projected-envelope) and an analytical curve.
#
#   julia --project=scripts -t auto scripts/gen_basins_vp.jl
#
# Output: results/basins_vp_snr=<snr>.csv, one row per (p, q, ε).
include("setup.jl")

cfg = (u = 2.0, N = 1000, eps = logrange(1e-4, 1e3, 100), trials = 100, seed = 1,
       positive = true,   # perturbation directions in the positive orthant (as in the submitted figures)
       runs = [(snr_db = Inf, pq = [(2, 1), (2, 5), (5, 1), (5, 5)], realizations = 1),
               (snr_db = 0.0, pq = [(2, 1), (5, 5)], realizations = 30)])
QUICK && (cfg = merge(cfg, (eps = logrange(1e-4, 1e3, 12), trials = 4,
                            runs = [merge(r, (realizations = min(r.realizations, 3),)) for r in cfg.runs])))

function realization(P, S, snr_db, r)
    xs, ys = ground_truth(P)
    rng = seeded_rng(cfg.seed, nblocks(P), ncoef(P), r)
    z, w = observe(rng, P, xs, ys, snr_db)
    sw = sweep_vp(rng, P, z, xs, cfg.eps; trials = cfg.trials, positive = cfg.positive)
    # analytical curve of the submitted figures (curvature part only; see `vp_curvature_envelope`)
    sA = svdvals(dictionary(P, xs))
    env = [vp_curvature_envelope(ε, S, norm(ys), opnorm(jacobian(P, xs, ys)), norm(yhat(P, xs, z)),
                                 maximum(sA), minimum(sA), norm(w)) for ε in cfg.eps]
    return (lambda_star = sw.λstar, min_eig = sw.λmin,
            lower_vp = sw.λstar .- sw.env_vp,
            lower_lift = sw.λstar .- sw.env_lift,
            lower_analytical = sw.λstar .- env)
end

for run in cfg.runs
    rows = NamedTuple[]
    for (p, q) in run.pq
        P = paper_problem(; u = cfg.u, p, q, N = cfg.N)
        S = spectral_constants(P)
        res = tmap(r -> realization(P, S, run.snr_db, r), 1:run.realizations; label = "SNR $(run.snr_db) dB, (p,q) = ($p,$q)")
        st = summarize(res)
        xnorm = norm(ground_truth(P)[1])
        for (i, ε) in enumerate(cfg.eps)
            push!(rows, (p = p, q = q, eps = ε, x = ε / xnorm,
                         lambda_star_mean = st.lambda_star[1], lambda_star_std = st.lambda_star[2],
                         min_eig_mean = st.min_eig[1][i], min_eig_std = st.min_eig[2][i],
                         lower_vp_mean = st.lower_vp[1][i], lower_vp_std = st.lower_vp[2][i],
                         lower_lift_mean = st.lower_lift[1][i], lower_lift_std = st.lower_lift[2][i],
                         lower_analytical_mean = st.lower_analytical[1][i], lower_analytical_std = st.lower_analytical[2][i]))
        end
    end
    save_table(results_path("basins_vp_snr=$(run.snr_db).csv"), rows; meta = merge(cfg, run))
end
