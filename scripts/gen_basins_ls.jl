# Data for Fig. ls-envelopes (noiseless) and Fig. noisy-envelopes (0 dB): Monte Carlo probe
# of the least-squares landscape around θ⋆ (min Hessian eigenvalue, Weyl envelope) and the
# analytical envelope of Thm. least-squares-basin.
#
#   julia --project=scripts -t auto scripts/gen_basins_ls.jl
#
# Output: results/basins_ls_snr=<snr>.csv, one row per (p, q, ε).
include("setup.jl")

cfg = (u = 2.0, N = 1000, eps = logrange(1e-4, 1e3, 100), trials = 100, seed = 1,
       runs = [(snr_db = Inf, pq = [(2, 1), (2, 5), (5, 1), (5, 5)], realizations = 1),
               (snr_db = 0.0, pq = [(2, 1), (5, 5)], realizations = 30)])
QUICK && (cfg = merge(cfg, (eps = logrange(1e-4, 1e3, 12), trials = 4,
                            runs = [merge(r, (realizations = min(r.realizations, 3),)) for r in cfg.runs])))

function realization(P, S, snr_db, r)
    xs, ys = ground_truth(P)
    rng = seeded_rng(cfg.seed, nblocks(P), ncoef(P), r)
    z, w = observe(rng, P, xs, ys, snr_db)
    sw = sweep_ls(rng, P, z, xs, ys, S, cfg.eps; trials = cfg.trials)
    # Thm. least-squares-basin with ‖J(θ⋆)‖ and c_{r,0} evaluated at θ⋆ (not their sup over Ω)
    c = ls_envelope_coefficients(S, norm(ys), norm(w);
                                 Jnorm = opnorm(jacobian(P, xs, ys)), cr0 = local_cr0(P, xs, norm(ys)))
    return (lambda_star = sw.λstar, min_eig = sw.λmin,
            lower_env = sw.λstar .- sw.env,
            lower_analytical = sw.λstar .- ls_envelope.(Ref(c), cfg.eps))
end

for run in cfg.runs
    rows = NamedTuple[]
    for (p, q) in run.pq
        P = paper_problem(; u = cfg.u, p, q, N = cfg.N)
        S = spectral_constants(P)
        res = tmap(r -> realization(P, S, run.snr_db, r), 1:run.realizations; label = "SNR $(run.snr_db) dB, (p,q) = ($p,$q)")
        st = summarize(res)
        ρstar = rho_norm(S, ground_truth(P)...)
        for (i, ε) in enumerate(cfg.eps)
            push!(rows, (p = p, q = q, eps = ε, x = ε / ρstar,
                         lambda_star_mean = st.lambda_star[1], lambda_star_std = st.lambda_star[2],
                         min_eig_mean = st.min_eig[1][i], min_eig_std = st.min_eig[2][i],
                         lower_env_mean = st.lower_env[1][i], lower_env_std = st.lower_env[2][i],
                         lower_analytical_mean = st.lower_analytical[1][i], lower_analytical_std = st.lower_analytical[2][i]))
        end
    end
    save_table(results_path("basins_ls_snr=$(run.snr_db).csv"), rows; meta = merge(cfg, run))
end
