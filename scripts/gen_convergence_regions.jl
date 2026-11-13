# Data for Fig. convergence_regions: success rate of Levenberg–Marquardt on the projected
# problem versus initialization distance, the empirical strong-convexity radius (min
# eigenvalue of H_vp) and the analytical radii of Thm. radii-comparison.
#
#   julia --project=scripts -t auto scripts/gen_convergence_regions.jl
#
# Output: results/convergence_regions.csv, one row per (u, p, q, ε).
include("setup.jl")

cfg = (us = [0.5, 1.0, 2.0, 5.0], pq = [(2, 1), (5, 5)], N = 10_000, snr_db = 10.0, realizations = 10,
       eps = logrange(1e-4, 1e1, 20), trials = 100, iterations = 100,
       tol = 1e-2,              # success iff (ρ(θ̂, θ⋆)/‖θ⋆‖_ρ)² ≤ tol
       divide_by_cvp = false,   # Thm. radii-comparison divides by c_vp; the submitted figure did not
       seed = 3)
QUICK && (cfg = merge(cfg, (us = [0.5, 5.0], N = 1000, realizations = 2, eps = logrange(1e-4, 1e1, 6), trials = 3)))

# per realization: analytical radii (Thm. least-squares-basin + Thm. radii-comparison)
function radii(P, S, iu, r)
    xs, ys = ground_truth(P)
    z, w = observe(seeded_rng(cfg.seed, iu, nblocks(P), ncoef(P), r), P, xs, ys, cfg.snr_db)
    λ = eigmin(Symmetric(hessian(P, xs, ys, z)))
    λvp = eigmin(Symmetric(hessian_vp(P, xs, z)))
    c = ls_envelope_coefficients(S, norm(ys), norm(w);
                                 Jnorm = opnorm(jacobian(P, xs, ys)), cr0 = local_cr0(P, xs, norm(ys)))
    r_ls = ls_radius(c, λ)
    cvp = c_vp(S, norm(ys), minimum(svdvals(dictionary(P, xs))))   # σ_min(A(x⋆)) in place of σ̃min
    b = vp_radius_bounds(r_ls, λvp / λ, cfg.divide_by_cvp ? cvp : 1.0)
    xn = norm(xs)
    return (r_ls = r_ls, k_vp = λvp / λ, c_vp = cvp, radius_lower = b.lower / xn, radius_upper = b.upper / xn)
end

# per realization and ε: Monte Carlo over initializations at distance ε from x⋆
function probe(P, S, iu, r, iε)
    xs, ys = ground_truth(P)
    z, _ = observe(seeded_rng(cfg.seed, iu, nblocks(P), ncoef(P), r), P, xs, ys, cfg.snr_db)
    rng = seeded_rng(cfg.seed, iu, nblocks(P), ncoef(P), r, iε)
    ρstar = rho_norm(S, xs, ys)
    λmin, successes, err2 = Inf, 0, 0.0
    for _ in 1:cfg.trials
        x0 = perturb_l2(rng, xs, cfg.eps[iε])
        λmin = min(λmin, eigmin(Symmetric(hessian_vp(P, x0, z))))
        xh, yh = lm_vp(P, z, x0; iterations = cfg.iterations)
        e2 = (rho(S, ys, xh - xs, yh - ys) / ρstar)^2
        err2 += e2
        successes += e2 <= cfg.tol
    end
    return (min_eig = λmin, success = successes / cfg.trials, err2 = err2 / cfg.trials)
end

rows = NamedTuple[]
for (iu, u) in enumerate(cfg.us), (p, q) in cfg.pq
    P = paper_problem(; u, p, q, N = cfg.N)
    S = spectral_constants(P)
    rad = summarize(tmap(r -> radii(P, S, iu, r), 1:cfg.realizations))
    jobs = [(r, iε) for r in 1:cfg.realizations for iε in eachindex(cfg.eps)]
    res = tmap(((r, iε),) -> probe(P, S, iu, r, iε), jobs; label = "u = $u, (p,q) = ($p,$q)")
    for (iε, ε) in enumerate(cfg.eps)
        st = summarize(res[[j[2] == iε for j in jobs]])
        push!(rows, (; u, p, q, eps = ε, x = ε / norm(ground_truth(P)[1]),
                       min_eig_mean = st.min_eig[1], min_eig_std = st.min_eig[2],
                       success_mean = st.success[1], success_std = st.success[2], err2_mean = st.err2[1],
                       (k => v[1] for (k, v) in pairs(rad))...))   # radii etc.: mean over realizations
    end
end
save_table(results_path("convergence_regions.csv"), rows; meta = cfg)
