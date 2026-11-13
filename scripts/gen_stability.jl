# Data for Fig. stability: recovery error of least squares and variable projection (both
# solved with Levenberg–Marquardt) versus SNR, and the bounds of Cor. ls-stability and
# Lemma vp-stability.
#
#   julia --project=scripts -t auto scripts/gen_stability.jl
#
# Output: results/stability.csv, one row per (p, q, SNR).
include("setup.jl")

cfg = (u = 2.0, N = 10_000, pq = [(2, 1), (5, 5)], snr_db = -10.0:1.0:20.0, realizations = 100,
       iterations = 1000, seed = 2)
QUICK && (cfg = merge(cfg, (N = 1000, snr_db = -10.0:10.0:20.0, realizations = 3)))

function realization(P, S, isnr, r)
    xs, ys = ground_truth(P)
    p, d, N = nblocks(P), ncoef(P), length(P.t)
    rng = seeded_rng(cfg.seed, p, d, isnr, r)
    z, w = observe(rng, P, xs, ys, cfg.snr_db[isnr])
    σw = norm(w) / sqrt(N)                                    # per-sample noise level

    # initialization: x uniform on Ω, y around y⋆
    x0 = P.xmin .+ (P.xmax - P.xmin) .* rand(rng, p)
    y0 = ys .+ 0.1norm(ys) .* randn(rng, d) ./ sqrt(d)
    x_ls, y_ls = lm_ls(P, z, x0, y0; iterations = cfg.iterations)
    x_vp, y_vp = lm_vp(P, z, x0; iterations = cfg.iterations)

    # bounds, with ‖Jᵀw‖ replaced by its root mean square σw‖J‖_F and α by σ_min(J)²
    J, Jvp = jacobian(P, xs, ys), jacobian_vp(P, xs, z)
    sJ, sJvp = svdvals(J), svdvals(Jvp)
    σA = minimum(svdvals(dictionary(P, xs)))                # σ_min(A(x⋆)) in place of σ̃min
    b_ls = ls_stability_bound(S, norm(ys), σw * norm(J), minimum(sJ)^2)
    b_vp = vp_stability_bound(S, norm(ys), σw * norm(Jvp), minimum(sJvp)^2, σA, σw)   # wterm = σw (paper: ‖w‖)

    return (rho2_ls = rho(S, ys, x_ls - xs, y_ls - ys)^2, rho2_vp = rho(S, ys, x_vp - xs, y_vp - ys)^2,
            obj_ls = loss(P, x_ls, y_ls, z), obj_vp = loss_vp(P, x_vp, z),
            bound2_ls = b_ls^2, bound2_vp = b_vp^2,
            cond_J = maximum(sJ) / minimum(sJ), cond_Jvp = maximum(sJvp) / minimum(sJvp))
end

rows = NamedTuple[]
for (p, q) in cfg.pq
    P = paper_problem(; u = cfg.u, p, q, N = cfg.N)
    S = spectral_constants(P)
    jobs = [(isnr, r) for isnr in eachindex(cfg.snr_db) for r in 1:cfg.realizations]
    res = tmap(((isnr, r),) -> realization(P, S, isnr, r), jobs; label = "(p,q) = ($p,$q)")
    for (isnr, snr) in enumerate(cfg.snr_db)
        st = summarize(res[[j[1] == isnr for j in jobs]])
        # one column `<field>_mean` per field returned by `realization`
        push!(rows, (; p, q, snr_db = snr, rho_norm = rho_norm(S, ground_truth(P)...),
                       (Symbol(k, "_mean") => v[1] for (k, v) in pairs(st))...))
    end
end
save_table(results_path("stability.csv"), rows; meta = cfg)
