# Fig. stability with the bounds centred at the empirical minimizer θ̂ (theorem_two_proposal.md §4), deterministic in w.
# SNR grid and noise realizations of the submitted Fig. stability (seed 2).
#   θ̂ = (x̂, ŷ(x̂)): `empirical_minimizer` (LM on the projected problem from x⋆, to machine precision); LS and VP share it.
#   error  ρ(θ̂, θ⋆) = â‖x̂ − x⋆‖ + σ1‖ŷ − y⋆‖,  â = σ2‖ŷ‖ + σ1.
#   LS     Corollary 1: ρ ≤ √(â² + σ1²) ‖J(θ⋆)ᵀw‖ / α_ls,  α_ls = min λ_min(H) on the segment [θ̂, θ⋆].
#   VP     ‖x̂ − x⋆‖ ≤ E = ‖∇L_vp(x⋆)‖ / α_vp,  α_vp = min λ_min(H_vp) on [x̂, x⋆];  ŷ − y⋆ = A(x̂)⁺(A(x⋆) − A(x̂))y⋆ + A(x̂)⁺w, so
#          ρ ≤ (â + σ1²‖y⋆‖/σ̂) E + σ1‖A(x̂)⁺w‖,  σ̂ = σ_min(A(x̂))   (the paper's Lemma vp-stability at θ̂, with ‖A(x̂)⁺w‖ ≤ ‖w‖/σ̂).
#   A bound is Inf when α ≤ 0 on its segment (hypothesis of the corollary fails). Sizes relative to ‖θ̂‖_ρ.
# Kernel: the unit-energy, unit-speed kernel (`normalized_kernel`); x⋆ = centre of Ω, w⋆ = 3.16e-3, Δ = 5e-3: the "mid"
# level of gen_theorem2x_envelopes.jl, same dictionaries.
#
#   julia --project=scripts -t auto scripts/gen_stability_hat.jl     # then plot_stability_hat.jl
#
# Output: results/stability_hat_normalized.csv, one row per (p, q, SNR, realization).
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")

cfg = (u = 2.0, N = 10_000, pq = [(2, 1), (5, 5)], snr_db = -10.0:1.0:20.0, realizations = 100, seed = 2, segment = 33)
QUICK && (cfg = merge(cfg, (N = 1000, snr_db = -10.0:10.0:20.0, realizations = 3)))

function realization(P, S, isnr, r)
    xs, ys = ground_truth(P)
    p, d = nblocks(P), ncoef(P)
    z, w = observe(seeded_rng(cfg.seed, p, d, isnr, r), P, xs, ys, cfg.snr_db[isnr])
    E = empirical_minimizer(P, z, xs)
    x0, y0 = E.x, E.y
    a0 = S.σ2 * norm(y0) + S.σ1; θ0n = a0 * norm(x0) + S.σ1 * norm(y0)
    st = stability(P, S, xs, ys, z, w, (; x0, y0, a0, θ0n); n = cfg.segment)
    A0 = dictionary(P, x0); σ̂ = minimum(svdvals(A0)); apw = norm(A0 \ w)
    Evp = st.alpha_vp > 0 ? st.grad_vp / st.alpha_vp : Inf
    stab_vp = ((a0 + S.σ1^2 * norm(ys) / σ̂) * Evp + S.σ1 * apw) / θ0n
    return (; in_omega = all(P.xmin .<= x0 .<= P.xmax), grad_hat = E.grad, err = st.err, err_x = st.err_x,
            alpha_ls = st.alpha_ls, alpha_vp = st.alpha_vp, grad_ls = st.grad_ls, grad_vp = st.grad_vp,
            stab_ls = st.stab_ls, stab_vp, stab_vp_x = st.stab_vp, sigma_hat = σ̂, apw, w_norm = norm(w), theta_hat_rho = θ0n)
end

rows = NamedTuple[]
for (p, q) in cfg.pq
    P = paper_problem(; u = cfg.u, p, q, N = cfg.N, kernel = normalized_kernel(cfg.u, cfg.N))
    S = spectral_constants(P)
    jobs = [(isnr, r) for isnr in eachindex(cfg.snr_db) for r in 1:cfg.realizations]
    res = tmap(((isnr, r),) -> realization(P, S, isnr, r), jobs; label = "(p,q) = ($p,$q)")
    for ((isnr, r), v) in zip(jobs, res)
        push!(rows, (; p, q, snr_db = cfg.snr_db[isnr], realization = r, v...))
    end
end
save_table(results_path("stability_hat_normalized.csv"), rows; meta = merge(cfg, (kernel = :normalized,)))
