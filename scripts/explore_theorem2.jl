# EXPLORATORY (Theorem 2 revision): coupling constant K, interlacing factor k_vp, lift constant
# c_vp, and a candidate noisy / coupled version of Thm. radii-comparison, compared with the
# empirical strong-convexity radius of L_vp. Current kernel vs. unit-energy normalized kernel.
#
#   julia --project=scripts -t auto scripts/explore_theorem2.jl      (~2 min on 16 threads)
#
# Candidate statement (re-centred at the lifted point θ̄ = θ(x⋆) = (x⋆, ŷ(x⋆)); to be checked):
#   Lemma:   λ_min(H_vp(x)) ≥ λ_min(H_vp(x⋆)) − K ‖H(θ(x)) − H(θ̄)‖,
#            K = (1 + β(x))(1 + β(x⋆)) ≤ max{K(x), K(x⋆)},  β = ‖∇²_xy L(θ(·))‖ / σ_min(A(·))²
#   Thm 1 at base θ̄ (y⋆ → ŷ(x⋆), ‖w‖ → ‖r(θ̄)‖):  ‖H(θ) − H(θ̄)‖ ≤ c̄1 ρ̄ + c̄2 ρ̄²
#   Lift:    ρ̄(θ(x), θ̄) ≤ c̄_vp ‖x − x⋆‖,
#            c̄_vp = σ2‖ŷ(x⋆)‖ + σ1 + σ1²‖y⋆‖/σ̃ + σ1² (‖A⁺w‖/σ̃ + ‖w‖/σ̃²)      (= c_vp when w = 0)
#   ⇒  r_vp ≥ ε_vp = (√(c̄1² + 4 c̄2 λ_min(H_vp(x⋆))/K) − c̄1) / (2 c̄2 c̄_vp)
#            ∈ [min(√k′, k′), max(√k′, k′)] · r̄_LS / c̄_vp,   k′ = k_vp / K.
# It reduces to the submitted Theorem 2 when w = 0 and ∇²_xy L ≡ 0 (K = 1).
#
# Columns: K and k_vp at x⋆; r_sc = empirical radius (last ε with λ_min(H_vp) ≥ 0 over sampled
# shells); r_lemma = Lemma with the *sampled* lifted envelope ‖H(θ(x)) − H(θ̄)‖ (isolates K);
# r_thm = ε_vp (fully analytic). Radii relative to ‖x⋆‖ in each kernel's own coordinate.
using Printf
include("setup.jl")

cfg = (us = [2.0, 5.0], pq = [(2, 1), (5, 5)], Δs = [5e-3, 2e-2], N = 10_000, snr_db = 10.0,
       xrel = logrange(1e-5, 3.0, 36), trials = 20, seed = 7)
QUICK && (cfg = merge(cfg, (N = 1000, us = [2.0], xrel = logrange(1e-5, 3.0, 12), trials = 3)))

function problem(kernel, u, p, q, Δ)
    K = kernel == :current ? UnitSpeedLaplaceKernel(u, WMIN) :
        NormalizedLaplaceKernel(u, WMIN; scale = sqrt(2T / (cfg.N - 1)))   # unit-norm sampled atoms
    return paper_problem(; u, p, q, N = cfg.N, Δ, kernel = K)
end

last_nonneg(x, y) = (j = findfirst(<(0), y); j === nothing ? x[end] : j == 1 ? NaN : x[j-1])

function explore(kernel, u, p, q, Δ)
    P = problem(kernel, u, p, q, Δ)
    xs, ys = ground_truth(P)
    z, w = observe(seeded_rng(cfg.seed, p, q), P, xs, ys, cfg.snr_db)
    S = spectral_constants(P)
    A = dictionary(P, xs); ŷ = A \ z; r̄ = z - A * ŷ; σ̃ = minimum(svdvals(A))
    H̄ = hessian(P, xs, ŷ, z)
    λ̄, λ̄vp = eigmin(Symmetric(H̄)), eigmin(Symmetric(schur_x(H̄, p)))
    K = (1 + opnorm(H̄[1:p, (p+1):end]) / σ̃^2)^2
    c̄ = ls_envelope_coefficients(S, norm(ŷ), norm(r̄); Jnorm = opnorm(jacobian(P, xs, ŷ)), cr0 = local_cr0(P, xs, norm(ŷ)))
    cvp = S.σ2 * norm(ŷ) + S.σ1 + S.σ1^2 * norm(ys) / σ̃ + S.σ1^2 * (norm(A \ w) / σ̃ + norm(w) / σ̃^2)
    ε = (sqrt(c̄.c1^2 + 4c̄.c2 * λ̄vp / K) - c̄.c1) / (2c̄.c2 * cvp)
    sw = sweep_vp(seeded_rng(cfg.seed + 1, p, q), P, z, xs, cfg.xrel .* norm(xs); trials = cfg.trials)
    r_sc = last_nonneg(cfg.xrel, sw.λmin)
    r_lemma = last_nonneg(cfg.xrel, sw.λstar .- K .* sw.env_lift)
    r_thm = ε / norm(xs)
    return (; kernel = string(kernel), u, p, q, Δ, K, k_vp = λ̄vp / λ̄, c_vp = cvp, r_sc, r_lemma, r_thm,
            sc_over_lemma = r_sc / r_lemma, sc_over_thm = r_sc / r_thm)
end

jobs = [(k, u, p, q, Δ) for k in (:current, :normalized) for u in cfg.us for (p, q) in cfg.pq for Δ in cfg.Δs]
res = tmap(j -> explore(j...), jobs; label = "configs")
println(join(keys(first(res)), "\t"))
for r in res
    println(join((v isa Union{Integer,String} ? string(v) : @sprintf("%.3g", v) for v in values(r)), "\t"))
end
save_table(results_path("explore_theorem2.csv"), res; meta = cfg)
