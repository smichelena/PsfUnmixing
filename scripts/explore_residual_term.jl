# EXPLORATORY: where does the residual-Hessian bound of Theorem 1 (Appendix A.3) lose, along the
# lifted path θ(x) = (x, ŷ(x)), with base point θ̄ = θ(x⋆)?
#
#   H_r(θ) − H_r(θ̄) = T1 + T2,   T1 = M_θ̄(r(θ) − r(θ̄)),   T2 = (M_θ − M_θ̄)(r(θ)),
#   where M_θ(v) = Σ_l v_l ∇²r_l(θ)  (so H_r(θ) = M_θ(r(θ))).
#   Paper:  ‖T1‖ ≤(a) ‖M_θ̄‖‖Δr‖ ≤(b) c_{r,0}‖Δr‖ ≤(c) c_{r,0} ρ1
#           ‖T2‖ ≤(d) ‖M_θ − M_θ̄‖‖r‖ ≤(e) ρ2 ‖r‖ ≤(f) ρ2 (‖r̄‖ + ρ1)
#
# Each ratio below is (actual)/(bound) for one inequality, worst case over samples (1 = tight).
# ‖M‖ = sup_{‖u‖=1} ‖D²(Ay)[u,u]‖ is estimated by projected gradient ascent (a lower estimate).
# Candidate refinements using only the PSF block structure (no kernel assumption):
#   (b′) ‖M_θ̄‖ ≤ (a + √(a² + 4b²))/2,  a = maxᵢ‖∂²Aᵢ(x̄ᵢ)ȳᵢ‖, b = maxᵢ‖∂Aᵢ(x̄ᵢ)‖
#        (D²A is block diagonal, and ‖u_x‖² + ‖u_y‖² = 1 so 2‖u_x‖‖u_y‖ ≤ 1)
#   (e′) ‖M_θ − M_θ̄‖ ≤ same form with a′ = maxᵢ(σ3|Δxᵢ|‖ȳᵢ‖ + σ2‖Δyᵢ‖), b′ = σ2 maxᵢ|Δxᵢ|
#   (d′) M_Δ(v) only sees v through span S_Δ of the difference vectors ⇒ ‖T2‖ ≤ ‖M_θ − M_θ̄‖ ‖P_{S_Δ} r‖
#   (a′) likewise ‖T1‖ ≤ ‖M_θ̄‖ ‖P_{S̄} Δr‖
#   (c′) on the optimal-value surface Δr = (I − P(x))(A(x̄) − A(x))ȳ − P(x) r̄, and A(x)ᵀr̄ = (A(x) − A(x̄))ᵀr̄,
#        so ‖Δr‖ ≤ σ1‖ȳ‖‖Δx‖ + ‖(A(x) − A(x̄))ᵀ r̄‖ / σ_min(A(x))  (no σ0‖Δy‖ term)
#
#   julia --project=scripts -t auto scripts/explore_residual_term.jl
using Printf
include("setup.jl")

cfg = (u = 2.0, N = 10_000, pq = [(2, 1), (5, 5)], Δs = [5e-3, 2e-2], snrs = [Inf, 10.0],
       eps_rel = logrange(1e-3, 0.1, 6), trials = 8, starts = 12, iters = 60, seed = 21)
QUICK && (cfg = merge(cfg, (N = 1000, pq = [(2, 1)], Δs = [5e-3], eps_rel = logrange(1e-3, 0.1, 2), trials = 2, starts = 3, iters = 10)))

# second-derivative "tensor" of y ↦ A(x)y at θ = (x, y): per block, B2ᵢ = ∂²Aᵢ yᵢ and A1ᵢ = ∂Aᵢ
function tensor(P, x, y)
    _, A1, A2 = atoms(P, x, Val(2))
    R = blockranges(P)
    return (B2 = [A2[:, J] * y[J] for J in R], A1 = [A1[:, J] for J in R], R = R)
end
tdiff(T, S) = (B2 = T.B2 .- S.B2, A1 = T.A1 .- S.A1, R = T.R)

# M(v): xx diagonal −vᵀB2ᵢ, xy entries −vᵀ∂a_j (j ∈ block i)
function Mmat(T, v)
    p, d = length(T.R), T.R[end][end]
    M = zeros(p + d, p + d)
    for (i, J) in enumerate(T.R)
        M[i, i] = -dot(v, T.B2[i])
        for (k, j) in enumerate(J)
            M[i, p+j] = M[p+j, i] = -dot(v, view(T.A1[i], :, k))
        end
    end
    return M
end

# G(u) = D²(Ay)[u,u] = Σᵢ uᵢ² B2ᵢ + 2 Σᵢ uᵢ A1ᵢ w_{Jᵢ}, u = (u_x, w);  ‖M‖ = sup_{‖u‖=1} ‖G(u)‖
function Gvec(T, u)
    p = length(T.R)
    return sum(u[i]^2 .* T.B2[i] .+ 2u[i] .* (T.A1[i] * u[p .+ T.R[i]]) for i in 1:p)
end
function tensor_norm(T, rng; starts, iters)
    p, d = length(T.R), T.R[end][end]
    best = 0.0
    for _ in 1:starts
        u = normalize(randn(rng, p + d)); g = Gvec(T, u); f = norm(g)
        for _ in 1:iters
            ∇ = zeros(p + d)
            for i in 1:p
                ∇[i] = 2dot(g, 2u[i] .* T.B2[i] .+ 2 .* (T.A1[i] * u[p .+ T.R[i]]))
                ∇[p .+ T.R[i]] .= 2 .* (2u[i] .* (T.A1[i]' * g))
            end
            η, improved = 1.0, false
            while η > 1e-6
                un = normalize(u .+ η .* ∇ ./ max(norm(∇), eps()))
                gn = Gvec(T, un)
                if norm(gn) > f
                    u, g, f, improved = un, gn, norm(gn), true
                    break
                end
                η /= 2
            end
            improved || break
        end
        best = max(best, f)
    end
    return best
end
blockform(a, b) = (a + sqrt(a^2 + 4b^2)) / 2
projnorm(V, v) = norm(Matrix(qr(V).Q)' * v)

function analyse(p, q, Δ, snr)
    Kn = NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(2T / (cfg.N - 1)))
    P = paper_problem(; u = cfg.u, p, q, N = cfg.N, Δ, kernel = Kn)
    xs, ys = ground_truth(P); xn = norm(xs)
    rng = seeded_rng(cfg.seed, p, q, round(Int, 1e4Δ), isinf(snr) ? 0 : 1)
    z, w = observe(rng, P, xs, ys, snr)
    S = spectral_constants(P)
    A = dictionary(P, xs); ȳ = A \ z; r̄ = z - A * ȳ; ȳn = norm(ȳ); R = blockranges(P)
    T̄ = tensor(P, xs, ȳ)
    M̄n = tensor_norm(T̄, rng; cfg.starts, cfg.iters)
    cr0 = local_cr0(P, xs, ȳn)
    cblk = blockform(maximum(norm, T̄.B2), maximum(opnorm, T̄.A1))
    Hr(x, y, r) = Mmat(tensor(P, x, y), r)
    worst = Dict{Symbol,Float64}(); sums = Dict{Symbol,Float64}()
    upd!(k, v) = (worst[k] = max(get(worst, k, 0.0), v))
    acc!(k, v) = (sums[k] = get(sums, k, 0.0) + v)
    for ε in cfg.eps_rel .* xn, _ in 1:cfg.trials
        x = perturb_l2(rng, xs, ε)
        y = yhat(P, x, z); r = z - dictionary(P, x) * y
        Δx, Δy, Δr = x - xs, y - ȳ, r - r̄
        Tθ = tensor(P, x, y); TΔ = tdiff(Tθ, T̄)
        T1 = Mmat(T̄, Δr); T2 = Mmat(TΔ, r)
        MΔn = tensor_norm(TΔ, rng; cfg.starts, cfg.iters)
        ρ1 = S.σ1 * ȳn * norm(Δx) + S.σ0 * norm(Δy)
        ρ2 = (S.σ3 * ȳn + S.σ2) * norm(Δx) + 2S.σ2 * norm(Δy)
        ρ2blk = blockform(maximum(S.σ3 * abs(Δx[i]) * norm(ȳ[J]) + S.σ2 * norm(Δy[J]) for (i, J) in enumerate(R)),
                          S.σ2 * maximum(abs, Δx))
        SΔ = hcat(TΔ.B2..., TΔ.A1...); S̄ = hcat(T̄.B2..., T̄.A1...)
        upd!(:sanity, opnorm(T1 + T2 - (Hr(x, y, r) - Hr(xs, ȳ, r̄))) / opnorm(T1 + T2))
        # paper's chain
        upd!(:a_T1_contraction, opnorm(T1) / (M̄n * norm(Δr)))
        upd!(:b_tensor_bound, M̄n / cr0)
        upd!(:c_residual_lip, norm(Δr) / ρ1)
        upd!(:d_T2_contraction, opnorm(T2) / (MΔn * norm(r)))
        upd!(:e_tensor_diff_bound, MΔn / ρ2)
        upd!(:f_residual_size, norm(r) / (norm(r̄) + ρ1))
        upd!(:T1_actual_over_bound, opnorm(T1) / (cr0 * ρ1))
        upd!(:T2_actual_over_bound, opnorm(T2) / (ρ2 * (norm(r̄) + ρ1)))
        # candidate refinements (each must stay ≤ 1)
        upd!(:bprime_valid, M̄n / cblk)
        upd!(:eprime_valid, MΔn / ρ2blk)
        upd!(:aprime_valid, opnorm(T1) / (M̄n * projnorm(S̄, Δr)))
        upd!(:dprime_valid, opnorm(T2) / (MΔn * projnorm(SΔ, r)))
        Ax = dictionary(P, x)
        ρ1lift = S.σ1 * ȳn * norm(Δx) + norm((Ax - A)' * r̄) / minimum(svdvals(Ax))
        upd!(:cprime_valid, norm(Δr) / ρ1lift)
        acc!(:gain_c, ρ1 / ρ1lift)
        # how much the refinements shrink each factor (averaged)
        acc!(:gain_b, cr0 / cblk); acc!(:gain_e, ρ2 / ρ2blk)
        acc!(:gain_a, norm(Δr) / projnorm(S̄, Δr)); acc!(:gain_d, norm(r) / projnorm(SΔ, r))
        acc!(:share_bound_T1, cr0 * ρ1 / (cr0 * ρ1 + ρ2 * (norm(r̄) + ρ1)))
        acc!(:share_actual_T1, opnorm(T1) / (opnorm(T1) + opnorm(T2)))
        acc!(:n, 1.0)
    end
    n = sums[:n]
    return (; p, q, Δ, snr, (k => worst[k] for k in sort(collect(keys(worst))))...,
            (k => sums[k] / n for k in sort(collect(keys(sums))) if k != :n)...)
end

jobs = [(p, q, Δ, snr) for (p, q) in cfg.pq for Δ in cfg.Δs for snr in cfg.snrs]
res = tmap(j -> analyse(j...), jobs; label = "configs")
for r in res
    println("\n(p,q) = ($(r.p),$(r.q)), Δ = $(r.Δ), SNR = $(r.snr)")
    for (k, v) in pairs(r)
        k in (:p, :q, :Δ, :snr) && continue
        @printf("  %-22s %.3g\n", k, v)
    end
end
save_table(results_path("explore_residual_term.csv"), res; meta = cfg)
