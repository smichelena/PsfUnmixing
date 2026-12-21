# Certified vs sampled radii of strong convexity around θ̂ (α = 0) on the convergence setups (gen_iterations_setups.jl:
# 3 coherence levels × (p, q), normalized kernel, 10 dB, seed 53, realization 1, same noise). ρ sizes relative to ‖θ̂‖_ρ.
#   LS  `ls_cert`  r_ls (Theorem 1); `ls_emp` sampled radius (envelope study, results/theorem2x_radii.csv).
#   VP  x units: `vp_cert` r_vp (Theorem 2, composition form, K = √(1 + ‖Dŷ(x̂)‖²)·√(1 + κ̄²)), `vp_cert_K1` the same root with K ≡ 1 (idealized coupling),
#       `vp_emp` the sampled radius r̃_vp (envelope study, vp_emp ‖θ̂‖_ρ/â).
#       Lifted (ρ units, for the comparison with LS): r_lift(r) = sup{s ≥ 0 : B_s(θ̂) ∩ M ⊂ θ(B_r(x̂))}, M = {θ(x) : x ∈ ℝᵖ}
#       the graph of ŷ, i.e. r_lift(r) = inf{ρ(θ(x), θ̂) : ‖x − x̂‖ ≥ r}, with â r ≤ r_lift(r) ≤ l(r) r.
#         `lift_lo`, `lift_hi`        [â r_vp, l(r_vp) r_vp]
#         `lift_K1_lo`, `lift_K1_hi`  [â r_vp1, l(r_vp1) r_vp1]
#         `lift_mc`, `lift_emp_mc`    r_lift(r_vp), r_lift(r̃_vp) sampled: minimum of ρ(θ(x), θ̂) over `dirs` uniform directions and
#                                     the ±eᵢ on the sphere ‖x − x̂‖ = r, then along the `scan` best directions on radii in
#                                     [r, m/â] (m = minimum so far; farther points cannot do better since ρ ≥ â‖x − x̂‖). An upper
#                                     estimate of the infimum.
#       `in_omega`: B_{r_vp}(x̂) ⊂ Ω (θ(B) ⊂ Ω × ℝᵈ).
#   Two rows per setup, column `noise`: `cs` (Cauchy–Schwarz noise term ‖r̂‖c_{r,2} in Theorem 1's c₁) and `b1` (Lemma B1,
#   c_w(r̂)); see `composition_radii`. The sampled columns do not depend on it.
#
#   julia --project=scripts -t auto scripts/gen_radii_table.jl
#
# Output: results/radii_table.csv (one row per setup) and the markdown table on stdout.
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")
using Printf

cfg = (u = 2.0, N = 10_000, seed = 53, snr_db = 10.0, r = 1, dirs = 1000, scan = 20, scan_points = 16, mc_seed = 7,
       levels = [(name = "low", tag = 1, frac = 0.2, Δ = 1e-2), (name = "mid", tag = 2, frac = 0.5, Δ = 5e-3),
                 (name = "high", tag = 3, frac = 0.8, Δ = 5e-3)],
       pq = [(2, 1), (5, 5), (10, 5)])
QUICK && (cfg = merge(cfg, (N = 1000, dirs = 20, scan = 2, scan_points = 4, levels = cfg.levels[1:1], pq = cfg.pq[1:2])))
emp_tab = select(load_table(joinpath(ROOT, "results", "theorem2x_radii.csv"))[1]; snr_db = cfg.snr_db, r = cfg.r)

# sampled r_lift(r) = inf{ρ(θ(x), θ̂) : ‖x − x̂‖ ≥ r} (header)
function lift_mc(rng, P, S, z, x̂, ŷ, a0, r)
    p = length(x̂)
    ρ(x) = a0 * norm(x - x̂) + S.σ1 * norm(yhat(P, x, z) - ŷ)
    D = [[unit(randn(rng, p)) for _ in 1:cfg.dirs]; [s * (1:p .== i) for i in 1:p for s in (-1.0, 1.0)]]
    v = [ρ(x̂ + r * d) for d in D]
    m = minimum(v)
    for d in D[partialsortperm(v, 1:min(cfg.scan, length(D)))], t in range(r, max(r, m / a0); length = cfg.scan_points)[2:end]
        m = min(m, ρ(x̂ + t * d))
    end
    return m
end

function row((lev, p, q))
    P = paper_problem(; cfg.u, p, q, cfg.N, lev.Δ, kernel = normalized_kernel(cfg.u, cfg.N))
    xs = fill(P.xmin + lev.frac * (P.xmax - P.xmin), p); ys = ones(p * q); S = spectral_constants(P)
    z, w = observe(seeded_rng(cfg.seed, lev.tag, p, q, 1, cfg.r), P, xs, ys, cfg.snr_db)   # as gen_iterations_setups.jl
    C = certify(P, xs, ys, S, z, w)
    (; x0, y0, a0, θ0n) = C
    old = select(emp_tab; level = lev.name, p, q)
    vp_emp = only(old.vp_emp) * θ0n / a0                                        # x units
    rng = seeded_rng(cfg.mc_seed, lev.tag, p, q)
    mc(r) = isfinite(r) ? lift_mc(rng, P, S, z, x0, y0, a0, r) / θ0n : NaN
    lift_emp_mc = mc(vp_emp)
    return map([:cs, :b1]) do noise
        R = composition_radii(P, S, C; noise)
        (; level = lev.name, p, q, noise = string(noise), ls_cert = R.r_ls / θ0n, ls_emp = only(old.ls_emp),
         vp_cert = R.r_vp, vp_cert_K1 = R.r_vp1, vp_emp,
         lift_lo = a0 * R.r_vp / θ0n, lift_hi = R.l * R.r_vp / θ0n, lift_mc = mc(R.r_vp),
         lift_K1_lo = a0 * R.r_vp1 / θ0n, lift_K1_hi = R.l1 * R.r_vp1 / θ0n, lift_emp_mc,
         k_vp = R.k_vp, K = R.K, l_over_a = R.l / a0, in_omega = all(P.xmin .<= x0 .- R.r_vp) && all(x0 .+ R.r_vp .<= P.xmax),
         x_norm = norm(x0), a_hat = a0, theta_rho = θ0n, cw = R.c.cw)
    end
end

keys_ = [(lev, p, q) for lev in cfg.levels for (p, q) in cfg.pq]
rows = [r for rs in tmap(row, keys_; label = "setups") for r in rs]
save_table(results_path("radii_table.csv"), rows; meta = cfg)

e(v) = isfinite(v) ? @sprintf("%.1e", v) : "–"
for noise in ("cs", "b1")
println("\n**noise term: $noise**")
println("\n| setup | LS cert | LS sampled | VP cert r_lift ∈ | r_lift (MC) | VP K=1 r_lift ∈ | VP sampled r_lift (MC) | k_vp | K | l/â |")
println("|---|---|---|---|---|---|---|---|---|---|")
for r in filter(r -> r.noise == noise, rows)
    println("| $(r.level) ($(r.p),$(r.q)) | $(e(r.ls_cert)) | $(e(r.ls_emp)) | [$(e(r.lift_lo)), $(e(r.lift_hi))] | $(e(r.lift_mc)) | ",
            "[$(e(r.lift_K1_lo)), $(e(r.lift_K1_hi))] | $(e(r.lift_emp_mc)) | $(@sprintf("%.2f", r.k_vp)) | $(@sprintf("%.2f", r.K)) | ",
            "$(@sprintf("%.2f", r.l_over_a)) |")
end
println("\n| setup | r_vp | r_vp (K=1) | r̃_vp sampled | ‖x̂‖ |")
println("|---|---|---|---|---|")
for r in filter(r -> r.noise == noise, rows)
    println("| $(r.level) ($(r.p),$(r.q)) | $(e(r.vp_cert)) | $(e(r.vp_cert_K1)) | $(e(r.vp_emp)) | $(@sprintf("%.2f", r.x_norm)) |")
end
end
