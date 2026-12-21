# Radii of strong convexity (α = 0) around the empirical minimizer θ̂ against the SNR, at three separations (high, mid and low
# coherence): sampled vs exact theorem vs coherence. Setting of gen_coherence_radii.jl (normalized kernel, every block at the
# width x⋆, y⋆ = 1, comb dictionary at spacing Δ, contiguous blocks) plus Gaussian noise rescaled to the SNR exactly (`observe`);
# θ̂ = `empirical_minimizer` (LM on the VP problem from x⋆), r̂ = z − A(x̂)ŷ. Noise term of c₁: Lemma B1, c_w(r̂).
#   r_thm  `radii_from_constants` with the exact constants at θ̂ (γ_r the sup), the exact global σ_k and the correlations
#          ω_k(r̂) (`noise_constants`).
#   r_coh  the same with the dictionary constants replaced by their coherence bounds at the widths of x̂ (two-width ϱ over the
#          blocks, `coherence_ingredients(K, x̂, …)`; neighbour sums over the atoms present) and the global σ_k by
#          `global_bounds`. The noise enters only through the data ‖ŷ‖, maxᵢ‖ŷᵢ‖, minᵢ‖ŷᵢ‖, ‖r̂‖ and ω_k(r̂): N_θ̂(r̂) in H_xy,
#          λ_min(H), λ_min(H_vp) (`local_bounds` with ω) and c_w(r̂) in c₁.
#   *_emp  `sampled` around θ̂.
# Units as gen_coherence_radii.jl (LS: ρ units of its metric, VP: x units). One row per ((p, q), level, SNR, realization).
# Distance to the ground truth: x_err = ‖x̂ − x⋆‖ (compare with r_vp), rho_thm / rho_coh = ρ(θ⋆, θ̂) in each metric (compare
# with r_ls_thm / r_ls_coh: θ⋆ lies in the certified LS ball iff ρ ≤ r).
#
#   julia --project=scripts -t auto scripts/gen_coherence_radii_snr.jl   → results/coherence_radii_snr.csv
#   FRAC=<f>   x⋆ = xmin + f (xmax − xmin) (default 0.5, the centre of X)
#   SNRS="a:s:b" or "s1,s2,…"   SNR values in dB (default 0:5:40)
#   TEST=1     cheap run: SNR −20:5:40, 2 realizations, fewer distances and directions → coherence_radii_snr_test.csv
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")
include("coherence_bounds.jl")
include("convexity_radii.jl")

cfg = (u = 2.0, h = 1e-4, frac = parse(Float64, get(ENV, "FRAC", "0.5")), pq = [(2, 1), (5, 5)],
       levels = [(name = "high", ratio = 2.75), (name = "mid", ratio = 3.5), (name = "low", ratio = 6.0)],
       snrs = collect(0.0:5.0:40.0), realizations = 4, gfracs = collect(range(0.0, 1.0, length = 11)),
       dmax = 3.0, ndist = 50, trials = 12, seed = 83, margin = 0.05, tail_widths = 40)
QUICK && (cfg = merge(cfg, (h = 5e-4, levels = cfg.levels[[1, 3]], snrs = [10.0, 30.0], realizations = 1, gfracs = [0.0, 1.0],
                            ndist = 12, trials = 1)))
const TEST = get(ENV, "TEST", "0") == "1"
TEST && (cfg = merge(cfg, (snrs = collect(-20.0:5.0:40.0), realizations = 2, ndist = 25, trials = 4)))
parsesnrs(s) = occursin(":", s) ? (v = parse.(Float64, split(s, ":")); collect(v[1]:v[2]:v[3])) : parse.(Float64, split(s, ","))
haskey(ENV, "SNRS") && (cfg = merge(cfg, (snrs = parsesnrs(ENV["SNRS"]),)))
const OUTNAME = "coherence_radii_snr$(cfg.frac == 0.5 ? "" : "_frac$(cfg.frac)")$(TEST ? "_test" : "").csv"

h = cfg.h
K = NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(h))
X = (arclength(K, WMIN), arclength(K, WMAX))
xstar = X[1] + cfg.frac * (X[2] - X[1]); w = width(K, xstar)
t1 = comb_grid(1.0, h)
tloc = comb_grid(ceil((cfg.tail_widths + 12) * WMAX * 10) / 10, h)          # local grid for the two-width tails at x̂
gings = [coherence_ingredients(K, X[1] + f * (X[2] - X[1]), t1; jmax = min(length(t1) ÷ 2, ceil(Int, cfg.tail_widths * WMAX / h)))
         for f in cfg.gfracs]

function point((ip, il, is, r))
    (p, q) = cfg.pq[ip]; lev = cfg.levels[il]; snr = cfg.snrs[is]
    Δ = lev.ratio * w
    P = PsfProblem(K, comb_grid(comb_halfwidth(p, q, Δ, cfg.margin), h), comb(Δ, p, q), X...)
    xs, ys = fill(xstar, p), ones(p * q)
    rng = seeded_rng(cfg.seed, ip, il, is, r)
    z, _ = observe(rng, P, xs, ys, snr)
    E = empirical_minimizer(P, z, xs); x̂, ŷ, r̂ = E.x, E.y, E.r
    S = spectral_constants(P)
    ex, _ = exact_constants(P, S, x̂, ŷ, z, rng)
    yb = [norm(ŷ[I]) for I in blockranges(P)]; yinf, ymin = maximum(yb), minimum(yb)
    ω = noise_constants(P, r̂)
    nkw = (; ω, yinf); scale = X[2] - X[1]
    Rt = radii_from_constants(S, ex; scale, nkw)
    ing = coherence_ingredients(K, x̂, tloc; jmax = ceil(Int, cfg.tail_widths * maximum(width.(Ref(K), x̂)) / h))
    lb = local_bounds(ing, p, q, Δ, h; Y = yinf, ymin, yn = ex.yn, ω)
    Sc = global_bounds(gings, p, q, Δ, h)
    co = coherence_constants(lb, Sc, ex.yn, ex.rn)
    Rc = radii_from_constants(Sc, co; scale, nkw)
    ls = sampled(rng, P, x̂, ŷ, z, S, ex.a0, :ls, radius_scan(Rt.r_ls / ex.a0, cfg.dmax, cfg.ndist); cfg.trials)
    vp = sampled(rng, P, x̂, ŷ, z, S, ex.a0, :vp, radius_scan(Rt.r_vp, cfg.dmax, cfg.ndist); cfg.trials)
    xe, ye = norm(x̂ - xs), norm(ŷ - ys)
    return (; p, q, level = lev.name, ratio = lev.ratio, Delta = Δ, snr, realization = r, x_err = xe, y_err = ye,
            rho_thm = ex.a0 * xe + S.σ1 * ye, rho_coh = co.a0 * xe + Sc.σ1 * ye, grad = E.grad,
            rn = ex.rn, yinf, ymin, w1 = ω.ω1, w2 = ω.ω2, w3 = ω.ω3, cw_thm = Rt.c.cw, cw_coh = Rc.c.cw,
            lam = ex.λ, lamvp = ex.λvp, lam_b = lb.lam_b, lamvp_b = lb.lamvp_b, a_thm = ex.a0, a_coh = co.a0,
            r_ls_thm = Rt.r_ls, r_vp_thm = Rt.r_vp, r_ls_coh = Rc.r_ls, r_vp_coh = Rc.r_vp, r_ls_emp = ls.r, r_vp_emp = vp.r,
            ls_cens = ls.cens, vp_cens = vp.cens)
end

jobs = [(ip, il, is, r) for ip in eachindex(cfg.pq) for il in eachindex(cfg.levels) for is in eachindex(cfg.snrs)
        for r in 1:cfg.realizations]
rows = tmap(point, jobs; label = "points")
save_table(results_path(OUTNAME), rows; meta = merge(cfg, (; xstar, w)))
println("points: $(length(rows)); certified thm LS/VP: $(count(r -> r.r_ls_thm > 0, rows))/$(count(r -> r.r_vp_thm > 0, rows)), ",
        "coh LS/VP: $(count(r -> r.r_ls_coh > 0, rows))/$(count(r -> r.r_vp_coh > 0, rows)); censored emp LS/VP: ",
        "$(count(r -> r.ls_cens, rows))/$(count(r -> r.vp_cens, rows)); r_thm > r_emp (LS/VP): ",
        "$(count(r -> r.r_ls_thm > r.r_ls_emp, rows))/$(count(r -> r.r_vp_thm > r.r_vp_emp, rows)); max ‖∇L(θ̂)‖ = $(maximum(r -> r.grad, rows))")
