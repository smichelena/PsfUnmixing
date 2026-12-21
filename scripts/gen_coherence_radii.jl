# Radii of strong convexity (α = 0) around θ̂ = θ⋆ (noiseless) against Δ/w⋆ at a few widths x⋆ (slices): sampled vs exact
# theorem vs coherence. Normalized kernel; every block at the same width x⋆; y⋆ = 1; dictionary = equispaced comb of pq spikes
# at spacing exactly Δ, contiguous blocks (within-block separation Δ), centred in the window (−L, L), L ≥ 1 large enough for
# the comb (`comb_halfwidth`): neighbours at Δ on both sides, the configuration the coherence sums are built for.
#   r_thm  `radii_from_constants` (basin_probe.jl, = `composition_radii`) with the exact constants at θ⋆ and the exact global σ_k
#          (`spectral_constants`, sup over X). γ_r is the sup itself (`gamma_r_sup`); `certify` uses the upper bound
#          `residual_curvature` (stored as `gamma_frob`), which can exceed the coherence bound.
#   r_coh  the same with every constant replaced by its coherence bound: local constants (`local_bounds`) and global σ_k
#          (`global_bounds`, sup over the widths `gfracs` of X), neighbour sums over the atoms actually present (pq − 1 for
#          whole-support Gram matrices, q − 1 within a block). A priori: a function of (Δ, x⋆, p, q) only. Its metric ρ uses the
#          bounded σ's (weight `a_coh`).
#   *_emp  `sampled` (convexity_radii.jl) on `ndist` log-spaced distances from a tenth of the exact theorem radius to `dmax`.
# Noiseless, so the noise term of c₁ (c_w) vanishes. Units: LS radii in their metric's ρ units (divide by `a_*` for the
# x-extent of the ball), VP radii in x units.
#
#   julia --project=scripts -t auto scripts/gen_coherence_radii.jl   → results/coherence_radii.csv
#   PQ="2,5;10,5" FRACS="0.5,1.0" …   run these (p, q) and widths only; the other rows of the CSV are kept
#   RATIOS="0.05,0.1,…"  run these Δ/w⋆ only (other rows kept); seeds of a Δ/w⋆ outside `ratios_all` are keyed by its value
# VP curvature: Schur complement without regularization (`reg = 0`): with reg = 1e-8, λ_min(H_vp) is inflated once σ_min(A)² is
# not ≫ 1e-8 (Δ/w⋆ ≤ 0.625 for p ≥ 5). Points where λ_min(H(θ⋆)) or λ_min(H_vp(x⋆)) is not resolved in double precision
# (columns ls_resolved, vp_resolved; guard in `point`) get NaN radii for that method: the basin has collapsed below rounding.
#   TEST=1 …   few separations and directions → results/coherence_radii_test.csv
# Seeds depend on the position of (p, q) in `pq_all` and of x⋆ in `fracs_all`, so subsets reproduce the full run.
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")
include("coherence_bounds.jl")
include("convexity_radii.jl")

const TEST = get(ENV, "TEST", "0") == "1"
parsepq(s) = [Tuple(parse.(Int, split(x, ","))) for x in split(s, ";")]
cfg = (u = 2.0, h = 1e-4, pq_all = [(2, 1), (5, 5), (2, 5), (5, 1), (10, 5)], fracs_all = [0.0, 0.5, 1.0],
       ratios_all = collect(range(0.5, 6.0, length = 45)), gfracs = collect(range(0.0, 1.0, length = 11)),
       dmax = 3.0, ndist = 50, trials = 12, seed = 71, margin = 0.05, tail_widths = 40)
cfg = merge(cfg, (pq = haskey(ENV, "PQ") ? parsepq(ENV["PQ"]) : [(2, 1), (5, 5)],
                  fracs = haskey(ENV, "FRACS") ? parse.(Float64, split(ENV["FRACS"], ",")) : cfg.fracs_all,
                  ratios = haskey(ENV, "RATIOS") ? parse.(Float64, split(ENV["RATIOS"], ",")) : cfg.ratios_all))
TEST && (cfg = merge(cfg, (ratios_all = collect(range(0.5, 6.0, length = 8)), ratios = collect(range(0.5, 6.0, length = 8)), trials = 4)))
QUICK && (cfg = merge(cfg, (h = 5e-4, fracs = [0.0, 1.0], ratios = [1.0, 4.0], gfracs = [0.0, 1.0], ndist = 12, trials = 1)))
const OUTNAME = "coherence_radii$(TEST ? "_test" : "").csv"

h = cfg.h
t1 = comb_grid(1.0, h)                                           # base grid; same step everywhere, so the same kernel scale √h
K = NormalizedLaplaceKernel(cfg.u, WMIN; scale = sqrt(h))
X = (arclength(K, WMIN), arclength(K, WMAX))
xgrid = [X[1] + f * (X[2] - X[1]) for f in cfg.fracs]
ingr(x) = coherence_ingredients(K, x, t1; jmax = min(length(t1) ÷ 2, ceil(Int, cfg.tail_widths * width(K, x) / h)))
ings = ingr.(xgrid)                                              # local constants at x⋆
gings = ingr.([X[1] + f * (X[2] - X[1]) for f in cfg.gfracs])    # global σ_k: sup over the widths of X

function point((ip, i, j))
    (p, q) = cfg.pq[ip]; x = xgrid[i]; w = width(K, x); Δ = cfg.ratios[j] * w
    base = (; p, q, frac = cfg.fracs[i], x, w, ratio = cfg.ratios[j], Delta = Δ)
    L = comb_halfwidth(p, q, max(maximum(cfg.ratios_all), maximum(cfg.ratios)) * w, cfg.margin)   # same window for every Δ
    P = PsfProblem(K, comb_grid(L, h), comb(Δ, p, q), X...)
    xs, ys = fill(x, p), ones(p * q)
    S = spectral_constants(P)
    z = dictionary(P, xs) * ys
    scale = X[2] - X[1]
    jr = something(findfirst(r -> isapprox(r, cfg.ratios[j]), cfg.ratios_all), 1000 + round(Int, 1000 * cfg.ratios[j]))
    rng = seeded_rng(cfg.seed, findfirst(==((p, q)), cfg.pq_all), something(findfirst(==(cfg.fracs[i]), cfg.fracs_all), 10 + i), jr)
    ex, γ = exact_constants(P, S, xs, ys, z, rng)
    # resolution guard: λ_min(H(θ⋆)) above 1e3 ε‖H‖ (‖H‖ = ‖J‖², noiseless), and λ_min(H_vp(x⋆)) from the Schur complement within
    # 10% of σ_min(J_vp(x⋆))² (QR, exact at θ⋆ since r = 0) and above the same floor; otherwise that method's radii are NaN
    floor_ = 1e3 * eps() * ex.J^2
    lamvp_qr = minimum(svdvals(jacobian_vp(P, xs, z)))^2
    ls_ok = ex.λ > floor_
    vp_ok = ex.λvp > floor_ && abs(ex.λvp - lamvp_qr) <= 0.1 * lamvp_qr
    lb = local_bounds(ings[i], p, q, Δ, h)
    Sc = global_bounds(gings, p, q, Δ, h)
    co = coherence_constants(lb, Sc, ex.yn, 0.0)
    Rt = radii_from_constants(S, ex; scale)
    Rc = radii_from_constants(Sc, co; scale)
    none = (r = NaN, cens = false)
    ls = ls_ok ? sampled(rng, P, xs, ys, z, S, ex.a0, :ls, radius_scan(Rt.r_ls / ex.a0, cfg.dmax, cfg.ndist); cfg.trials) : none
    vp = vp_ok ? sampled(rng, P, xs, ys, z, S, ex.a0, :vp, radius_scan(Rt.r_vp, cfg.dmax, cfg.ndist); cfg.trials) : none
    return merge(base, (; fits = true),
                 (; L, s0 = S.σ0, s1 = S.σ1, s2 = S.σ2, s3 = S.σ3, s0_coh = Sc.σ0, s1_coh = Sc.σ1, s2_coh = Sc.σ2, s3_coh = Sc.σ3,
                  a_thm = ex.a0, a_coh = co.a0, J = ex.J, gamma = γ.sup, gamma_frob = γ.frob, cr0 = ex.cr0, smin = ex.smin, Hxy = ex.Hxy,
                  Dy = ex.Dy, lam = ex.λ, lamvp = ex.λvp, lb...,
                  r_ls_thm = ls_ok ? Rt.r_ls : NaN, r_vp_thm = vp_ok ? Rt.r_vp : NaN, r_ls_coh = Rc.r_ls, r_vp_coh = Rc.r_vp,
                  K_thm = Rt.K, K_coh = Rc.K, r_ls_emp = ls.r, r_vp_emp = vp.r, ls_cens = ls.cens, vp_cens = vp.cens,
                  lamvp_qr, lam_floor = floor_, ls_resolved = Float64(ls_ok), vp_resolved = Float64(vp_ok)))
end

jobs = [(ip, i, j) for ip in eachindex(cfg.pq) for i in eachindex(cfg.fracs) for j in eachindex(cfg.ratios)]
new = tmap(point, jobs; label = "grid points")
# keep the rows of the (p, q, x⋆) not run here, in the column order of the new rows (columns missing from an older run: NaN)
rows = NamedTuple[]
if (haskey(ENV, "PQ") || haskey(ENV, "RATIOS")) && isfile(results_path(OUTNAME))
    old, _ = load_table(results_path(OUTNAME))
    ks = keys(first(new))
    conv(c, v) = c in (:p, :q) ? Int(v) : c in (:fits, :ls_cens, :vp_cens) ? (v == "true" || v == 1.0) : v
    for k in eachindex(old.p)
        (Int(old.p[k]), Int(old.q[k])) in cfg.pq && old.frac[k] in cfg.fracs && any(r -> isapprox(r, old.ratio[k]), cfg.ratios) && continue
        push!(rows, NamedTuple{ks}(Tuple(haskey(old, c) ? conv(c, old[c][k]) : NaN for c in ks)))
    end
end
rows = [rows; new]
save_table(results_path(OUTNAME), rows; meta = merge(cfg, (; pq_run = cfg.pq)))
println("points run: $(length(new)); certified (coh) LS/VP: $(count(r -> r.r_ls_coh > 0, new))/$(count(r -> r.r_vp_coh > 0, new)); ",
        "censored emp LS/VP: $(count(r -> r.ls_cens, new))/$(count(r -> r.vp_cens, new))")
# valid ordering: r_thm ≤ r_emp (r_emp ≥ the true radius ≥ r_thm). r_coh lives in another metric (bounded σ's) and is not monotone
# in σ₁ (c₁ ∋ γ_r/σ₁), so no ordering with r_thm is implied.
println("r_thm > r_emp (LS/VP): $(count(r -> r.r_ls_thm > r.r_ls_emp, new))/$(count(r -> r.r_vp_thm > r.r_vp_emp, new))")
