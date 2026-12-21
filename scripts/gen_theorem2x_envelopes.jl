# Envelope study with the current best bound of each method (theorem_two_proposal.md), Gaussian noise at 10 dB, both centred at
# the empirical minimizer θ̂ = (x̂, ŷ(x̂)) (`empirical_minimizer`: LM-VP from x⋆ to machine precision):
#   VP: Theorem 2′ as a statement in x at x̂, lift envelope E_lift (lift base θ̄ = θ̂).
#   LS: Theorem 1 at θ̂, revised constants (corrected c_{r,1}, c_{r,2}, exact first-order residual γ_r, c_{r,0} at the base).
#   Both with the correlation constants ω_k of the residual r̂ = z − A(x̂)ŷ (B1, `noise_constants`).
# Sizes in ρ units relative to ‖θ̂‖_ρ (â = σ2‖ŷ‖ + σ1): VP abscissa â‖x − x̂‖ (ρ-size of the lifted basin around θ̂), LS ρ(θ, θ̂).
# Ordinates normalized by the base curvature: λ_min(H_vp(x))/λ_min(H_vp(x̂)) and λ_min(H(θ))/λ_min(H(θ̂)).
# Sampled curves: running minimum over the samples up to the abscissa.
#   VP samples: x = x̂ + εd, d Gaussian or a single width (±e_i), y = ŷ(x).
#   LS samples: ρ-budget R split uniformly between x and y (t ~ U(0,1): Δx = tR/â d_x, Δy = (1−t)R/σ1 d_y),
#               Gaussian or single-block directions.
# Validity: λ_min ≥ certified floor at every sample inside Ω (the σ_k are sups over Ω).
# Stability (Corollary 1, VP analogue): ρ(θ⋆, θ̂) against the sampled radius and against √(â²+σ1²)‖∇L(θ⋆)‖/α (α = min λ_min on
# the segment [θ̂, θ⋆]; VP: â‖x⋆ − x̂‖ against â‖∇L_vp(x⋆)‖/α_vp), columns err, err_x, alpha_*, grad_*, stab_* of the radii table.
#
#   julia --project=scripts -t auto scripts/gen_theorem2x_envelopes.jl   # progress + ETA on stderr (tail -f a redirected log)
#
# Output: results/theorem2x_envelopes.csv (curves, mean ± std over realizations with a basin),
#         results/theorem2x_radii.csv (radii and diagnostics per realization) and
#         results/theorem2x_certified.csv (certified curves only, same grid; the figure reads its certified curves from here).
# CERT_ONLY=1 writes theorem2x_certified.csv only (no sampling: minutes); the noise realizations are the same seeds.
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")
using Printf

cfg = (u = 2.0, N = 10_000, seed = 53,
       levels = [(name = "low", tag = 1, frac = 0.2, Δ = 1e-2), (name = "mid", tag = 2, frac = 0.5, Δ = 5e-3),
                 (name = "high", tag = 3, frac = 0.8, Δ = 5e-3)],
       pq = [(2, 1), (5, 5), (10, 5)],
       runs = [(snr_db = 10.0, realizations = 16)],
       vp_rel = logrange(1e-4, 2.0, 64),    # ‖x − x̂‖/‖x̂‖
       ls_rel = logrange(1e-4, 2.0, 64),    # ρ/‖θ̂‖_ρ
       trials = 24,                         # per direction family (Gaussian, single block) and distance
       grid = logrange(1e-4, 2.0, 240),     # output abscissa, size/‖θ̂‖_ρ
       grid_low = 1e-6)                     # output grid extended below cfg.grid down to here (80 points); sampled curves
                                            # are 1 below the smallest sample (running minimum from the base value)
QUICK && (cfg = merge(cfg, (N = 1000, levels = cfg.levels[1:1], pq = cfg.pq[1:2], vp_rel = logrange(1e-4, 2.0, 10),
                            ls_rel = logrange(1e-4, 2.0, 10), trials = 2, grid = logrange(1e-4, 2.0, 30),
                            runs = [(snr_db = 10.0, realizations = 2)])))

function problem(lev, p, q)
    P = paper_problem(; u = cfg.u, p, q, N = cfg.N, Δ = lev.Δ, kernel = normalized_kernel(cfg.u, cfg.N))
    return P, fill(P.xmin + lev.frac * (P.xmax - P.xmin), p), ones(p * q), spectral_constants(P)
end

const CERT_ONLY = get(ENV, "CERT_ONLY", "0") == "1"
out_grid = vcat(logrange(cfg.grid_low, first(cfg.grid), 81)[1:end-1], cfg.grid)

# certified curves only (same noise realization as `realization`, no sampling)
function certified_curves(P, xs, ys, S, lev, snr_db, r)
    p, d = nblocks(P), ncoef(P); q = d ÷ p
    rng = seeded_rng(cfg.seed, lev.tag, p, q, isinf(snr_db) ? 0 : 1, r)
    z, w = observe(rng, P, xs, ys, snr_db)
    (; b, lb, λ0, c0, a0, θ0n) = certify(P, xs, ys, S, z, w)
    G = out_grid .* θ0n
    nb(λb, c) = λb > 0 ? c ./ λb : fill(NaN, length(c))    # as in probe
    return (vp_cert = nb(b.λvp, [lb.qx(g / a0) for g in G]), ls_cert = nb(λ0, λ0 .- ls_envelope.(Ref(c0), G)))
end

function realization(P, xs, ys, S, lev, snr_db, r, progress)
    p, d = nblocks(P), ncoef(P); q = d ÷ p
    rng = seeded_rng(cfg.seed, lev.tag, p, q, isinf(snr_db) ? 0 : 1, r)
    z, w = observe(rng, P, xs, ys, snr_db)
    pr = probe(rng, P, xs, ys, S, z, w; cfg.vp_rel, cfg.ls_rel, cfg.trials, grid = out_grid, progress)
    return (; pr.curves, radii = (; level = lev.name, p, q, snr_db, r, pr.radii...))
end

keys_ = [(lev, p, q) for lev in cfg.levels for (p, q) in cfg.pq]
problems = Dict((lev.name, p, q) => problem(lev, p, q) for (lev, p, q) in keys_)
jobs = [(lev, p, q, run.snr_db, r) for (lev, p, q) in keys_ for run in cfg.runs for r in 1:run.realizations]

# mean ± std over the realizations with a basin (finite curve), per grid point
function stats(cs)
    ok = filter(c -> !all(isnan, c), cs); n = length(first(cs))
    isempty(ok) && return fill(NaN, n), fill(NaN, n), 0
    M = reduce(hcat, ok)
    m = [all(isfinite, M[i, :]) ? mean(M[i, :]) : minimum(M[i, :]) for i in axes(M, 1)]
    s = [all(isfinite, M[i, :]) && size(M, 2) > 1 ? std(M[i, :]) : 0.0 for i in axes(M, 1)]
    return m, s, length(ok)
end
cres = tmap(((lev, p, q, snr, r),) -> certified_curves(problems[(lev.name, p, q)]..., lev, snr, r), jobs; label = "certified curves")
crows = NamedTuple[]
for (lev, p, q) in keys_, run in cfg.runs
    R = cres[[j[1:3] == (lev, p, q) && j[4] === run.snr_db for j in jobs]]
    st = Dict(f => stats([getproperty(x, f) for x in R]) for f in (:vp_cert, :ls_cert))
    for (i, x) in enumerate(out_grid)
        push!(crows, (; level = lev.name, p, q, snr_db = run.snr_db, x, n_vp = st[:vp_cert][3], n_ls = st[:ls_cert][3],
                        (Symbol(f, s) => st[f][k][i] for f in (:vp_cert, :ls_cert) for (k, s) in ((1, :_mean), (2, :_std)))...))
    end
end
save_table(results_path("theorem2x_certified.csv"), crows; meta = cfg)
CERT_ONLY && exit()

meter = Progress(length(jobs) * 2cfg.trials * (length(cfg.vp_rel) + length(cfg.ls_rel)); label = "Hessian samples")
res = tmap(((lev, p, q, snr, r),) -> realization(problems[(lev.name, p, q)]..., lev, snr, r, meter), jobs)

rows = NamedTuple[]
for (lev, p, q) in keys_, run in cfg.runs
    R = res[[j[1:3] == (lev, p, q) && j[4] === run.snr_db for j in jobs]]
    st = Dict(f => stats([getproperty(x.curves, f) for x in R]) for f in (:vp_emp, :vp_cert, :ls_emp, :ls_cert))
    for (i, x) in enumerate(out_grid)
        push!(rows, (; level = lev.name, p, q, snr_db = run.snr_db, x, n_runs = length(R), n_vp = st[:vp_emp][3], n_ls = st[:ls_emp][3],
                       (Symbol(f, s) => st[f][k][i] for f in (:vp_emp, :vp_cert, :ls_emp, :ls_cert) for (k, s) in ((1, :_mean), (2, :_std)))...))
    end
end
save_table(results_path("theorem2x_envelopes.csv"), rows; meta = cfg)
save_table(results_path("theorem2x_radii.csv"), [x.radii for x in res]; meta = cfg)

println("\nCentre θ̂. Sizes relative to ‖θ̂‖_ρ (median over realizations with a basin); gap = empirical / certified")
println("| level | (p,q) | SNR | basin VP / LS | k̂ | K(x̂) | VP emp / cert (gap) | LS emp / cert (gap) | VP/LS emp | VP/LS cert | violations VP / LS |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
med(v) = (v = filter(isfinite, v); isempty(v) ? NaN : median(v))
for (lev, p, q) in keys_, run in cfg.runs
    R = [x.radii for (x, j) in zip(res, jobs) if j[1:3] == (lev, p, q) && j[4] === run.snr_db]
    f(k) = med([getproperty(r, k) for r in R])
    @printf("| %s | (%d,%d) | %s | %d / %d of %d | %.2g | %.2g | %.2g / %.2g (%.3g) | %.2g / %.2g (%.3g) | %.2g | %.2g | %d / %d of %d / %d |\n",
            lev.name, p, q, isinf(run.snr_db) ? "noiseless" : "$(Int(run.snr_db)) dB",
            count(r -> r.lambda_vp > 0, R), count(r -> r.lambda_ls > 0, R), length(R), f(:k_star), f(:K_star),
            f(:vp_emp), f(:vp_cert), f(:vp_emp) / f(:vp_cert), f(:ls_emp), f(:ls_cert), f(:ls_emp) / f(:ls_cert),
            med([r.vp_emp / r.ls_emp for r in R]), med([r.vp_cert / r.ls_cert for r in R]),
            sum(r -> r.viol_vp, R), sum(r -> r.viol_ls, R), sum(r -> r.n_vp, R), sum(r -> r.n_ls, R))
end

println("\nStability (Corollary 1 at θ̂): θ⋆ inside the sampled basin (count), median ρ(θ⋆, θ̂), median bound/error")
println("| level | (p,q) | SNR | θ⋆ in sampled basin VP / LS | ‖θ⋆−θ̂‖ (x part) | LS bound / error | VP bound / error (x) | min α_ls/λ̂, α_vp/λ̂_vp | max ‖∇L(θ̂)‖ |")
println("|---|---|---|---|---|---|---|---|---|")
for (lev, p, q) in keys_, run in cfg.runs
    R = [x.radii for (x, j) in zip(res, jobs) if j[1:3] == (lev, p, q) && j[4] === run.snr_db]
    @printf("| %s | (%d,%d) | %s | %d / %d of %d | %.2g (%.2g) | %.3g | %.3g | %.2g, %.2g | %.1e |\n", lev.name, p, q,
            isinf(run.snr_db) ? "noiseless" : "$(Int(run.snr_db)) dB",
            count(r -> r.err_x < r.vp_emp, R), count(r -> r.err < r.ls_emp, R), length(R), med([r.err for r in R]), med([r.err_x for r in R]),
            med([r.stab_ls / r.err for r in R]), med([r.stab_vp / r.err_x for r in R]),
            minimum(r -> r.alpha_ls / r.lambda_ls, R), minimum(r -> r.alpha_vp / r.lambda_vp, R), maximum(r -> r.grad_hat, R))
end
