# Iterations to convergence for VP (lifted) and LS on the setups of gen_theorem2x_envelopes.jl (3 coherence levels × (p,q)),
# 10 dB, realization 1 of that study (same seed, same noise).
# Centre: the empirical minimizer θ̂ = (x̂, ŷ(x̂)) (reference minimizer below; `certify`, basin_probe.jl). Sizes in ρ units relative
# to ‖θ̂‖_ρ (â = σ2‖ŷ‖ + σ1), `points` uniform starts per setup, size and method, no restriction to Ω:
#   VP  x⁰ = x̂ + (R/â) d, d uniform on the unit sphere of ℝᵖ (lifted size â‖x⁰ − x̂‖ = R); solver on the projected problem.
#   LS  θ⁰ uniform on {ρ(θ⁰, θ̂) = R} (cone measure: t = â‖Δx‖/R ~ Beta(p, pq), directions uniform per block); solver on the
#       joint problem.
# Solver (SOLVER=gd, default, or lm):
#   gd  plain gradient descent in the original coordinates (x for VP, (x, y) for LS) with Armijo backtracking (c1 = 1e-4,
#       halving), each line search starting from twice the last accepted step; at most `gd_iterations` accepted steps; a start
#       fails if the line search finds no decrease. Iteration = accepted gradient step. Loss, gradient (and ŷ for VP) come
#       from one fused evaluation on the atom supports (`loss_grad!`, `loss_vp_grad!`, src/fastmodel.jl).
#   lm  LM as lm_vp / lm_ls (LeastSquaresOptim), at most `iterations` steps (rejected steps count), stopping early once a step
#       is below 1e-14 in every coordinate.
# Iterations to convergence: first iteration with the (lifted for VP) iterate within tol·‖θ̂‖_ρ of the reference minimizer in
# ρ; the cap for a start that does not converge. A start with a degenerate width (narrower than the grid step or wider than the
# window: the atom is unresolved or flat) is not run and counts as not converging (column `degenerate`). Reference θ̂: LM-VP
# from x⋆, lifted, run to machine precision (`empirical_minimizer`; checked against LM-LS from θ⋆). No radii are stored here:
# plot_iterations_setups.jl takes the certified radii from results/radii_table.csv (gen_radii_table.jl) and the sampled ones
# from results/theorem2x_radii.csv (gen_theorem2x_envelopes.jl).
#
#   julia --project=scripts -t auto scripts/gen_iterations_setups.jl     # then plot_iterations_setups.jl
#   POINTS=<n>, NSIZES=<n> override the number of starts and of sizes (timing probes).
#
# Restartable: each finished job (setup × method × size) is saved to results/iterations_setups_<solver>/jobs/, and a restart
# skips the saved jobs (same configuration only: delete the folder to start over). Setups run cheapest first; when a setup is
# complete its table goes to results/iterations_setups_<solver>/<setup>.csv and its figure to
# figures/iterations_setups_<solver>/<setup>.pdf (plotted in a separate process; log in results/…/plots.log). Delete
# figures/iterations_setups_<solver>/ and rerun to rewrite the tables and figures from the saved jobs.
#
# Output: results/iterations_setups_<solver>.csv (one row per setup, method and size), written when every job is done.
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")
using Printf, LeastSquaresOptim

cfg = (u = 2.0, N = 10_000, seed = 53,
       levels = [(name = "low", tag = 1, frac = 0.2, Δ = 1e-2), (name = "mid", tag = 2, frac = 0.5, Δ = 5e-3),
                 (name = "high", tag = 3, frac = 0.8, Δ = 5e-3)],
       pq = [(2, 1), (5, 5), (10, 5)],
       snr_db = 10.0, r = 1, size = logrange(1e-4, 1e2, 31), points = 1000, iterations = 100, gd_iterations = 1000, tol = 1e-6)
haskey(ENV, "POINTS") && (cfg = merge(cfg, (points = parse(Int, ENV["POINTS"]),)))
haskey(ENV, "NSIZES") && (cfg = merge(cfg, (size = logrange(first(cfg.size), last(cfg.size), parse(Int, ENV["NSIZES"])),)))
QUICK && (cfg = merge(cfg, (levels = cfg.levels[1:1], pq = cfg.pq[1:2], size = logrange(1e-4, 1e2, 5), points = 4)))
const SOLVER = Symbol(get(ENV, "SOLVER", "gd")); SOLVER in (:lm, :gd) || error("SOLVER must be lm or gd")
const CAP = SOLVER == :gd ? cfg.gd_iterations : cfg.iterations
const LM_FULL = (x_tol = 0.0, f_tol = 0.0, g_tol = 0.0)
const LM_RUN = (x_tol = 1e-14, f_tol = 0.0, g_tol = 0.0)

function setup((lev, p, q))
    P = paper_problem(; cfg.u, p, q, cfg.N, lev.Δ, kernel = normalized_kernel(cfg.u, cfg.N))
    xs = fill(P.xmin + lev.frac * (P.xmax - P.xmin), p); ys = ones(p * q); S = spectral_constants(P)
    z, w = observe(seeded_rng(cfg.seed, lev.tag, p, q, 1, cfg.r), P, xs, ys, cfg.snr_db)   # as gen_theorem2x_envelopes.jl
    C = certify(P, xs, ys, S, z, w)                                  # base θ̂ = (C.x0, C.y0)
    ρn(dx, dy) = (C.a0 * norm(dx) + S.σ1 * norm(dy)) / C.θ0n
    xr, yr = C.x0, C.y0
    xl, yl = lm_ls(P, z, xs, ys; iterations = 1000, LM_FULL...)
    return (; lev, p, q, P, xs, ys, S, d = length(ys), z, C, ρn, xr, yr,
            ref_dist = ρn(xs - xr, ys - yr), ref_check = ρn(xl - xr, yl - yr))      # ref_dist = ρ(θ⋆, θ̂)/‖θ̂‖_ρ
end
keys_ = [(lev, p, q) for lev in cfg.levels for (p, q) in cfg.pq]
setups = Dict((k[1].name, k[2], k[3]) => B for (k, B) in zip(keys_, tmap(setup, keys_; label = "setups")))

# LM exactly as lm_vp / lm_ls. The solver calls f! once before the loop and once per iteration, g! at the start of every
# iteration that follows an accepted step: the iterate seen by g! after nf − 1 iterations. Returns the first iteration count
# with dist(iterate) ≤ tol (the run is stopped there), or nothing.
struct Reached <: Exception end
function lm_iterations(fr, fJ, θ0, dist, m)
    nf = Ref(0); hit = Ref(-1)
    f!(out, θ) = (nf[] += 1; out .= fr(θ); out)
    g!(J, θ) = (dist(θ) <= cfg.tol && (hit[] = nf[] - 1; throw(Reached())); J .= fJ(θ); J)
    prob = LeastSquaresProblem(x = copy(θ0), f! = f!, g! = g!, output_length = m, autodiff = :none)
    res = try
        optimize!(prob, LevenbergMarquardt(); iterations = cfg.iterations, LM_RUN...)
    catch e
        e isa Reached && return hit[]
        rethrow()
    end
    return dist(res.minimizer) <= cfg.tol ? res.iterations : nothing      # reached on the last step
end
# gradient descent with Armijo backtracking on a fused evaluation fg(θ) -> (L, ∇L, ŷ or nothing); returns the first iteration
# with dist(θ, ŷ) ≤ tol, or nothing. Every trial point comes with its gradient, so an accepted step costs no extra evaluation.
function gd_iterations(fg, θ0, dist; c1 = 1e-4, β = 0.5, αmin = 1e-30)
    θ = copy(θ0); L, gr, aux = fg(θ)
    isfinite(L) || return nothing
    dist(θ, aux) <= cfg.tol && return 0
    α = 1.0
    for k in 1:cfg.gd_iterations
        g2 = dot(gr, gr); (isfinite(g2) && g2 > 0) || return nothing
        α *= 2; ok = false
        while α >= αmin
            θt = θ .- α .* gr; Lt, gt, at = fg(θt)
            if isfinite(Lt) && Lt <= L - c1 * α * g2
                θ, L, gr, aux = θt, Lt, gt, at; ok = true; break
            end
            α *= β
        end
        ok || return nothing                                    # no decrease along −∇L
        dist(θ, aux) <= cfg.tol && return k
    end
    return nothing
end
safe(fg) = θ -> (try fg(θ) catch; (Inf, nothing, nothing) end)
# some atom narrower than the grid step or wider than the window
function degenerate(P, x)
    h, T = (P.t[end] - P.t[1]) / (length(P.t) - 1), P.t[end] - P.t[1]
    return any(s -> !(h <= width(P.kernel, s) <= T), x)
end
function run_start(B, W, method, θ0)
    (; P, z, p, xr, yr, ρn) = B
    if method == :vp
        SOLVER == :lm && return lm_iterations(x -> residual_vp(P, x, z), x -> jacobian_vp(P, x, z), θ0,
                                              x -> ρn(x - xr, yhat(P, x, z) - yr), length(z))
        return gd_iterations(safe(x -> loss_vp_grad!(W, P, x, z)), θ0, (x, ŷ) -> ρn(x - xr, ŷ - yr))
    end
    dist = θ -> ρn(θ[1:p] - xr, θ[p+1:end] - yr)
    SOLVER == :lm && return lm_iterations(θ -> residual(P, θ[1:p], θ[p+1:end], z), θ -> jacobian(P, θ[1:p], θ[p+1:end]), θ0,
                                          dist, length(z))
    return gd_iterations(safe(θ -> (loss_grad!(W, P, θ[1:p], θ[p+1:end], z)..., nothing)), θ0, (θ, _) -> dist(θ))
end

# ---- checkpoints (one file per job), per-setup tables and figures
const DIR = results_path("iterations_setups_$SOLVER")
const JOBDIR = joinpath(DIR, "jobs")
mkpath(JOBDIR)
let meta = repr(merge(cfg, (solver = SOLVER, center = :hat))), f = joinpath(DIR, "config.txt")
    isfile(f) ? (read(f, String) == meta || error("$DIR holds jobs of another configuration; delete it to start over")) :
                write(f, meta)
end
setupname((lev, p, q)) = "$(lev.name)_$(p)_$(q)"
jobfile(k, m, i) = joinpath(JOBDIR, "$(setupname(k))_$(m)_$(lpad(i, 2, '0')).csv")
readrow(path) = (t = load_table(path)[1]; NamedTuple{keys(t)}(map(first, values(t))))
# job row without the radii that older job files carry (cert, prev; the plot takes them from the radii tables)
const DROPPED = (:cert, :prev, :band_lo, :band_hi)
function jobrow(k, m, i)
    r = readrow(jobfile(k, m, i))
    return NamedTuple{Tuple(n for n in keys(r) if n ∉ DROPPED)}(r)
end
function finalize_setup(k)
    name = setupname(k)
    save_table(joinpath(DIR, "$name.csv"), [jobrow(k, m, i) for m in (:vp, :ls) for i in eachindex(cfg.size)];
               meta = merge(cfg, (solver = SOLVER,)))
    log = joinpath(DIR, "plots.log")
    cmd = addenv(`$(Base.julia_cmd()) --project=$(@__DIR__) $(joinpath(@__DIR__, "plot_iterations_setups.jl"))`,
                 "SETUP" => name, "SOLVER" => string(SOLVER))
    run(pipeline(cmd; stdout = log, stderr = log, append = true); wait = false)
    return nothing
end

skeys = keys_[sortperm([p * q for (_, p, q) in keys_])]           # cheapest setups first (stable: low, mid, high)
jobs = [(k, m, i) for k in skeys for m in (:ls, :vp) for i in reverse(eachindex(cfg.size))]   # expensive jobs first
todo = filter(j -> !isfile(jobfile(j...)), jobs)
left = Dict(setupname(k) => Threads.Atomic{Int}(count(j -> j[1] == k, todo)) for k in keys_)
for k in skeys      # complete setups whose figure is missing (e.g. a restart after the last job of a setup)
    left[setupname(k)][] == 0 && !isfile(figures_path(joinpath("iterations_setups_$SOLVER", "$(setupname(k)).pdf"))) && finalize_setup(k)
end
println(stderr, "jobs: $(length(jobs) - length(todo)) of $(length(jobs)) already done")
meter = Progress(length(todo) * cfg.points; label = "starts")
function level_run(((lev, p, q), method, i))
    B = setups[(lev.name, p, q)]; (; P, S, d, C, xr, yr) = B; (; a0, θ0n) = C; W = AtomWorkspace(P)   # starts around θ̂ = (xr, yr)
    rng = seeded_rng(cfg.seed, 8, lev.tag, p, q, method == :vp ? 1 : 2, i); R = cfg.size[i] * θ0n
    err = 0; its = Int[]; conv = Int[]; inΩ = 0; deg = 0
    t = @elapsed for _ in 1:cfg.points
        if method == :vp
            x0 = xr + R / a0 * unit(randn(rng, p)); θ0 = x0
        else
            tt = sort!(rand(rng, p + d - 1))[p]
            x0 = xr + tt * R / a0 * unit(randn(rng, p)); θ0 = vcat(x0, yr + (1 - tt) * R / S.σ1 * unit(randn(rng, d)))
        end
        inΩ += all(P.xmin .<= x0 .<= P.xmax)
        bad = degenerate(P, x0); deg += bad
        k = bad ? nothing : try run_start(B, W, method, θ0) catch; err += 1; nothing end
        k === nothing ? push!(its, CAP) : (push!(its, k); push!(conv, k))
        tick!(meter)
    end
    qs = quantile(its, [0.1, 0.5, 0.9])
    return (; level = lev.name, p, q, method = string(method), size = cfg.size[i], n = cfg.points, in_omega = inΩ / cfg.points,
            success = length(conv) / cfg.points, errors = err, degenerate = deg, it_mean = mean(its), it_q10 = qs[1], it_median = qs[2],
            it_q90 = qs[3], it_mean_conv = isempty(conv) ? NaN : mean(conv), cap = CAP, sec_per_start = t / cfg.points)
end
Threads.@threads :greedy for j in todo
    save_table(jobfile(j...), [level_run(j)])
    if Threads.atomic_sub!(left[setupname(j[1])], 1) == 1
        try finalize_setup(j[1]) catch e; @warn "setup $(setupname(j[1])): table or figure failed" exception = e end
    end
end
rows = [jobrow(k, m, i) for k in keys_ for m in (:vp, :ls) for i in eachindex(cfg.size)]
save_table(results_path("iterations_setups_$SOLVER.csv"), rows; meta = merge(cfg, (solver = SOLVER,)))

println("\nCentre θ̂; sizes relative to ‖θ̂‖_ρ")
println("| setup | ρ(θ⋆, θ̂) | ref. check | s per start (total) |")
println("|---|---|---|---|")
for (lev, p, q) in keys_
    B = setups[(lev.name, p, q)]; R = [r for r in rows if r.level == lev.name && r.p == p && r.q == q]
    @printf("| %s (%d,%d) | %.3g | %.1e | %.3g |\n", lev.name, p, q, B.ref_dist, B.ref_check, sum(r.sec_per_start for r in R))
end
