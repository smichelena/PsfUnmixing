# Data for Fig. optim-behavior: loss and gradient-norm traces of Levenberg–Marquardt,
# Gauss–Newton and gradient descent, on least squares (θ = (x, y)) and on variable projection
# (x only), from the same initialization at distance ε of x⋆.
#
#   julia --project=scripts -t auto scripts/gen_solver_traces.jl
#
# Output: results/solver_traces.csv, one row per (u, p, q, iteration).
include("setup.jl")

cfg = (us = [0.5, 5.0], pq = [(2, 1), (5, 5)], N = 10_000, snr_db = 0.0, realizations = 10,
       eps = 0.1, maxiters = 1000, seed = 4)
QUICK && (cfg = merge(cfg, (N = 1000, realizations = 2, maxiters = 30)))

const SOLVERS = (LM = trace_lm, GN = trace_gn, GD = trace_gd)

function realization(P, iu, r)
    xs, ys = ground_truth(P)
    p = nblocks(P)
    rng = seeded_rng(cfg.seed, iu, p, ncoef(P), r)
    z, _ = observe(rng, P, xs, ys, cfg.snr_db)
    x0 = perturb_l2(rng, xs, cfg.eps)
    θ0 = vcat(x0, yhat(P, x0, z))           # LS starts on the optimal-value surface
    vp = (x -> residual_vp(P, x, z), x -> jacobian_vp(P, x, z))
    ls = (θ -> residual(P, θ[1:p], θ[(p+1):end], z), θ -> jacobian(P, θ[1:p], θ[(p+1):end]))
    out = Pair{Symbol,Vector{Float64}}[]
    for (name, solve) in pairs(SOLVERS), (prob, (rf, jf), start) in ((:vp, vp, x0), (:ls, ls, θ0))
        L, g = solve(rf, jf, start; maxiters = cfg.maxiters)
        push!(out, Symbol(prob, :_, name, :_loss) => L, Symbol(prob, :_, name, :_grad) => g)
    end
    return (; out...)
end

rows = NamedTuple[]
for (iu, u) in enumerate(cfg.us), (p, q) in cfg.pq
    P = paper_problem(; u, p, q, N = cfg.N)
    st = summarize(tmap(r -> realization(P, iu, r), 1:cfg.realizations; label = "u = $u, (p,q) = ($p,$q)"))
    for it in 0:cfg.maxiters
        # columns <prob>_<solver>_<loss|grad>_<mean|std>
        push!(rows, (; u, p, q, iter = it,
                       (Symbol(k, s) => v[j][it+1] for (k, v) in pairs(st) for (j, s) in ((1, :_mean), (2, :_std)))...))
    end
end
save_table(results_path("solver_traces.csv"), rows; meta = cfg)
