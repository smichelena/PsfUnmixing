# Data for Fig. coherence and Fig. coherence-decay: block spectral constants
# maxᵢ sup_x ‖∂ₖAᵢ(x)‖ over random dictionaries with minimal separation Δ, versus the
# truncated coherence μ_k(Δ) (Thm. coherence), plus the kernel profiles of Fig. coherence-decay.
#
#   julia --project=scripts -t auto scripts/gen_coherence.jl
#
# Output: results/coherence.csv (one row per (u, k, Δ)), results/coherence_kernels.csv.
include("setup.jl")

Δ_01 = range(7e-3, 4e-2, length = 100)   # separations for k ∈ {0, 1}
Δ_23 = range(1e-3, 5e-3, length = 100)   # separations for k ∈ {2, 3}
cfg = (p = 2, q = 2, N = 10_000, nx = 10, dictionaries = 200, seed = 5,
       # M: truncation of the coherence sum over m ∈ -M:M
       sweeps = [(u = 2.0, k = 0, M = 2, Δ = Δ_01), (u = 2.0, k = 1, M = 2, Δ = Δ_01),
                 (u = 2.0, k = 2, M = 3, Δ = Δ_23), (u = 2.0, k = 3, M = 3, Δ = Δ_23),
                 (u = 5.0, k = 0, M = 2, Δ = Δ_01), (u = 5.0, k = 1, M = 2, Δ = Δ_01)],
       profile_width = 0.3)     # kernel width (for u = 2) at which the profiles are drawn
QUICK && (cfg = merge(cfg, (N = 2000, dictionaries = 5,
                            sweeps = [merge(s, (Δ = s.Δ[1:20:end],)) for s in cfg.sweeps])))

function point(s, iΔ, is)
    K = UnitSpeedLaplaceKernel(s.u, WMIN)
    t = collect(range(-T, T, length = cfg.N))
    xmin, xmax = arclength(K, WMIN), arclength(K, WMAX)
    rng = seeded_rng(cfg.seed, is, iΔ)
    σ = map(1:cfg.dictionaries) do _
        locs = generate_spike_groups(rng, -T, T, s.Δ[iΔ], cfg.p, cfg.q)
        block_norm_sup(PsfProblem(K, t, locs, xmin, xmax), s.k; nx = cfg.nx)
    end
    μ = coherence(K, range(xmin, xmax, length = cfg.nx), s.Δ[iΔ], t; k = s.k, M = s.M)
    return (u = s.u, k = s.k, Delta = s.Δ[iΔ], sigma_mean = mean(σ), sigma_std = std(σ), mu = μ)
end

jobs = [(is, iΔ) for (is, s) in enumerate(cfg.sweeps) for iΔ in eachindex(s.Δ)]
rows = tmap(((is, iΔ),) -> point(cfg.sweeps[is], iΔ, is), jobs; label = "coherence")
save_table(results_path("coherence.csv"), rows; meta = cfg)

# kernel profiles g_u(x, t) and ∂ₓg_u(x, t) for u = 2 and 5 at the same shape parameter x
t = range(-T, T, length = cfg.N)
x = arclength(UnitSpeedLaplaceKernel(2.0, WMIN), cfg.profile_width)
K2, K5 = UnitSpeedLaplaceKernel(2.0, WMIN), UnitSpeedLaplaceKernel(5.0, WMIN)
g = [psf(K, x, t; k) for K in (K2, K5), k in 0:1]
save_table(results_path("coherence_kernels.csv"),
           [(t = t[i], g0_u2 = g[1, 1][i], g1_u2 = g[1, 2][i], g0_u5 = g[2, 1][i], g1_u5 = g[2, 2][i]) for i in eachindex(t)];
           meta = (x = x, profile_width = cfg.profile_width))
