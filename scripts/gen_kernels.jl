# Kernel profiles of the unit-energy, unit-speed u-Laplace kernel (top row of prelim_kernels_coherence.pdf):
# kernel_profiles.csv   ∂ₛᵏ k_u(s⋆, t), k = 0..3, in L²(ℝ) units, at the centre of Ω (for every u this is the
#                       geometric-mean width √(wmin wmax)), t in units of that width.
#
#   julia --project=scripts scripts/gen_kernels.jl
include("setup.jl")

cfg = (us = [1.0, 2.0, 5.0], profile_halfwidth = 10.0, profile_points = 2001)
QUICK && (cfg = merge(cfg, (profile_points = 201,)))

prof = NamedTuple[]
for u in cfg.us
    K = NormalizedLaplaceKernel(u, WMIN)
    s = (arclength(K, WMIN) + arclength(K, WMAX)) / 2
    w = width(K, s)
    τ = range(-cfg.profile_halfwidth, cfg.profile_halfwidth, length = cfg.profile_points)
    g = [psf(K, s, w .* τ; k) for k in 0:3]
    append!(prof, [(; u, s, w, tau = τ[i], g0 = g[1][i], g1 = g[2][i], g2 = g[3][i], g3 = g[4][i]) for i in eachindex(τ)])
end
save_table(results_path("kernel_profiles.csv"), prof; meta = cfg)
