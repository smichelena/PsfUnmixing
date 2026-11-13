# Data for Fig. var-pro-feasible-sets: a sphere of shape parameters around x⋆ (p = 3, q = 1)
# and its image under the optimal-value map ŷ(x) = A(x)⁺z, with the loss on the sphere, for
# noiseless and noisy observations.
#
#   julia --project=scripts scripts/gen_spheres.jl
#
# Output: results/spheres.csv, one row per point of the sphere.
include("setup.jl")

cfg = (u = 2.0, wmin = 1e-3, wmax = 1e-2, N = 1100, Δ = 2e-2, n = 100, snr_db = -10.0, seed = 6)
QUICK && (cfg = merge(cfg, (n = 20,)))

# raw-width Laplace kernel, three single-spike blocks at distance Δ near the left edge
locs = [[-T + 1e-5 + i * cfg.Δ] for i in 0:2]
P = PsfProblem(LaplaceKernel(cfg.u), collect(range(-T, T, length = cfg.N)), locs, cfg.wmin, cfg.wmax)
xs, ys = fill((cfg.wmin + cfg.wmax) / 2, 3), ones(3) / sqrt(3)
R = (cfg.wmax - cfg.wmin) / 2                        # sphere radius: Ω's inscribed ball
z = dictionary(P, xs) * ys
zn = z + noise(seeded_rng(cfg.seed), z, cfg.snr_db)

rows = NamedTuple[]
for (i, φ) in enumerate(range(0, π, length = cfg.n)), (j, ψ) in enumerate(range(0, 2π, length = cfg.n))
    x = xs .+ R .* [sin(φ) * cos(ψ), sin(φ) * sin(ψ), cos(φ)]
    y, yn = yhat(P, x, z), yhat(P, x, zn)
    push!(rows, (i = i, j = j, x1 = x[1], x2 = x[2], x3 = x[3],
                 y1 = y[1], y2 = y[2], y3 = y[3], loss = loss(P, x, y, z),
                 yn1 = yn[1], yn2 = yn[2], yn3 = yn[3], loss_noisy = loss(P, x, yn, zn)))
end
save_table(results_path("spheres.csv"), rows; meta = cfg)
