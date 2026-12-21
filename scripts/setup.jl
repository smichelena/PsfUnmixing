# Shared by every script: paper-wide constants (Sec. V of main.tex), output locations and
# the construction of the PSF-unmixing instances.
#
# Environment variables:
#   QUICK=1          tiny Monte Carlo configs for smoke tests; outputs go to quick/
#   PSF_OUT=<dir>    write results/ and figures/ under <dir> instead of the repository root

using PsfUnmixing, LinearAlgebra, Random, Statistics

const QUICK = get(ENV, "QUICK", "0") == "1"
const ROOT = dirname(@__DIR__)
const OUT = get(ENV, "PSF_OUT", QUICK ? joinpath(ROOT, "quick") : ROOT)
results_path(name) = joinpath(OUT, "results", name)
figures_path(name) = joinpath(OUT, "figures", name)

# ---------------------------------------------------------------- paper constants (Sec. V)
const WMIN, WMAX = 1e-3, 1e-2   # kernel widths; Ω = [arclength(WMIN), arclength(WMAX)]^p
const T = 1.0                   # length of the signal window (Sec. V)
const WINDOW = (-T / 2, T / 2)  # sampling grid AND spike locations
const DELTA = 5e-3              # minimal separation Δ
const DICT_SEED = 20250208      # one dictionary per (p, q), shared by all experiments

"Sampling grid of `N` equispaced points on `window` (both ends included)."
sampling_grid(N; window = WINDOW) = collect(range(window..., length = N))

"Unit-energy kernel whose atoms sampled on the `N`-point grid of `window` have unit norm (scale = √h)."
normalized_kernel(u, N; window = WINDOW) = NormalizedLaplaceKernel(u, WMIN; scale = sqrt((window[2] - window[1]) / (N - 1)))

"""
    paper_problem(; u, p, q, N, Δ = DELTA, dict_rng = MersenneTwister(DICT_SEED + 10_000p + q),
                  kernel = normalized_kernel(u, N; window), window = WINDOW)

Instance of Sec. V: N samples on the window [-T/2, T/2], a random dictionary of p blocks of q spikes
in the same window with minimal separation Δ, and Ω = [arclength(WMIN), arclength(WMAX)]^p in the
kernel's shape coordinate (unit-energy, unit-speed u-Laplace kernel by default). The dictionary depends
only on (p, q) (and Δ).
"""
function paper_problem(; u, p, q, N, Δ = DELTA, dict_rng = MersenneTwister(DICT_SEED + 10_000p + q),
                       window = WINDOW, kernel = normalized_kernel(u, N; window))
    K = kernel
    locs = generate_spike_groups(dict_rng, window..., Δ, p, q)
    return PsfProblem(K, sampling_grid(N; window), locs, arclength(K, WMIN), arclength(K, WMAX))
end

"Ground truth of Sec. V: x⋆ = centre of Ω, y⋆ = 1."
ground_truth(P) = (fill((P.xmin + P.xmax) / 2, nblocks(P)), ones(ncoef(P)))

"Noisy observation z = A(x⋆)y⋆ + w at the given SNR; returns (z, w)."
function observe(rng, P, xs, ys, snr_db)
    s = dictionary(P, xs) * ys
    w = noise(rng, s, snr_db)
    return s + w, w
end

# parallelism is over Monte Carlo jobs (`tmap`): keep BLAS single-threaded inside each job
Threads.nthreads() > 1 && BLAS.set_num_threads(1)
