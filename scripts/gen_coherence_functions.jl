# Pointwise coherence functions at one fixed width x (psf_block_forms.md §4), for every u and every pair 0 ≤ l ≤ k ≤ 3:
#   μ_{k,l}(x, x, Δ) = Σ_{m ≠ 0} ϱ_{k,l}(x, x, |m|Δ),  ϱ_{k,l}(x, x, δ) = sup_{|δ'| ≥ δ} |⟨∂ᵏg(x, t), ∂ˡg(x, t − δ')⟩|,
#   ν_{k,l}(x) = |⟨∂ᵏg(x, ·), ∂ˡg(x, ·)⟩|  (self pairing, the m = 0 term of a Gram row),
# so that the paper's coherence is μ̄_k(Δ) = sup_x {ν_{k,k}(x) + μ_{k,k}(x, x, Δ)}. Evaluated at the separations Δ = jh
# (j = 1, 2, …; h the grid step): ϱ from `correlation_tail` (sup over grid shifts), μ(jh) = 2 Σ_{m ≥ 1} ϱ(mjh) exactly,
# up to the largest shift N/2·h.
#
#   julia --project=scripts scripts/gen_coherence_functions.jl
#   US=<u,u,…>   kernel exponents (default 1,2,5, as the kernel profiles)
#   FRAC=<f>     x = xmin + f (xmax − xmin), the position in X = [arclength(WMIN), arclength(WMAX)] (default 0.5: the
#                centre, w = √(w_min w_max) for every u, as the kernel profiles)
#
# Output: results/coherence_functions<TAG>.csv, one row per (u, k, l, j); TAG is empty for the defaults.
include("setup.jl")

cfg = (us = parse.(Float64, split(get(ENV, "US", "1,2,5"), ",")), frac = parse(Float64, get(ENV, "FRAC", "0.5")),
       N = 10_000, smax = 8.0,                       # largest separation stored, in widths w(x)
       pairs = [(k, l) for k in 0:3 for l in 0:k])
QUICK && (cfg = merge(cfg, (N = 2000,)))
const TAG = (cfg.us, cfg.frac) == ([1.0, 2.0, 5.0], 0.5) ? "" : "_u$(join(cfg.us, "-"))_frac$(cfg.frac)"

t = sampling_grid(cfg.N)
h = t[2] - t[1]

rows = mapreduce(vcat, [(u, k, l) for u in cfg.us for (k, l) in cfg.pairs]) do (u, k, l)
    K = normalized_kernel(u, cfg.N)
    x = arclength(K, WMIN) + cfg.frac * (arclength(K, WMAX) - arclength(K, WMIN))
    w = width(K, x)
    ϱ = correlation_tail(K, x, x, t; k, l)                 # ϱ[j + 1]: sup over grid shifts |i| ≥ j, j ≤ N ÷ 2
    jmax = length(ϱ) - 1
    ν = abs(dot(psf(K, x, t; k), psf(K, x, t; k = l)))
    μ(j) = 2 * sum(ϱ[m*j+1] for m in 1:(jmax÷j))
    [(; u, k, l, x, w, Delta = j * h, Delta_over_w = j * h / w, mu = μ(j), nu = ν) for j in 1:ceil(Int, cfg.smax * w / h)]
end
save_table(results_path("coherence_functions$TAG.csv"), rows; meta = merge(cfg, (kernel = "normalized", h)))
println("| u | (k,l) | ν | μ(Δ = w) | μ(Δ = 2w) | μ(Δ = 4w) |\n|---|---|---|---|---|---|")
for u in cfg.us, (k, l) in cfg.pairs
    B = filter(r -> (r.u, r.k, r.l) == (u, k, l), rows)
    at(c) = B[argmin(abs.(getproperty.(B, :Delta_over_w) .- c))].mu
    println("| $u | ($k,$l) | $(round(B[1].nu; sigdigits = 3)) | ", join(round.(at.((1, 2, 4)); sigdigits = 3), " | "), " |")
end
