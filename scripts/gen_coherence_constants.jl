# PRELIMINARY: local (at-optimum) constants of Theorems 1–2 versus their pointwise coherence bounds (psf_block_forms.md §4),
# over random dictionaries with minimal separation Δ of the whole support. Noiseless, so θ̂ = θ⋆ = (x⋆1, 1) and r̂ = 0;
# normalized kernel with u ∈ `us`, all blocks at the centre of X (w⋆ = √(w_min w_max) for every u). Y = maxᵢ‖yᵢ‖, y_min = minᵢ‖yᵢ‖ (= √q here) and
# M_{k,l} = ν_{k,l}(x⋆) + μ_{k,l}(x⋆, x⋆, Δ) bounds ‖G_{k,l}(x⋆)‖ (Schur test, whole-support separation):
#   ‖J(θ̂)‖²          ≤ λ_max [Y²M₁₁, YM₁₀; YM₁₀, M₀₀]                       (‖[T_ij]‖ ≤ ‖[‖T_ij‖]‖ on JᵀJ)
#   σ_min(A(x̂))²     ≥ ν₀₀ − μ₀₀                                            (Gershgorin on G₀₀)
#   c_{r,0}           ≤ ‖ŷ‖√M₂₂ + 2√M₁₁                                     (block norms ‖∂ₖAᵢ‖ ≤ √M_{k,k})
#   γ_r               ≤ max_{a²+b²=1} ‖(a²Y²M₂₁ + 2abYM₁₁, a²YM₂₀ + 2abM₁₀)‖  (the four Gram pairings of ⟨D²r[u,u], Dr[v]⟩)
#   ‖H_xy(θ̂)‖        ≤ YM₁₀                                                (r̂ = 0: H_xy = ȲᵀG₁₀)
#   ‖Dŷ(x̂)‖          ≤ YM₁₀/(ν₀₀ − μ₀₀)
#   λ_min(H(θ̂))      ≥ λ_min [y_min²(ν₁₁ − μ₁₁), −YM₁₀; −YM₁₀, ν₀₀ − μ₀₀]
#   λ_min(H_vp(x̂))   ≥ y_min²(ν₁₁ − μ₁₁) − Y²M₁₀²/(ν₀₀ − μ₀₀)
# Sampled: γ_r = sup_{‖u‖=‖v‖=1} ⟨D²r(θ̂)[u,u], Dr(θ̂)[v]⟩ by alternating maximization (monotone; `restarts` random starts plus
# the top singular vector of the matrix of `residual_curvature`, whose spectral norm, the value used by `certify`, is stored
# as `gamma_frob`). Worst draw = max over draws for upper-bounded quantities, min for lower-bounded ones. Spikes are placed in
# [−T/2 + margin, T/2 − margin] so that no atom is truncated by the grid edge (the bounds assume full atoms).
#
#   julia --project=scripts -t auto scripts/gen_coherence_constants.jl
#   BOUNDS_ONLY=1 …   keep the sampled worst draws of results/coherence_constants.csv and recompute the bound columns only
#                     (seconds; the draws are seeded, so a full rerun reproduces the same worst draws)
# `finite_sums`: neighbour sums over the atoms present (pq − 1 whole support, q − 1 within a block), or the infinite sums.
#
# Output: results/coherence_constants.csv, one row per (u, (p, q), Δ).
include("setup.jl")
include("coherence_bounds.jl")

cfg = (us = [1.0, 2.0, 5.0], frac = 0.5, N = 10_000, pq = [(2, 1), (5, 5)], ratios = collect(range(0.5, 6.0, length = 23)),
       draws = 1000, seed = 61, margin = 0.05, restarts = 4, finite_sums = true)
QUICK && (cfg = merge(cfg, (N = 2000, ratios = cfg.ratios[1:6:end], draws = 5)))

t = sampling_grid(cfg.N)
h = t[2] - t[1]
# ---- kernel and pointwise coherence ingredients at x⋆, per u (coherence_bounds.jl)
KER = Dict(map(cfg.us) do u
    K = normalized_kernel(u, cfg.N)
    X = (arclength(K, WMIN), arclength(K, WMAX))
    x = X[1] + cfg.frac * (X[2] - X[1])
    u => (; K, X, x, w = width(K, x), ing = coherence_ingredients(K, x, t))
end)
w = KER[cfg.us[1]].w                                # the same for every u (log-width coordinate, same position in X)
bounds(u, p, q, Δ) = local_bounds(KER[u].ing, p, q, Δ, h; finite = cfg.finite_sums)

function draw(u, p, q, Δ, rng)
    (; K, X, x) = KER[u]
    locs = generate_spike_groups(rng, WINDOW[1] + cfg.margin, WINDOW[2] - cfg.margin, Δ, p, q)
    P = PsfProblem(K, t, locs, X...)
    xs, ys = fill(x, p), ones(p * q)
    A = dictionary(P, xs)
    J = jacobian(P, xs, ys)
    H = hessian(P, xs, ys, A * ys)                   # r̂ = 0
    γ = gamma_r_sup(P, xs, ys, rng; cfg.restarts)    # coherence_bounds.jl
    Hyy, Hyx = H[(p+1):end, (p+1):end], H[(p+1):end, 1:p]
    return (J = snorm(J), smin = smin_(A), cr0 = local_cr0(P, xs, norm(ys)), gamma = γ.sup, gamma_frob = γ.frob,
            Hxy = snorm(Hyx), Dy = snorm(Symmetric(Hyy) \ Hyx), lam = eigmin(Symmetric(H)), lamvp = eigmin(Symmetric(schur_x(H, p))))
end

const UPPER = (:J, :cr0, :gamma, :gamma_frob, :Hxy, :Dy)
const LOWER = (:smin, :lam, :lamvp)
function job((u, ip, ir))
    (p, q), Δ = cfg.pq[ip], cfg.ratios[ir] * w
    rng = seeded_rng(cfg.seed, round(Int, 10u), p, q, ir)
    D, failed = [], 0                                # a draw that still raises a LAPACK error is skipped and counted
    for _ in 1:cfg.draws
        try
            push!(D, draw(u, p, q, Δ, rng))
        catch e
            e isa LAPACKException || rethrow()
            failed += 1
        end
    end
    worst = NamedTuple(f => (f in UPPER ? maximum : minimum)(getproperty.(D, f)) for f in (UPPER..., LOWER...))
    return merge((; u, p, q, Delta = Δ, Delta_over_w = Δ / w, failed), worst, bounds(u, p, q, Δ))
end

# ---- SIGMAS=1: global constants σ_k (sup over X, Lemma thm:sigmas) of the worst of `draws` dictionaries vs `global_bounds`
"""
    sigmas_fast(K, t, locs, X; nx = 100) -> (; σ0, σ1, σ2, σ3)

`spectral_constants` (same `nx`-point grid of X, same discrete atoms) from local supports: per block and width, the q × q Gram
of the block's atoms on ±(2 + 30^{1/u}) widths around each atom (beyond, the atoms are below e⁻³⁰ of their peak), all four
derivative orders from one `kernel_derivs` pass. Agrees with `spectral_constants` to the truncation error (checked below).
"""
function sigmas_fast(K, t, locs, X; nx = 100)
    h, t1, N = t[2] - t[1], t[1], length(t)
    cut = 2 + 30^(1 / K.u)
    b = zeros(4)
    for x in range(X..., length = nx)
        half = cut * width(K, x)
        for τs in locs
            q = length(τs)
            rg = [max(1, ceil(Int, (τ - half - t1) / h) + 1):min(N, floor(Int, (τ + half - t1) / h) + 1) for τ in τs]
            D = [Matrix{Float64}(undef, 4, length(r)) for r in rg]
            for a in 1:q, (j, n) in enumerate(rg[a])
                D[a][:, j] .= kernel_derivs(K, x, t[n] - τs[a])
            end
            G = zeros(q, q)
            for k in 1:4
                for a in 1:q, c in a:q
                    lo, hi = max(first(rg[a]), first(rg[c])), min(last(rg[a]), last(rg[c]))
                    oa, oc = first(rg[a]) - 1, first(rg[c]) - 1
                    s = 0.0
                    for n in lo:hi
                        s += D[a][k, n-oa] * D[c][k, n-oc]
                    end
                    G[a, c] = G[c, a] = s
                end
                b[k] = max(b[k], sqrt(snorm(G)))     # G is a Gram matrix (PSD): λ_max = ‖G‖ (syevr can fail on these)
            end
        end
    end
    return (σ0 = sqrt(length(locs)) * b[1], σ1 = b[2], σ2 = b[3], σ3 = b[4])
end

if get(ENV, "SIGMAS", "0") == "1"
    gfracs = collect(range(0.0, 1.0, length = QUICK ? 2 : 11))
    GINGS = Dict(u => [coherence_ingredients(KER[u].K, KER[u].X[1] + f * (KER[u].X[2] - KER[u].X[1]), t) for f in gfracs] for u in cfg.us)
    if get(ENV, "CHECK", "0") == "1"                 # sigmas_fast against spectral_constants on a few dictionaries
        rng = MersenneTwister(5)
        for u in cfg.us, (p, q) in cfg.pq, r in (0.5, 2.0)
            P = PsfProblem(KER[u].K, t, generate_spike_groups(rng, WINDOW[1] + cfg.margin, WINDOW[2] - cfg.margin, r * w, p, q), KER[u].X...)
            a, b = sigmas_fast(KER[u].K, t, P.locs, KER[u].X), spectral_constants(P)
            println("u=$u ($p,$q) Δ/w=$r: max rel diff ", maximum(abs(a[k] - b[k]) / b[k] for k in 1:4))
        end
        exit()
    end
    function sjob((u, ip, ir))
        (p, q), Δ = cfg.pq[ip], cfg.ratios[ir] * w
        rng = seeded_rng(cfg.seed, round(Int, 10u), p, q, ir, 2)
        S = [sigmas_fast(KER[u].K, t, generate_spike_groups(rng, WINDOW[1] + cfg.margin, WINDOW[2] - cfg.margin, Δ, p, q), KER[u].X)
             for _ in 1:cfg.draws]
        g = global_bounds(GINGS[u], p, q, Δ, h; finite = cfg.finite_sums)
        worst = NamedTuple(Symbol(:s, k) => maximum(getindex.(S, k + 1)) for k in 0:3)
        return merge((; u, p, q, Delta = Δ, Delta_over_w = Δ / w), worst, (s0_b = g.σ0, s1_b = g.σ1, s2_b = g.σ2, s3_b = g.σ3))
    end
    srows = tmap(sjob, [(u, ip, ir) for u in cfg.us for ip in eachindex(cfg.pq) for ir in eachindex(cfg.ratios)]; label = "sigmas")
    save_table(results_path("coherence_sigmas.csv"), srows; meta = merge(cfg, (; w, h, gfracs, nx = 100)))
    viol = count(r -> any(getproperty(r, Symbol(:s, k)) > (1 + 1e-6) * getproperty(r, Symbol(:s, k, :_b)) for k in 0:3), srows)
    println("rows: $(length(srows)); worst draw above the coherence bound (rel. 1e-6): $viol")
    exit()
end

if get(ENV, "BOUNDS_ONLY", "0") == "1"
    old, oldmeta = load_table(results_path("coherence_constants.csv"))
    all(oldmeta[string(k)] == repr(getproperty(cfg, k)) for k in (:us, :frac, :N, :draws, :seed)) || error("cfg differs from the saved run")
    sampledcols = [k for k in keys(old) if !endswith(string(k), "_b")]
    toint(k, v) = k in (:p, :q, :failed) ? Int(v) : v
    rows = [merge(NamedTuple(k => toint(k, old[k][i]) for k in sampledcols), bounds(old.u[i], Int(old.p[i]), Int(old.q[i]), old.Delta[i]))
            for i in eachindex(old.u)]
else
    rows = tmap(job, [(u, ip, ir) for u in cfg.us for ip in eachindex(cfg.pq) for ir in eachindex(cfg.ratios)]; label = "constants")
end
save_table(results_path("coherence_constants.csv"), rows; meta = merge(cfg, (; w, h)))
println("| u | (p,q) | Δ/w | ‖J‖ b/s | σ_min b/s | c_r0 b/s | γ_r b/s (frob) | ‖H_xy‖ b/s | ‖Dŷ‖ b/s | λ b/s | λ_vp b/s |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
f(v) = isfinite(v) ? string(round(v; sigdigits = 3)) : "–"
for r in rows
    r.Delta_over_w in cfg.ratios[filter(<=(length(cfg.ratios)), [1, 3, 7, 11, 15, 23])] || continue
    println("| $(r.u) | ($(r.p),$(r.q)) | $(round(r.Delta_over_w; digits = 2)) | $(f(r.J_b))/$(f(r.J)) | $(f(r.smin_b))/$(f(r.smin)) | ",
            "$(f(r.cr0_b))/$(f(r.cr0)) | $(f(r.gamma_b))/$(f(r.gamma)) ($(f(r.gamma_frob))) | $(f(r.Hxy_b))/$(f(r.Hxy)) | ",
            "$(f(r.Dy_b))/$(f(r.Dy)) | $(f(r.lam_b))/$(f(r.lam)) | $(f(r.lamvp_b))/$(f(r.lamvp)) |")
end
