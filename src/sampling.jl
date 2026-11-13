# Noise, random perturbations and Monte Carlo probes of the loss landscape (Sec. V-A).

"""
    seeded_rng(tags::Integer...)

Independent, reproducible RNG stream for a job identified by non-negative integer tags,
e.g. `seeded_rng(seed, p, q, realization)`. Independent of thread scheduling.
"""
seeded_rng(tags::Integer...) = Xoshiro(UInt64[tags...])

"""
    noise(rng, s, snr_db)

Gaussian noise w with ‖w‖ = ‖s‖·10^(−snr_db/20), i.e. SNR = 20 log₁₀(‖s‖/‖w‖) exactly, and
a uniformly random direction. `snr_db = Inf` gives w = 0.
"""
function noise(rng::AbstractRNG, s::AbstractVector, snr_db::Real)
    isinf(snr_db) && return zero(s)
    w = randn(rng, length(s))
    return w .* (norm(s) * 10^(-snr_db / 20) / norm(w))
end

"""
    perturb_rho(rng, S, xstar, ystar, ε) -> (x, y)

Random θ = (x, y) at unmixing-metric distance ρ(θ, θ⋆) = ε (Gaussian direction).
"""
function perturb_rho(rng::AbstractRNG, S, xstar, ystar, ε)
    dx, dy = randn(rng, length(xstar)), randn(rng, length(ystar))
    s = ε / rho(S, ystar, dx, dy)
    return xstar .+ s .* dx, ystar .+ s .* dy
end

"""
    perturb_l2(rng, xstar, ε; positive = false)

Random x with ‖x − x⋆‖ = ε. The direction is Gaussian, or uniform on the positive orthant
cube if `positive = true` (only widens the kernels).
"""
function perturb_l2(rng::AbstractRNG, xstar, ε; positive::Bool = false)
    d = positive ? rand(rng, length(xstar)) : randn(rng, length(xstar))
    return xstar .+ (ε / norm(d)) .* d
end

# spectral norm of a symmetric matrix
symnorm(M) = maximum(abs, eigvals(Symmetric(M)))

"""
    sweep_ls(rng, P, z, xstar, ystar, S, εs; trials) -> (; λstar, λmin, env)

Least-squares landscape probe. For each ε in `εs`, draw `trials` points θ at ρ-distance ε
and record the smallest Hessian eigenvalue `λmin` and the largest Weyl envelope
`env = ‖H(θ) − H(θ⋆)‖` (Eq. weyl). `λstar = λ_min(H(θ⋆))`.
"""
function sweep_ls(rng::AbstractRNG, P::PsfProblem, z, xstar, ystar, S, εs; trials::Int)
    Hstar = hessian(P, xstar, ystar, z)
    λmin, env = fill(Inf, length(εs)), fill(-Inf, length(εs))
    for (i, ε) in enumerate(εs), _ in 1:trials
        x, y = perturb_rho(rng, S, xstar, ystar, ε)
        H = hessian(P, x, y, z)
        λmin[i] = min(λmin[i], eigmin(Symmetric(H)))
        env[i] = max(env[i], symnorm(H - Hstar))
    end
    return (λstar = eigmin(Symmetric(Hstar)), λmin, env)
end

"""
    sweep_vp(rng, P, z, xstar, εs; trials, positive = false)
        -> (; λstar, βstar, λmin, env_vp, env_lift, lemma)

Variable-projection landscape probe. For each ε, draw `trials` points x at ℓ₂-distance ε
(see `perturb_l2`) and record:
- `λmin`: smallest projected-Hessian eigenvalue;
- `env_vp`: largest Weyl envelope ‖H_vp(x) − H_vp(x⋆)‖;
- `env_lift`: largest lifted envelope ‖H(θ(x)) − H(θ(x⋆))‖ (Lemma thm:projected-envelope with K = 1);
- `lemma`: smallest two-point Lemma bound λ_min(H_vp(x⋆)) − (1 + β(x))(1 + β(x⋆))‖H(θ(x)) − H(θ(x⋆))‖.
`λstar = λ_min(H_vp(x⋆))`, `βstar = β(x⋆)` (see `coupling_beta`).
"""
function sweep_vp(rng::AbstractRNG, P::PsfProblem, z, xstar, εs; trials::Int, positive::Bool = false)
    p, n = nblocks(P), length(εs)
    Hl_star = hessian_lifted(P, xstar, z)
    Hvp_star = schur_x(Hl_star, p)
    λstar = eigmin(Symmetric(Hvp_star))
    βstar = coupling_beta(P, xstar, z; H = Hl_star)
    λmin, env_vp, env_lift, lemma = fill(Inf, n), fill(-Inf, n), fill(-Inf, n), fill(Inf, n)
    for (i, ε) in enumerate(εs), _ in 1:trials
        x = perturb_l2(rng, xstar, ε; positive)
        Hl = hessian_lifted(P, x, z)
        Hvp = schur_x(Hl, p)
        Δlift = symnorm(Hl - Hl_star)
        λmin[i] = min(λmin[i], eigmin(Symmetric(Hvp)))
        env_vp[i] = max(env_vp[i], symnorm(Hvp - Hvp_star))
        env_lift[i] = max(env_lift[i], Δlift)
        lemma[i] = min(lemma[i], λstar - (1 + coupling_beta(P, x, z; H = Hl)) * (1 + βstar) * Δlift)
    end
    return (; λstar, βstar, λmin, env_vp, env_lift, lemma)
end

"""
    probe_vp(rng, P, z, xstar, εs; trials, positive = false) -> Vector{NamedTuple}

One record per sampled x at ℓ₂-distance ε from x⋆ (`trials` per ε), for analyses in any
topology: `(eps, dx = ‖x − x⋆‖, dy = ‖ŷ(x) − ŷ(x⋆)‖, λmin = λ_min(H_vp(x)),
env_vp = ‖H_vp(x) − H_vp(x⋆)‖, env_lift = ‖H(θ(x)) − H(θ(x⋆))‖, β = β(x))`.
The lifted distance is then ρ̄(θ(x), θ(x⋆)) = (σ2‖ŷ(x⋆)‖ + σ1) dx + σ1 dy.
"""
function probe_vp(rng::AbstractRNG, P::PsfProblem, z, xstar, εs; trials::Int, positive::Bool = false)
    p = nblocks(P)
    ystar = yhat(P, xstar, z)
    Hl_star = hessian(P, xstar, ystar, z)
    Hvp_star = schur_x(Hl_star, p)
    recs = NamedTuple[]
    for ε in εs, _ in 1:trials
        x = perturb_l2(rng, xstar, ε; positive)
        y = yhat(P, x, z)
        Hl = hessian(P, x, y, z)
        Hvp = schur_x(Hl, p)
        push!(recs, (eps = ε, dx = norm(x - xstar), dy = norm(y - ystar), λmin = eigmin(Symmetric(Hvp)),
                     env_vp = symnorm(Hvp - Hvp_star), env_lift = symnorm(Hl - Hl_star),
                     β = coupling_beta(P, x, z; H = Hl)))
    end
    return identity.(recs)
end

"""
    tmap(f, xs; label = "")

Threaded `map` preserving order (start Julia with `-t auto`). Prints progress if `label`
is non-empty.
"""
function tmap(f, xs; label::AbstractString = "")
    xs = collect(xs)
    out = Vector{Any}(undef, length(xs))
    done = Threads.Atomic{Int}(0)
    Threads.@threads :dynamic for i in eachindex(xs)
        out[i] = f(xs[i])
        n = Threads.atomic_add!(done, 1) + 1
        isempty(label) || (print(stderr, "\r$label: $n/$(length(xs))"); n == length(xs) && println(stderr))
    end
    return identity.(out)
end

"""
    meanstd(vs) -> (mean, std)

Mean and standard deviation across realizations: `vs` is a vector of scalars, or of
equal-length vectors (elementwise statistics). The std of a single realization is NaN.
"""
meanstd(vs::AbstractVector{<:Real}) = (mean(vs), std(vs))
meanstd(vs) = (M = reduce(hcat, vs); (vec(mean(M, dims = 2)), vec(std(M, dims = 2))))

"""
    summarize(results) -> NamedTuple

For a vector of NamedTuples (one per realization), `(mean, std)` of every field, e.g.
`summarize(res).min_eig == (mean_vector, std_vector)`.
"""
summarize(results) = (ks = keys(first(results)); NamedTuple{ks}(Tuple(meanstd(getfield.(results, k)) for k in ks)))
