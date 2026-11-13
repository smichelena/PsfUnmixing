# Random spike-location dictionaries with prescribed minimal separation (Sec. V, main.tex):
# the first spike is uniform on [a, b], the second is placed at distance ±Δ, and each further
# spike is uniform on the set of points at distance ≥ Δ from all previous ones.

"""
    generate_spike_groups(rng, a, b, Δ, p, q) -> Vector{Vector{Float64}}

Sample `p*q` spike locations in `[a, b]` with minimal pairwise separation `Δ` (attained by
one pair), then split them at random into `p` groups of `q` locations.
"""
function generate_spike_groups(rng::AbstractRNG, a::Real, b::Real, Δ::Real, p::Int, q::Int)
    spikes = place_spikes(rng, float(a), float(b), float(Δ), p * q)
    perm = randperm(rng, p * q)
    groups = [spikes[perm[((i-1)*q+1):(i*q)]] for i in 1:p]
    return groups[randperm(rng, p)]
end

"""
    min_separation(groups) -> Float64

Minimal distance between any two spikes across all groups (`Inf` for fewer than two spikes).
"""
function min_separation(groups)
    s = sort!(reduce(vcat, groups; init = Float64[]))
    return length(s) < 2 ? Inf : minimum(diff(s))
end

function place_spikes(rng::AbstractRNG, a::Float64, b::Float64, Δ::Float64, n::Int)
    a < b || error("require a < b")
    Δ > 0 || error("require Δ > 0")
    n ≥ 2 || error("need at least two spikes")
    b - a ≥ Δ || error("interval shorter than Δ")

    # forced pair at distance exactly Δ
    t0, t1 = 0.0, 0.0
    while true
        t0 = a + rand(rng) * (b - a)
        candidates = filter(t -> a <= t <= b, [t0 - Δ, t0 + Δ])
        if !isempty(candidates)
            t1 = rand(rng, candidates)
            break
        end
    end
    spikes = [t0, t1]
    allowed = [(a, b)]
    for t in spikes
        allowed = subtract_interval(allowed, t - Δ, t + Δ)
    end
    for _ in 3:n
        isempty(allowed) && error("ran out of space: reduce n or Δ, or widen [a, b]")
        t = sample_from_intervals(rng, allowed)
        push!(spikes, t)
        allowed = subtract_interval(allowed, t - Δ, t + Δ)
    end
    return spikes
end

function sample_from_intervals(rng::AbstractRNG, intervals)
    lengths = [r - l for (l, r) in intervals]
    v = rand(rng) * sum(lengths)
    acc = 0.0   # (accumulate rather than subtract: bit-identical to the pre-refactor sampler)
    for ((l, r), len) in zip(intervals, lengths)
        v <= acc + len && return l + (v - acc)
        acc += len
    end
    return intervals[end][2]
end

function subtract_interval(intervals, L::Float64, R::Float64)
    out = Tuple{Float64,Float64}[]
    for (a, b) in intervals
        if R <= a || L >= b
            push!(out, (a, b))
        else
            a < L && push!(out, (a, L))
            R < b && push!(out, (R, b))
        end
    end
    return filter!(iv -> iv[2] > iv[1], out)
end
