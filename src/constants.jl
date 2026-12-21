# Spectral constants σ_k, projected noise constants ω_k and the tail correlations behind the coherence bounds
# (Eq. spectral-norms; Lemma thm:sigmas).

"""
    block_norm_sup(P, k; nx = 100, center = nothing, radius = nothing)

`maxᵢ sup_x ‖∂ₖAᵢ(x)‖`, with the sup over `nx` equispaced points of X = [xmin, xmax], or, if
`radius` is given, of [centerᵢ − radius, centerᵢ + radius] (the projection of the ball
B(center, radius) on coordinate i).
"""
function block_norm_sup(P::PsfProblem, k::Int; nx::Int = 100, center = nothing, radius = nothing)
    interval(i) = radius === nothing ? range(P.xmin, P.xmax, length = nx) :
                  range(center[i] - radius, center[i] + radius, length = radius == 0 ? 1 : nx)
    return maximum(opnorm(block(P, i, x, k)) for i in 1:nblocks(P) for x in interval(i))
end

"""
    spectral_constants(P; nx = 100, center = nothing, radius = nothing) -> (σ0, σ1, σ2, σ3)

Upper bounds on σ_k = sup ‖DᵏA(x)‖ from Lemma thm:sigmas: σ0 ≤ √p maxᵢ sup‖Aᵢ‖ and
σ_k ≤ maxᵢ sup‖∂ₖAᵢ‖ for k ≥ 1. The sup is over Ω, or over the ball B(center, radius) when
`radius` is given (local constants, see `block_norm_sup`).
"""
function spectral_constants(P::PsfProblem; nx::Int = 100, center = nothing, radius = nothing)
    b = [block_norm_sup(P, k; nx, center, radius) for k in 0:3]
    return (σ0 = sqrt(nblocks(P)) * b[1], σ1 = b[2], σ2 = b[3], σ3 = b[4])
end

"""
    noise_constants(P, v; nx = 100) -> (ω1, ω2, ω3)

Projected noise constants (proposal B1): `ω_k = maxᵢ sup_x ‖∂ₖAᵢ(x)ᵀv‖`, the largest correlation of `v` with the k-th
shape derivatives of one block's atoms, over the same `nx`-point grid of X = [xmin, xmax] as `spectral_constants`.
`ω_k ≤ σ_k‖v‖`; for white noise `ω_k/(σ_k‖v‖)` is of order `√(q/N)`.
"""
function noise_constants(P::PsfProblem, v::AbstractVector; nx::Int = 100)
    xs = range(P.xmin, P.xmax, length = nx)
    ω = [maximum(norm(block(P, i, x, k)' * v) for i in 1:nblocks(P) for x in xs) for k in 1:3]
    return (ω1 = ω[1], ω2 = ω[2], ω3 = ω[3])
end

# -------------------- tail correlations of shifted kernel derivatives (used by scripts/coherence_bounds.jl)

"""
    correlation_tail(K, x, x′, t; k, l, jmax = length(t) ÷ 2) -> ϱ

Tail correlation of shifted kernel derivatives on the grid `t` (spacing h, atoms centred at 0):
`ϱ[j+1] = max_{j ≤ |i| ≤ jmax} |⟨∂ᵏg(x, t), ∂ˡg(x′, t − ih)⟩|`, the sup over shifts |δ| ≥ jh (grid
shifts up to jmax·h). It is nonincreasing, and `ϱ[⌊δ/h⌋ + 1]` bounds every such correlation at
distance ≥ δ. With (k, l) = (0, 0) and x = x′ it is the paper's ϱ₀(x, ·) up to the sup over off-grid
shifts.
"""
function correlation_tail(K, x, x′, t; k::Int, l::Int, jmax::Int = length(t) ÷ 2)
    a, b = psf(K, x, t; k), psf(K, x′, t; k = l)
    N = length(t)
    c = [max(abs(dot(view(a, (j+1):N), view(b, 1:(N-j)))), abs(dot(view(a, 1:(N-j)), view(b, (j+1):N))))
         for j in 0:jmax]
    return reverse!(accumulate(max, reverse!(c)))
end

"""
    neighbor_sum(ϱ, h, Δ, n)

Bound on `Σ_{l≠j} ϱ(|t_l − t_j|)` over the `n` other spikes of a dictionary with minimal separation
Δ: the k-th neighbour on either side is at distance ≥ kΔ, so the sum is at most the sum of the n
largest values of {ϱ(kΔ), ϱ(kΔ) : k ≥ 1}. `ϱ` comes from `correlation_tail` on a grid of spacing `h`;
distances beyond its range are assumed negligible (they contribute ϱ[end]). As n → ∞ this is the
off-diagonal part of the paper's coherence μ(Δ).
"""
function neighbor_sum(ϱ, h, Δ, n::Int)
    val(k) = ϱ[min(floor(Int, k * Δ / h) + 1, length(ϱ))]
    return sum((val(cld(i, 2)) for i in 1:n); init = 0.0)
end
