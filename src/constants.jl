# Spectral constants σ_k, the unmixing metric ρ and the parametric coherence μ_k
# (Eqs. spectral-norms, rho; Lemma thm:sigmas; Thm. coherence).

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
    rho(S, ystar, dx, dy)

Unmixing metric (Eq. rho) of a displacement (dx, dy) = θ − θ⋆:
`(σ2‖y⋆‖ + σ1)‖dx‖ + σ1‖dy‖`, with `S = spectral_constants(P)`.
"""
rho(S, ystar, dx, dy) = (S.σ2 * norm(ystar) + S.σ1) * norm(dx) + S.σ1 * norm(dy)

"`‖θ⋆‖_ρ = ρ(θ⋆, 0)`, used to normalise distances in the figures."
rho_norm(S, xstar, ystar) = rho(S, ystar, xstar, ystar)

"""
    coherence(K, xs, Δ, t; k, M)

Truncated parametric coherence of the k-th kernel derivative,
`max_{x ∈ xs} Σ_{m=-M}^{M} |⟨∂ᵏg(x, t), ∂ᵏg(x, t − mΔ)⟩|`.

Note: the correlation is evaluated at exactly |m|Δ, whereas ϱ_k in the paper takes a
sup over |δ| ≥ |m|Δ, and the paper sums over all m ∈ ℤ.
"""
function coherence(K, xs, Δ::Real, t::AbstractVector; k::Int, M::Int)
    return maximum(xs) do x
        g = psf(K, x, t; k)
        sum(abs(dot(g, psf(K, x, t .- m * Δ; k))) for m in -M:M)
    end
end
