# Spectral constants σ_k, the unmixing metric ρ and the parametric coherence μ_k
# (Eqs. spectral-norms, rho; Lemma thm:sigmas; Thm. coherence).

"""
    block_norm_sup(P, k; nx = 100)

`maxᵢ sup_{x ∈ X} ‖∂ₖAᵢ(x)‖`, with the sup over `nx` equispaced points of X = [xmin, xmax].
"""
function block_norm_sup(P::PsfProblem, k::Int; nx::Int = 100)
    xs = range(P.xmin, P.xmax, length = nx)
    return maximum(opnorm(block(P, i, x, k)) for x in xs, i in 1:nblocks(P))
end

"""
    spectral_constants(P; nx = 100) -> (σ0, σ1, σ2, σ3)

Upper bounds on σ_k = sup_Ω ‖DᵏA(x)‖ from Lemma thm:sigmas:
σ0 ≤ √p maxᵢ sup‖Aᵢ‖ and σ_k ≤ maxᵢ sup‖∂ₖAᵢ‖ for k ≥ 1.
"""
function spectral_constants(P::PsfProblem; nx::Int = 100)
    b = [block_norm_sup(P, k; nx) for k in 0:3]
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
