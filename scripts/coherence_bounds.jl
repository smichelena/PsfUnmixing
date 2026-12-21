# Pointwise coherence bounds (psf_block_forms.md §4, "Local constants of Theorems 1–2 at θ̂" and "Derivations") on the local
# constants at a noiseless base θ̂ = (x1, 1) with every block of the same width x, and on the global σ_k (block norms, sup over
# the widths). Shared by gen_coherence_constants.jl and gen_coherence_radii.jl (include after setup.jl).
#   M_{k,l} = ν_{k,l} + μ_{k,l} ≥ ‖G_{k,l}‖ (Schur test), g_k = ν_{k,k} − μ_{k,k} ≤ λ_min(G_{k,k}) (Gershgorin), with μ the neighbour
#   sum over the atoms actually present (`finite = true`, default): n other atoms, the i-th nearest at distance ≥ ⌈i/2⌉Δ, so
#   μ ≤ Σ_{i=1}^{n} ϱ(⌈i/2⌉Δ) (`neighbor_sum`), n = pq − 1 for whole-support Gram matrices and n = q − 1 for block norms;
#   `finite = false` gives the infinite sum Σ_{m≠0} ϱ(|m|Δ) of the paper's coherence. ϱ from `correlation_tail` (grid shifts),
#   read at ⌊mΔ/h⌋h ≤ mΔ.

const COH_PAIRS = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 3)]

"Tail correlations ϱ_{k,l}(x, x, ·) on the grid shifts of `t` (up to `jmax`) and self pairings ν_{k,l}(x), for `COH_PAIRS`."
function coherence_ingredients(K, x::Real, t; jmax = length(t) ÷ 2)
    tails = Dict(kl => correlation_tail(K, x, x, t; k = kl[1], l = kl[2], jmax) for kl in COH_PAIRS)
    selfp = Dict(kl => abs(dot(psf(K, x, t; k = kl[1]), psf(K, x, t; k = kl[2]))) for kl in COH_PAIRS)
    return (; tails, selfp, selfmin = selfp)
end

"""
    coherence_ingredients(K, xs::AbstractVector, t; jmax)

Two-width version for blocks of widths `xs` (e.g. x̂): ϱ_{k,l} is the entrywise max of `correlation_tail(K, xᵢ, xⱼ, t)` over the
ordered pairs of distinct widths (the Schur test with different widths per block), `selfp` the max and `selfmin` the min of
ν_{k,l}(xᵢ) (upper and lower bounds use them respectively). A single distinct width gives the single-width ingredients.
"""
function coherence_ingredients(K, xs::AbstractVector, t; jmax = length(t) ÷ 2)
    ws = unique(xs)
    length(ws) == 1 && return coherence_ingredients(K, ws[1], t; jmax)
    tails = Dict(kl => reduce((a, b) -> max.(a, b), [correlation_tail(K, a, b, t; k = kl[1], l = kl[2], jmax) for a in ws for b in ws])
                 for kl in COH_PAIRS)
    ν(a, kl) = abs(dot(psf(K, a, t; k = kl[1]), psf(K, a, t; k = kl[2])))
    return (; tails, selfp = Dict(kl => maximum(ν(a, kl) for a in ws) for kl in COH_PAIRS),
            selfmin = Dict(kl => minimum(ν(a, kl) for a in ws) for kl in COH_PAIRS))
end

"""
    coh_mu(ing, kl, Δ, h, n)

Neighbour sum of ϱ_{k,l}(x, x, ·) at minimal separation Δ (grid step `h`): over `n` other atoms (`neighbor_sum`), or the infinite
sum 2 Σ_{m ≥ 1} ϱ(mΔ) for `n = nothing` (truncated at the largest stored shift).
"""
function coh_mu(ing, kl, Δ, h, n)
    ϱ = ing.tails[kl]
    n === nothing || return neighbor_sum(ϱ, h, Δ, n)
    return 2 * sum((ϱ[floor(Int, m * Δ / h)+1] for m in 1:floor(Int, (length(ϱ) - 1) * h / Δ)); init = 0.0)
end
coh_pos(v) = v > 0 ? v : NaN

"""
    local_bounds(ing, p, q, Δ, h; finite = true, Y = √q, ymin = √q, yn = √(pq), ω = nothing)
        -> (; J_b, smin_b, cr0_b, gamma_b, Hxy_b, Dy_b, lam_b, lamvp_b)

Coherence bounds on ‖J(θ̂)‖, σ_min(A(x̂)), c_{r,0}, γ_r (the sup, not divided by σ₁), ‖H_xy‖, ‖Dŷ(x̂)‖, λ_min(H(θ̂)),
λ_min(H_vp(x̂)) at θ̂ = (x̂, ŷ), minimal separation Δ of the whole support; Y = maxᵢ‖ŷᵢ‖, y_min = minᵢ‖ŷᵢ‖, yn = ‖ŷ‖ (defaults:
ŷ = 1). Noiseless (r̂ = 0) by default; with the correlations `ω = noise_constants(P, r̂)` the residual part N_θ̂(r̂) of the
Hessian (a direct sum of arrow matrices with |dᵢ| ≤ Y ω₂ and ‖bᵢ‖ ≤ ω₁, psf_block_forms.md §3) enters:
‖H_xy‖ ≤ Y M₁₀ + ω₁, λ_min(H) ≥ (noiseless bound) − arw(Y ω₂, ω₁), λ_min(H_vp) ≥ y_min² g₁ − Y ω₂ − ‖H_xy‖²/g₀ (H_yy = AᵀA has no
residual part). Vacuous lower bounds (and the bounds that divide by them) are NaN. Neighbour sums over pq − 1 (whole support)
and q − 1 (block norms, c_{r,0}) atoms, or infinite with `finite = false`.
"""
function local_bounds(ing, p, q, Δ, h; finite = true, Y = sqrt(q), ymin = sqrt(q), yn = sqrt(p * q), ω = nothing)
    selfp, selfmin = ing.selfp, ing.selfmin
    nw, nb = finite ? (p * q - 1, q - 1) : (nothing, nothing)
    M = Dict(kl => selfp[kl] + coh_mu(ing, kl, Δ, h, nw) for kl in COH_PAIRS)
    Mb(k) = selfp[(k, k)] + coh_mu(ing, (k, k), Δ, h, nb)
    g00 = selfmin[(0, 0)] - coh_mu(ing, (0, 0), Δ, h, nw)
    g11 = selfmin[(1, 1)] - coh_mu(ing, (1, 1), Δ, h, nw)
    n1, n2 = ω === nothing ? (0.0, 0.0) : (ω.ω1, ω.ω2)
    J = sqrt(eigmax(Symmetric([Y^2*M[(1, 1)] Y*M[(1, 0)]; Y*M[(1, 0)] M[(0, 0)]])))
    γ = maximum(range(0, π / 2, length = 2001)) do φ
        a, b = cos(φ), sin(φ)
        hypot(a^2 * Y^2 * M[(2, 1)] + 2a * b * Y * M[(1, 1)], a^2 * Y * M[(2, 0)] + 2a * b * M[(1, 0)])
    end
    hxy = Y * M[(1, 0)] + n1
    λ = g00 > 0 && g11 > 0 ? eigmin(Symmetric([ymin^2*g11 -Y*M[(1, 0)]; -Y*M[(1, 0)] g00])) - arrow_norm(Y * n2, n1) : NaN
    return (J_b = J, smin_b = sqrt(coh_pos(g00)), cr0_b = yn * sqrt(Mb(2)) + 2sqrt(Mb(1)), gamma_b = γ,
            Hxy_b = hxy, Dy_b = g00 > 0 ? hxy / g00 : NaN, lam_b = coh_pos(λ),
            lamvp_b = g00 > 0 ? coh_pos(ymin^2 * g11 - Y * n2 - hxy^2 / g00) : NaN)
end

"""
    global_bounds(ings, p, q, Δ, h; finite = true) -> (; σ0, σ1, σ2, σ3)

Coherence bounds on the global constants of Lemma thm:sigmas (σ0 = √p maxᵢ sup‖Aᵢ‖, σ_k = maxᵢ sup‖∂ₖAᵢ‖): ‖∂ₖAᵢ(x)‖² ≤
ν_{k,k}(x) + μ_{k,k}(x, x, Δ) with Δ the within-block separation and the q − 1 other atoms of a block (infinite sum with
`finite = false`), maximized over the widths of `ings` (for the normalized kernel the maximum is at the widest atom).
"""
function global_bounds(ings, p, q, Δ, h; finite = true)
    nb = finite ? q - 1 : nothing
    b(k) = maximum(sqrt(ing.selfp[(k, k)] + coh_mu(ing, (k, k), Δ, h, nb)) for ing in ings)
    return (σ0 = sqrt(p) * b(0), σ1 = b(1), σ2 = b(2), σ3 = b(3))
end

# ---- exact local constants that need more than one LAPACK call

# LAPACK's divide-and-conquer SVD (gesdd) can fail to converge on ill-conditioned matrices: fall back to QR iteration
qrsvd(M) = svd(M; alg = LinearAlgebra.QRIteration())
lapack(f, g) = try f() catch e; e isa LAPACKException || rethrow(); g() end
snorm(M) = lapack(() -> opnorm(M), () -> qrsvd(M).S[1])
smin_(M) = lapack(() -> minimum(svdvals(M)), () -> minimum(qrsvd(M).S))
topv(M) = lapack(() -> svd(M).V[:, 1], () -> qrsvd(M).V[:, 1])

"""
    gamma_r_sup(P, x, y, rng; restarts = 4) -> (; sup, frob)

γ_r = sup_{‖u‖=‖v‖=1} ⟨D²r(θ)[u,u], Dr(θ)[v]⟩ at θ = (x, y) by alternating maximization over Lₖ = M_θ(J eₖ): u ← eigenvector of
Σₖ vₖLₖ with largest |λ|, v ← (uᵀLₖu)ₖ normalized (both steps ascend); `restarts` random starts plus the top singular vector of
[vec L₁ … vec Lₙ]. `frob` = the spectral norm of that matrix (`residual_curvature`, an upper bound on the sup, used by `certify`).
"""
function gamma_r_sup(P, x, y, rng; restarts = 4)
    _, A1, A2 = atoms(P, x, Val(2))
    J = jacobian(P, x, y)
    L = [PsfUnmixing._residual_hessian(P, A1, A2, y, J[:, k]) for k in axes(J, 2)]
    F = reduce(hcat, vec.(L))
    starts = [[normalize(randn(rng, length(L))) for _ in 1:restarts]; [topv(F)]]
    best = maximum(starts) do v
        val = 0.0
        for _ in 1:500
            E = eigen(Symmetric(sum(v[k] * L[k] for k in eachindex(L))))
            u = E.vectors[:, argmax(abs.(E.values))]
            g = [dot(u, L[k] * u) for k in eachindex(L)]
            new = norm(g); v = g / new
            abs(new - val) <= 1e-12 * new && return new
            val = new
        end
        val
    end
    return (sup = best, frob = snorm(F))
end
