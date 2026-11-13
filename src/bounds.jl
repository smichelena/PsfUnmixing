# Analytical bounds of the paper as small pure functions of scalar ingredients.
# Scripts compute the ingredients (σ's, eigenvalues, norms) and call these, so each
# theorem lives in exactly one place.

# ------------------------------------------------ Theorem least-squares-basin (Theorem 1)

"""
    ls_envelope_coefficients(S, ynorm, wnorm; Jnorm, cr0) -> (; c1, c2, cr0, cr1, cr2)

Coefficients of Thm. least-squares-basin, `‖H(θ) − H(θ⋆)‖ ≤ c1 ρ + c2 ρ²`, with
`c1 = 2‖J(θ⋆)‖ + c_{r,0}c_{r,1} + ‖w‖c_{r,2}` and `c2 = 1 + c_{r,1}c_{r,2}`.

The theorem uses the global values `Jnorm = σ1‖y⋆‖ + σ0` and `cr0 = σ2‖y⋆‖ + 2σ1`
(defaults); pass local values evaluated at θ⋆ to tighten them (see `local_cr0`).
"""
function ls_envelope_coefficients(S, ynorm, wnorm;
                                  Jnorm = S.σ1 * ynorm + S.σ0,
                                  cr0 = S.σ2 * ynorm + 2S.σ1)
    cr1 = max(S.σ0 / (S.σ2 * ynorm + S.σ1), 1 / ynorm)
    cr2 = max((S.σ3 * ynorm + 2S.σ2) / (S.σ2 * ynorm + S.σ1), 2S.σ2 / ynorm)
    return (c1 = 2Jnorm + cr0 * cr1 + wnorm * cr2, c2 = 1 + cr1 * cr2, cr0, cr1, cr2)
end

"Analytical Weyl envelope `c1 ρ + c2 ρ²` of Thm. least-squares-basin."
ls_envelope(c, ρ) = c.c1 * ρ + c.c2 * ρ^2

"""
    ls_radius(c, λmin; α = 0)

Radius of α-convexity r_{α,ls} of Thm. least-squares-basin: the positive root of
`c1 ρ + c2 ρ² = λmin − α` (0 if λmin ≤ α).
"""
ls_radius(c, λmin; α = 0) = (sqrt(c.c1^2 + 4c.c2 * max(λmin - α, 0)) - c.c1) / (2c.c2)

"""
    local_cr0(P, x, ynorm)

`maxᵢ (‖∂₂Aᵢ(xᵢ)‖‖y⋆‖ + 2‖∂₁Aᵢ(xᵢ)‖)`: c_{r,0} with the sups over Ω replaced by values at x.
"""
local_cr0(P::PsfProblem, x, ynorm) =
    maximum(opnorm(block(P, i, x[i], 2)) * ynorm + 2opnorm(block(P, i, x[i], 1))
            for i in 1:nblocks(P))

# ------------------------------------------- Lemma projected-envelope and Theorem radii-comparison

"""
    coupling_K(P, x, z)

Pointwise coupling factor from the proof of Lemma thm:projected-envelope,
`K(x) = (1 + ‖∇²_{xy}L(θ(x))‖ ‖∇²_{yy}L(θ(x))⁻¹‖)²`. Since ∇²_{yy}L = AᵀA, the second
factor is σ_min(A(x))⁻² (the Lemma statement writes σ_min(A(x))⁻¹).
"""
function coupling_K(P::PsfProblem, x, z)
    p = nblocks(P)
    H = hessian_lifted(P, x, z)
    smin = minimum(svdvals(dictionary(P, x)))
    return (1 + opnorm(H[1:p, (p+1):end]) / smin^2)^2
end

"`c_vp = (σ2 + σ1²/σ̃min)‖y⋆‖ + σ1` (Eq. rho-lift-bound); σ̃min = min_Ω σ_min(A(x))."
c_vp(S, ynorm, σ̃min) = (S.σ2 + S.σ1^2 / σ̃min) * ynorm + S.σ1

"""
    vp_radius_bounds(r_ls, k_vp, c)

Thm. radii-comparison: `√k_vp r_LS / c ≤ r_vp ≤ k_vp r_LS / c`, with `c = c_vp` in the
paper. Returns `(lower, upper)`.
"""
vp_radius_bounds(r_ls, k_vp, c) = (lower = sqrt(k_vp) * r_ls / c, upper = k_vp * r_ls / c)

"""
    vp_curvature_envelope(ε, S, ynorm, Jnorm, yhat_norm, smax_A, smin_A, wnorm)

Analytical curve shown in Figs. vp-envelopes and varpro-noisy-envelopes (pre-refactor):
the curvature-part envelope `2‖J⋆‖t + t²` with
`t = (σ2‖y⋆‖ + σ1)ε + σ1 ε (σ1‖ŷ(x⋆)‖σ_max(A⋆)/σ_min(A⋆)² + ‖w‖)`, ε = ‖x − x⋆‖.
It contains neither K nor the residual-Hessian term of Lemma thm:projected-envelope.
"""
function vp_curvature_envelope(ε, S, ynorm, Jnorm, yhat_norm, smax_A, smin_A, wnorm)
    lift = S.σ1 * yhat_norm * smax_A / smin_A^2 + wnorm
    t = (S.σ2 * ynorm + S.σ1) * ε + S.σ1 * lift * ε
    return 2Jnorm * t + t^2
end

# ------------------------------------------------------------------- stability corollaries

"""
    ls_stability_bound(S, ynorm, Jtw, α)

Cor. ls-stability: `ρ(θ̂, θ⋆) ≤ (σ2‖y⋆‖ + σ1) ‖J(θ⋆)ᵀw‖ / α`.
"""
ls_stability_bound(S, ynorm, Jtw, α) = (S.σ2 * ynorm + S.σ1) * Jtw / α

"""
    vp_stability_bound(S, ynorm, Jtw_vp, α_vp, σ̃min, wterm)

Lemma vp-stability: with E = ‖J_vp(x⋆)ᵀw‖/α_vp,
`ρ(θ̂_vp, θ⋆) ≤ (σ2‖y⋆‖ + σ1)E + σ1‖w‖/σ̃min + σ1² E ‖y⋆‖/σ̃min`  (wterm = ‖w‖).
"""
function vp_stability_bound(S, ynorm, Jtw_vp, α_vp, σ̃min, wterm)
    E = Jtw_vp / α_vp
    return (S.σ2 * ynorm + S.σ1) * E + S.σ1 * wterm / σ̃min + S.σ1^2 * E * ynorm / σ̃min
end
