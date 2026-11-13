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
    coupling_beta(P, x, z; H = hessian_lifted(P, x, z))

`β(x) = ‖∇²_{xy}L(θ(x))‖ ‖∇²_{yy}L(θ(x))⁻¹‖ = ‖H_xy(θ(x))‖ / σ_min(A(x))²` (∇²_{yy}L = AᵀA).
Pass the lifted Hessian `H` if it is already available.
"""
function coupling_beta(P::PsfProblem, x, z; H = hessian_lifted(P, x, z))
    p = nblocks(P)
    return opnorm(H[1:p, (p+1):end]) / minimum(svdvals(dictionary(P, x)))^2
end

"""
    coupling_K(P, x, z)

Pointwise coupling factor `K(x) = (1 + β(x))²` of Lemma thm:projected-envelope. The two-point
version of the Lemma uses `(1 + β(x))(1 + β(x′)) ≤ max{K(x), K(x′)}`. (The submitted Lemma
writes σ_min(A(x))⁻¹ where ‖∇²_{yy}L⁻¹‖ = σ_min(A(x))⁻².)
"""
coupling_K(P::PsfProblem, x, z) = (1 + coupling_beta(P, x, z))^2

"`c_vp = (σ2 + σ1²/σ̃min)‖y⋆‖ + σ1` (Eq. rho-lift-bound); σ̃min = min_Ω σ_min(A(x))."
c_vp(S, ynorm, σ̃min) = (S.σ2 + S.σ1^2 / σ̃min) * ynorm + S.σ1

"""
    vp_radius_bounds(r_ls, k_vp, c)

Thm. radii-comparison: `√k_vp r_LS / c ≤ r_vp ≤ k_vp r_LS / c`, with `c = c_vp` in the
paper. Returns `(lower, upper)`.
"""
vp_radius_bounds(r_ls, k_vp, c) = (lower = sqrt(k_vp) * r_ls / c, upper = k_vp * r_ls / c)

# ------------------------------------------- DRAFT Theorem 2′ (theorem_two_proposal.md, §5)

"""
    vp_base_point(P, xs, ys, z, w) -> NamedTuple

Quantities at the lifted base point θ̄ = θ(x⋆) = (x⋆, ŷ(x⋆)) used by `vp_certified_envelope`:
λ_min of H_vp(x⋆) and of H(θ̄), ‖ŷ(x⋆)‖, ‖y⋆‖, ‖r(θ̄)‖, ‖w‖, ‖J(θ̄)‖, local c_{r,0},
‖H_xy(θ̄)‖ and σ_min(A(x⋆)).
"""
function vp_base_point(P::PsfProblem, xs, ys, z, w)
    p = nblocks(P)
    A = dictionary(P, xs)
    ŷ = A \ z
    H = hessian(P, xs, ŷ, z)
    return (λvp = eigmin(Symmetric(schur_x(H, p))), λ = eigmin(Symmetric(H)),
            yhat_norm = norm(ŷ), ystar_norm = norm(ys), r_norm = norm(z - A * ŷ), w_norm = norm(w),
            J_norm = opnorm(jacobian(P, xs, ŷ)), cr0 = local_cr0(P, xs, norm(ŷ)),
            Hxy_norm = opnorm(H[1:p, (p+1):end]), smin = minimum(svdvals(A)))
end

"""
    vp_certified_envelope(ε, S, b)

DRAFT Theorem 2′: lower bound on λ_min(H_vp(x)) valid for every ‖x − x⋆‖ ≤ ε, where `S` are
spectral constants valid on B(x⋆, ε) (local or global) and `b = vp_base_point(...)`:

    σ̃ = σ_min(A⋆) − σ1 ε                                  (Weyl; bound on σ_min(A(x)) over B_ε)
    c̄_vp = σ2‖ŷ⋆‖ + σ1 + σ1²‖y⋆‖/σ̃ + 2σ1²‖w‖/σ̃²         (lift constant, §4)
    E = c̄1 ρ + c̄2 ρ²,  ρ = c̄_vp ε                         (Thm 1 at base θ̄)
    K = (1 + ‖H_xy(θ̄)‖/σ_min(A⋆)²)(1 + (‖H_xy(θ̄)‖ + E)/σ̃²)   (two-point Lemma 2′, β bounded on B_ε)
    bound = λ_min(H_vp(x⋆)) − K E

Returns -Inf when σ̃ ≤ 0. With local constants the bound decreases in ε and its zero is the
certified radius (largest fixed point r = ε_vp(r)).
"""
function vp_certified_envelope(ε, S, b)
    σ̃ = b.smin - S.σ1 * ε
    σ̃ <= 0 && return -Inf
    c = ls_envelope_coefficients(S, b.yhat_norm, b.r_norm; Jnorm = b.J_norm, cr0 = b.cr0)
    cvp = S.σ2 * b.yhat_norm + S.σ1 + S.σ1^2 * b.ystar_norm / σ̃ + 2S.σ1^2 * b.w_norm / σ̃^2
    E = ls_envelope(c, cvp * ε)
    K = (1 + b.Hxy_norm / b.smin^2) * (1 + (b.Hxy_norm + E) / σ̃^2)
    return b.λvp - K * E
end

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

"""
    vp_certified_envelope_lifted(ρ, S, b; βΩ = nothing)

DRAFT Theorem 2′ in the lifted topology: lower bound on λ_min(H_vp(x)) for every x with
ρ̄(θ(x), θ̄) ≤ ρ, where ρ̄ is the unmixing metric at the base ȳ = ŷ(x⋆). No lift constant
c_vp is involved. K bounds β over that set through the same envelope, using
‖x − x⋆‖ ≤ ρ/(σ2‖ȳ‖ + σ1) for σ_min(A(x)); pass `βΩ` to use the uniform K_Ω = (1 + βΩ)² instead.
"""
function vp_certified_envelope_lifted(ρ, S, b; βΩ = nothing)
    c = ls_envelope_coefficients(S, b.yhat_norm, b.r_norm; Jnorm = b.J_norm, cr0 = b.cr0)
    E = ls_envelope(c, ρ)
    βΩ === nothing || return b.λvp - (1 + βΩ)^2 * E
    σ̃ = b.smin - S.σ1 * ρ / (S.σ2 * b.yhat_norm + S.σ1)
    σ̃ <= 0 && return -Inf
    K = (1 + b.Hxy_norm / b.smin^2) * (1 + (b.Hxy_norm + E) / σ̃^2)
    return b.λvp - K * E
end

# ------------------------------------------- REVISED Theorem 1 constants (envelope_refining.md)

"""
    residual_first_order(P, S, x, y) -> γ_r

Exact first-order coefficient of the residual-Hessian variation at the base θ = (x, y), in the
unmixing metric ρ = a‖Δx‖ + b‖Δy‖ (a = σ2‖y‖ + σ1, b = σ1): γ_r = sup_{ρ(Δθ) ≤ 1} ‖M_θ(J(θ)Δθ)‖,
with M_θ = `residual_hessian`. The ρ-unit ball is the convex hull of the x- and y-unit balls
(scaled by 1/a and 1/b), so γ_r = max(‖L_x‖/a, ‖L_y‖/b), where ‖L‖ = sup_{‖v‖=1} ‖Σₖ vₖ Lₖ‖ is
bounded above by the spectral norm of [vec(L₁) … vec(Lₙ)] (returned value: a valid upper bound).
"""
function residual_first_order(P::PsfProblem, S, x, y)
    p, d = nblocks(P), ncoef(P)
    J = jacobian(P, x, y)
    _, A1, A2 = atoms(P, x, Val(2))
    L = [_residual_hessian(P, A1, A2, y, J[:, k]) for k in 1:(p+d)]
    nrm(Ls) = opnorm(reduce(hcat, vec.(Ls)))
    a, b = S.σ2 * norm(y) + S.σ1, S.σ1
    return max(nrm(L[1:p]) / a, nrm(L[(p+1):end]) / b)
end

"""
    theorem1_coefficients(S, ynorm, rnorm; Jnorm, γr = nothing) -> (; c1, c2, cr0, cr1, cr2)

REVISED Theorem 1 envelope `‖H(θ) − H(θ̄)‖ ≤ c1 ρ + c2 ρ²` at a base θ̄ = (x̄, ȳ) with residual
norm `rnorm` (= ‖w‖ at θ⋆), with ‖J(θ̄)‖ exact (`Jnorm`) and corrected norm-equivalence constants:
`c_{r,1} = max(σ1‖ȳ‖/(σ2‖ȳ‖+σ1), σ0/σ1)`, `c_{r,2} = max((σ3‖ȳ‖+2σ2)/(σ2‖ȳ‖+σ1), σ2/σ1)`,
`c1 = 2‖J‖ + c_{r,0}c_{r,1} + ‖r̄‖c_{r,2}`, `c2 = 1 + c_{r,1}c_{r,2}` (c_{r,0} = σ2‖ȳ‖ + 2σ1).
With `γr` (see `residual_first_order`) the first-order part of T1 is exact:
`c1 = 2‖J‖ + γr + ‖r̄‖c_{r,2}` and the Taylor remainder adds
`c_{r,0}(σ2‖ȳ‖/(2a²) + σ1/(4ab))` to c2 (‖Δx‖² ≤ ρ²/a², ‖Δx‖‖Δy‖ ≤ ρ²/(4ab)).
"""
function theorem1_coefficients(S, ynorm, rnorm; Jnorm, γr = nothing)
    a, b = S.σ2 * ynorm + S.σ1, S.σ1
    cr0 = S.σ2 * ynorm + 2S.σ1
    cr1 = max(S.σ1 * ynorm / a, S.σ0 / S.σ1)
    cr2 = max((S.σ3 * ynorm + 2S.σ2) / a, S.σ2 / S.σ1)
    γr === nothing && return (c1 = 2Jnorm + cr0 * cr1 + rnorm * cr2, c2 = 1 + cr1 * cr2, cr0, cr1, cr2)
    return (c1 = 2Jnorm + γr + rnorm * cr2,
            c2 = 1 + cr1 * cr2 + cr0 * (S.σ2 * ynorm / (2a^2) + S.σ1 / (4a * b)), cr0, cr1, cr2)
end

"""
    vp_certified_envelope_lifted(ρ, S, b, c)

As `vp_certified_envelope_lifted(ρ, S, b)` but with explicit Theorem 1 coefficients `c = (c1, c2)`
at the base θ̄ (e.g. from `theorem1_coefficients`).
"""
function vp_certified_envelope_lifted(ρ, S, b, c)
    E = c.c1 * ρ + c.c2 * ρ^2
    σ̃ = b.smin - S.σ1 * ρ / (S.σ2 * b.yhat_norm + S.σ1)
    σ̃ <= 0 && return -Inf
    return b.λvp - (1 + b.Hxy_norm / b.smin^2) * (1 + (b.Hxy_norm + E) / σ̃^2) * E
end
