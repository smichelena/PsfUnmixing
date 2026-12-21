# Analytical bounds of the paper as small pure functions of scalar ingredients.
# Scripts compute the ingredients (σ's, eigenvalues, norms) and call these, so each
# theorem lives in exactly one place.

# ------------------------------------------------ Theorem least-squares-basin (Theorem 1)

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

c_{r,0} at the base point: `‖D²A(x)‖ ynorm + 2‖DA(x)‖`, a bound on ‖D²r(θ)[u,u]‖ at θ = (x, y) with ‖y‖ = `ynorm`, ‖u‖ = 1
(the sups σ2, σ1 of the global c_{r,0} = σ2‖y‖ + 2σ1 replaced by the values at x). `derivative_norm(P, x, k) = ‖D^kA(x)‖`.
"""
local_cr0(P::PsfProblem, x, ynorm) = derivative_norm(P, x, 2) * ynorm + 2derivative_norm(P, x, 1)

"""
    derivative_norm(P, x, k)

`‖D^kA(x)‖` (induced norm of the multilinear map, k ≥ 1). For the block-separable dictionary D^kA(x)[h₁,…,h_k]v =
Σᵢ h₁ᵢ⋯h_kᵢ ∂^kAᵢ(xᵢ)vᵢ, so the norm is maxᵢ‖∂^kAᵢ(xᵢ)‖: Cauchy–Schwarz over the blocks bounds it, h = eᵢ attains it.
"""
derivative_norm(P::PsfProblem, x, k::Int) = maximum(opnorm(block(P, i, x[i], k)) for i in 1:nblocks(P))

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

# ------------------------------------------- DRAFT Theorem 2′ (theorem_two_proposal.md, §5)

"""
    vp_base_point(P, xs, ys, z, w) -> NamedTuple

Quantities at the lifted base point θ̄ = θ(x⋆) = (x⋆, ŷ(x⋆)) (Theorem 2 certificates, scripts/basin_probe.jl):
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

# ------------------------------------------- REVISED Theorem 1 constants (envelope_refining.md)

"""
    residual_curvature(P, x, y) -> γ̃_r

First-order coefficient of the residual-Hessian variation at the base θ = (x, y) in the Euclidean norm:
γ̃_r = sup_{‖Δθ‖=1} ‖M_θ(J(θ)Δθ)‖ = sup_{‖u‖=‖v‖=1} ⟨D²r(θ)[u, u], Dr(θ)[v]⟩, with M_θ = `_residual_hessian` (M_θ(v) = Σₗ vₗ∇²rₗ(θ)). With
L_k = M_θ(J(θ)e_k), ‖Σₖ vₖLₖ‖ ≤ ‖Σₖ vₖLₖ‖_F = ‖[vec(L₁) … vec(Lₙ)] v‖, so the spectral norm of that matrix is returned
(a valid upper bound).
"""
function residual_curvature(P::PsfProblem, x, y)
    J = jacobian(P, x, y)
    _, A1, A2 = atoms(P, x, Val(2))
    L = [_residual_hessian(P, A1, A2, y, J[:, k]) for k in axes(J, 2)]
    return opnorm(reduce(hcat, vec.(L)))
end

"""
    residual_first_order(P, S, x, y) -> γ_r = γ̃_r/σ1

First-order coefficient of the residual-Hessian variation in the unmixing metric ρ = a‖Δx‖ + b‖Δy‖ (a = σ2‖y‖ + σ1 ≥ b = σ1):
‖M_θ(J(θ)Δθ)‖ ≤ γ̃_r‖Δθ‖ ≤ γ̃_r ρ(Δθ)/σ1, since ‖Δθ‖ ≤ ‖Δx‖ + ‖Δy‖ ≤ ρ(Δθ)/min(a, b) (equality for Δθ = (0, Δy)).
γ̃_r = `residual_curvature(P, x, y)`.
"""
residual_first_order(P::PsfProblem, S, x, y) = residual_curvature(P, x, y) / S.σ1

"""
    theorem1_coefficients(S, ynorm, rnorm; Jnorm, γr = nothing) -> (; c1, c2, cr0, cr1, cr2)

REVISED Theorem 1 envelope `‖H(θ) − H(θ̄)‖ ≤ c1 ρ + c2 ρ²` at a base θ̄ = (x̄, ȳ) with residual
norm `rnorm` (= ‖w‖ at θ⋆), with ‖J(θ̄)‖ exact (`Jnorm`) and corrected norm-equivalence constants:
`c_{r,1} = max(σ1‖ȳ‖/(σ2‖ȳ‖+σ1), σ0/σ1)`, `c_{r,2} = max((σ3‖ȳ‖+2σ2)/(σ2‖ȳ‖+σ1), σ2/σ1)`,
`c1 = 2‖J‖ + c_{r,0}c_{r,1} + ‖r̄‖c_{r,2}`, `c2 = 1 + c_{r,1}c_{r,2}` (c_{r,0} = σ2‖ȳ‖ + 2σ1).
With `γr = residual_first_order(P, S, x̄, ȳ)` (= γ̃_r/σ1) the first-order part of T1 is bounded by γr ρ:
`c1 = 2‖J‖ + γr + ‖r̄‖c_{r,2}` and the Taylor remainder adds
`c_{r,0}(σ2‖ȳ‖/(2a²) + σ1/(4ab))` to c2 (‖Δx‖² ≤ ρ²/a², ‖Δx‖‖Δy‖ ≤ ρ²/(4ab)).
With `ω = noise_constants(P, r̄)` (B1, projected noise) the noise term ‖r̄‖c_{r,2} of c1 is replaced by `noise_slope`
(`yinf = maxᵢ‖ȳᵢ‖`). The result also carries that noise term as `cw`. `cr0` defaults to the global σ2‖ȳ‖ + 2σ1; pass
`local_cr0(P, x̄, ‖ȳ‖)` (= ‖D²A(x̄)‖‖ȳ‖ + 2‖DA(x̄)‖, the current statement) for its value at the base point.
"""
function theorem1_coefficients(S, ynorm, rnorm; Jnorm, γr = nothing, ω = nothing, yinf = ynorm, cr0 = S.σ2 * ynorm + 2S.σ1)
    a, b = S.σ2 * ynorm + S.σ1, S.σ1
    cr1 = max(S.σ1 * ynorm / a, S.σ0 / S.σ1)
    cr2 = max((S.σ3 * ynorm + 2S.σ2) / a, S.σ2 / S.σ1)
    cw = ω === nothing ? rnorm * cr2 : noise_slope(ω, yinf, a, b)
    γr === nothing && return (c1 = 2Jnorm + cr0 * cr1 + cw, c2 = 1 + cr1 * cr2, cr0, cr1, cr2, cw)
    return (c1 = 2Jnorm + γr + cw,
            c2 = 1 + cr1 * cr2 + cr0 * (S.σ2 * ynorm / (2a^2) + S.σ1 / (4a * b)), cr0, cr1, cr2, cw)
end

"Spectral norm of the symmetric arrow matrix [d bᵀ; b 0] with ‖b‖ = `b`."
arrow_norm(d, b) = abs(d) / 2 + sqrt(d^2 / 4 + b^2)

"""
    noise_slope(ω, yinf, a, b)

B1: `‖(M_θ − M_θ̄)(v)‖ ≤ noise_slope · ρ(θ, θ̄)` for θ ∈ Ω, with `ω = noise_constants(P, v)`, `yinf = maxᵢ‖ȳᵢ‖` and the metric
weights a (on ‖Δx‖), b (on ‖Δy‖). For PSF unmixing (M_θ − M_θ̄)(v) splits into one arrow matrix per block, with diagonal entry
`d_i = Δy_iᵀ∂²A_i(x_i)ᵀv + ȳ_iᵀ(∂²A_i(x_i) − ∂²A_i(x̄_i))ᵀv`, |d_i| ≤ ω2‖Δy_i‖ + ω3‖ȳ_i‖|Δx_i|, and arm
`(∂A_i(x_i) − ∂A_i(x̄_i))ᵀv` of norm ≤ ω2|Δx_i|. The bound is convex in (‖Δx‖, ‖Δy‖), so its sup on the ρ-unit ball is attained
at ‖Δx‖ = 1/a or ‖Δy‖ = 1/b.
"""
noise_slope(ω, yinf, a, b) = max(arrow_norm(ω.ω3 * yinf / a, ω.ω2 / a), ω.ω2 / b)
