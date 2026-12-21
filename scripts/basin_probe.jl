# Probe of one observation z = A(x⋆)y⋆ + w with the current best bound of each method (include after setup.jl and
# lift_bound.jl). Shared by every revision experiment except the kernel and coherence-function scripts.
# Base point: the empirical minimizer θ̂ = (x̂, ŷ(x̂)) (`empirical_minimizer`; `center = :star` in `certify` for the old θ⋆ base).
#   VP: Theorem 2′ in x at x̂ (lift envelope, θ̄ = θ̂); sampled λ_min(H_vp(x)) at x = x̂ + εd, d Gaussian or a single width (±e_i).
#   LS: Theorem 1 at θ̂ (revised constants); sampled λ_min(H(θ)) with the ρ-budget R split uniformly between x and y
#       (t ~ U(0,1): Δx = tR/â d_x, Δy = (1−t)R/σ1 d_y), Gaussian or single-block directions.
#   Both certificates use the correlation constants (B1) of the residual r̂ = z − A(x̂)ŷ at the base.
# Sizes in ρ units relative to ‖θ̂‖_ρ (metric weight â = σ2‖ŷ‖ + σ1): VP â‖x − x̂‖, LS ρ(θ, θ̂).
# Stability (Corollary 1 and its VP analogue, `stability`): distance to the truth, α along the segment [θ̂, θ⋆], bounds.

crossing(x, y) = (j = findfirst(v -> !(v > 0), y); j === nothing ? x[end] : j == 1 ? NaN :
                  !isfinite(y[j]) ? x[j-1] : exp(log(x[j-1]) + y[j-1] / (y[j-1] - y[j]) * (log(x[j]) - log(x[j-1]))))
radius(ds, v) = (o = sortperm(ds); crossing(ds[o], accumulate(min, v[o])))
root(f, scale) = (g = collect(logrange(1e-16, 2.0, 8000)) .* scale; crossing(g, f.(g)))
safe(f) = try f() catch; NaN end
unit(v) = v / norm(v)

# running minimum of vals over samples sorted by s, read off on the grid (start value at s = 0)
function running(s, vals, grid, start)
    o = sortperm(s); out = similar(grid); acc = start; k = 1
    for (g, sg) in enumerate(grid)
        while k <= length(o) && s[o[k]] <= sg
            acc = min(acc, vals[o[k]]); k += 1
        end
        out[g] = acc
    end
    return out
end

"""
    empirical_minimizer(P, z, x0) -> (; x, y, r, grad)

θ̂ = (x̂, ŷ(x̂)): LM on the projected problem from `x0` (x⋆ in the studies), run to machine precision; residual r̂ = z − A(x̂)ŷ and
‖∇L(θ̂)‖ (check).
"""
function empirical_minimizer(P, z, x0)
    x, y = lm_vp(P, z, x0; iterations = 1000, x_tol = 0.0, f_tol = 0.0, g_tol = 0.0)
    r = z - dictionary(P, x) * y
    return (; x, y, r, grad = norm(jacobian(P, x, y)' * r))
end

"""
    certify(P, xs, ys, S, z, w; center = :hat)

Both certificates for one observation z = A(x⋆)y⋆ + w (`xs`, `ys` = ground truth), at the base point (x0, y0) = θ̂
(`center = :hat`, `empirical_minimizer` from x⋆) or θ⋆ (`center = :star`, the previous statement): VP Theorem 2′ in x (`lb`,
base `b`) and LS Theorem 1 (`c0`, `λ0` = λ_min(H(θ0))), with residual `r0` = z − A(x0)y0, a = `a0`, ‖θ0‖_ρ = `θ0n` and the
certified sizes relative to ‖θ0‖_ρ (`vp_cert`, `ls_cert`; NaN without a basin). All constants at the base: c_{r,0} =
‖D²A(x0)‖‖y0‖ + 2‖DA(x0)‖, γ_r, ‖J(θ0)‖, ω_k(r0).
"""
function certify(P, xs, ys, S, z, w; center = :hat)
    center in (:hat, :star) || error("center must be :hat or :star")
    E = center === :hat ? empirical_minimizer(P, z, xs) : (x = xs, y = ys, r = z - dictionary(P, xs) * ys, grad = NaN)
    x0, y0, r0 = E.x, E.y, E.r
    a0 = S.σ2 * norm(y0) + S.σ1; θ0n = a0 * norm(x0) + S.σ1 * norm(y0)
    b = vp_base_point(P, x0, y0, z, r0)
    lb = lift_bound(P, S, x0, z, b)
    λ0 = eigmin(Symmetric(hessian(P, x0, y0, z)))
    c0 = theorem1_coefficients(S, norm(y0), norm(r0); Jnorm = opnorm(jacobian(P, x0, y0)), γr = residual_first_order(P, S, x0, y0),
                               ω = noise_constants(P, r0), yinf = maximum(norm(y0[I]) for I in lb.blocks), cr0 = local_cr0(P, x0, norm(y0)))
    return (; center, x0, y0, r0, grad0 = E.grad, b, lb, λ0, c0, a0, θ0n,
            vp_cert = b.λvp > 0 ? a0 * root(lb.qx, norm(x0)) / θ0n : NaN,
            ls_cert = λ0 > 0 ? ls_radius(c0, λ0) / θ0n : NaN)
end

"""
    stability(P, S, xs, ys, z, w, C; n = 33)

Corollary 1 (LS) and its VP analogue between the base θ0 of `C = certify(…)` and the truth θ⋆ = (`xs`, `ys`), sizes relative
to ‖θ0‖_ρ (metric weight a0): `err` = ρ(θ⋆, θ0), `err_x` = a0‖x⋆ − x0‖; strong-monotonicity constants along the segments,
`alpha_ls` = min λ_min(H) on [θ0, θ⋆], `alpha_vp` = min λ_min(H_vp) on [x0, x⋆] (n points); gradients at the truth
`grad_ls` = ‖∇L(θ⋆)‖ = ‖J(θ⋆)ᵀw‖, `grad_vp` = ‖∇L_vp(x⋆)‖; bounds `stab_ls` = √(a0² + σ1²)‖∇L(θ⋆)‖/α_ls (≥ ρ(θ⋆, θ0), since
ρ ≤ √(a0² + σ1²)‖Δθ‖) and `stab_vp` = a0‖∇L_vp(x⋆)‖/α_vp (≥ a0‖x⋆ − x0‖). Valid whenever α > 0 on the segment, e.g. when θ⋆ lies
in a ball around θ0 where L is strongly convex.
"""
function stability(P, S, xs, ys, z, w, C; n = 33)
    (; x0, y0, a0, θ0n) = C; p = nblocks(P)
    err = (a0 * norm(xs - x0) + S.σ1 * norm(ys - y0)) / θ0n; err_x = a0 * norm(xs - x0) / θ0n
    ts = range(0, 1; length = n)
    α_ls = minimum(t -> safe(() -> eigmin(Symmetric(hessian(P, x0 + t * (xs - x0), y0 + t * (ys - y0), z)))), ts)
    α_vp = minimum(t -> (x = x0 + t * (xs - x0); safe(() -> eigmin(Symmetric(schur_x(hessian(P, x, yhat(P, x, z), z), p))))), ts)
    g_ls = norm(jacobian(P, xs, ys)' * (dictionary(P, xs) * ys - z))
    ȳ = yhat(P, xs, z); g_vp = norm((jacobian(P, xs, ȳ)' * (dictionary(P, xs) * ȳ - z))[1:p])
    return (; err, err_x, alpha_ls = α_ls, alpha_vp = α_vp, grad_ls = g_ls, grad_vp = g_vp,
            stab_ls = α_ls > 0 ? sqrt(a0^2 + S.σ1^2) * g_ls / α_ls / θ0n : Inf, stab_vp = α_vp > 0 ? a0 * g_vp / α_vp / θ0n : Inf)
end

"""
    composition_radii(P, S, C; noise = :b1, coupling = :sharp) -> (; r_vp, r_vp1, r_ls, K, l, l1, k_vp, lfun, c, Kfun, Dyhat)

Certified radii at α = 0 in the paper's form, at the base θ̂ of `C = certify(…)` (absolute units, not relative to ‖θ̂‖_ρ):
  `r_ls`   Theorem 1, ρ units.
  `r_vp`   Theorem 2 by composition, x units: the root of λ_min(H_vp(x̂)) = K(ε) E(ε), with E(ε) = c₁ l(ε) ε + c₂ l(ε)² ε²
           (Theorem 1's envelope at ρ(θ(x), θ̂) ≤ l(ε) ε), l(ε) = â + σ₁ L_y(ε), L_y(ε) = σ₁‖ŷ‖/σ̄ + σ₁‖r̂‖/σ̄², σ̄ = σ̂ − σ₁ε,
           K(ε) = (1 + κ̂)(1 + (‖H_xy‖ + E(ε))/σ̄²), κ̂ = ‖H_xy‖/σ̂² (Lemma 2′, cap ε̄ = ε).
  `r_vp1`  the same root with K ≡ 1 (idealized coupling).
`K`, `l` at r_vp; `l1` = l(r_vp1); `lfun` = ε ↦ l(ε); `k_vp` = λ_min(H_vp(x̂))/λ_min(H(θ̂)); `c` Theorem 1's coefficients.
Noise term of c₁ (`noise`): `:b1` (default, the paper's) Lemma B1, c_w(r̂) from the correlations ω_k(r̂)
(`noise_constants`) and ŷ_∞ = maxᵢ‖ŷᵢ‖ (as `certify`); `:cs` Cauchy–Schwarz ‖r̂‖c_{r,2}. L_y keeps the Cauchy–Schwarz residual term σ₁‖r̂‖/σ̄² in both.
Coupling factor of Lemma 2′ (`coupling`): `:sharp` (default, the paper's) K(ε) = √(1 + ‖Dŷ(x̂)‖²)·√(1 + κ̄(ε)²),
from H_vp = DθᵀH(θ(x))Dθ with Dŷ(x̂) = −H_yy(θ̂)⁻¹H_yx(θ̂) (`Dyhat` = ‖Dŷ(x̂)‖ ≤ κ̂), κ̄(ε) = (‖H_xy‖ + E(ε))/σ̄²; `:product` the older (1 + κ̂)(1 + κ̄(ε)); `:perturbed` the sharp form with
sup_B‖Dŷ‖ ≤ min(κ̄, κ̃), κ̃(ε) = ‖Dŷ(x̂)‖ + √(1 + ‖Dŷ(x̂)‖²) E(ε)/σ̄(ε)² (from H_yy(x)(Dŷ(x) − Dŷ(x̂)) = −(ΔH Dθ(x̂))_y and
H_yy(x) = A(x)ᵀA(x) ≽ σ̄²). `Kfun` = ε ↦ K(ε).
"""
function composition_radii(P, S, C; noise = :b1, coupling = :sharp)
    noise in (:cs, :b1) || error("noise must be :cs or :b1")
    (; x0, y0, r0, a0, b, λ0) = C
    yn, p = norm(y0), length(x0)
    nkw = noise === :b1 ? (ω = noise_constants(P, r0), yinf = maximum(norm(y0[I]) for I in blockranges(P))) : (;)
    H = hessian(P, x0, y0, r0 + dictionary(P, x0) * y0)
    k = (; yn, rn = norm(r0), a0, J = b.J_norm, γr = residual_first_order(P, S, x0, y0), cr0 = local_cr0(P, x0, yn),
         smin = b.smin, Hxy = b.Hxy_norm, Dy = opnorm(H[(p+1):end, (p+1):end] \ H[(p+1):end, 1:p]),   # ‖Dŷ(x̂)‖ = ‖H_yy⁻¹H_yx‖ at θ̂
         λ = λ0, λvp = b.λvp)
    return radii_from_constants(S, k; coupling, scale = norm(x0), nkw)
end

"""
    radii_from_constants(S, k; coupling = :sharp, scale, nkw = (;))

The radii of `composition_radii` from the constants alone: global `S` = (σ0, σ1, σ2, σ3) and the base-point constants
`k = (; yn, rn, a0, J, γr, cr0, smin, Hxy, Dy, λ, λvp)` = ‖ŷ‖, ‖r̂‖, â, ‖J(θ̂)‖, γ_r/σ₁ (as `residual_first_order`), c_{r,0},
σ_min(A(x̂)), ‖H_xy(θ̂)‖, ‖Dŷ(x̂)‖, λ_min(H(θ̂)), λ_min(H_vp(x̂)). Exact constants give `composition_radii`; upper bounds on
J, γr, cr0, Hxy, Dy, σ_k and lower bounds on smin, λ, λvp give smaller radii (the radii are monotone in every constant). The VP
root is searched on `scale`·[1e-16, 2]; `nkw` is passed to `theorem1_coefficients` (Lemma B1 noise term). A NaN constant gives
NaN radii for the method that uses it.
"""
function radii_from_constants(S, k; coupling = :sharp, scale, nkw = (;))
    coupling in (:product, :sharp, :perturbed) || error("coupling must be :product, :sharp or :perturbed")
    (; yn, rn, a0, J, γr, cr0, smin, Hxy, Dy, λ, λvp) = k
    c = theorem1_coefficients(S, yn, rn; Jnorm = J, γr, cr0, nkw...)
    σ̂ = smin; κ̂ = Hxy / σ̂^2
    σ̄(ε) = σ̂ - S.σ1 * ε
    l(ε) = a0 + S.σ1 * (S.σ1 * yn / σ̄(ε) + S.σ1 * rn / σ̄(ε)^2)
    E(ε) = c.c1 * l(ε) * ε + c.c2 * l(ε)^2 * ε^2
    κ̄(ε) = (Hxy + E(ε)) / σ̄(ε)^2
    κ̃(ε) = Dy + sqrt(1 + Dy^2) * E(ε) / σ̄(ε)^2
    K(ε) = coupling === :product ? (1 + κ̂) * (1 + κ̄(ε)) :
           coupling === :sharp ? sqrt(1 + Dy^2) * sqrt(1 + κ̄(ε)^2) : sqrt(1 + Dy^2) * sqrt(1 + min(κ̄(ε), κ̃(ε))^2)
    vproot(kf) = λvp > 0 ? root(ε -> σ̄(ε) <= 0 ? -Inf : λvp - kf(ε) * E(ε), scale) : NaN
    r_vp, r_vp1 = vproot(K), vproot(_ -> 1.0)
    return (; r_vp, r_vp1, r_ls = λ > 0 ? ls_radius(c, λ) : NaN, K = K(r_vp), l = l(r_vp), l1 = l(r_vp1), k_vp = λvp / λ,
            lfun = l, c, Kfun = K, Dyhat = Dy, kbar = κ̄, ktilde = κ̃)
end

"""
    probe(rng, P, xs, ys, S, z, w; vp_rel, ls_rel, trials, grid)

Sampled and certified curves on `grid` (size/‖θ̂‖_ρ, normalized by the base curvature; NaN without a basin), radii and the
stability quantities (`stability`), around the base θ̂ of `certify` (truth `xs`, `ys`, noise `w`). `vp_rel` (‖x − x̂‖/‖x̂‖) and
`ls_rel` (ρ/‖θ̂‖_ρ) are the sampled distances, `trials` per direction family.
"""
function probe(rng, P, xs, ys, S, z, w; vp_rel, ls_rel, trials, grid, progress = nothing)   # progress: one tick! per sample
    p, d = nblocks(P), ncoef(P)
    C = certify(P, xs, ys, S, z, w); (; x0, y0, b, lb, λ0, c0, a0, θ0n) = C
    G = grid .* θ0n
    inΩ(x) = all(P.xmin .<= x .<= P.xmax)
    # ---- VP: Theorem 2′ in x at x̂
    vp = NamedTuple[]
    for εr in vp_rel, fam in (:gauss, :block), _ in 1:trials
        dx = fam == :gauss ? unit(randn(rng, p)) : (e = zeros(p); e[rand(rng, 1:p)] = rand(rng, (-1.0, 1.0)); e)
        ε = εr * norm(x0); x = x0 + ε * dx
        λ = safe(() -> eigmin(Symmetric(schur_x(hessian(P, x, yhat(P, x, z), z), p))))
        push!(vp, (; s = a0 * ε, in = inΩ(x), λ, q = lb.qx(ε))); tick!(progress)
    end
    # ---- LS: Theorem 1 at θ̂, revised constants
    blocks = lb.blocks
    ls = NamedTuple[]
    for εr in ls_rel, fam in (:gauss, :block), _ in 1:trials
        if fam == :gauss
            dx, dy = unit(randn(rng, p)), unit(randn(rng, d))
        else
            i = rand(rng, 1:p); dx = zeros(p); dx[i] = rand(rng, (-1.0, 1.0)); dy = zeros(d); dy[blocks[i]] = randn(rng, length(blocks[i])); dy = unit(dy)
        end
        t = rand(rng); R = εr * θ0n; x = x0 + t * R / a0 * dx
        λ = safe(() -> eigmin(Symmetric(hessian(P, x, y0 + (1 - t) * R / S.σ1 * dy, z))))
        push!(ls, (; s = R, in = inΩ(x), λ, q = λ0 - ls_envelope(c0, R))); tick!(progress)
    end
    col(v, f) = [getproperty(e, f) for e in v]
    nb(λb, c) = λb > 0 ? c ./ λb : fill(NaN, length(c))   # normalized curve; NaN without a basin
    curves = (vp_emp = nb(b.λvp, running(col(vp, :s), col(vp, :λ), G, b.λvp)),
              vp_cert = nb(b.λvp, [lb.qx(g / a0) for g in G]),
              ls_emp = nb(λ0, running(col(ls, :s), col(ls, :λ), G, λ0)),
              ls_cert = nb(λ0, λ0 .- ls_envelope.(Ref(c0), G)))
    viol(v, λb) = count(e -> e.in && isfinite(e.λ) && e.q > e.λ + 1e-9 * abs(λb), v)
    radii = (lambda_vp = b.λvp, lambda_ls = λ0, k_star = b.λvp / λ0, K_star = (1 + lb.βs)^2,
             vp_emp = b.λvp > 0 ? radius(col(vp, :s), col(vp, :λ)) / θ0n : NaN,
             vp_cert = C.vp_cert,
             ls_emp = λ0 > 0 ? radius(col(ls, :s), col(ls, :λ)) / θ0n : NaN,
             ls_cert = C.ls_cert,
             viol_vp = viol(vp, b.λvp), n_vp = count(e -> e.in, vp), viol_ls = viol(ls, λ0), n_ls = count(e -> e.in, ls),
             grad_hat = C.grad0, stability(P, S, xs, ys, z, w, C)...)
    return (; curves, radii)
end
