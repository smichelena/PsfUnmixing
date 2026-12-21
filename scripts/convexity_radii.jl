# Shared by gen_coherence_radii.jl and gen_coherence_radii_snr.jl (include after setup.jl and basin_probe.jl): the comb
# dictionary, a window that holds it, and the sampled radius of strong convexity around a centre (x_c, y_c).

"Equispaced comb of p·q spikes at spacing Δ centred at 0, contiguous blocks of q (within-block separation Δ)."
comb(Δ, p, q) = (c = ((1:p*q) .- (p * q + 1) / 2) .* Δ; [collect(c[((i-1)*q+1):(i*q)]) for i in 1:p])

"Half-width L ≥ 1 (a multiple of 0.1) of a window (−L, L) holding the comb of p·q spikes at spacing `Δmax` with `margin` to spare."
comb_halfwidth(p, q, Δmax, margin) = max(1.0, ceil(((p * q - 1) / 2 * Δmax + margin) * 10) / 10)

"Grid on (−L, L) with step `h` (the grid of `sampling_grid` for N = 2L/h + 1; L = 1, h = 1e-4 is N = 20 001)."
comb_grid(L, h) = sampling_grid(round(Int, 2L / h) + 1; window = (-L, L))

"`n` log-spaced distances from a tenth of `r` (a certified radius, below the true one) to `dmax`; from 1e-14 without one."
radius_scan(r, dmax, n) = collect(logrange(isfinite(r) && r > 0 ? min(r / 10, dmax / 10) : 1e-14, dmax, n))

"""
    sampled(rng, P, xc, yc, z, S, a0, method, dists; trials) -> (; r, cens)

Sampled radius of strong convexity around (xc, yc) for the observation z: at each distance ε of `dists` (x units), `trials`
Gaussian and `trials` single-block directions; VP (`method = :vp`) λ_min(H_vp(xc + εd)), LS (`:ls`) λ_min(H(θ)) on the ρ-sphere
of radius R = a0 ε with the budget split τ ~ U(0, 1) between x (τR/a0) and y ((1 − τ)R/σ₁), as `probe`. Stops at the first
distance with a sample λ ≤ 0 (or NaN); `r` = the log-interpolated crossing of the running minimum (`radius`; x units for VP, ρ
units for LS), `cens` = no crossing up to the largest distance.
"""
function sampled(rng, P, xc, yc, z, S, a0, method, dists; trials)
    p, blocks = nblocks(P), blockranges(P)
    ds, λs = Float64[], Float64[]
    for ε in dists
        lo = Inf
        for fam in (:gauss, :block), _ in 1:trials
            if method === :vp
                dx = fam === :gauss ? unit(randn(rng, p)) : (e = zeros(p); e[rand(rng, 1:p)] = rand(rng, (-1.0, 1.0)); e)
                x = xc + ε * dx
                λ = safe(() -> eigmin(Symmetric(schur_x(hessian(P, x, yhat(P, x, z), z), p; reg = 0.0))))
                push!(ds, ε)
            else
                if fam === :gauss
                    dx, dy = unit(randn(rng, p)), unit(randn(rng, length(yc)))
                else
                    i = rand(rng, 1:p); dx = zeros(p); dx[i] = rand(rng, (-1.0, 1.0))
                    dy = zeros(length(yc)); dy[blocks[i]] = randn(rng, length(blocks[i])); dy = unit(dy)
                end
                τ = rand(rng); R = a0 * ε
                λ = safe(() -> eigmin(Symmetric(hessian(P, xc + τ * R / a0 * dx, yc + (1 - τ) * R / S.σ1 * dy, z))))
                push!(ds, R)
            end
            push!(λs, λ); lo = min(lo, λ)
        end
        lo > 0 || break
    end
    return (r = radius(ds, λs), cens = all(>(0), λs))
end

"""
    exact_constants(P, S, x, y, z, rng) -> (k, γ)

The base-point constants of `radii_from_constants` at θ = (x, y) for the observation z, exact: γ_r is the sup
(`gamma_r_sup`; `γ.frob` = `residual_curvature`). `k.rn` = ‖z − A(x)y‖.
"""
function exact_constants(P, S, x, y, z, rng)
    p = nblocks(P)
    A = dictionary(P, x)
    H = hessian(P, x, y, z)
    Hyy, Hyx = H[(p+1):end, (p+1):end], H[(p+1):end, 1:p]
    yn = norm(y)
    γ = gamma_r_sup(P, x, y, rng)
    k = (; yn, rn = norm(z - A * y), a0 = S.σ2 * yn + S.σ1, J = snorm(jacobian(P, x, y)), γr = γ.sup / S.σ1,
         cr0 = local_cr0(P, x, yn), smin = smin_(A), Hxy = snorm(Hyx), Dy = snorm(Symmetric(Hyy) \ Hyx),
         λ = eigmin(Symmetric(H)), λvp = eigmin(Symmetric(schur_x(H, p; reg = 0.0))))
    return k, γ
end

"Base-point constants from the coherence bounds `lb` (`local_bounds`) and the global bounds `Sg`, with ‖ŷ‖ = yn and ‖r̂‖ = rn."
coherence_constants(lb, Sg, yn, rn) = (; yn, rn, a0 = Sg.σ2 * yn + Sg.σ1, J = lb.J_b, γr = lb.gamma_b / Sg.σ1, cr0 = lb.cr0_b,
                                       smin = lb.smin_b, Hxy = lb.Hxy_b, Dy = lb.Dy_b, λ = lb.lam_b, λvp = lb.lamvp_b)
