# Unit-energy, unit-speed u-Laplace point spread function, built on g(w, t) = exp(-(|t|/w)^u).
#
# `kernel_derivs(K, x, τ)` returns (g, ∂ₓg, ∂ₓ²g, ∂ₓ³g) at offset τ = t - t_ik, where x is
# the kernel's shape parameter. Everything else in the package builds on this one function,
# so adding a new kernel family only requires a new type and a `kernel_derivs` method.

# derivatives of exp(-(|τ|/w)^u) with respect to the width w
@inline function _laplace_derivs(u, w, τ)
    a = abs(τ) / w
    au = a^u
    g = exp(-au)
    c = u * au * g
    g1 = c / w
    g2 = c * (u * au - (u + 1)) / w^2
    g3 = c * ((u^2 + 3u + 2) - (3u^2 + 3u) * au + u^2 * au^2) / w^3
    return (g, g1, g2, g3)
end

"""
    NormalizedLaplaceKernel(u, wmin; scale = 1)

Unit-energy u-Laplace PSF in its own unit-speed coordinate:
`g(s, t) = scale · (κ_u w(s))^{-1/2} exp(-(|t|/w(s))^u)`, `w(s) = wmin exp(2s/√u)`,
`κ_u = 2^{1-1/u} Γ(1/u)/u`. In L²(ℝ): ‖g(s,·)‖ = scale, ‖∂ₛg(s,·)‖ = scale and
⟨g, ∂ₛg⟩ = 0 for every s (an atom is orthogonal to its own shape derivative). On a grid
of spacing h, `scale = √h` makes the sampled atoms and derivatives unit-norm.
"""
struct NormalizedLaplaceKernel
    u::Float64
    wmin::Float64
    scale::Float64
end
NormalizedLaplaceKernel(u::Real, wmin::Real; scale::Real = 1.0) = NormalizedLaplaceKernel(u, wmin, scale)

width(K::NormalizedLaplaceKernel, s) = K.wmin * exp(2s / sqrt(K.u))
arclength(K::NormalizedLaplaceKernel, w) = sqrt(K.u) / 2 * log(w / K.wmin)

@inline function kernel_derivs(K::NormalizedLaplaceKernel, s, τ)
    u = K.u
    c = 2 / sqrt(u)                       # w' = c w, w'' = c² w, w''' = c³ w
    w = K.wmin * exp(c * s)
    κ = 2^(1 - 1 / u) * gamma(1 / u) / u
    a = K.scale / sqrt(κ * w)             # amplitude: a' = -(c/2) a, a'' = (c²/4) a, a''' = -(c³/8) a
    h0, h1, h2, h3 = _laplace_derivs(u, w, τ)
    G0, G1 = h0, c * w * h1
    G2 = c^2 * (w * h1 + w^2 * h2)
    G3 = c^3 * (w * h1 + 3w^2 * h2 + w^3 * h3)
    a1, a2, a3 = -c / 2, c^2 / 4, -c^3 / 8   # (relative to a)
    return a .* (G0, a1 * G0 + G1, a2 * G0 + 2a1 * G1 + G2, a3 * G0 + 3a2 * G1 + 3a1 * G2 + G3)
end

"""
    psf(K, x, t; k = 0)

k-th derivative (k ∈ 0:3) with respect to the shape parameter of the PSF centred at 0,
evaluated at the points `t`.
"""
psf(K, x, t; k::Int = 0) = [kernel_derivs(K, x, τ)[k+1] for τ in t]
