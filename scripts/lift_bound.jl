# Theorem 2′ as a statement in x (theorem_two_proposal.md §4–5): lift envelope E_lift(ε; L), the monotone fixed point for
# L ≥ sup_{B(x⋆,ε)} ‖Dŷ‖, and the certified floor q_x(ε) = λ̄_vp − K(ε)E_lift(ε) on B(x⋆, ε).
# Used through basin_probe.jl (include after setup.jl, before basin_probe.jl).
#
# Block-separable model, global σ_k, ‖y‖_{2,∞} = max_i ‖y_i‖, base θ̄ = θ(x⋆) = (x⋆, ȳ):
#   ‖ΔJ‖  ≤ jε,  j = σ2‖ȳ‖_{2,∞} + σ1(1 + L)
#   GN    ≤ 2‖J̄‖jε + j²ε²
#   T1    ≤ γ̃_r√(1 + L²)ε + c_{r,0}(½σ2‖ȳ‖_{2,∞} + σ1L)ε²,  c_{r,0} = ‖D²A(x⋆)‖‖ȳ‖_{2,∞} + 2‖DA(x⋆)‖ (at the base),
#           γ̃_r = residual_curvature at θ̄
#           (‖Δθ‖ ≤ √(1 + L²)ε along the lift)
#   T2    ≤ (σ3‖ȳ‖_{2,∞} + 2σ2 + σ2L)ε · (‖r̄‖ + σ1‖ȳ‖ε)   [‖r_vp(x)‖ ≤ ‖z − A(x)ȳ‖ by optimality]
#   T2    ≤ n(L)ε + (σ3‖ȳ‖_{2,∞} + 2σ2 + σ2L)(σ1‖ȳ‖ + σ0L)ε²   [B1, `projected = true`: T2 = ΔM(r̄) + ΔM(r_vp(x) − r̄),
#           n(L) = arrow_norm(ω2L + ω3‖ȳ‖_{2,∞}, ω2), ω = noise_constants(P, r̄); ‖r_vp(x) − r̄‖ = ‖A(x)ŷ(x) − Āȳ‖ ≤ (σ1‖ȳ‖ + σ0L)ε];
#           E_lift uses the smaller of the two T2 bounds, `coef` the B1 polynomial
#   L₀ = σ1‖ȳ‖/σ̃ + 2σ1‖r̄‖/σ̃²,  L_{k+1} = min(L_k, (‖H_xy(θ̄)‖ + E_lift(ε; L_k))/σ̃²),  σ̃ = σ_min(A(x⋆)) − σ1ε
#   K(ε) = (1 + β⋆)(1 + (‖H_xy(θ̄)‖ + E_lift)/σ̃²)

"""
    lift_bound(P, S, xs, z, b; projected = true)

Closures of Theorem 2′-x at x⋆ = `xs` for data `z`, with `b = vp_base_point(P, xs, ys, z, w)` and `S = spectral_constants(P)`:
`Elift(ε, L)`, `lipschitz(ε)`, `qx(ε)`, `Kx(ε)`, `coef(L)` (E_lift ≤ B1 ε + B2 ε²), `active(ε, L)` (coefficients of the T2
branch active at ε, E_lift(ε, L) = B1 ε + B2 ε²), `σt(ε)`, plus `βs = β(x⋆)`, the column
`blocks`, `γt = γ̃_r` and the projected noise constants `ω` of r̄ (`projected = true`, B1).
"""
function lift_bound(P, S, xs, z, b; projected = true)
    ȳ = yhat(P, xs, z); βs = coupling_beta(P, xs, z)
    blocks = blockranges(P); yinf = maximum(norm(ȳ[I]) for I in blocks)
    γt = residual_curvature(P, xs, ȳ)
    cr0 = local_cr0(P, xs, yinf)
    σt(ε) = b.smin - S.σ1 * ε
    ω = projected ? noise_constants(P, z - dictionary(P, xs) * ȳ) : nothing
    # GN + T1 coefficients, and the two T2 bounds (plain: ‖r̄‖; B1: projected noise + second-order remainder)
    function parts(L)
        j = S.σ2 * yinf + S.σ1 * (1 + L); m3 = S.σ3 * yinf + 2S.σ2 + S.σ2 * L
        base = (B1 = 2b.J_norm * j + γt * sqrt(1 + L^2), B2 = j^2 + cr0 * (S.σ2 * yinf / 2 + S.σ1 * L))
        plain = (B1 = m3 * b.r_norm, B2 = m3 * S.σ1 * b.yhat_norm)
        proj = ω === nothing ? plain : (B1 = arrow_norm(ω.ω2 * L + ω.ω3 * yinf, ω.ω2), B2 = m3 * (S.σ1 * b.yhat_norm + S.σ0 * L))
        return base, plain, proj
    end
    coef(L) = ((base, _, proj) = parts(L); (B1 = base.B1 + proj.B1, B2 = base.B2 + proj.B2))
    # coefficients of the branch of E_lift active at ε: E_lift(ε, L) = B1 ε + B2 ε² there
    function active(ε, L)
        base, plain, proj = parts(L)
        t = plain.B1 * ε + plain.B2 * ε^2 <= proj.B1 * ε + proj.B2 * ε^2 ? plain : proj
        return (B1 = base.B1 + t.B1, B2 = base.B2 + t.B2)
    end
    function Elift(ε, L)
        base, plain, proj = parts(L)
        return base.B1 * ε + base.B2 * ε^2 + min(plain.B1 * ε + plain.B2 * ε^2, proj.B1 * ε + proj.B2 * ε^2)
    end
    function lipschitz(ε)
        s = σt(ε); s <= 0 && return Inf
        L = S.σ1 * b.yhat_norm / s + 2S.σ1 * b.r_norm / s^2
        for _ in 1:50
            Ln = (b.Hxy_norm + Elift(ε, L)) / s^2
            Ln >= L * (1 - 1e-10) && break
            L = Ln
        end
        return L
    end
    function Kx(ε)
        L = lipschitz(ε); isfinite(L) || return Inf
        return (1 + βs) * (1 + (b.Hxy_norm + Elift(ε, L)) / σt(ε)^2)
    end
    function qx(ε)
        L = lipschitz(ε); isfinite(L) || return -Inf
        return b.λvp - (1 + βs) * (1 + (b.Hxy_norm + Elift(ε, L)) / σt(ε)^2) * Elift(ε, L)
    end
    return (; Elift, lipschitz, qx, Kx, coef, active, σt, βs, blocks, yinf, γt, ω)
end
