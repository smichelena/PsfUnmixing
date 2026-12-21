# Levenberg–Marquardt via LeastSquaresOptim (empirical minimizer θ̂; LM option of the iterations study).

# `tols` = (x_tol, f_tol, g_tol) of LeastSquaresOptim (defaults 1e-8); zeros run the full iteration budget
function _lm(f!, g!, θ0, m, iterations; x_tol = 1e-8, f_tol = 1e-8, g_tol = 1e-8)
    prob = LeastSquaresProblem(x = copy(θ0), f! = f!, g! = g!, output_length = m, autodiff = :none)
    return optimize!(prob, LevenbergMarquardt(); iterations, x_tol, f_tol, g_tol).minimizer
end

"""
    lm_ls(P, z, x0, y0; iterations = 1000, x_tol = 1e-8, f_tol = 1e-8, g_tol = 1e-8) -> (x̂, ŷ)

Levenberg–Marquardt on the joint least-squares problem (Eq. lstq); tolerances as in LeastSquaresOptim.
"""
function lm_ls(P::PsfProblem, z, x0, y0; iterations::Int = 1000, tols...)
    p = nblocks(P)
    f!(out, θ) = (out .= residual(P, θ[1:p], θ[(p+1):end], z); out)
    g!(J, θ) = (J .= jacobian(P, θ[1:p], θ[(p+1):end]); J)
    θ = _lm(f!, g!, vcat(x0, y0), length(z), iterations; tols...)
    return θ[1:p], θ[(p+1):end]
end

"""
    lm_vp(P, z, x0; iterations = 1000, x_tol = 1e-8, f_tol = 1e-8, g_tol = 1e-8) -> (x̂, ŷ(x̂))

Levenberg–Marquardt on the projected problem (Eq. projected-lstq), Kaufman Jacobian; tolerances as in LeastSquaresOptim.
"""
function lm_vp(P::PsfProblem, z, x0; iterations::Int = 1000, tols...)
    f!(out, x) = (out .= residual_vp(P, x, z); out)
    g!(J, x) = (J .= jacobian_vp(P, x, z); J)
    x = _lm(f!, g!, x0, length(z), iterations; tols...)
    return x, yhat(P, x, z)
end
