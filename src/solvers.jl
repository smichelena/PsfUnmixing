# Nonconvex solvers: Levenberg–Marquardt via LeastSquaresOptim (stability and convergence
# experiments), and hand-written LM / Gauss–Newton / gradient descent that record traces of
# the loss and gradient norm (solver-comparison experiment).

function _lm(f!, g!, θ0, m, iterations)
    prob = LeastSquaresProblem(x = copy(θ0), f! = f!, g! = g!, output_length = m, autodiff = :none)
    return optimize!(prob, LevenbergMarquardt(); iterations).minimizer
end

"""
    lm_ls(P, z, x0, y0; iterations = 1000) -> (x̂, ŷ)

Levenberg–Marquardt on the joint least-squares problem (Eq. lstq).
"""
function lm_ls(P::PsfProblem, z, x0, y0; iterations::Int = 1000)
    p = nblocks(P)
    f!(out, θ) = (out .= residual(P, θ[1:p], θ[(p+1):end], z); out)
    g!(J, θ) = (J .= jacobian(P, θ[1:p], θ[(p+1):end]); J)
    θ = _lm(f!, g!, vcat(x0, y0), length(z), iterations)
    return θ[1:p], θ[(p+1):end]
end

"""
    lm_vp(P, z, x0; iterations = 1000) -> (x̂, ŷ(x̂))

Levenberg–Marquardt on the projected problem (Eq. projected-lstq), Kaufman Jacobian.
"""
function lm_vp(P::PsfProblem, z, x0; iterations::Int = 1000)
    f!(out, x) = (out .= residual_vp(P, x, z); out)
    g!(J, x) = (J .= jacobian_vp(P, x, z); J)
    x = _lm(f!, g!, x0, length(z), iterations)
    return x, yhat(P, x, z)
end

# ------------------------------------------------------------------------- traced solvers
#
# Each takes `rfun(θ) -> r` and `jfun(θ) -> J = ∂r/∂θ`, runs exactly `maxiters` iterations
# and returns (loss, gradnorm), vectors of length maxiters + 1 (entry 1 = initial point),
# with loss = ½‖r‖² and gradnorm = ‖Jᵀr‖.

"""
    trace_lm(rfun, jfun, θ0; maxiters, λ0 = 1e-3, ν = 10, λmin = 1e-12, λmax = 1e12)

Levenberg–Marquardt, `(JᵀJ + λI)δ = −Jᵀr`; a step is accepted iff it does not increase the
loss, then λ ← max(λ/ν, λmin), otherwise λ ← min(λν, λmax).
"""
function trace_lm(rfun, jfun, θ0; maxiters::Int, λ0 = 1e-3, ν = 10.0, λmin = 1e-12, λmax = 1e12)
    return _trace_newton(rfun, jfun, θ0, maxiters, true, λ0, ν, λmin, λmax)
end

"""
    trace_gn(rfun, jfun, θ0; maxiters)

Gauss–Newton, `δ = −J⁺r` (least-squares solution of `(JᵀJ)δ = −Jᵀr`), every step accepted.
"""
trace_gn(rfun, jfun, θ0; maxiters::Int) = _trace_newton(rfun, jfun, θ0, maxiters, false, 0.0, 1.0, 0.0, 0.0)

function _trace_newton(rfun, jfun, θ0, maxiters, damped, λ, ν, λmin, λmax)
    θ = copy(θ0)
    r, J = rfun(θ), jfun(θ)
    L = sum(abs2, r) / 2
    losses, grads = fill(NaN, maxiters + 1), fill(NaN, maxiters + 1)
    losses[1], grads[1] = L, norm(J' * r)
    n = length(θ)
    for k in 1:maxiters
        # step = argmin ‖r + Jδ‖² + λ‖δ‖², solved by pivoted QR (robust to rank loss)
        δ = damped ? -([J; sqrt(λ) * I(n)] \ [r; zeros(n)]) : -(J \ r)
        r_trial = rfun(θ .+ δ)
        L_trial = sum(abs2, r_trial) / 2
        if !damped || (isfinite(L_trial) && L_trial <= L)
            θ .+= δ
            r, J, L = r_trial, jfun(θ), L_trial
            damped && (λ = max(λ / ν, λmin))
        else
            λ = min(λ * ν, λmax)
        end
        losses[k+1], grads[k+1] = L, norm(J' * r)
    end
    return losses, grads
end

"""
    trace_gd(rfun, jfun, θ0; maxiters, α0 = 1.0, β = 0.5, c1 = 1e-4, αmin = 1e-12)

Gradient descent with Armijo backtracking (step α0, shrink β, sufficient decrease c1);
if no step ≥ αmin is accepted the iterate is kept.
"""
function trace_gd(rfun, jfun, θ0; maxiters::Int, α0 = 1.0, β = 0.5, c1 = 1e-4, αmin = 1e-12)
    θ = copy(θ0)
    r, J = rfun(θ), jfun(θ)
    L = sum(abs2, r) / 2
    g = J' * r
    losses, grads = fill(NaN, maxiters + 1), fill(NaN, maxiters + 1)
    losses[1], grads[1] = L, norm(g)
    for k in 1:maxiters
        g2 = dot(g, g)
        α = α0
        while isfinite(g2) && g2 > 0 && α >= αmin
            θ_trial = θ .- α .* g
            r_trial = rfun(θ_trial)
            L_trial = sum(abs2, r_trial) / 2
            if isfinite(L_trial) && L_trial <= L - c1 * α * g2
                θ, r, L = θ_trial, r_trial, L_trial
                J = jfun(θ)
                g = J' * r
                break
            end
            α *= β
        end
        losses[k+1], grads[k+1] = L, norm(g)
    end
    return losses, grads
end
