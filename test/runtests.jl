using PsfUnmixing, Test, LinearAlgebra, Random
using ForwardDiff
using QuadGK: quadgk

# generic (AD-friendly) reference implementations of A(x), L(θ) and L_vp(x)
Aref(P, x) = reduce(hcat, [[kernel_derivs(P.kernel, x[i], t - c)[1] for t in P.t]
                           for (i, blk) in enumerate(P.locs) for c in blk])
Lref(P, z, θ) = (p = nblocks(P); sum(abs2, z - Aref(P, θ[1:p]) * θ[(p+1):end]) / 2)
Lvp_ref(P, z, x) = (A = Aref(P, x); sum(abs2, z - A * ((A' * A) \ (A' * z))) / 2)

# unmixing metric ρ of a displacement (dx, dy) at base y, its value ‖θ‖_ρ, a random point at ρ-distance ε, and the residual
# part of the Hessian M_θ(v) = Σₗ vₗ∇²rₗ(θ) (hessian = JᵀJ + M_θ(r(θ)))
rho(S, y, dx, dy) = (S.σ2 * norm(y) + S.σ1) * norm(dx) + S.σ1 * norm(dy)
rho_norm(S, x, y) = rho(S, y, x, y)
function perturb_rho(rng, S, x, y, ε)
    dx, dy = randn(rng, length(x)), randn(rng, length(y))
    s = ε / rho(S, y, dx, dy)
    return x .+ s .* dx, y .+ s .* dy
end
Mθ(P, x, y, v) = ((_, A1, A2) = atoms(P, x, Val(2)); PsfUnmixing._residual_hessian(P, A1, A2, y, v))

function test_problem(rng; u = 2.0, p = 2, q = 2, N = 200)
    K = NormalizedLaplaceKernel(u, 1e-2; scale = 0.1)
    locs = generate_spike_groups(rng, -0.8, 0.8, 0.1, p, q)
    return PsfProblem(K, collect(range(-1, 1, length = N)), locs, 0.0, arclength(K, 5e-2))
end

@testset "kernels" begin
    for K in (NormalizedLaplaceKernel(2.0, 1e-3), NormalizedLaplaceKernel(5.0, 1e-3), NormalizedLaplaceKernel(0.5, 1e-3; scale = 0.1)),
        τ in (-0.02, 0.003, 0.05)
        x0 = 0.2
        for k in 1:3
            ad = ForwardDiff.derivative(x -> kernel_derivs(K, x, τ)[k], x0)
            @test ad ≈ kernel_derivs(K, x0, τ)[k+1] rtol = 1e-10
        end
    end
    # normalized kernel: unit energy, unit speed, atom ⟂ its own shape derivative
    for u in (0.5, 2.0, 5.0), s in (0.0, 0.4)
        K = NormalizedLaplaceKernel(u, 1e-3)
        w = width(K, s)
        I(f) = quadgk(v -> w * f(kernel_derivs(K, s, w * v)), -Inf, 0.0, Inf)[1]
        @test I(g -> g[1]^2) ≈ 1 rtol = 1e-6
        @test I(g -> g[2]^2) ≈ 1 rtol = 1e-6
        @test abs(I(g -> g[1] * g[2])) < 1e-8
        @test arclength(K, width(K, s)) ≈ s atol = 1e-12
    end
end

@testset "dictionary" begin
    rng = Xoshiro(1)
    for (p, q) in ((2, 1), (5, 5))
        locs = generate_spike_groups(rng, -1, 1, 5e-3, p, q)
        @test length(locs) == p && all(length.(locs) .== q)
        @test minimum(diff(sort(reduce(vcat, locs)))) ≈ 5e-3
        @test all(-1 .<= reduce(vcat, locs) .<= 1)
    end
end

@testset "model derivatives" begin
    rng = Xoshiro(2)
    for (u, p, q) in ((2.0, 2, 2), (0.5, 3, 1), (5.0, 2, 2))
        P = test_problem(rng; u, p, q)
        x = P.xmin .+ (P.xmax - P.xmin) .* rand(rng, p)
        y = 1 .+ 0.3randn(rng, ncoef(P))
        z = dictionary(P, x .+ 0.01) * ones(ncoef(P)) .+ 0.05randn(rng, length(P.t))
        θ = vcat(x, y)

        @test dictionary(P, x) ≈ Aref(P, x)
        @test jacobian(P, x, y) ≈ ForwardDiff.jacobian(θ -> z - Aref(P, θ[1:p]) * θ[(p+1):end], θ)
        @test hessian(P, x, y, z) ≈ ForwardDiff.hessian(θ -> Lref(P, z, θ), θ) rtol = 1e-8
        @test jacobian_vp(P, x, z)' * residual_vp(P, x, z) ≈ ForwardDiff.gradient(x -> Lvp_ref(P, z, x), x) rtol = 1e-7
        @test schur_x(hessian_lifted(P, x, z), p) ≈ ForwardDiff.hessian(x -> Lvp_ref(P, z, x), x) rtol = 1e-6
        S = spectral_constants(P; nx = 20)
        @test S.σ1 >= maximum(opnorm(block(P, i, x[i], 1)) for i in 1:p) * (1 - 1e-9)
    end
end

@testset "fast loss and gradient on atom supports" begin
    rng = MersenneTwister(11)
    for u in (2.0, 1.0, 5.0)
        P = test_problem(rng; u, p = 3, q = 2)
        W = AtomWorkspace(P)
        for _ in 1:3
            x = P.xmin .+ (P.xmax - P.xmin) .* rand(rng, 3); y = randn(rng, 6); z = randn(rng, length(P.t))
            L, g = loss_grad!(W, P, x, y, z)
            @test L ≈ loss(P, x, y, z) rtol = 1e-12
            @test g ≈ jacobian(P, x, y)' * residual(P, x, y, z) rtol = 1e-10
            Lv, gv, ŷ = loss_vp_grad!(W, P, x, z)
            @test Lv ≈ loss_vp(P, x, z) rtol = 1e-10
            @test gv ≈ jacobian_vp(P, x, z)' * residual_vp(P, x, z) rtol = 1e-8
            @test ŷ ≈ yhat(P, x, z) rtol = 1e-8
        end
    end
end

@testset "solvers" begin
    rng = Xoshiro(3)
    P = test_problem(rng; p = 2, q = 2)
    xs, ys = fill((P.xmin + P.xmax) / 2, 2), ones(4)
    z = dictionary(P, xs) * ys
    x0 = xs .+ 0.01
    @test lm_vp(P, z, x0)[1] ≈ xs atol = 1e-6
    @test lm_ls(P, z, x0, yhat(P, x0, z))[1] ≈ xs atol = 1e-6
end

@testset "io" begin
    path = joinpath(mktempdir(), "t.csv")
    rows = [(a = 1, b = 2.5, c = "x"), (a = 2, b = Inf, c = "y")]
    save_table(path, rows; meta = (n = 3, r = 1e-4:0.5:2))
    tab, meta = load_table(path)
    @test tab.a == [1.0, 2.0] && tab.b == [2.5, Inf] && tab.c == ["x", "y"]
    @test meta["n"] == "3"
    @test select(tab; a = 2).c == ["y"]
end

@testset "revised Theorem 1 envelope is valid (corrected and first-order residual γ_r)" begin
    rng = Xoshiro(6)
    for u in (2.0, 5.0), (p, q) in ((2, 1), (2, 2))
        P = test_problem(rng; u, p, q)
        xs, ys = fill((P.xmin + P.xmax) / 2, p), ones(ncoef(P))
        s = dictionary(P, xs) * ys
        w = 0.05 * norm(s) / sqrt(length(s)) * randn(rng, length(s))
        z = s + w
        S = spectral_constants(P; nx = 50)
        Jn = opnorm(jacobian(P, xs, ys))
        variants = (theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn),
                    theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn, γr = residual_first_order(P, S, xs, ys)),
                    theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn, γr = residual_first_order(P, S, xs, ys),
                                          cr0 = local_cr0(P, xs, norm(ys))))
        Hstar = hessian(P, xs, ys, z)
        θn = rho_norm(S, xs, ys)
        for ε in logrange(1e-3, 0.5, 8) .* θn, _ in 1:5
            x, y = perturb_rho(rng, S, xs, ys, ε)
            ΔH = opnorm(hessian(P, x, y, z) - Hstar)
            for c in variants
                @test ΔH <= c.c1 * ε + c.c2 * ε^2
            end
        end
        @test Mθ(P, xs, ys, z - s) + jacobian(P, xs, ys)' * jacobian(P, xs, ys) ≈ Hstar
    end
end

@testset "local c_{r,0} = ‖D²A(x)‖‖y‖ + 2‖DA(x)‖ bounds ‖D²r(θ)[u,u]‖" begin
    rng = Xoshiro(9)
    for u in (2.0, 5.0), (p, q) in ((2, 1), (3, 2))
        P = test_problem(rng; u, p, q)
        x, y = P.xmin .+ rand(rng, p) .* (P.xmax - P.xmin), randn(rng, ncoef(P))
        S = spectral_constants(P; nx = 50)
        c = local_cr0(P, x, norm(y))
        @test c <= S.σ2 * norm(y) + 2S.σ1 + 1e-12
        for k in (1, 2)   # ‖D^kA(x)‖ ≥ value on random directions; equality at h = eᵢ (block max)
            for _ in 1:20
                h, v = normalize(randn(rng, p)), normalize(randn(rng, ncoef(P)))
                Dv = sum(h[i]^k * block(P, i, x[i], k) * v[I] for (i, I) in enumerate(blockranges(P)))
                @test norm(Dv) <= derivative_norm(P, x, k) * (1 + 1e-10)
            end
        end
        # D²r(θ)[u,u] = Σᵢ u₁ᵢ²∂²Aᵢyᵢ + 2u₁ᵢ∂Aᵢu₂ᵢ; ⟨D²r[u,u], v⟩ = uᵀ M_θ(v) u
        for _ in 1:30
            u = normalize(randn(rng, p + ncoef(P))); v = normalize(randn(rng, size(dictionary(P, x), 1)))
            @test abs(dot(u, Mθ(P, x, y, v) * u)) <= c * (1 + 1e-10)
        end
    end
end

@testset "first-order residual constant γ_r = γ̃_r/σ1 bounds ‖M(JΔθ)‖" begin
    rng = Xoshiro(8)
    for u in (2.0, 5.0), (p, q) in ((2, 1), (3, 2))
        P = test_problem(rng; u, p, q)
        xs, ys = fill(P.xmin + 0.4 * (P.xmax - P.xmin), p), 0.5 .+ rand(rng, ncoef(P))
        S = spectral_constants(P; nx = 50)
        J = jacobian(P, xs, ys)
        γt, γ = residual_curvature(P, xs, ys), residual_first_order(P, S, xs, ys)
        @test γ ≈ γt / S.σ1
        for _ in 1:20
            Δ = randn(rng, p + ncoef(P)); Δx, Δy = Δ[1:p], Δ[p+1:end]
            m = opnorm(Mθ(P, xs, ys, J * Δ))
            @test m <= γt * norm(Δ) * (1 + 1e-10)
            @test m <= γ * rho(S, ys, Δx, Δy) * (1 + 1e-10)
        end
    end
end

@testset "projected noise (B1): noise term and Theorem 1 envelope are valid" begin
    rng = Xoshiro(7)
    for u in (2.0, 5.0), (p, q) in ((2, 1), (2, 2), (3, 2))
        P = test_problem(rng; u, p, q)
        xs, ys = fill(P.xmin + 0.3 * (P.xmax - P.xmin), p), 0.5 .+ rand(rng, ncoef(P))
        s = dictionary(P, xs) * ys
        S = spectral_constants(P; nx = 200)
        yinf = maximum(norm(ys[I]) for I in blockranges(P))
        a = S.σ2 * norm(ys) + S.σ1
        for scale in (0.05, 1.0)
            w = scale * norm(s) / sqrt(length(s)) * randn(rng, length(s))
            ω = noise_constants(P, w; nx = 200)
            @test ω.ω1 <= S.σ1 * norm(w) && ω.ω2 <= S.σ2 * norm(w) && ω.ω3 <= S.σ3 * norm(w)
            cw = noise_slope(ω, yinf, a, S.σ1)
            c = theorem1_coefficients(S, norm(ys), norm(w); Jnorm = opnorm(jacobian(P, xs, ys)),
                                      γr = residual_first_order(P, S, xs, ys), ω, yinf)
            @test c.cw ≈ cw && cw <= norm(w) * c.cr2
            ΔM(x, y) = (hessian(P, x, y, s + w) - hessian(P, x, y, s)) - (hessian(P, xs, ys, s + w) - hessian(P, xs, ys, s))
            Hstar = hessian(P, xs, ys, s + w)
            θn = rho_norm(S, xs, ys)
            n = 0
            for ε in logrange(1e-3, 0.5, 8) .* θn, _ in 1:6
                x, y = perturb_rho(rng, S, xs, ys, ε)
                all(P.xmin .<= x .<= P.xmax) || continue
                ρ = rho(S, ys, x - xs, y - ys); n += 1
                @test opnorm(ΔM(x, y)) <= cw * ρ * (1 + 1e-6)
                @test opnorm(hessian(P, x, y, s + w) - Hstar) <= c.c1 * ρ + c.c2 * ρ^2
            end
            @test n >= 20
        end
    end
end

@testset "tail correlations bound every correlation at a larger shift" begin
    t = collect(range(-1, 1, length = 2000)); h = t[2] - t[1]
    for u in (1.0, 2.0, 5.0), (k, l) in ((0, 0), (1, 0), (1, 1), (3, 2))
        K = NormalizedLaplaceKernel(u, 1e-2; scale = sqrt(h)); x = arclength(K, 2e-2)
        ϱ = correlation_tail(K, x, x, t; k, l, jmax = 400)
        @test all(diff(ϱ) .<= 0)
        a, b = psf(K, x, t; k), psf(K, x, t; k = l)
        for j in (1, 5, 20, 100), i in (j, j + 3, 2j)
            c = abs(dot(a, psf(K, x, t .- i * h; k = l)))
            @test c <= ϱ[j+1] * (1 + 1e-12) + 1e-14
        end
    end
end
