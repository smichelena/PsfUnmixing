using PsfUnmixing, Test, LinearAlgebra, Random
using ForwardDiff
using QuadGK: quadgk

# generic (AD-friendly) reference implementations of A(x), L(θ) and L_vp(x)
Aref(P, x) = reduce(hcat, [[kernel_derivs(P.kernel, x[i], t - c)[1] for t in P.t]
                           for (i, blk) in enumerate(P.locs) for c in blk])
Lref(P, z, θ) = (p = nblocks(P); sum(abs2, z - Aref(P, θ[1:p]) * θ[(p+1):end]) / 2)
Lvp_ref(P, z, x) = (A = Aref(P, x); sum(abs2, z - A * ((A' * A) \ (A' * z))) / 2)

function test_problem(rng; u = 2.0, p = 2, q = 2, N = 200, normalized = false)
    K = normalized ? NormalizedLaplaceKernel(u, 1e-2; scale = 0.1) : UnitSpeedLaplaceKernel(u, 1e-2)
    locs = generate_spike_groups(rng, -0.8, 0.8, 0.1, p, q)
    return PsfProblem(K, collect(range(-1, 1, length = N)), locs, 0.0, arclength(K, 5e-2))
end

@testset "kernels" begin
    for K in (LaplaceKernel(2.0), LaplaceKernel(0.5), UnitSpeedLaplaceKernel(5.0, 1e-3),
              NormalizedLaplaceKernel(2.0, 1e-3), NormalizedLaplaceKernel(0.5, 1e-3; scale = 0.1)), τ in (-0.02, 0.003, 0.05)
        x0 = K isa LaplaceKernel ? 0.01 : 0.2
        for k in 1:3
            ad = ForwardDiff.derivative(x -> kernel_derivs(K, x, τ)[k], x0)
            @test ad ≈ kernel_derivs(K, x0, τ)[k+1] rtol = 1e-10
        end
    end
    # unit speed: ‖∂ₓ g(x, ·)‖_{L²} = 1 for every x
    for u in (0.5, 1.0, 2.0, 5.0), x in (0.0, 0.1, 0.3)
        K = UnitSpeedLaplaceKernel(u, 1e-3)
        w = width(K, x)   # integrate in s = t/w so quadgk resolves the narrow kernel
        @test quadgk(s -> w * kernel_derivs(K, x, w * s)[2]^2, -Inf, 0.0, Inf)[1] ≈ 1 rtol = 1e-6
        @test arclength(K, width(K, x)) ≈ x atol = 1e-12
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
        @test min_separation(locs) ≈ 5e-3
        @test all(-1 .<= reduce(vcat, locs) .<= 1)
    end
end

@testset "model derivatives" begin
    rng = Xoshiro(2)
    for (u, p, q, normalized) in ((2.0, 2, 2, false), (0.5, 3, 1, false), (2.0, 2, 2, true))
        P = test_problem(rng; u, p, q, normalized)
        x = P.xmin .+ (P.xmax - P.xmin) .* rand(rng, p)
        y = 1 .+ 0.3randn(rng, ncoef(P))
        z = dictionary(P, x .+ 0.01) * ones(ncoef(P)) .+ 0.05randn(rng, length(P.t))
        θ = vcat(x, y)

        @test dictionary(P, x) ≈ Aref(P, x)
        @test jacobian(P, x, y) ≈ ForwardDiff.jacobian(θ -> z - Aref(P, θ[1:p]) * θ[(p+1):end], θ)
        @test hessian(P, x, y, z) ≈ ForwardDiff.hessian(θ -> Lref(P, z, θ), θ) rtol = 1e-8
        @test jacobian_vp(P, x, z)' * residual_vp(P, x, z) ≈ ForwardDiff.gradient(x -> Lvp_ref(P, z, x), x) rtol = 1e-7
        @test hessian_vp(P, x, z) ≈ ForwardDiff.hessian(x -> Lvp_ref(P, z, x), x) rtol = 1e-6
        @test coupling_K(P, x, z) >= 1
        S = spectral_constants(P; nx = 20)
        @test S.σ1 >= maximum(opnorm(block(P, i, x[i], 1)) for i in 1:p) * (1 - 1e-9)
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
    rfun(x) = residual_vp(P, x, z)
    jfun(x) = jacobian_vp(P, x, z)
    for tr in (trace_lm, trace_gn, trace_gd)
        L, g = tr(rfun, jfun, x0; maxiters = 50)
        @test length(L) == 51 && L[end] < L[1]
    end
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

@testset "Theorem 2′ draft: bounds lie below the sampled minimum eigenvalue" begin
    rng = Xoshiro(4)
    for normalized in (false, true), (p, q) in ((2, 1), (2, 2))
        P = test_problem(rng; p, q, normalized)
        xs, ys = fill((P.xmin + P.xmax) / 2, p), ones(ncoef(P))
        s = dictionary(P, xs) * ys
        w = 0.05 * norm(s) / sqrt(length(s)) * randn(rng, length(s))
        z = s + w
        εs = collect(logrange(1e-4, 0.3, 8)) .* norm(xs)
        sw = sweep_vp(rng, P, z, xs, εs; trials = 10)
        b = vp_base_point(P, xs, ys, z, w)
        @test b.λvp ≈ sw.λstar
        @test all(sw.lemma .<= sw.λmin .+ 1e-9 * abs(sw.λstar))
        @test vp_certified_envelope(0.0, spectral_constants(P; nx = 11, center = xs, radius = 0.0), b) ≈ b.λvp
        for (i, ε) in enumerate(εs)
            S = spectral_constants(P; nx = 11, center = xs, radius = ε)
            @test vp_certified_envelope(ε, S, b) <= sw.λmin[i]
        end
    end
end

@testset "Theorem 2′ draft (lifted topology): pointwise validity" begin
    rng = Xoshiro(5)
    for normalized in (false, true), (p, q) in ((2, 1), (2, 2))
        P = test_problem(rng; p, q, normalized)
        xs, ys = fill((P.xmin + P.xmax) / 2, p), ones(ncoef(P))
        s = dictionary(P, xs) * ys
        w = 0.05 * norm(s) / sqrt(length(s)) * randn(rng, length(s))
        z = s + w
        S, b = spectral_constants(P; nx = 21), vp_base_point(P, xs, ys, z, w)
        recs = probe_vp(rng, P, z, xs, collect(logrange(1e-4, 0.3, 8)) .* norm(xs); trials = 6)
        for r in recs
            ρ = (S.σ2 * b.yhat_norm + S.σ1) * r.dx + S.σ1 * r.dy
            @test vp_certified_envelope_lifted(ρ, S, b) <= r.λmin
            @test b.λvp - (1 + r.β) * (1 + coupling_beta(P, xs, z)) * r.env_lift <= r.λmin + 1e-9 * abs(b.λvp)
        end
    end
end

@testset "revised Theorem 1 envelope is valid (corrected and exact first-order residual)" begin
    rng = Xoshiro(6)
    for normalized in (false, true), (p, q) in ((2, 1), (2, 2))
        P = test_problem(rng; p, q, normalized)
        xs, ys = fill((P.xmin + P.xmax) / 2, p), ones(ncoef(P))
        s = dictionary(P, xs) * ys
        w = 0.05 * norm(s) / sqrt(length(s)) * randn(rng, length(s))
        z = s + w
        S = spectral_constants(P; nx = 50)
        Jn = opnorm(jacobian(P, xs, ys))
        variants = (theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn),
                    theorem1_coefficients(S, norm(ys), norm(w); Jnorm = Jn, γr = residual_first_order(P, S, xs, ys)))
        Hstar = hessian(P, xs, ys, z)
        θn = rho_norm(S, xs, ys)
        for ε in logrange(1e-3, 0.5, 8) .* θn, _ in 1:5
            x, y = perturb_rho(rng, S, xs, ys, ε)
            ΔH = opnorm(hessian(P, x, y, z) - Hstar)
            for c in variants
                @test ΔH <= c.c1 * ε + c.c2 * ε^2
            end
        end
        @test residual_hessian(P, xs, ys, z - s) + jacobian(P, xs, ys)' * jacobian(P, xs, ys) ≈ Hstar
    end
end
