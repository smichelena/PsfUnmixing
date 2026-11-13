# PRELIMINARY figures for the revised Theorem 2 in the lifted topology, from
# results/theorem2_envelopes_lifted.csv (gen_theorem2_envelopes.jl). One PDF per separation Δ
# (rows (p, q), columns noiseless / noisy), and a sharpness table printed to stdout.
include("plotting.jl")

tab = table("theorem2_envelopes_lifted.csv")
mpl = PyPlot.matplotlib
XLABEL_LIFT = L"\bar\rho(\bm{\theta}(\bm{x}),\bar{\bm{\theta}})/\|\bar{\bm{\theta}}\|_{\bar\rho}"

curves = [(:min_eig, "navy", "-", 2.0, L"\lambda_{\min}(\bm{H}_{\mathrm{vp}})" * " (sampled)"),
          (:weyl, "orange", "--", 2.0, "Weyl envelope of " * L"\bm{H}_{\mathrm{vp}}"),
          (:lemma, "darkgreen", "-.", 2.0, "Lemma 2' (sampled " * L"\|\Delta\bm{H}\|" * ")"),
          (:thm, "firebrick", ":", 2.5, "Theorem 2' (" * L"K" * " from envelope)"),
          (:thm_unif, "lightcoral", ":", 1.5, "Theorem 2' (uniform " * L"K_\Omega" * ")")]

# first sign change (radius), log-interpolated
function crossing(x, y)
    j = findfirst(v -> !(v > 0), y)
    j === nothing && return x[end]
    j == 1 && return NaN
    !isfinite(y[j]) && return x[j-1]
    s = y[j-1] / (y[j-1] - y[j])
    return exp(log(x[j-1]) + s * (log(x[j]) - log(x[j-1])))
end
sci(name, v) = isfinite(v) ? (s = split(@sprintf("%.1e", v), "e"); latexstring("\$$name = $(s[1]) \\cdot 10^{$(parse(Int, s[2]))}\$")) : latexstring("\$$name\$: none")

summary = NamedTuple[]
for Δ in sort(unique(tab.Δ))
    TΔ = select(tab; Δ)
    pairs_, snrs = pq_pairs(TΔ), sort(unique(TΔ.snr_db), rev = true)
    fig, axs = subplots(length(pairs_), length(snrs), figsize = (5.5length(snrs), 4.6length(pairs_)), squeeze = false)
    for (r, (p, q)) in enumerate(pairs_), (c, snr) in enumerate(snrs)
        ax, B = axs[r, c], select(TΔ; p, q, snr_db = snr)
        for (f, color, ls, lw, _) in curves
            m, s = getproperty(B, Symbol(f, :_mean)), getproperty(B, Symbol(f, :_std))
            ok = isfinite.(m)
            isinf(snr) ? ax.plot(B.x[ok], m[ok]; color, linestyle = ls, linewidth = lw) :
                         ribbon!(ax, B.x[ok], m[ok], replace(s[ok], NaN => 0.0); color, ls, lw)
        end
        radii = Dict(f => crossing(B.x, getproperty(B, Symbol(f, :_mean))) for (f, _) in curves)
        ax.axvline(radii[:min_eig]; color = "black", linestyle = "--", linewidth = 1.5, label = sci(raw"\rho_{\mathrm{sc}}", radii[:min_eig]))
        ax.axvline(radii[:thm]; color = "firebrick", linestyle = "-", linewidth = 1.2, label = sci(raw"\rho_{\mathrm{cert}}", radii[:thm]))
        ax.set_xscale("log")
        ax.set_xlim(1e-6, 1.0)
        ax.set_ylim(0.0, 1.15 * B.lambda_star_mean[1])
        ax.set_title(latexstring("p=$p,\\ q=$q,\\ ") * (isinf(snr) ? "noiseless" : latexstring("\\mathrm{SNR}=$(Int(snr))\\,\\mathrm{dB}")) *
                     latexstring(",\\ K(\\bm{x}^\\star)=$(@sprintf("%.2g", B.K_star_mean[1])),\\ \\beta_\\Omega=$(@sprintf("%.2g", B.beta_Omega_mean[1]))"), fontsize = 12)
        r == length(pairs_) && ax.set_xlabel(XLABEL_LIFT, fontsize = 16)
        ax.tick_params(labelsize = 13)
        ax.legend(loc = "lower left", fontsize = 11, framealpha = 0.85)
        push!(summary, (; Δ, p, q, snr, K = B.K_star_mean[1], beta_Omega = B.beta_Omega_mean[1],
                          rho_sc = radii[:min_eig], (Symbol(:gap_, f) => radii[:min_eig] / radii[f] for (f, _) in curves[2:end])...))
    end
    hs = [mpl.lines.Line2D([], []; color, linestyle = ls, linewidth = lw) for (_, color, ls, lw, _) in curves]
    fig.legend(hs, [lab for (_, _, _, _, lab) in curves]; loc = "lower center", ncol = 3, fontsize = 12,
               bbox_to_anchor = (0.5, -0.07), frameon = true)
    fig.suptitle(latexstring("\\text{Unit-energy kernel } (u=2),\\ \\Delta=$(Δ),\\ \\text{lifted topology}"), fontsize = 15)
    fig.tight_layout()
    save(fig, "prelim_theorem2_lifted_Delta=$(Δ).pdf")
end

println("\nSharpness (empirical lifted radius ρ_sc divided by each bound's radius; 1 = sharp):")
println("| Δ | (p,q) | SNR | K(x⋆) | β_Ω | ρ_sc | Weyl | Lemma 2′ | Thm 2′ (K envelope) | Thm 2′ (K_Ω) |")
println("|---|---|---|---|---|---|---|---|---|---|")
for s in summary
    @printf("| %g | (%d,%d) | %s | %.2g | %.2g | %.2g | %.2g | %.2g | %.2g | %.2g |\n", s.Δ, s.p, s.q,
            isinf(s.snr) ? "noiseless" : "$(Int(s.snr)) dB", s.K, s.beta_Omega, s.rho_sc, s.gap_weyl, s.gap_lemma, s.gap_thm, s.gap_thm_unif)
end
