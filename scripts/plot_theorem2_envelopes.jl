# PRELIMINARY figures for the revised Theorems 1 and 2, from results/theorem2_envelopes_lifted.csv and
# results/theorem1_envelopes.csv (gen_theorem2_envelopes.jl). Per setup (x⋆ position, Δ): one VP figure
# (lifted topology) and one LS figure (ρ topology), rows (p, q), columns noiseless / noisy; a sharpness
# table is printed to stdout.
include("plotting.jl")

mpl = PyPlot.matplotlib
crossing(x, y) = (j = findfirst(v -> !(v > 0), y); j === nothing ? x[end] : j == 1 ? NaN :
                  !isfinite(y[j]) ? x[j-1] : exp(log(x[j-1]) + y[j-1] / (y[j-1] - y[j]) * (log(x[j]) - log(x[j-1]))))
sci(name, v) = isfinite(v) ? (s = split(@sprintf("%.1e", v), "e"); latexstring("\$$name = $(s[1]) \\cdot 10^{$(parse(Int, s[2]))}\$")) : latexstring("\$$name\$: none")

const VP = [(:min_eig, "navy", "-", 2.0, L"\lambda_{\min}(\bm{H}_{\mathrm{vp}})" * " (sampled)"),
            (:weyl, "orange", "--", 2.0, "Weyl envelope of " * L"\bm{H}_{\mathrm{vp}}"),
            (:lemma, "darkgreen", "-.", 2.0, "Lemma 2' (sampled " * L"\|\Delta\bm{H}\|" * ")"),
            (:thm_corr, "lightcoral", ":", 1.8, "Theorem 2' (corrected Thm 1 constants)"),
            (:thm_ref, "firebrick", ":", 2.6, "Theorem 2' (exact first-order residual)")]
const LS = [(:min_eig, "navy", "-", 2.0, L"\lambda_{\min}(\bm{H})" * " (sampled)"),
            (:weyl, "orange", "--", 2.0, "Weyl envelope (sampled)"),
            (:thm_corr, "lightcoral", ":", 1.8, "Theorem 1 (corrected constants)"),
            (:thm_ref, "firebrick", ":", 2.6, "Theorem 1 (exact first-order residual)")]

function figure(tab, curves, xlabel, name, title)
    pairs_, snrs = pq_pairs(tab), sort(unique(tab.snr_db), rev = true)
    fig, axs = subplots(length(pairs_), length(snrs), figsize = (5.5length(snrs), 4.6length(pairs_)), squeeze = false)
    rows = NamedTuple[]
    for (r, (p, q)) in enumerate(pairs_), (c, snr) in enumerate(snrs)
        ax, B = axs[r, c], select(tab; p, q, snr_db = snr)
        ok = B.x .<= 1.0
        for (f, color, ls, lw, _) in curves
            m, s = getproperty(B, Symbol(f, :_mean))[ok], getproperty(B, Symbol(f, :_std))[ok]
            fin = isfinite.(m)
            isinf(snr) ? ax.plot(B.x[ok][fin], m[fin]; color, linestyle = ls, linewidth = lw) :
                         ribbon!(ax, B.x[ok][fin], m[fin], replace(s[fin], NaN => 0.0); color, ls, lw)
        end
        rad = Dict(f => crossing(B.x, getproperty(B, Symbol(f, :_mean))) for (f, _) in curves)
        ax.axvline(rad[:min_eig]; color = "black", linestyle = "--", linewidth = 1.5, label = sci(raw"r_{\mathrm{sc}}", rad[:min_eig]))
        ax.axvline(rad[:thm_ref]; color = "firebrick", linestyle = "-", linewidth = 1.2, label = sci(raw"r_{\mathrm{cert}}", rad[:thm_ref]))
        ax.set_xscale("log"); ax.set_xlim(1e-5, 1.0); ax.set_ylim(0.0, 1.15 * B.lambda_star_mean[1])
        extra = hasproperty(B, :K_star_mean) ? latexstring(",\\ K=$(@sprintf("%.2g", B.K_star_mean[1])),\\ k_{\\mathrm{vp}}=$(@sprintf("%.2g", B.k_vp_mean[1]))") : ""
        ax.set_title(latexstring("p=$p,\\ q=$q,\\ ") * (isinf(snr) ? "noiseless" : latexstring("\\mathrm{SNR}=$(Int(snr))\\,\\mathrm{dB}")) * extra, fontsize = 12)
        r == length(pairs_) && ax.set_xlabel(xlabel, fontsize = 16)
        ax.tick_params(labelsize = 13)
        ax.legend(loc = "lower left", fontsize = 11, framealpha = 0.85)
        push!(rows, (; p, q, snr, r_sc = rad[:min_eig], (Symbol(:gap_, f) => rad[:min_eig] / rad[f] for (f, _) in curves[2:end])...))
    end
    hs = [mpl.lines.Line2D([], []; color, linestyle = ls, linewidth = lw) for (_, color, ls, lw, _) in curves]
    fig.legend(hs, [lab for (_, _, _, _, lab) in curves]; loc = "lower center", ncol = 3, fontsize = 12,
               bbox_to_anchor = (0.5, -0.07), frameon = true)
    fig.suptitle(title, fontsize = 15)
    fig.tight_layout()
    save(fig, name)
    return rows
end

vp, ls = table("theorem2_envelopes_lifted.csv"), table("theorem1_envelopes.csv")
for s in unique(zip(vp.frac, vp.Δ))
    tag = "frac=$(s[1])_Delta=$(s[2])"
    ttl = latexstring("\\text{Normalized kernel } (u=2),\\ x^\\star\\text{ at }$(s[1])\\text{ of }\\Omega,\\ \\Delta=$(s[2])")
    rv = figure(select(vp; frac = s[1], Δ = s[2]), VP,
                L"\bar\rho(\bm{\theta}(\bm{x}),\bar{\bm{\theta}})/\|\bar{\bm{\theta}}\|_{\bar\rho}", "prelim_theorem2_lifted_$(tag).pdf", ttl)
    rl = figure(select(ls; frac = s[1], Δ = s[2]), LS, XLABEL_RHO, "prelim_theorem1_$(tag).pdf", ttl)
    println("\nSetup $tag — gaps = empirical radius / bound radius (1 = sharp)")
    println("| (p,q) | SNR | LS: Weyl / corrected / refined | VP: Weyl / Lemma 2′ / corrected / refined |")
    println("|---|---|---|---|")
    for (a, b) in zip(rl, rv)
        @printf("| (%d,%d) | %s | %.2g / %.2g / %.2g | %.2g / %.2g / %.2g / %.2g |\n", a.p, a.q, isinf(a.snr) ? "noiseless" : "$(Int(a.snr)) dB",
                a.gap_weyl, a.gap_thm_corr, a.gap_thm_ref, b.gap_weyl, b.gap_lemma, b.gap_thm_corr, b.gap_thm_ref)
    end
end
