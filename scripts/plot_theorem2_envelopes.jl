# PRELIMINARY figure for the revised Theorem 2, from results/theorem2_envelopes.csv
# (gen_theorem2_envelopes.jl). One PDF per kernel: rows (p, q), columns noiseless / noisy.
include("plotting.jl")

tab = table("theorem2_envelopes.csv")
# keep x ≤ 1 (r_sc ≈ 0.35): far-field values are huge and their ribbons would cover the panels
tab = map(col -> col[tab.x .<= 1], tab)
mpl = PyPlot.matplotlib

curves = [(:min_eig, "navy", "-", 2.0, L"\lambda_{\min}(\bm{H}_{\mathrm{vp}}(\bm{x}))"),
          (:lower_weyl, "orange", "--", 2.0, "Weyl envelope of " * L"\bm{H}_{\mathrm{vp}}"),
          (:lemma, "darkgreen", "-.", 2.0, "Lemma 2' (two-point " * L"K" * ", sampled " * L"\|\Delta\bm{H}\|" * ")"),
          (:analytic_local, "firebrick", ":", 2.5, "Theorem 2' (constants on " * L"B_\varepsilon" * ")"),
          (:analytic_global, "lightcoral", ":", 1.5, "Theorem 2' (global constants)")]

# last x with y ≥ 0 (first sign change), log-interpolated
function crossing(x, y)
    j = findfirst(v -> !(v >= 0), y)
    j === nothing && return x[end]
    j == 1 && return NaN
    !isfinite(y[j]) && return x[j-1]
    s = y[j-1] / (y[j-1] - y[j])
    return exp(log(x[j-1]) + s * (log(x[j]) - log(x[j-1])))
end
sci(name, v) = (s = split(@sprintf("%.1e", v), "e"); latexstring("\$$name = $(s[1]) \\cdot 10^{$(parse(Int, s[2]))}\$"))

for kernel in unique(tab.kernel)
    T_k = select(tab; kernel)
    pairs_, snrs = pq_pairs(T_k), sort(unique(T_k.snr_db), rev = true)
    radii = [crossing(B.x, B.analytic_local_mean) for (p, q) in pairs_ for snr in snrs for B in (select(T_k; p, q, snr_db = snr),)]
    xlo = 10.0^(floor(log10(minimum(filter(isfinite, radii)))) - 1)
    fig, axs = subplots(length(pairs_), length(snrs), figsize = (5.5length(snrs), 4.6length(pairs_)), squeeze = false)
    for (r, (p, q)) in enumerate(pairs_), (c, snr) in enumerate(snrs)
        ax, B = axs[r, c], select(T_k; p, q, snr_db = snr)
        for (f, color, ls, lw, _) in curves
            m, s = getproperty(B, Symbol(f, :_mean)), getproperty(B, Symbol(f, :_std))
            ok = isfinite.(m)
            isinf(snr) ? ax.plot(B.x[ok], m[ok]; color, linestyle = ls, linewidth = lw) :
                         ribbon!(ax, B.x[ok], m[ok], replace(s[ok], NaN => 0.0); color, ls, lw)
        end
        r_sc, r_cert = crossing(B.x, B.min_eig_mean), crossing(B.x, B.analytic_local_mean)
        ax.axvline(r_sc; color = "black", linestyle = "--", linewidth = 1.5, label = sci(raw"r_{\mathrm{sc}}", r_sc))
        ax.axvline(r_cert; color = "firebrick", linestyle = "-", linewidth = 1.2, label = sci(raw"r_{\mathrm{cert}}", r_cert))
        ax.set_xscale("log")
        ax.set_xlim(xlo, 1.0)
        ax.set_ylim(0.0, 1.15 * B.lambda_star_mean[1])
        ax.set_title(latexstring("p=$p,\\ q=$q,\\ ") * (isinf(snr) ? "noiseless" : latexstring("\\mathrm{SNR}=$(Int(snr))\\,\\mathrm{dB}")) *
                     latexstring(",\\ K(\\bm{x}^\\star)=$(@sprintf("%.2g", B.K_star_mean[1]))"), fontsize = 13)
        r == length(pairs_) && ax.set_xlabel(XLABEL_X, fontsize = 16)
        ax.tick_params(labelsize = 13)
        ax.legend(loc = "lower left", fontsize = 11, framealpha = 0.85)
    end
    hs = [mpl.lines.Line2D([], []; color, linestyle = ls, linewidth = lw) for (_, color, ls, lw, _) in curves]
    fig.legend(hs, [lab for (_, _, _, _, lab) in curves]; loc = "lower center", ncol = 3, fontsize = 12,
               bbox_to_anchor = (0.5, -0.07), frameon = true)
    fig.suptitle(kernel == "normalized" ? "Unit-energy, unit-speed u-Laplace kernel (u = 2)" : "Current unit-speed u-Laplace kernel (u = 2)", fontsize = 15)
    fig.tight_layout()
    save(fig, "prelim_theorem2_envelopes_$(kernel).pdf")
end
