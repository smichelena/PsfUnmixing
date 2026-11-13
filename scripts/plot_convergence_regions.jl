# Fig. convergence_regions (tsp_convergence_regions.pdf), from results/convergence_regions.csv
# (gen_convergence_regions.jl).
include("plotting.jl")

tab = table("convergence_regions.csv")

# last x at which y ≥ level, log-interpolated towards the first point below it
function last_above(x, y, level)
    j = findfirst(<(level), y)
    j === nothing && return x[end]
    j == 1 && return NaN
    s = (y[j-1] - level) / (y[j-1] - y[j])
    return exp(log(x[j-1]) + s * (log(x[j]) - log(x[j-1])))
end

sci_label(name, v) = (s = split(@sprintf("%.2e", v), "e"); latexstring("\$$name = $(s[1]) \\cdot 10^{$(parse(Int, s[2]))}\$"))

function panel!(ax, B, title)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.2)
    ax.set_title(title, fontsize = 18)
    ax.plot(B.x, B.success_mean; color = "navy", linestyle = "-", linewidth = 2, marker = "s", markersize = 5.5,
            markerfacecolor = "white", markeredgewidth = 1.2, markeredgecolor = "navy", zorder = 6)
    s = replace(B.success_std, NaN => 0.0)
    any(s .> 0) && ax.fill_between(B.x, B.success_mean .- s, B.success_mean .+ s; color = "navy", alpha = 0.12, linewidth = 0, zorder = 3)
    # empirical convergence radius: last ε with success rate 1
    r_conv = last_above(B.x, B.success_mean, 1.0)
    isfinite(r_conv) && ax.axvline(r_conv; color = "tab:cyan", linestyle = "--", linewidth = 1.5, zorder = 4, label = sci_label(raw"r_{\mathrm{conv}}", r_conv))
    # empirical strong-convexity radius: last ε with mean λ_min(H_vp) ≥ 0
    r_sc = last_above(B.x, B.min_eig_mean, 0.0)
    isfinite(r_sc) && ax.axvline(r_sc; color = "black", linestyle = "--", linewidth = 2.5, zorder = 5, label = sci_label(raw"r_{\mathrm{sc}}", r_sc))
    # analytical band of Thm. radii-comparison
    lo, hi = B.radius_lower[1], B.radius_upper[1]
    ax.axvspan(lo, hi; color = "tab:orange", alpha = 0.10, linewidth = 0, zorder = 2)
    ax.axvline(lo; color = "tab:orange", linestyle = "--", linewidth = 2, zorder = 4, label = sci_label(raw"r_{\mathrm{vp}, l}", lo))
    ax.axvline(hi; color = "tab:orange", linestyle = "--", linewidth = 2, zorder = 4, label = sci_label(raw"r_{\mathrm{vp}, u}", hi))
    ax.tick_params(axis = "x", labelsize = 16)
    ax.tick_params(axis = "y", labelsize = 16)
    ax.legend(loc = "lower left", fontsize = 18, frameon = true, framealpha = 0.85)
end

ulabel(u) = u == 0.5 ? "1/2" : string(Int(u))
us = sort(unique(tab.u))
pairs_ = pq_pairs(tab)
ncol = 4
nrow = cld(length(us) * length(pairs_), ncol)
fig, axs = subplots(nrow, ncol, figsize = (22, 5.5nrow), squeeze = false)
panels = [(u, pq) for u in us for pq in pairs_]   # row-major: u = 1/2, 1 on top; u = 2, 5 below
for (k, (u, (p, q))) in enumerate(panels)
    ax = axs[cld(k, ncol), mod1(k, ncol)]
    panel!(ax, select(tab; u, p, q), latexstring("u=$(ulabel(u)),\\; p=$p,\\; q=$q"))
    cld(k, ncol) == nrow && ax.set_xlabel(XLABEL_X, fontsize = 18)
end

mpl = PyPlot.matplotlib
handles = [mpl.lines.Line2D([], []; color = "navy", linestyle = "-", linewidth = 2.5, marker = "s", markersize = 8,
                            markerfacecolor = "white", markeredgecolor = "navy", markeredgewidth = 1.5),
           mpl.lines.Line2D([], []; color = "black", linestyle = "--", linewidth = 2.5),
           mpl.lines.Line2D([], []; color = "tab:cyan", linestyle = "--", linewidth = 2.5),
           mpl.lines.Line2D([], []; color = "tab:orange", linestyle = "--", linewidth = 2.5)]
fig.legend(handles, ["Success rate", L"r_\mathrm{sc}", L"r_\mathrm{conv}", L"r_{\mathrm{vp},l},\ r_{\mathrm{vp},u}"];
           loc = "lower center", ncol = 4, frameon = true, bbox_to_anchor = (0.5, -0.02), fontsize = 18)
fig.subplots_adjust(left = 0.05, right = 0.995, bottom = 0.12, top = 0.92, wspace = 0.20, hspace = 0.25)
save(fig, "tsp_convergence_regions.pdf")
