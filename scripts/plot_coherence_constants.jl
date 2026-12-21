# PRELIMINARY: local constants at θ̂ (noiseless, θ̂ = θ⋆) versus their pointwise coherence bounds, from gen_coherence_constants.jl:
# one figure per (p, q), 2 × 4 panels, colour = u (as plot_kernels_coherence.jl), solid = worst of the sampled dictionaries,
# dashed = coherence bound, against Δ/w⋆ (log y). Lower bounds that are vacuous (≤ 0) are not drawn. A third row with the global
# σ₀…σ₃ (exact sup over X of the worst draw vs `global_bounds`) when results/coherence_sigmas.csv exists (SIGMAS=1 run).
#   julia --project=scripts scripts/plot_coherence_constants.jl  → figures/prelim_coherence_constants_p<p>q<q>.pdf
include("plotting.jl")

mpl = PyPlot.matplotlib
PyPlot.rc("font", size = 9)
tab, meta = load_table(results_path("coherence_constants.csv"))
us = sort(unique(tab.u))
ucolor = Dict(zip(us, ["#7a4fb5", "#1b9e77", "#444444", "#b5651d"][1:length(us)]))
ulabel(u) = u == 0.5 ? L"u=1/2" : latexstring("u=$(Int(u))")
panels = [(:J, L"\|\bm J(\hat{\bm\theta})\|"), (:smin, L"\sigma_{\min}(\bm A(\hat{\bm x}))"), (:cr0, L"c_{r,0}"),
          (:gamma, L"\gamma_r"), (:Hxy, L"\|\bm H_{xy}(\hat{\bm\theta})\|"), (:Dy, L"\|\mathrm{D}\hat{\bm y}(\hat{\bm x})\|"),
          (:lam, L"\lambda_{\min}(\bm H(\hat{\bm\theta}))"), (:lamvp, L"\lambda_{\min}(\bm H_{\mathrm{vp}}(\hat{\bm x}))")]
L2(; kw...) = mpl.lines.Line2D([], []; kw...)
# third row (if results/coherence_sigmas.csv exists, `SIGMAS=1 gen_coherence_constants.jl`): global σ_k, sup over X
const SIG = isfile(results_path("coherence_sigmas.csv")) ? load_table(results_path("coherence_sigmas.csv"))[1] : nothing
spanels = [(Symbol(:s, k), latexstring("\\sigma_$k")) for k in 0:3]
nrows = SIG === nothing ? 2 : 3

for (p, q) in pq_pairs(tab)
    fig, axs = subplots(nrows, 4, figsize = (10, 2.4nrows), sharex = true)
    for (i, (f, title)) in enumerate(SIG === nothing ? panels : [panels; spanels])
        ax = axs[cld(i, 4), mod1(i, 4)]
        T = i > 8 ? SIG : tab
        for u in us
            B = select(T; u, p, q)
            ax.plot(B.Delta_over_w, getproperty(B, f); color = ucolor[u], linewidth = 1.2)
            ax.plot(B.Delta_over_w, getproperty(B, Symbol(f, :_b)); color = ucolor[u], linewidth = 1.2, linestyle = "--")
        end
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()                       # flat panels (q = 1): at least a factor 1.5 in y, so that a 0.5%
        hi / lo < 1.5 && ax.set_ylim(sqrt(lo * hi) / 1.25, sqrt(lo * hi) * 1.25)   # discretization gap is not blown up
        ax.set_title(title, fontsize = 9)
        cld(i, 4) == nrows && ax.set_xlabel(L"\Delta/w^\star")
        ax.tick_params(labelsize = 8)
    end
    axs[1, 1].set_xlim(extrema(tab.Delta_over_w)...)
    fig.tight_layout(rect = (0, 0.07, 1, 1), h_pad = 0.6, w_pad = 0.5)
    fig.legend([[L2(color = ucolor[u], linewidth = 1.5) for u in us]; L2(color = "0.2", linewidth = 1.2);
                L2(color = "0.2", linewidth = 1.2, linestyle = "--")],
               [[ulabel(u) for u in us]; "worst of $(meta["draws"]) dictionaries"; "coherence bound"];
               loc = "lower center", ncol = length(us) + 2, fontsize = 8.5, frameon = false, bbox_to_anchor = (0.5, 0.0))
    save(fig, "prelim_coherence_constants_p$(p)q$(q).pdf")
end
