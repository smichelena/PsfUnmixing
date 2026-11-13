# Fig. coherence (tsp_coherence.pdf) and Fig. coherence-decay (tsp_coherence_decay.pdf), from
# results/coherence.csv and results/coherence_kernels.csv (gen_coherence.jl).
include("plotting.jl")

tab = table("coherence.csv")
kern = table("coherence_kernels.csv")
mpl = PyPlot.matplotlib

# σ (mean ± std over dictionaries, solid) and √μ (dash-dot) versus Δ
function sigma_mu!(ax, u, k; color, scale = 1.0)
    B = select(tab; u, k)
    ribbon!(ax, B.Delta, scale .* B.sigma_mean, scale .* B.sigma_std; color, lw = 2.5, α = 0.15)
    ax.plot(B.Delta, scale .* sqrt.(B.mu); color, linestyle = "-.", linewidth = 2.5)
end

function panel_labels!(axs)
    for (lab, ax) in zip(["(a)", "(b)", "(c)", "(d)"], [axs[1, 1], axs[1, 2], axs[2, 1], axs[2, 2]])
        ax.text(0.02, 0.96, lab; transform = ax.transAxes, va = "top", ha = "left", fontsize = 16,
                bbox = Dict("facecolor" => "white", "alpha" => 0.7, "edgecolor" => "none"))
    end
end

function ticks!(ax; scilimits, xlocator = false)
    ax.tick_params(axis = "x", labelsize = 18)
    ax.tick_params(axis = "y", labelsize = 16)
    xlocator && ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.ticklabel_format(axis = "y", style = "sci", scilimits = scilimits)
    ax.yaxis.get_offset_text().set_fontsize(16)
end

# ---- Fig. coherence: u = 2, k = 0..3
fig, axs = subplots(2, 2, figsize = (10, 10), constrained_layout = true)
for (ax, k, color) in zip([axs[1, 1], axs[1, 2], axs[2, 1], axs[2, 2]], 0:3, ["tab:blue", "darkorange", "firebrick", "darkgreen"])
    sigma_mu!(ax, 2.0, k; color)
    ax.set_xlabel(L"\Delta", fontsize = 20)
    ticks!(ax; scilimits = (0, 0))
    hs = [mpl.lines.Line2D([], []; color, linestyle = ls, linewidth = 2.5) for ls in ("-", "-.")]
    ax.legend(hs, [latexstring("\\sigma_$k(\\Delta)"), latexstring("\\sqrt{\\mu_$k(\\Delta)}")]; loc = "upper right", fontsize = 18, frameon = true)
end
panel_labels!(axs)
save(fig, "tsp_coherence.pdf")

# ---- Fig. coherence-decay: kernels (top) and σ vs √μ for u = 2, 5 (bottom)
fig, axs = subplots(2, 2, figsize = (10, 10), constrained_layout = true)
for (ax, k, title, colors) in ((axs[1, 1], 0, L"$g_u(x, t)$", ("tab:blue", "tab:cyan")),
                               (axs[1, 2], 1, L"$\frac{\partial}{\partial x} g_u(x, t)$", ("darkorange", "tab:red")))
    ax.plot(kern.t, getproperty(kern, Symbol(:g, k, :_u2)); color = colors[1], linewidth = 2.5, label = L"u=2")
    ax.plot(kern.t, getproperty(kern, Symbol(:g, k, :_u5)); color = colors[2], linewidth = 2.5, label = L"u=5")
    ax.set_title(title, fontsize = 15)
    ax.set_xlabel(L"t", fontsize = 20)
    ax.set_xlim(-T, T)
    ax.legend(loc = "upper right", fontsize = 18, frameon = true)
    ax.tick_params(axis = "x", labelsize = 18)
    ax.tick_params(axis = "y", labelsize = 16)
end
sigma_mu!(axs[2, 1], 2.0, 0; color = "tab:blue", scale = 1e2)
sigma_mu!(axs[2, 1], 5.0, 0; color = "tab:cyan", scale = 1e2)
sigma_mu!(axs[2, 2], 2.0, 1; color = "darkorange")
sigma_mu!(axs[2, 2], 5.0, 1; color = "tab:red")
for ax in (axs[2, 1], axs[2, 2])
    ax.set_xlabel(L"\Delta", fontsize = 20)
    ticks!(ax; scilimits = (2, 2), xlocator = true)
end
panel_labels!(axs)
hs = [mpl.lines.Line2D([], []; color = "black", linestyle = ls, linewidth = 2.5) for ls in ("-", "-.")]
fig.legend(hs, [L"\sigma(\Delta)", L"\sqrt{\mu(\Delta)}"]; loc = "lower center", ncol = 2, frameon = true,
           bbox_to_anchor = (0.5, -0.06), fontsize = 18)
save(fig, "tsp_coherence_decay.pdf")
