# Fig. vp-envelopes (tsp_var_pro_envelopes.pdf) and Fig. varpro-noisy-envelopes
# (tsp_var_pro_envelopes_noisy.pdf), from results/basins_vp_snr=*.csv (gen_basins_vp.jl).
include("plotting.jl")

clean, noisy = table("basins_vp_snr=Inf.csv"), table("basins_vp_snr=0.0.csv")
# keep x ≤ 1 (the axes stop at 0.15): far-field values reach 1e20 and make matplotlib drop ribbons
clean, noisy = (map(col -> col[tab.x .<= 1], tab) for tab in (clean, noisy))

# (column, colour, line style) of each curve
curves = [(:min_eig, "navy", "-"),            # λ_min(H_vp)
          (:lower_vp, "orange", "--"),        # λ_min(H_vp(x⋆)) − Weyl envelope of H_vp
          (:lower_lift, "darkgreen", "-."),   # λ_min(H_vp(x⋆)) − ‖H(θ(x)) − H(θ(x⋆))‖
          (:lower_analytical, "firebrick", ":")]
mean_(B, c) = getproperty(B, Symbol(c, :_mean))
std_(B, c) = getproperty(B, Symbol(c, :_std))

function style!(ax, p, q, ytop; xlabel)
    ax.set_xscale("log")
    ax.set_ylim(0.0, ytop)
    ax.set_xlim(1e-3, 1.5e-1)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1e0])
    ax.set_title(L"p=%$p,\ q=%$q", fontsize = 20)
    xlabel && ax.set_xlabel(XLABEL_X, fontsize = 20)
    ax.tick_params(axis = "x", labelsize = 20)
    ax.tick_params(axis = "y", labelsize = 15)
    ax.ticklabel_format(axis = "y", style = "sci", scilimits = (0, 0))
    ax.yaxis.get_offset_text().set_fontsize(16)
end

# ---- noiseless: 2×2 grid
fig, axs = subplots(2, 2, figsize = (10, 10))
for (ax, (p, q)) in zip(vec(axs), pq_pairs(clean))
    B = select(clean; p, q)
    for (c, color, ls) in curves
        ax.plot(B.x, mean_(B, c); color, linestyle = ls, linewidth = 2)
    end
    style!(ax, p, q, q == 1 ? 200.0 : 1700.0; xlabel = q == 5)
    p == 5 && ax.set_yticks([])
end
fig.subplots_adjust(left = 0.13, right = 0.98, bottom = 0.10, top = 0.95, wspace = 0.15, hspace = 0.17)
save(fig, "tsp_var_pro_envelopes.pdf")

# ---- noisy: one panel per (p, q), noiseless baselines in black
pairs_ = pq_pairs(noisy)
fig, axs = subplots(1, length(pairs_), figsize = (10, 5))
for (ax, (p, q)) in zip(vec(axs), pairs_)
    B0, B = select(clean; p, q), select(noisy; p, q)
    for (c, color, ls) in curves
        ax.plot(B0.x, mean_(B0, c); color = "black", linestyle = ls, linewidth = 2)
        ribbon!(ax, B.x, mean_(B, c), std_(B, c); color, ls)
    end
    style!(ax, p, q, q == 1 ? 200.0 : 1400.0; xlabel = true)
end
fig.subplots_adjust(left = 0.13, right = 0.98, bottom = 0.10, top = 0.95, wspace = 0.15, hspace = 0.25)
save(fig, "tsp_var_pro_envelopes_noisy.pdf")
