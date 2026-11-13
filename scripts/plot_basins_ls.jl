# Fig. ls-envelopes (tsp_full_envelopes.pdf) and Fig. noisy-envelopes
# (tsp_full_envelopes_noisy.pdf), from results/basins_ls_snr=*.csv (gen_basins_ls.jl).
include("plotting.jl")

clean, noisy = table("basins_ls_snr=Inf.csv"), table("basins_ls_snr=0.0.csv")
# keep x ≤ 1 (the axes stop below 1): far-field values are huge and can make matplotlib drop ribbons
clean, noisy = (map(col -> col[tab.x .<= 1], tab) for tab in (clean, noisy))

# ---- noiseless: 2×2 grid, q varies down the columns, p across
fig, axs = subplots(2, 2, figsize = (10, 10))
for (ax, (p, q)) in zip(vec(axs), pq_pairs(clean))
    B = select(clean; p, q)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.5)
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax.set_title(L"p=%$p,\ q=%$q", fontsize = 20)
    ax.plot(B.x, B.min_eig_mean; color = "navy", linestyle = "-", linewidth = 2)
    ax.plot(B.x, B.lower_env_mean; color = "orange", linestyle = "--", linewidth = 2)
    ax.plot(B.x, B.lower_analytical_mean; color = "firebrick", linestyle = ":", linewidth = 2)
    q == 5 && ax.set_xlabel(XLABEL_RHO, fontsize = 20)
    p == 5 && ax.set_yticks([])
    ax.tick_params(axis = "x", labelsize = 20)
    ax.tick_params(axis = "y", labelsize = 15)
end
fig.subplots_adjust(left = 0.13, right = 0.98, bottom = 0.10, top = 0.95, wspace = 0.15, hspace = 0.17)
save(fig, "tsp_full_envelopes.pdf")

# ---- noisy: one panel per (p, q), noiseless baselines in black
pairs_ = pq_pairs(noisy)
ymax = 1.2 * maximum(vcat([select(clean; p, q).min_eig_mean for (p, q) in pairs_]..., noisy.min_eig_mean))
fig, axs = subplots(1, length(pairs_), figsize = (10, 5))
for (ax, (p, q)) in zip(vec(axs), pairs_)
    B0, B = select(clean; p, q), select(noisy; p, q)
    ax.set_xscale("log")
    ax.set_ylim(0.0, ymax)
    ax.set_xlim(4e-7, 2e-1)
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_title(L"p=%$p,\ q=%$q", fontsize = 20)
    ax.plot(B0.x, B0.min_eig_mean; color = "black", linestyle = "-", linewidth = 2)
    ax.plot(B0.x, B0.lower_env_mean; color = "black", linestyle = "--", linewidth = 2)
    ax.plot(B0.x, B0.lower_analytical_mean; color = "black", linestyle = ":", linewidth = 2)
    ribbon!(ax, B.x, B.min_eig_mean, B.min_eig_std; color = "navy", ls = "-")
    ribbon!(ax, B.x, B.lower_env_mean, B.lower_env_std; color = "orange", ls = "--")
    ribbon!(ax, B.x, B.lower_analytical_mean, B.lower_analytical_std; color = "firebrick", ls = ":")
    ax.set_xlabel(XLABEL_RHO, fontsize = 20)
    p == 5 && ax.set_yticks([])
    ax.tick_params(axis = "x", labelsize = 20)
    ax.tick_params(axis = "y", labelsize = 15)
end
fig.subplots_adjust(left = 0.13, right = 0.98, bottom = 0.10, top = 0.95, wspace = 0.12, hspace = 0.25)
save(fig, "tsp_full_envelopes_noisy.pdf")
