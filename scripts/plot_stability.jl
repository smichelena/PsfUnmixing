# Fig. stability (tsp_stability.pdf), from results/stability.csv (gen_stability.jl).
# All quantities are squared and normalised by ‖θ⋆‖_ρ².
include("plotting.jl")

tab = table("stability.csv")

fig = PyPlot.figure(figsize = (10, 8))
ax = fig.add_subplot(1, 1, 1)
curves = Dict()
for (p, q) in pq_pairs(tab)
    B = select(tab; p, q)
    nf2 = B.rho_norm .^ 2
    for (key, col, ls) in ((:bound_ls, :bound2_ls_mean, "--"), (:bound_vp, :bound2_vp_mean, ":"),
                           (:err_ls, :rho2_ls_mean, "-"), (:err_vp, :rho2_vp_mean, "-"))
        y = getproperty(B, col) ./ nf2
        ax.plot(B.snr_db, y; linewidth = 2, linestyle = ls)
        curves[(p, q, key)] = (B.snr_db, y)
    end
end
ax.set_xlabel(L"\mathrm{SNR\ (dB)}", fontsize = 20)
ax.set_ylabel(L"\rho(\hat{\bm{\theta}}, \bm{\theta}^\star)^2/ \|\bm{\theta}^\star\|_\rho^2", fontsize = 20)
ax.set_yscale("log")
ax.tick_params(axis = "x", labelsize = 20)
ax.tick_params(axis = "y", labelsize = 15)

# annotate a curve with an arrow from the point nearest to SNR = x0
function annotate!(key, txt; x0, dx, ymult, rad)
    snr, y = curves[key]
    i = argmin(abs.(snr .- x0))
    ax.annotate(txt, xy = (snr[i], y[i]), xytext = (snr[i] + dx, y[i] * ymult), textcoords = "data", fontsize = 18,
                arrowprops = Dict("arrowstyle" => "->", "lw" => 1.2, "shrinkA" => 0, "shrinkB" => 0,
                                  "connectionstyle" => "arc3,rad=$rad"))
end
annotate!((5, 5, :bound_ls), L"\text{LS Stability bound} \ (p=5,q=5)"; x0 = 2, dx = 3, ymult = 10.2, rad = 0.10)
annotate!((5, 5, :bound_vp), L"\text{VP stability bound} \ (p=5,q=5)"; x0 = 5, dx = -7, ymult = 30.5, rad = 0.10)
annotate!((5, 5, :err_ls), L"\text{LS recovery error}  \ (p=5,q=5)"; x0 = 10, dx = -4, ymult = 0.04, rad = 0.15)
annotate!((5, 5, :err_vp), L"\text{VP recovery error}  \ (p=5,q=5)"; x0 = 2, dx = -7, ymult = 0.03, rad = -0.15)
annotate!((2, 1, :bound_ls), L"\text{LS stability bound} \ (p=2,q=1)"; x0 = 5, dx = -8, ymult = 0.1, rad = 0.10)
annotate!((2, 1, :bound_vp), L"\text{VP stability bound} \ (p=2,q=1)"; x0 = 13, dx = -7, ymult = 30.5, rad = -0.15)
annotate!((2, 1, :err_ls), L"\text{LS recovery error}  \ (p=2,q=1)"; x0 = -8, dx = -3, ymult = 0.03, rad = -0.15)
annotate!((2, 1, :err_vp), L"\text{VP recovery error}  \ (p=2,q=1)"; x0 = -6, dx = -3, ymult = 30.2, rad = -0.15)

PyPlot.tight_layout()
save(fig, "tsp_stability.pdf")
