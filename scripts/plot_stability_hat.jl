# Fig. stability with the bounds centred at θ̂, from results/stability_hat_normalized.csv (gen_stability_hat.jl), in the
# layout of the submitted Fig. stability: one panel, both (p, q), curves labelled by arrows. Mean over the
# realizations of the recovery error ρ(θ̂, θ⋆)/‖θ̂‖_ρ (solid) and of the LS (Corollary 1) and VP bounds (dashed).
# LS and VP share θ̂, hence one error curve per (p, q). (2, 1) is drawn in a lighter tint of the same colour.
#   → figures/prelim_stability_normalized.pdf
include("plotting.jl")

tab = table("stability_hat_normalized.csv")
const COLOR = Dict(:stab_ls => "#eb6834", :stab_vp => "#2a78d6", :err => "0.15")
const STYLE = Dict(:stab_ls => "--", :stab_vp => "--", :err => "-")
tint(c, t) = Tuple(1 - t + t * v for v in PyPlot.matplotlib.colors.to_rgb(c))

fig = PyPlot.figure(figsize = (10, 8))
ax = fig.add_subplot(1, 1, 1)
curves = Dict()
for (p, q) in pq_pairs(tab)
	B = select(tab; p, q)
	snrs = sort(unique(B.snr_db))
	for key in (:stab_ls, :stab_vp, :err)
		y = [mean(getproperty(B, key)[B.snr_db .== s]) for s in snrs]
		ax.plot(
			snrs,
			y;
			linewidth = 2,
			linestyle = STYLE[key],
			color = tint(COLOR[key], (p, q) == (2, 1) ? 0.55 : 1.0),
		)
		curves[(p, q, key)] = (snrs, y)
	end
end
ax.set_xlabel(L"\mathrm{SNR\ (dB)}", fontsize = 20)
ax.set_ylabel(
	L"\rho(\hat{\bm{\theta}}, \bm{\theta}^\star)/\|\hat{\bm{\theta}}\|_\rho",
	fontsize = 20,
)
ax.set_yscale("log")
ax.set_xlim(-10, 20)
ax.set_ylim(9e-4, 5.0)
ax.tick_params(axis = "x", labelsize = 20)
ax.tick_params(axis = "y", labelsize = 15)

# annotate a curve with an arrow from the point nearest to SNR = x0, label at the absolute position (xt, yt)
function annotate_at!(key, txt; x0, xt, yt, rad)
	snr, y = curves[key]
	i = argmin(abs.(snr .- x0))
	ax.annotate(txt, xy = (snr[i], y[i]), xytext = (xt, yt),
		textcoords = "data", fontsize = 18,
		arrowprops = Dict("arrowstyle" => "->", "lw" => 1.2, "shrinkA" => 0,
			"shrinkB" => 0,
			"connectionstyle" => "arc3,rad=$rad"))
end
# labels above the curves (right) and below them (left); bounds within 1–16× of the error
annotate_at!(
	(5, 5, :stab_ls),
	L"\text{LS stability bound} \ (p=5,q=5)";
	x0 = -8,
	xt = -6,
	yt = 2.3,
	rad = 0.15,
)
annotate_at!(
	(2, 1, :stab_ls),
	L"\text{LS stability bound} \ (p=2,q=1)";
	x0 = -7,
	xt = -5,
	yt = 0.9,
	rad = -0.15,
)
annotate_at!(
	(5, 5, :stab_vp),
	L"\text{VP stability bound} \ (p=5,q=5)";
	x0 = 15,
	xt = 7.2,
	yt = 0.6,
	rad = -0.25,
)
annotate_at!(
	(2, 1, :stab_vp),
	L"\text{VP stability bound} \ (p=2,q=1)";
	x0 = 11,
	xt = 2,
	yt = 0.3,
	rad = -0.15,
)
annotate_at!(
	(5, 5, :err),
	L"\text{recovery error} \ (p=5,q=5)";
	x0 = 12,
	xt = 7,
	yt = 1.5e-3,
	rad = 0.2,
)
annotate_at!(
	(2, 1, :err),
	L"\text{recovery error} \ (p=2,q=1)";
	x0 = -5,
	xt = -9.5,
	yt = 0.002,
	rad = 0.15,
)

PyPlot.tight_layout()
save(fig, "prelim_stability_normalized.pdf")
