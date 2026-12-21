# Loss landscapes from gen_loss_contours.jl, (p, q) = (2, 1): rows LS (slice y = ŷ) and VP, columns = coherence level.
# Filled contours of L − L(θ̂) over (x₁, x₂) (colour levels shared by LS and VP within a level; Plots.jl's default colormap,
# inferno), x̂ marked at the centre, certified disk dashed (LS: â‖x − x̂‖ = r_ls, VP: ‖x − x̂‖ = r_vp).
#   AXES=linear (default)  axes x₁, x₂, linear colour levels → figures/prelim_loss_contours.pdf
#   AXES=symlog            axes x − x̂ on symmetric-log scales (linear up to t = max(r_vp, r_ls/â), one decade per t-width,
#                          as the grid of gen_loss_contours.jl), logarithmic colour levels → figures/prelim_loss_contours_symlog.pdf
include("plotting.jl")

mpl = PyPlot.matplotlib
pe = PyPlot.pyimport("matplotlib.patheffects")
PyPlot.rc("font", size = 9)
const VPC, LSC = "#2a78d6", "#eb6834"
const COL = Dict(
	"low" => "low coherence",
	"mid" => "mid coherence",
	"high" => "high coherence",
)
const ROWLABEL =
	Dict("ls" => L"\mathrm{LS},\ \bm{y}=\hat{\bm{y}}", "vp" => L"\mathrm{VP}")
const NLEV = 14
const SYMLOG = get(ENV, "AXES", "linear") == "symlog"
const TAG = SYMLOG ? "_symlog" : ""

tab = table("loss_contours$TAG.csv")
rad = table("loss_contours_radii$TAG.csv")
levels = [l for l in ("low", "mid", "high") if l in rad.level]
halo = [pe.Stroke(linewidth = 2.2, foreground = "white"), pe.Normal()]

log_normalize(z) = log10(abs(z) + 1.0)
# symlog ticks from the decades ±10ᵏ in (t, h], none inside the linear core nor within 15% of the edge (display coordinate
# 1 + log₁₀(d/t), as the grid): major (labelled) = 0 and the outermost decade, minor = the other decades
function symticks(t, h)
	Y = 1 + log10(h / t)
	d = [10.0^k for k in floor(Int, log10(t)):floor(Int, log10(h)) if t < 10.0^k && 1 + log10(10.0^k / t) <= 0.85Y]
	isempty(d) && return ([0.0], Float64[])
	return ([-d[end], 0.0, d[end]], [-reverse(d[1:end-1]); d[1:end-1]])
end

fig, axs = subplots(2, length(levels), figsize = (7.16, 5.0), squeeze = false,
	sharex = "col", sharey = "col",
	layout = "constrained")
fig.get_layout_engine().set(w_pad = 0.04, h_pad = 0.04, wspace = 0.06)
for (c, lev) in enumerate(levels)
	R = select(rad; level = lev)
	x̂ = (R.x1_hat[1], R.x2_hat[1]);
	h = R.half_width[1]
	B = select(tab; level = lev)
	vmax = maximum(B.excess)
	if SYMLOG                                       # log levels from the 1% quantile of the positive values (below: lowest colour)
		pos = sort(filter(>(0), B.excess))
		lv = 10 .^ range(log10(pos[ceil(Int, 0.01length(pos))]), log10(vmax); length = NLEV + 1)
		o = (0.0, 0.0)                              # axes show x − x̂
	else
		lv = range(0, vmax; length = NLEV + 1)
		o = x̂
	end
	local cs
	for (r, m) in enumerate(("ls", "vp"))
		ax = axs[r, c]
		M = select(B; method = m)
		g1, g2 = sort(unique(M.x1)), sort(unique(M.x2))
		Z = reshape(M.excess, length(g2), length(g1))           # rows written with x2 fastest
		SYMLOG && (g1 = g1 .- x̂[1]; g2 = g2 .- x̂[2]; Z = max.(Z, first(lv) / 2))   # Z(x̂) = 0: lowest colour
		cs = ax.contourf(
			g1,
			g2,
			Z,
			levels = lv,
			cmap = "inferno",
			extend = SYMLOG ? "min" : "neither",
			norm = SYMLOG ? mpl.colors.LogNorm(first(lv), last(lv)) : nothing,
		)
		ρ = m == "ls" ? R.r_ls_x[1] : R.r_vp[1]
		φ = range(0, 2π; length = 400)
		ax.plot(o[1] .+ ρ .* cos.(φ), o[2] .+ ρ .* sin.(φ);
			color = m == "ls" ? LSC : VPC, linestyle = "--",
			linewidth = 1.3, path_effects = halo)
		ax.plot(
			o[1],
			o[2];
			marker = "+",
			color = "white",
			markersize = 7,
			markeredgewidth = 1.2,
			linestyle = "none",
		)
		ax.set_xlim(o[1] - h, o[1] + h);
		ax.set_ylim(o[2] - h, o[2] + h);
		if SYMLOG                                   # linscale 0.9: the linear part [0, t] is one decade wide, as the grid
			t = R.linthresh[1]
			ax.set_xscale("symlog"; linthresh = t, linscale = 0.9)
			ax.set_yscale("symlog"; linthresh = t, linscale = 0.9)
			major, minor = symticks(t, h)
			for a in (ax.xaxis, ax.yaxis)
				a.set_major_locator(mpl.ticker.FixedLocator(major))
				a.set_minor_locator(mpl.ticker.FixedLocator(minor))
				a.set_minor_formatter(mpl.ticker.NullFormatter())
			end
			ax.set_box_aspect(1)
		else
			ax.set_aspect("equal")
			ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3));
			ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
		end
		ax.tick_params(labelsize = 8)
		r == 1 && ax.set_title(COL[lev], fontsize = 9)
		xl, yl = SYMLOG ? (L"x_1-\hat{x}_1", L"x_2-\hat{x}_2") : (L"x_1", L"x_2")
		r == 2 && ax.set_xlabel(xl)
		ax.set_ylabel(c == 1 ? ROWLABEL[m] * "\n" * yl : yl)
	end
	cb = fig.colorbar(
		cs,
		ax = axs[:, c],
		orientation = "horizontal",
		fraction = 0.05,
		pad = 0.02,
		aspect = 22,
	)
	cb.set_label(L"\mathcal{L}-\mathcal{L}(\hat{\bm\theta})", fontsize = 9)
	cb.ax.tick_params(labelsize = 7)
	if SYMLOG
		cb.ax.xaxis.set_major_locator(mpl.ticker.LogLocator())
		cb.ax.xaxis.set_major_formatter(mpl.ticker.LogFormatterSciNotation())
		cb.ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
	else
		cb.locator = mpl.ticker.MaxNLocator(3);
		cb.formatter = mpl.ticker.ScalarFormatter(useMathText = true)
		cb.formatter.set_powerlimits((-2, 2));
		cb.update_ticks()
	end
end
L2(; kw...) = mpl.lines.Line2D([], []; kw...)
fig.legend(
	[
		L2(
			color = "0.15",
			marker = "+",
			markersize = 7,
			markeredgewidth = 1.2,
			linestyle = "none",
		),
		L2(color = LSC, linestyle = "--", linewidth = 1.3),
		L2(color = VPC, linestyle = "--", linewidth = 1.3)],
	[L"\hat{\bm x}", "LS certified radius", "VP certified radius"];
	loc = "outside upper center", ncol = 3, fontsize = 8.5, frameon = false)
save(fig, "prelim_loss_contours$TAG.pdf")
