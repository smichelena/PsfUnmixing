# Radii of strong convexity against Δ/w⋆ at the widths x⋆ of gen_coherence_radii.jl (TEST=1 reads the coarse test run), one
# figure per (p, q): rows LS / VP, columns x⋆; solid sampled, dashed exact theorem, dotted coherence (no curve: no certificate).
# Units: x units. LS: the x-extent r/â of the certified ρ-ball (â of the metric the radius lives in); VP: ‖x − x⋆‖.
#   julia --project=scripts scripts/plot_coherence_radii.jl  → figures/prelim_coherence_radii_p<p>q<q>.pdf and, at one x⋆
#   (FRAC = position in X, default 1.0), the joint figure prelim_coherence_radii_joint.pdf: rows LS / VP, columns (p, q)
#   Joint figure: the (2,1) column on a log x axis over the full sweep (down to Δ/w⋆ = 0.05, where its collapse is visible), the
#   other columns on a linear x axis over Δ/w⋆ ∈ [0.5, 6]; log axes carry a major + minor grid. Points whose curvature at θ⋆ is
#   below double-precision resolution are NaN in the CSV (no curve: the basin has collapsed below rounding).
include("plotting.jl")

mpl = PyPlot.matplotlib
PyPlot.rc("font", size = 9)
const SUF = get(ENV, "TEST", "0") == "1" ? "_test" : ""
const VPC, LSC = "#2a78d6", "#eb6834"
const ROW = Dict("ls" => "LS", "vp" => "VP")
tab = table("coherence_radii$SUF.csv")

xext(B, m, kind) =
	m == "ls" ?
	getproperty(B, Symbol(:r_ls_, kind)) ./
	(kind == "coh" ? B.a_coh : B.a_thm) :
	getproperty(B, Symbol(:r_vp_, kind))
L2(; kw...) = mpl.lines.Line2D([], []; kw...)

for (p, q) in pq_pairs(tab)
	B = select(tab; p, q)
	xs = sort(unique(B.x))
	fig, axs = subplots(
		2,
		length(xs),
		figsize = (7.16, 4.4),
		sharex = true,
		sharey = "row",
		squeeze = false,
	)
	for (r, m) in enumerate(("ls", "vp")), (c, x) in enumerate(xs)
		ax = axs[r, c];
		S = select(B; x)
		o = sortperm(S.ratio)
		for (kind, ls) in (("emp", "-"), ("thm", "--"), ("coh", ":"))
			ax.plot(
				S.ratio[o],
				xext(S, m, kind)[o];
				color = m == "ls" ? LSC : VPC,
				linestyle = ls,
				linewidth = 1.3,
			)
		end
		ax.set_yscale("log")
		r == 1 && ax.set_title(
			latexstring(
				"x^\\star=$(round(x; digits = 2)),\\ w^\\star=$(round(S.w[1]; sigdigits = 2))",
			),
			fontsize = 9,
		)
		r == 2 && ax.set_xlabel(L"\Delta/w^\star")
		c == 1 && ax.set_ylabel(ROW[m] * " radius")
		ax.tick_params(labelsize = 8)
	end
	fig.tight_layout(rect = (0, 0.07, 1, 1))
	fig.legend(
		[
			L2(color = "0.2", linestyle = ls, linewidth = 1.3) for
			ls in ("-", "--", ":")
		],
		["sampled", "exact theorem", "coherence"];
		loc = "lower center", ncol = 3, fontsize = 8.5, frameon = false,
		bbox_to_anchor = (0.5, 0.0))
	save(fig, "prelim_coherence_radii_p$(p)q$(q)$SUF.pdf")
end

# ---- joint figure: one width x⋆ (FRAC, position in X, default 1.0 = the widest atom), rows LS / VP, columns (p, q)
const JFRAC = parse(Float64, get(ENV, "FRAC", "1.0"))
const XMIN = 0.5                      # x range of the p > 2 / q > 1 columns (the (2,1) column runs over the full sweep)
pqs = pq_pairs(tab)
fig, axs = subplots(
	2,
	length(pqs),
	figsize = (7.16, 3.3),
	sharex = "col",
	squeeze = false,
)
# one panel of the joint figures: method m at (p, q); the (2,1) panel on a log x axis over the full sweep
function joint_panel!(ax, p, q, m)
	S = select(tab; p, q, frac = JFRAC)
	full = (p, q) == (2, 1)
	full || (S = map(v -> v[S.ratio .>= XMIN - 1e-9], S))
	o = sortperm(S.ratio)
	for (kind, ls) in (("emp", "-"), ("thm", "--"), ("coh", ":"))
		ax.plot(
			S.ratio[o],
			xext(S, m, kind)[o];
			color = m == "ls" ? LSC : VPC,
			linestyle = ls,
			linewidth = 1.1,
		)
	end
	ax.set_yscale("log")
	ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks = 5))
	lo, hi = ax.get_ylim()                     # minor grid at 2..9 × 10^k on short axes, else one line per decade
	ax.yaxis.set_minor_locator(mpl.ticker.LogLocator(subs = log10(hi / lo) <= 4 ? (2:9) : [1.0], numticks = 40))
	ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
	if full
		ax.set_xscale("log")
		ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([0.05, 0.2, 1, 5]))
		ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
		ax.xaxis.set_minor_locator(mpl.ticker.LogLocator(subs = 1:9, numticks = 12))
		ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
	end
	ax.grid(which = "major", linewidth = 0.5, color = "0.8")
	ax.grid(which = "minor", linewidth = 0.3, color = "0.9")
	ax.set_axisbelow(true)
	ax.tick_params(labelsize = 7)
end

for (c, (p, q)) in enumerate(pqs), (r, m) in enumerate(("ls", "vp"))
	ax = axs[r, c]
	joint_panel!(ax, p, q, m)
	r == 1 && ax.set_title(latexstring("(p,q)=($p,$q)"), fontsize = 8)
	r == 2 && ax.set_xlabel(L"\Delta/w^\star", fontsize = 8)
	c == 1 && ax.set_ylabel(ROW[m] * " radius", fontsize = 8)
end
fig.tight_layout(rect = (0, 0.07, 1, 1), h_pad = 0.4, w_pad = 0.4)
fig.legend(
	[
		L2(color = "0.2", linestyle = ls, linewidth = 1.1) for
		ls in ("-", "--", ":")
	], ["sampled", "exact theorem", "coherence"];
	loc = "lower center", ncol = 3, fontsize = 7.5, frameon = false,
	bbox_to_anchor = (0.5, 0.0))
save(
	fig,
	"prelim_coherence_radii_joint$(JFRAC == 1.0 ? "" : "_frac$JFRAC")$SUF.pdf",
)

# ---- single-column variant: the joint figure transposed (rows (p, q), columns LS / VP), (2,5) and (5,5) dropped
cpqs = [pq for pq in pqs if pq ∉ ((2, 5), (5, 5))]
fig, axs = subplots(length(cpqs), 2, figsize = (3.5, 1.45 * length(cpqs) + 0.55), squeeze = false)
for (r, (p, q)) in enumerate(cpqs), (c, m) in enumerate(("ls", "vp"))
	ax = axs[r, c]
	joint_panel!(ax, p, q, m)
	r == 1 && ax.set_title(ROW[m] * " radius", fontsize = 8)
	(r == length(cpqs) || (p, q) == (2, 1)) && ax.set_xlabel(L"\Delta/w^\star", fontsize = 8, labelpad = 1)
	c == 1 && ax.set_ylabel(latexstring("(p,q)=($p,$q)"), fontsize = 8)
end
fig.tight_layout(rect = (0, 0.035, 1, 1), h_pad = 0.3, w_pad = 0.3)
fig.legend(
	[
		L2(color = "0.2", linestyle = ls, linewidth = 1.1) for
		ls in ("-", "--", ":")
	], ["sampled", "exact theorem", "coherence"];
	loc = "lower center", ncol = 3, fontsize = 7.5, frameon = false,
	bbox_to_anchor = (0.5, 0.0))
save(
	fig,
	"prelim_coherence_radii_column$(JFRAC == 1.0 ? "" : "_frac$JFRAC")$SUF.pdf",
)
