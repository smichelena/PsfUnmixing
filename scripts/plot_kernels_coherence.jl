# Kernel profiles and pointwise coherences in one figure: top row the kernel profiles (√w⋆ ∂ₓᵏ k_u(x⋆, t),
# k = 0..3, results/kernel_profiles.csv from gen_kernels.jl), below the 2 × 5 grid of μ_{k,l}(x⋆, x⋆, Δ) of
# the pointwise coherences (results/coherence_functions.csv from gen_coherence_functions.jl, default US and FRAC). Colour = u,
# one legend. Two stacked subfigures (the rows have 4 and 5 panels), constrained layout.
#   julia --project=scripts scripts/plot_kernels_coherence.jl  → figures/prelim_kernels_coherence.pdf
# KMAX=2: derivatives up to order 2 only (3 profiles, 6 coherences μ_{k,l}, 0 ≤ l ≤ k ≤ 2), two rows: profiles on top, the 6
# coherences in one row below → figures/prelim_kernels_coherence_k2.pdf
include("plotting.jl")

mpl = PyPlot.matplotlib
PyPlot.rc("font", size = 9)
const XLIM = (0.5, 6.0)               # Δ/w drawn
const YMIN = 1e-8
const KMAX = parse(Int, get(ENV, "KMAX", "3"))
const NC = KMAX == 3 ? 5 : 6          # coherence panels per row

prof = table("kernel_profiles.csv")
coh = table("coherence_functions.csv")
us = sort(unique(coh.u))
ucolor = Dict(zip(us, ["#7a4fb5", "#1b9e77", "#444444", "#b5651d"][1:length(us)]))
ulabel(u) = u == 0.5 ? L"u=1/2" : latexstring("u=$(Int(u))")
ylabels = [L"k_u(x^\star,t)",
	L"\tfrac{\partial}{\partial_x} k_u(x^\star,t)",
	L"\tfrac{\partial^2}{\partial_x^2} k_u(x^\star,t)",
	L"\tfrac{\partial^3}{\partial_x^3} k_u(x^\star,t)"]

fig = figure(figsize = KMAX == 3 ? (10, 7.4) : (10, 4.4), layout = "constrained")
top, bot = fig.subfigures(2, 1, height_ratios = KMAX == 3 ? [1, 2.1] : [1, 1.15], hspace = 0.04)

# ---- kernel profiles
axk = top.subplots(1, KMAX + 1)
for k in 0:KMAX
	ax = axk[k+1]
	for u in us
		B = select(prof; u)
		ax.plot(B.tau, sqrt(B.w[1]) .* getproperty(B, Symbol(:g, k)); color = ucolor[u], linewidth = 0.8)
	end
	ax.axhline(0; color = "0.6", linewidth = 0.5)
	ax.set_xlim(-6, 6)
	ax.set_xlabel(L"t/w^\star")
	ax.set_ylabel(ylabels[k+1], labelpad = 2)
	ax.set_axisbelow(true)
	ax.tick_params(labelsize = 8)
end

# ---- pointwise coherences
pairs = [(k, l) for k in 0:KMAX for l in 0:k]
inx = (XLIM[1] .<= coh.Delta_over_w .<= XLIM[2]) .& (coh.k .<= KMAX)
axc = bot.subplots(length(pairs) ÷ NC, NC, sharex = true, sharey = true, squeeze = false)
for (i, (k, l)) in enumerate(pairs)
	ax = axc[cld(i, NC), mod1(i, NC)]
	for u in us
		B = select(coh; u, k, l)
		in_ = XLIM[1] .<= B.Delta_over_w .<= XLIM[2]
		ax.plot(B.Delta_over_w[in_], B.mu[in_]; color = ucolor[u], linewidth = 1.0)
	end
	ax.set_yscale("log")
	ax.set_title(latexstring("\\mu_{$k,$l}(x^\\star,x^\\star,\\Delta)"), fontsize = 9)
	i > length(pairs) - NC && ax.set_xlabel(L"\Delta/w^\star")
	ax.tick_params(labelsize = 8)
end
axc[1, 1].set_xlim(XLIM...)
axc[1, 1].set_ylim(YMIN, 3maximum(coh.mu[inx]))
axc[1, 1].yaxis.set_major_locator(mpl.ticker.LogLocator(numticks = 6))

bot.legend([mpl.lines.Line2D([], []; color = ucolor[u], linewidth = 1.5) for u in us], [ulabel(u) for u in us];
	loc = "outside lower center", ncol = length(us), fontsize = 8.5, frameon = false)
save(fig, "prelim_kernels_coherence$(KMAX == 3 ? "" : "_k$KMAX").pdf")
