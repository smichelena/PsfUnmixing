# Figure from results/theorem2x_envelopes.csv (sampled) and theorem2x_certified.csv (certified, wider grid), both written by
# gen_theorem2x_envelopes.jl: sampled and certified λ_min against size, current
# best bound of each method (VP: Theorem 2′ in x at x̂, LS: Theorem 1 at θ̂, correlation constants of r̂), Gaussian noise; both
# centred at the empirical minimizer θ̂.
#   prelim_theorem2x_envelopes.pdf  rows = coherence level, columns = (p, q). Abscissa: size in ρ units over ‖θ̂‖_ρ (VP â‖x − x̂‖,
#                                   LS ρ(θ, θ̂)); ordinate: λ_min over its base value (VP λ_min(H_vp(x̂)), LS λ_min(H(θ̂))).
#                                   Colour = method, solid = sampled (running minimum, mean ± std over realizations),
#                                   dashed = certified; bands clipped to [0, 1].
include("plotting.jl")

mpl = PyPlot.matplotlib
PyPlot.rc("font", size = 9)
tab = table("theorem2x_envelopes.csv")
tab = select(tab; snr_db = minimum(tab.snr_db))    # one noise level (the run uses 10 dB only)
cer = table("theorem2x_certified.csv"); cer = select(cer; snr_db = minimum(tab.snr_db))
const VPC, LSC = "#2a78d6", "#eb6834"
const ROW = Dict("low" => "low coherence", "mid" => "mid coherence", "high" => "high coherence")
const CURVES = [(:vp_emp, VPC, "-", "VP, sampled"), (:vp_cert, VPC, "--", "VP, certified"),
                (:ls_emp, LSC, "-", "LS, sampled"), (:ls_cert, LSC, "--", "LS, certified")]

levels = [l for l in ("low", "mid", "high") if l in tab.level]
pairs_ = pq_pairs(tab)
fig, axs = subplots(length(levels), length(pairs_), figsize = (7.16, 1.9length(levels) + 0.5), sharex = true, sharey = true,
                    squeeze = false)
for (r, lev) in enumerate(levels), (c, (p, q)) in enumerate(pairs_)
    ax = axs[r, c]
    for (f, color, ls, _) in CURVES
        B = select(f in (:vp_cert, :ls_cert) ? cer : tab; level = lev, p, q)
        m, s = getproperty(B, Symbol(f, :_mean)), replace(getproperty(B, Symbol(f, :_std)), NaN => 0.0)
        fin = isfinite.(m)
        any(fin) || continue
        pos = fin .& (m .> 0)    # band only before the crossing
        rgb = mpl.colors.to_rgb(color)
        ax.fill_between(B.x[pos], clamp.(m[pos] .- s[pos], 0, 1), clamp.(m[pos] .+ s[pos], 0, 1);
                        facecolor = Tuple(0.82 + 0.18c for c in rgb), edgecolor = "none")
        ax.plot(B.x[fin], m[fin]; color, linestyle = ls, linewidth = 1.4)
    end
    ax.set_xscale("log"); ax.set_xlim(minimum(cer.x), maximum(cer.x)); ax.set_ylim(0.0, 1.05)
    ax.grid(color = "0.92", linewidth = 0.5); ax.set_axisbelow(true)
    ax.tick_params(labelsize = 8)
    r == 1 && ax.set_title(latexstring("(p,q)=($p,$q)"), fontsize = 9)
    r == length(levels) && ax.set_xlabel(L"r/\|\hat{\bm\theta}\|_\rho")
    c == 1 && ax.set_ylabel(ROW[lev] * "\n" * L"\lambda_{\min}/\hat\lambda_{\min}")
end
fig.tight_layout(rect = (0, 0.06, 1, 1), h_pad = 0.6, w_pad = 0.6)
fig.legend([mpl.lines.Line2D([], []; color, linestyle = ls, linewidth = 1.4) for (_, color, ls, _) in CURVES],
           [lab for (_, _, _, lab) in CURVES]; loc = "lower center", ncol = 4, fontsize = 8.5, frameon = false,
           bbox_to_anchor = (0.5, 0.0))
save(fig, "prelim_theorem2x_envelopes.pdf")
