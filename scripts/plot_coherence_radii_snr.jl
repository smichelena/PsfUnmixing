# Radii of strong convexity against the SNR from gen_coherence_radii_snr.jl (FRAC as there): one figure per (p, q), rows LS / VP,
# columns high / mid / low coherence (fixed Δ/w⋆); median over the noise realizations; solid sampled, dashed exact theorem,
# dotted coherence (no curve: no certificate), dash-dot grey the distance to θ⋆ in the same units (θ⋆ is certified iff it lies
# below the dashed curve). Units as plot_coherence_radii.jl (LS: x-extent r/â of the ρ-ball; VP: x units).
#   julia --project=scripts scripts/plot_coherence_radii_snr.jl  → figures/prelim_coherence_radii_snr_p<p>q<q>.pdf
include("plotting.jl")

mpl = PyPlot.matplotlib
PyPlot.rc("font", size = 9)
const FRAC = parse(Float64, get(ENV, "FRAC", "0.5"))
const SUF = (FRAC == 0.5 ? "" : "_frac$FRAC") * (get(ENV, "TEST", "0") == "1" ? "_test" : "")
const VPC, LSC = "#2a78d6", "#eb6834"
const ROW = Dict("ls" => "LS", "vp" => "VP")
tab = table("coherence_radii_snr$SUF.csv")
levels = [l for l in ("high", "mid", "low") if l in tab.level]
const hasdist = haskey(tab, :rho_thm)        # distance to θ⋆ (LS: ρ(θ⋆, θ̂)/â, the units of the radius; VP: ‖x̂ − x⋆‖)

xext(B, m, kind) = m == "ls" ? getproperty(B, Symbol(:r_ls_, kind)) ./ (kind == "coh" ? B.a_coh : B.a_thm) :
                   getproperty(B, Symbol(:r_vp_, kind))
"Median over the realizations at each SNR (NaN if fewer than half of them are finite and positive)."
function medcurve(B, v)
    snrs = sort(unique(B.snr))
    return snrs, map(snrs) do s
        x = filter(a -> isfinite(a) && a > 0, v[B.snr .== s])
        2length(x) >= count(==(s), B.snr) ? median(x) : NaN
    end
end
L2(; kw...) = mpl.lines.Line2D([], []; kw...)

for (p, q) in pq_pairs(tab)
    B = select(tab; p, q)
    fig, axs = subplots(2, length(levels), figsize = (7.16, 4.4), sharex = true, sharey = "row", squeeze = false)
    for (r, m) in enumerate(("ls", "vp")), (c, lev) in enumerate(levels)
        ax = axs[r, c]; S = select(B; level = lev)
        for (kind, ls) in (("emp", "-"), ("thm", "--"), ("coh", ":"))
            ax.plot(medcurve(S, xext(S, m, kind))...; color = m == "ls" ? LSC : VPC, linestyle = ls, linewidth = 1.3)
        end
        if hasdist
            ax.plot(medcurve(S, m == "ls" ? S.rho_thm ./ S.a_thm : S.x_err)...; color = "0.35", linestyle = "-.", linewidth = 1.1)
        end
        ax.set_yscale("log")
        r == 1 && ax.set_title(latexstring("\\text{$lev coherence},\\ \\Delta/w^\\star=$(S.ratio[1])"), fontsize = 9)
        r == 2 && ax.set_xlabel("SNR (dB)")
        c == 1 && ax.set_ylabel(ROW[m] * " radius")
        ax.tick_params(labelsize = 8)
    end
    fig.tight_layout(rect = (0, 0.07, 1, 1))
    hs = [L2(color = "0.2", linestyle = ls, linewidth = 1.3) for ls in ("-", "--", ":")]
    labs = ["sampled", "exact theorem", "coherence"]
    hasdist && (push!(hs, L2(color = "0.35", linestyle = "-.", linewidth = 1.1)); push!(labs, L"distance to $\theta^\star$"))
    fig.legend(hs, labs; loc = "lower center", ncol = length(hs), fontsize = 8.5, frameon = false, bbox_to_anchor = (0.5, 0.0))
    save(fig, "prelim_coherence_radii_snr_p$(p)q$(q)$SUF.pdf")
end
