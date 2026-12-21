# Figures from gen_iterations_setups.jl: iterations to convergence and success rate against the size of the initial
# displacement from the empirical minimizer θ̂, VP (lifted) and LS, on the setups of prelim_theorem2x_envelopes.pdf. Abscissa
# r₀/‖θ̂‖_ρ. Left axis (log, diamonds): mean iterations until the iterate is within tol·‖θ̂‖_ρ of θ̂ (the cap for a start that does
# not converge). Right axis (squares): fraction of the starts that converge. Dashed vertical = certified radius, dotted vertical =
# sampled radius of strong convexity around θ̂; colour = method. Blue ribbon: the lifted VP certified radius,
# â r_vp ≤ r_lift ≤ l(r_vp) r_vp (the dashed VP line is its lower end â r_vp, the VP certificate in the plot's own coordinate
# â‖x − x̂‖). The 10/50/90% quantiles stay in the tables.
# Three sources, joined here on (level, p, q):
#   empirical, static   iterations and success rate: results/iterations_setups_<solver>[/<setup>].csv (gen_iterations_setups.jl)
#   empirical, static   sampled radii: results/theorem2x_radii.csv (envelope study), at the SNR and realization of the iteration
#                       table (its meta)
#   theory              certified radii: results/radii_table.csv (gen_radii_table.jl; rows `noise` = NOISE, default b1)
# After a change of the bounds, rerun gen_radii_table.jl and this script; no Monte Carlo job is rerun.
#   default         results/iterations_setups_<solver>.csv → figures/prelim_iterations_setups_<solver>.pdf (rows = coherence
#                   level, columns = (p, q))
#   SETUP=<setup>   results/iterations_setups_<solver>/<setup>.csv → figures/iterations_setups_<solver>/<setup>.pdf (one setup,
#                   e.g. SETUP=mid_5_5; called by gen_iterations_setups.jl as each setup completes)
#   SOLVER=lm|gd (default gd) selects the tables; NOISE=b1|cs (default b1, Lemma B1's c_w) the noise term of the certified radii.
include("plotting.jl")

mpl = PyPlot.matplotlib
PyPlot.rc("font", size = 9)
const SOLVER = get(ENV, "SOLVER", "gd")
const SETUP = get(ENV, "SETUP", "")
const VPC, LSC = "#2a78d6", "#eb6834"
const LSD, VPD = (0, (3.5, 3.5)), (3.5, (3.5, 3.5))    # interleaved dashes: coincident radii show both colours
const ROW = Dict("low" => "low coherence", "mid" => "mid coherence", "high" => "high coherence")
const NOISE = get(ENV, "NOISE", "b1")
const META = load_table(results_path("iterations_setups_$SOLVER.csv"))[2]
const CERT = select(table("radii_table.csv"); noise = NOISE)
const EMP = select(table("theorem2x_radii.csv"); snr_db = parse(Float64, META["snr_db"]), r = parse(Float64, META["r"]))
"Certified (theory) and sampled (envelope study) radii of a setup, sizes relative to ‖θ̂‖_ρ."
function radii(lev, p, q)
    C = select(CERT; level = lev, p, q); E = select(EMP; level = lev, p, q)
    return (cert = (vp = only(C.lift_lo), ls = only(C.ls_cert)), band = (lo = only(C.lift_lo), hi = only(C.lift_hi)),
            prev = (vp = only(E.vp_emp), ls = only(E.ls_emp)))
end

# ax: iterations (log), ax2 = ax.twinx(): success rate; ms = marker sizes (LS, VP), VP drawn on top with smaller markers.
# Thin Monte Carlo curves (filled diamonds, open squares) so the radii stay readable.
function panel!(ax, ax2, tab, R; lw = 0.8, ms = (2.6, 2.0))
    for (m, color, msz, ds) in (("ls", LSC, ms[1], LSD), ("vp", VPC, ms[2], VPD))
        B = select(tab; method = m)
        isempty(B.size) && continue                             # no finished job yet (preliminary tables)
        ax.plot(B.size, B.it_mean; color, linewidth = lw, marker = "D", markersize = msz, markeredgewidth = 0, clip_on = false,
                zorder = 3)
        ax2.plot(B.size, B.success; color, linewidth = lw, marker = "s", markersize = msz, markerfacecolor = "white",
                 markeredgewidth = 0.6, clip_on = false, zorder = 3)
        m == "vp" && isfinite(R.band.lo) &&
            ax.axvspan(R.band.lo, R.band.hi; facecolor = VPC, alpha = 0.13, edgecolor = "none", zorder = 0)
        ax.axvline(getproperty(R.cert, Symbol(m)); color, linestyle = ds, linewidth = 1.1)
        ax.axvline(getproperty(R.prev, Symbol(m)); color, linestyle = ":", linewidth = 1.1)
    end
end
function yaxis!(ax, tab)
    cap = Int(tab.cap[1]); lo = max(1, floor(0.8minimum(tab.it_mean)))
    yt = sort(unique(vcat(filter(v -> lo <= v < 0.8cap, [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]), cap)))   # cap = top tick
    ax.set_yscale("log"); ax.set_ylim(lo, cap)
    ax.set_yticks(yt); ax.set_yticklabels(string.(yt)); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
end
function y2axis!(ax2; labels = true)
    ax2.set_ylim(0, 1); ax2.set_yticks([0, 0.5, 1])
    labels ? ax2.set_yticklabels(["0", "0.5", "1"]) : ax2.tick_params(labelright = false)
end
style!(ax) = (ax.grid(color = "0.92", linewidth = 0.5); ax.set_axisbelow(true); ax.tick_params(labelsize = 8))
L2(; kw...) = mpl.lines.Line2D([], []; kw...)
handles(ms) = [L2(color = VPC, linewidth = 1.0), L2(color = LSC, linewidth = 1.0),
               L2(color = "0.3", linestyle = "none", marker = "D", markersize = ms[1], markeredgewidth = 0),
               L2(color = "0.3", linestyle = "none", marker = "s", markersize = ms[1], markerfacecolor = "white", markeredgewidth = 0.6),
               L2(color = "0.2", linestyle = "--", linewidth = 1.1), L2(color = "0.2", linestyle = ":", linewidth = 1.1),
               mpl.patches.Patch(facecolor = VPC, alpha = 0.25, edgecolor = "none")]
const LABELS = ["VP", "LS", "mean iterations (left)", "success rate (right)", "certified radius", "sampled radius",
                "lifted VP certified radius"]

if !isempty(SETUP)
    tab = table(joinpath("iterations_setups_$SOLVER", "$SETUP.csv"))
    lev, p, q = tab.level[1], Int(tab.p[1]), Int(tab.q[1])
    fig, ax = subplots(figsize = (3.5, 3.3)); ax2 = ax.twinx()
    panel!(ax, ax2, tab, radii(lev, p, q); lw = 0.9, ms = (3.0, 2.3)); yaxis!(ax, tab); y2axis!(ax2); style!(ax); ax2.tick_params(labelsize = 8)
    ax.set_xscale("log"); ax.set_xlim(extrema(tab.size)...)
    ax.set_title(latexstring("(p,q)=($p,$q)") * ", " * ROW[lev], fontsize = 9)
    ax.set_xlabel(L"r_0/\|\hat{\bm\theta}\|_\rho"); ax.set_ylabel("iterations to convergence"); ax2.set_ylabel("success rate")
    fig.tight_layout(rect = (0, 0.21, 1, 1))
    fig.legend(handles((3.0, 2.3)), LABELS; fontsize = 7.5, frameon = false, ncol = 2, loc = "lower center", bbox_to_anchor = (0.5, 0.0))
    save(fig, joinpath("iterations_setups_$SOLVER", "$SETUP.pdf"))
else
    tab = table("iterations_setups_$SOLVER.csv")
    levels = [l for l in ("low", "mid", "high") if l in tab.level]
    pairs_ = pq_pairs(tab)
    nr, nc = length(levels), length(pairs_)
    fig, axs = subplots(nr, nc, figsize = (7.16, 1.9nr + 0.5), sharex = true, sharey = true, squeeze = false)
    for (r, lev) in enumerate(levels), (c, (p, q)) in enumerate(pairs_)
        local ax = axs[r, c]; local ax2 = ax.twinx()
        panel!(ax, ax2, select(tab; level = lev, p, q), radii(lev, p, q)); yaxis!(ax, tab); y2axis!(ax2; labels = c == nc); style!(ax)
        ax2.tick_params(labelsize = 8)
        ax.set_xscale("log"); ax.set_xlim(extrema(tab.size)...)
        r == 1 && ax.set_title(latexstring("(p,q)=($p,$q)"), fontsize = 9)
        r == nr && ax.set_xlabel(L"r_0/\|\hat{\bm\theta}\|_\rho")
        c == 1 && ax.set_ylabel(ROW[lev] * "\niterations")
        c == nc && ax2.set_ylabel("success rate")
    end
    fig.tight_layout(rect = (0, 0.08, 1, 1), h_pad = 0.6, w_pad = 0.6)
    fig.legend(handles((2.6, 2.0)), LABELS; loc = "lower center", ncol = 4, fontsize = 8, frameon = false, bbox_to_anchor = (0.5, 0.0))
    save(fig, "prelim_iterations_setups_$SOLVER.pdf")
end
