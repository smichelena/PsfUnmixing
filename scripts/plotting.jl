# Shared by the plot_*.jl scripts: matplotlib (through PyPlot) with LaTeX text, as in the paper.
include("setup.jl")
using PyPlot, LaTeXStrings, Printf

PyPlot.rc("text", usetex = true)
PyPlot.rc("font", family = "serif")
PyPlot.rc("text.latex", preamble = raw"\usepackage{amsmath,amssymb,bm}")

"Columns of results/<name> (see `load_table`)."
table(name) = load_table(results_path(name))[1]

"Sorted (p, q) pairs present in a table."
pq_pairs(tab) = sort(unique(zip(Int.(tab.p), Int.(tab.q))))

"Mean curve with a ±std ribbon. The ribbon is opaque (colour blended with white, no transparency)."
function ribbon!(ax, x, m, s; color, ls = "-", lw = 1, α = 0.2)
    ax.plot(x, m; color, linestyle = ls, linewidth = lw)
    rgb = PyPlot.matplotlib.colors.to_rgb(color)
    ax.fill_between(x, m .- s, m .+ s; facecolor = Tuple(1 - α + α * c for c in rgb), edgecolor = "none")
end

"Save `fig` to figures/<name>."
function save(fig, name)
    path = figures_path(name)
    mkpath(dirname(path))
    fig.savefig(path, bbox_inches = "tight")
    println("wrote ", path)
end

const XLABEL_RHO = L"\rho(\bm{\theta},\bm{\theta}^\star)/\|\bm{\theta}^\star\|_\rho"
const XLABEL_X = L"\|\bm{x}-\bm{x}^\star\|/\|\bm{x}^\star\|"
