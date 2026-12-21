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

"Save `fig` to figures/<name>."
function save(fig, name)
    path = figures_path(name)
    mkpath(dirname(path))
    fig.savefig(path, bbox_inches = "tight")
    println("wrote ", path)
end
