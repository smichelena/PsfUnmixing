# Fig. optim-behavior (tsp_convergence_comparison_simplest.pdf), from results/solver_traces.csv
# (gen_solver_traces.jl): gradient norm versus iteration for (p, q) = (5, 5).
include("plotting.jl")

tab = table("solver_traces.csv")
p, q = 5, 5
us = [0.5, 5.0]                   # one column per u; top row LS, bottom row VP
solvers = [("LM", "tab:blue", "^"), ("GN", "tab:orange", "o"), ("GD", "tab:green", "s")]

fig, axs = subplots(2, length(us), figsize = (10, 10))
for (c, u) in enumerate(us)
    B = select(tab; u, p, q)
    it = B.iter .+ 1
    title = latexstring("u=$(u == 0.5 ? "1/2" : string(Int(u))),\\;p=$p,\\; q=$q")
    for (r, prob) in enumerate(("ls", "vp"))
        ax = axs[r, c]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(true, alpha = 0.15)
        ax.tick_params(axis = "x", labelsize = 18)
        ax.tick_params(axis = "y", labelsize = 18)
        ax.set_title(title, fontsize = 18)
        c == 1 && ax.set_ylabel(latexstring("\\mathrm{$(uppercase(prob))}\\;\\|\\nabla \\mathcal{L}\\|"), fontsize = 18)
        r == 1 && ax.set_xlabel("Iterations", fontsize = 18)
        for (name, color, marker) in solvers
            g = getproperty(B, Symbol(prob, :_, name, :_grad_mean))
            ax.plot(it, g; color, linestyle = "-", linewidth = 2, zorder = 5)
            ax.scatter(it, g; color, marker, s = 18, facecolors = "white", linewidths = 1.1, zorder = 6)
        end
    end
end

mpl = PyPlot.matplotlib
handles = [mpl.lines.Line2D([], []; color, linestyle = "-", marker, markersize = 7, markerfacecolor = "white", markeredgewidth = 1.2)
           for (_, color, marker) in solvers]
fig.legend(handles, [L"\mathrm{Levenberg\text{-}Marquardt}", L"\mathrm{Gauss\text{-}Newton}", L"\mathrm{Gradient\ descent}"];
           loc = "lower center", ncol = 3, frameon = true, bbox_to_anchor = (0.53, -0.055), fontsize = 20)
fig.subplots_adjust(left = 0.06, right = 0.995, bottom = 0.08, top = 0.94, wspace = 0.2, hspace = 0.25)
save(fig, "tsp_convergence_comparison_simplest.pdf")
