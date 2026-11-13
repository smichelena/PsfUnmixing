# Fig. var-pro-feasible-sets (tsp_var_pro_spheres.pdf, tsp_var_pro_spheres_noisy.pdf), from
# results/spheres.csv (gen_spheres.jl). The noiseless loss is histogram-matched to the noisy
# one so that both panels share a colour scale.
include("plotting.jl")

tab = table("spheres.csv")
n = Int(maximum(tab.i))
grid(col) = permutedims(reshape(col, n, n))          # rows are stored with j varying fastest

"Quantile-map the values of `src` onto the empirical distribution of `ref`."
function match_histogram(src, ref)
    s, r = sort(vec(src)), sort(vec(ref))
    return map(v -> r[clamp(round(Int, searchsortedlast(s, v) / length(s) * (length(r) - 1)) + 1, 1, length(r))], src)
end

function spheres(X, Y, L, name; view = (30, 60))
    PyPlot.rc("font", family = "serif", size = 20)
    cnorm = PyPlot.matplotlib.colors.Normalize(vmin = minimum(L), vmax = maximum(L))
    cmap = PyPlot.cm.plasma
    fig = PyPlot.figure(figsize = (20, 10))
    axes = map(enumerate((X, Y))) do (k, (a, b, c))
        ax = fig.add_subplot(1, 2, k, projection = "3d")
        ax.plot_surface(a, b, c; facecolors = cmap(cnorm(L)), linewidth = 0, edgecolor = "none",
                        antialiased = false, shade = false, rcount = n, ccount = n)
        ax.view_init(elev = view[1], azim = view[2])
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax
    end
    sm = PyPlot.cm.ScalarMappable(cmap = cmap, norm = cnorm)
    sm.set_array(L)
    fig.colorbar(sm, ax = axes, fraction = 0.035, pad = 0.02, shrink = 0.85).ax.tick_params(labelsize = 20)
    fig.subplots_adjust(wspace = 0, right = 0.85)
    path = figures_path(name)
    mkpath(dirname(path))
    fig.savefig(path, bbox_inches = "tight", pad_inches = 0.02)
    println("wrote ", path)
end

X = (grid(tab.x1), grid(tab.x2), grid(tab.x3))
L, Ln = grid(tab.loss), grid(tab.loss_noisy)
Lm = match_histogram(L, Ln)
spheres(X, (grid(tab.y1), grid(tab.y2), grid(tab.y3)), Lm ./ maximum(abs, Lm), "tsp_var_pro_spheres.pdf")
spheres(X, (grid(tab.yn1), grid(tab.yn2), grid(tab.yn3)), Ln ./ maximum(abs, Ln), "tsp_var_pro_spheres_noisy.pdf")
