# Loss landscapes in the (x₁, x₂) plane for (p, q) = (2, 1) at the three coherence levels of the convergence study
# (gen_iterations_setups.jl: normalized kernel, 10 dB, seed 53, realization 1, same noise), centred at the empirical
# minimizer θ̂ = (x̂, ŷ(x̂)) (`certify`, basin_probe.jl).
#   LS  L(x, ŷ) on the slice y = ŷ of the joint problem. Certified ball (Theorem 1 at θ̂, ρ units): r_ls; its trace on the
#       slice is the disk â‖x − x̂‖ ≤ r_ls.
#   VP  L_vp(x) = min_y L(x, y). Certified disk (Theorem 2, composition form): ‖x − x̂‖ ≤ r_vp, the root of
#       λ_min(H_vp(x̂)) = K(ε) (c₁ l(ε) ε + c₂ l(ε)² ε²),  l(ε) = â + σ₁ L_y(ε),  K(ε) = √(1 + ‖Dŷ(x̂)‖²)·√(1 + κ̄(ε)²),
#       κ̄(ε) = (‖H_xy‖ + E(ε))/σ̄(ε)² (`composition_radii`, basin_probe.jl).
# Both are stored as L − L(θ̂) (L_vp(x̂) = L(x̂, ŷ) = L(θ̂)). The window is the square of half-width h = w × t around x̂,
# t = max(r_vp, r_ls/â), shared by LS and VP in each level, with one multiple w per level: WINDOW=<w> (all levels) or
# WINDOW=<w_low>,<w_mid>,<w_high>; GRID=<n> points per side (default 161).
#   AXES=linear (default)  grid uniform in x, WINDOW default 3 (all levels).
#   AXES=symlog            grid uniform in the symmetric-log coordinate of the displacement d = x − x̂: d/t for |d| ≤ t,
#                          sign(d)(1 + log₁₀(|d|/t)) beyond (linear inside the larger certified disk, logarithmic outside);
#                          WINDOW default 25,55,130: about 1.25× the sampled VP strong-convexity radius of each setup
#                          (results/theorem2x_radii.csv, r = 1: 20t, 44t, 106t). Outputs carry the suffix _symlog.
#
#   julia --project=scripts -t auto scripts/gen_loss_contours.jl                  # then plot_loss_contours.jl
#   AXES=symlog julia --project=scripts -t auto scripts/gen_loss_contours.jl      # then AXES=symlog plot_loss_contours.jl
#
# Output: results/loss_contours[_symlog].csv (one row per level, method and grid point) and results/loss_contours_radii[_symlog].csv
# (one row per level: x̂, â, t, r_vp and r_ls/â in x units, the same radii relative to ‖θ̂‖_ρ, k_vp, K, l).
include("setup.jl")
include("lift_bound.jl")
include("basin_probe.jl")

const SCALE = get(ENV, "AXES", "linear")
SCALE in ("linear", "symlog") || error("AXES must be linear or symlog")
const TAG = SCALE == "symlog" ? "_symlog" : ""

cfg = (u = 2.0, N = 10_000, seed = 53, snr_db = 10.0, r = 1, p = 2, q = 1, scale = SCALE,
	levels = [(name = "low", tag = 1, frac = 0.2, Δ = 1e-2),
		(name = "mid", tag = 2, frac = 0.5, Δ = 5e-3),
		(name = "high", tag = 3, frac = 0.8, Δ = 5e-3)],
	window = (w = parse.(Float64, split(get(ENV, "WINDOW", SCALE == "symlog" ? "25,55,130" : "3"), ","));
		length(w) == 1 ? fill(w[1], 3) : length(w) == 3 ? w : error("WINDOW takes 1 or 3 values (low,mid,high)")),
	grid = parse(Int, get(ENV, "GRID", "161")))
QUICK && (cfg = merge(cfg, (N = 1000, grid = 21)))

# n displacements in [−h, h]: uniform, or uniform in the symmetric-log coordinate with threshold t (header)
function offsets(h, t, n)
	SCALE == "linear" && return collect(range(-h, h; length = n))
	Y = 1 + log10(h / t)
	η(y) = abs(y) <= 1 ? y * t : sign(y) * t * 10^(abs(y) - 1)
	return η.(range(-Y, Y; length = n))
end

# Theorem 1 (LS, ρ units) and Theorem 2 (VP, composition form, x units) radii at θ̂, α = 0 (`composition_radii`, basin_probe.jl).
radii(P, S, C) = composition_radii(P, S, C)

function level(lev)
	(; p, q) = cfg
	P = paper_problem(;
		cfg.u,
		p,
		q,
		cfg.N,
		lev.Δ,
		kernel = normalized_kernel(cfg.u, cfg.N),
	)
	xs = fill(P.xmin + lev.frac * (P.xmax - P.xmin), p);
	ys = ones(p * q);
	S = spectral_constants(P)
	z, w = observe(
		seeded_rng(cfg.seed, lev.tag, p, q, 1, cfg.r),
		P,
		xs,
		ys,
		cfg.snr_db,
	)   # as gen_iterations_setups.jl
	C = certify(P, xs, ys, S, z, w)
	R = radii(P, S, C)
	x̂, ŷ, a0 = C.x0, C.y0, C.a0
	L̂ = loss(P, x̂, ŷ, z)
	t = max(R.r_vp, R.r_ls / a0)
	h = cfg.window[lev.tag] * t
	g1 = x̂[1] .+ offsets(h, t, cfg.grid)
	g2 = x̂[2] .+ offsets(h, t, cfg.grid)
	rows = NamedTuple[]
	for x1 in g1, x2 in g2
		x = [x1, x2]
		push!(
			rows,
			(
				level = lev.name,
				method = "ls",
				x1,
				x2,
				excess = loss(P, x, ŷ, z) - L̂,
			),
		)
		push!(
			rows,
			(
				level = lev.name,
				method = "vp",
				x1,
				x2,
				excess = loss_vp(P, x, z) - L̂,
			),
		)
	end
	rad = (level = lev.name, x1_hat = x̂[1], x2_hat = x̂[2], x_star = xs[1],
		a_hat = a0, half_width = h, linthresh = t,
		r_vp = R.r_vp, r_ls_x = R.r_ls / a0, vp_rel = a0 * R.r_vp / C.θ0n,
		lift_rel = R.l * R.r_vp / C.θ0n,
		ls_rel = R.r_ls / C.θ0n, k_vp = R.k_vp, K = R.K, l = R.l,
		loss_hat = L̂)
	return (; rows, rad)
end

res = tmap(level, cfg.levels; label = "levels")
save_table(
	results_path("loss_contours$TAG.csv"),
	reduce(vcat, [r.rows for r in res]);
	meta = cfg,
)
save_table(
	results_path("loss_contours_radii$TAG.csv"),
	[r.rad for r in res];
	meta = cfg,
)
for r in res
	(; level, r_vp, r_ls_x, half_width, k_vp, K) = r.rad
	println(rpad(level, 5), " r_vp = ", round(r_vp; sigdigits = 3),
		"  r_ls/â = ", round(r_ls_x; sigdigits = 3),
		"  half-width = ", round(half_width; sigdigits = 3), "  k_vp = ",
		round(k_vp; sigdigits = 3), "  K = ", round(K; sigdigits = 3))
end
