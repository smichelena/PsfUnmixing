# PsfUnmixing

Code for *Local Geometry of Least Squares for Unmixing Signals with Parameter-Dependent
Dictionaries* (S. Michelena, M. Ferreira Da Costa, J. Picheral).

- `src/` — the `PsfUnmixing` Julia package: a small library of functions (model, derivatives,
  constants, bounds, Monte Carlo probes, solvers).
- `scripts/` — one **data** script (`gen_*.jl`, writes `results/*.csv`) and one **plot**
  script (`plot_*.jl`, reads the CSV and writes `figures/*.pdf`) per experiment.
- `test/` — checks every analytic derivative against automatic differentiation.

## Setup

Julia ≥ 1.11. Plots use matplotlib through PyPlot and LaTeX text rendering (a `latex`
installation is required).

```sh
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project -e 'using Pkg; Pkg.test()'          # optional
```

PyPlot uses the Python that PyCall was built with. For a self-contained Python, run
`ENV["PYTHON"] = ""; using Pkg; Pkg.build("PyCall")` once (matplotlib is then installed
automatically through Conda).

## Reproducing the figures

```sh
julia --project=scripts -t auto scripts/gen_basins_ls.jl    # data → results/
julia --project=scripts scripts/plot_basins_ls.jl           # figure → figures/
```

| Figure (label in `main.tex`)  | Output PDF(s) in `figures/`                                | Data script                 | Plot script                  | Cost |
|-------------------------------|------------------------------------------------------------|-----------------------------|------------------------------|------|
| `fig:var-pro-feasible-sets`   | `tsp_var_pro_spheres.pdf`, `tsp_var_pro_spheres_noisy.pdf` | `gen_spheres.jl`            | `plot_spheres.jl`            | seconds |
| `fig:coherence`               | `tsp_coherence.pdf`                                        | `gen_coherence.jl`          | `plot_coherence.jl`          | minutes |
| `fig:coherence-decay`         | `tsp_coherence_decay.pdf`                                  | `gen_coherence.jl`          | `plot_coherence.jl`          | (same run) |
| `fig:ls-envelopes`            | `tsp_full_envelopes.pdf`                                   | `gen_basins_ls.jl`          | `plot_basins_ls.jl`          | minutes |
| `fig:noisy-envelopes`         | `tsp_full_envelopes_noisy.pdf`                             | `gen_basins_ls.jl`          | `plot_basins_ls.jl`          | (same run) |
| `fig:vp-envelopes`            | `tsp_var_pro_envelopes.pdf`                                | `gen_basins_vp.jl`          | `plot_basins_vp.jl`          | minutes |
| `fig:varpro-noisy-envelopes`  | `tsp_var_pro_envelopes_noisy.pdf`                          | `gen_basins_vp.jl`          | `plot_basins_vp.jl`          | (same run) |
| `fig:stability`               | `tsp_stability.pdf`                                        | `gen_stability.jl`          | `plot_stability.jl`          | ~5 min |
| `fig:optim-behavior`          | `tsp_convergence_comparison_simplest.pdf`                  | `gen_solver_traces.jl`      | `plot_solver_traces.jl`      | ~30 min |
| `fig:convergence_regions`     | `tsp_convergence_regions.pdf`                              | `gen_convergence_regions.jl`| `plot_convergence_regions.jl`| hours |

`fig:basin-visualization` (`basin_visualization_moved.pdf`) is a schematic and is not
generated here. `scripts/explore_theorem2.jl` is an exploratory diagnostic for the Theorem 2
revision (coupling constant K, candidate noisy/coupled radius, current vs. normalized kernel);
`gen_theorem2_envelopes.jl` / `plot_theorem2_envelopes.jl` produce the preliminary envelope figures
for the draft Theorem 2′ in the lifted topology (`figures/prelim_theorem2_lifted_Delta=*.pdf`);
`explore_residual_term.jl` checks each inequality of Theorem 1's residual-Hessian bound. Costs are indicative, on 20 threads.

**Configuration.** Constants shared by all experiments (kernel width range, interval, minimal
separation Δ, dictionary seed) live in `scripts/setup.jl`. Each `gen_*.jl` starts with a
single `cfg = (...)` block holding everything specific to that experiment. The configuration
is written as `# key = value` lines at the top of every CSV, so each data file records the
setup that produced it.

**Environment variables.**
- `QUICK=1` runs every experiment with tiny Monte Carlo sizes (seconds) and writes to `quick/`.
  Use it to check a change end to end before a long run.
- `PSF_OUT=<dir>` writes `results/` and `figures/` under `<dir>`, e.g. to keep a re-run with
  a modified setup next to the submitted figures.

**Randomness.** Dictionaries are drawn once per `(p, q)` with
`MersenneTwister(DICT_SEED + 10_000p + q)`, which reproduces the dictionaries of the
submitted figures exactly. Every Monte Carlo job draws from its own stream
`seeded_rng(seed, tags...)`, so results do not depend on the number of threads.

## Library map

| File            | Contents (paper reference) |
|-----------------|----------------------------|
| `kernels.jl`    | u-Laplace PSF and its shape derivatives up to order 3; unit-speed reparametrization (Sec. IV-B); unit-energy `NormalizedLaplaceKernel` (atom ⟂ its shape derivative) |
| `dictionary.jl` | random spike locations with minimal separation Δ (Sec. V) |
| `model.jl`      | `PsfProblem`, A(x) and derivatives, residual, Jacobian, Hessian (Thm. 1 proof); ŷ(x), projected residual, Kaufman Jacobian, H(θ(x)), H_vp (Eq. projected-hessian) |
| `constants.jl`  | σ_k (Lemma thm:sigmas), unmixing metric ρ (Eq. rho), coherence μ_k (Thm. coherence) |
| `bounds.jl`     | Thm. least-squares-basin coefficients and radius; K of Lemma thm:projected-envelope; c_vp and Thm. radii-comparison; stability bounds |
| `sampling.jl`   | noise at a given SNR, perturbations in ρ or ℓ₂, Monte Carlo landscape probes, threaded map |
| `solvers.jl`    | Levenberg–Marquardt (LeastSquaresOptim); traced LM / Gauss–Newton / gradient descent |
| `io.jl`         | self-describing CSV tables |

See `REFACTOR_NOTES.md` for how this code relates to the pre-refactor scripts and to the
statements in the paper.
