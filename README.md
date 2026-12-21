# PsfUnmixing

Code for the research article *Local Geometry of Least Squares for Unmixing Signals with Parameter-Dependent
Dictionaries* (S. Michelena, M. Ferreira Da Costa, J. Picheral).

- `src/` — the `PsfUnmixing` Julia package.
- `scripts/` — Every experiment has a **data** script (`gen_*.jl`, writes `results/*.csv`) and a **plot**
  script (`plot_*.jl`, reads the CSV and writes `figures/*.pdf`).

## Setup

Julia ≥ 1.11. Plots use matplotlib through PyPlot and LaTeX text rendering (a `latex`
installation is required).

```sh
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project -e 'using Pkg; Pkg.test()'          # optional
```

## Reproducing the figures

```sh
julia --project=scripts -t auto scripts/gen_coherence_radii.jl    # data → results/
julia --project=scripts scripts/plot_coherence_radii.jl           # figure → figures/
```

| Figure | Output PDF(s) in `figures/`                                | Data script                 | Plot script                  | Cost |
|-------------------------------|------------------------------------------------------------|-----------------------------|------------------------------|------|
| Kernels and coherence         | prelim_kernels_coherence.pdf                               | gen_kernels.jl + gen_coherence_functions.jl | plot_kernels_coherence.jl | seconds (profiles); coherence functions not measured |
| Coherence constants           | prelim_coherence_constants_.pdf                    | gen_coherence_constants.jl (then SIGMAS=1 gen_coherence_constants.jl) | plot_coherence_constants.jl | not measured |
| Convexity radii vs separation | prelim_coherence_radii_[].pdf, prelim_coherence_radii_joint.pdf, prelim_coherence_radii_column.pdf | gen_coherence_radii.jl | plot_coherence_radii.jl | not measured |
| Convexity radii vs SNR        | prelim_coherence_radii_snr_[].pdf                    | gen_coherence_radii_snr.jl  | plot_coherence_radii_snr.jl  | not measured |
| Stability                     | prelim_stability_normalized.pdf                            | gen_stability_hat.jl        | plot_stability_hat.jl        | not measured |
| Iterations to convergence     | prelim_iterations_setups_gd.pdf                            | gen_iterations_setups.jl + gen_radii_table.jl (after gen_theorem2x_envelopes.jl) | plot_iterations_setups.jl | ~9 h (18 threads; restartable) + radii table not measured |
| Envelopes (not in the paper)  | prelim_theorem2x_envelopes.pdf                             | gen_theorem2x_envelopes.jl  | plot_theorem2x_envelopes.jl  | ~1 h (18 threads) |
| Loss contours (not in the paper) | prelim_loss_contours.pdf, prelim_loss_contours_symlog.pdf | gen_loss_contours.jl (AXES=symlog for the symlog version) | plot_loss_contours.jl | not measured |

**Configuration.** Constants shared by all experiments (kernel width range, torus interval, support
separation Δ, dictionary seed) are contained in `scripts/setup.jl`. Each `gen_*.jl` script starts with a
single `cfg = (...)` block holding everything specific to that experiment.

**Environment variables.**
- `QUICK=1` runs every experiment with small Monte Carlo sizes (seconds) and writes to `quick/`.
- `PSF_OUT=<dir>` writes `results/` and `figures/` under `<dir>`.


**Randomness.** Dictionaries are drawn once per `(p, q)` with
`MersenneTwister(DICT_SEED + 10_000p + q)`. Every Monte Carlo job draws from its own stream
`seeded_rng(seed, tags...)`, so results do not depend on the number of threads.

## Library map

| File            | Contents |
|-----------------|----------------------------|
| `kernels.jl`    | Unit-energy, unit-speed u-Laplace PSF and its shape derivatives up to order 3|
| `dictionary.jl` | random spike locations with minimal separation Δ |
| `model.jl`      | `PsfProblem`, A(x) and derivatives, residual, Jacobian, Hessian, lift map ŷ(x), projected residual, Kaufman Jacobian, H(θ(x)), H_vp(x) |
| `constants.jl`  | Lipschitz constants σ_k, projected noise constants ω_k, unmixing metric ρ, coherence μ_kl |
| `bounds.jl`     | Theorem bounds |
| `sampling.jl`   | seeded RNG streams (seeded_rng), noise at a given SNR (noise), thread-safe progress meter (Progress, tick!), threaded map (tmap) |
| `solvers.jl`    | Levenberg–Marquardt on the joint and projected problems (lm_ls, lm_vp, through LeastSquaresOptim); lm_vp computes the empirical minimizer |
| `io.jl`         | self-describing CSV tables |

See `REFACTOR_NOTES.md` for how this code relates to the pre-refactor scripts and to the
statements in the paper.
