"""
    PsfUnmixing

Library behind "Local Geometry of Least Squares for Unmixing Signals with
Parameter-Dependent Dictionaries". Files, in dependency order:

- `kernels.jl`    u-Laplace PSFs and their shape derivatives (unit-speed reparametrization)
- `dictionary.jl` random spike locations with minimal separation Δ
- `model.jl`      A(x), residual, Jacobian, Hessian; variable-projection counterparts
- `constants.jl`  spectral constants σ_k, unmixing metric ρ, coherence μ_k
- `bounds.jl`     analytical bounds (Thm. 1, Lemma/Thm. 2 ingredients, stability)
- `sampling.jl`   noise, perturbations, Monte Carlo landscape probes, threaded map
- `solvers.jl`    Levenberg–Marquardt, traced LM / Gauss–Newton / gradient descent
- `io.jl`         self-describing CSV tables
"""
module PsfUnmixing

using LinearAlgebra, Random, Statistics
using QuadGK: quadgk
using SpecialFunctions: gamma
using LeastSquaresOptim: LeastSquaresProblem, LevenbergMarquardt, optimize!

include("kernels.jl")
include("dictionary.jl")
include("model.jl")
include("constants.jl")
include("bounds.jl")
include("sampling.jl")
include("solvers.jl")
include("io.jl")

# kernels
export LaplaceKernel, UnitSpeedLaplaceKernel, NormalizedLaplaceKernel, kernel_derivs, psf, width, arclength
# dictionary and model
export generate_spike_groups, min_separation
export PsfProblem, nblocks, ncoef, blockranges, atoms, dictionary, block
export residual, loss, jacobian, hessian, residual_hessian
export yhat, residual_vp, loss_vp, jacobian_vp, hessian_lifted, hessian_vp, schur_x
# constants and bounds
export block_norm_sup, spectral_constants, rho, rho_norm, coherence
export ls_envelope_coefficients, ls_envelope, ls_radius, local_cr0
export coupling_beta, coupling_K, c_vp, vp_radius_bounds, vp_curvature_envelope
export vp_base_point, vp_certified_envelope, vp_certified_envelope_lifted
export residual_first_order, theorem1_coefficients
export ls_stability_bound, vp_stability_bound
# sampling, solvers, io
export seeded_rng, noise, perturb_rho, perturb_l2, sweep_ls, sweep_vp, probe_vp, tmap, meanstd, summarize
export lm_ls, lm_vp, trace_lm, trace_gn, trace_gd
export save_table, load_table, select

end
