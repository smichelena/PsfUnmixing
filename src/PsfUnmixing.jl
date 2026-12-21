"""
    PsfUnmixing

Library behind "Local Geometry of Least Squares for Unmixing Signals with
Parameter-Dependent Dictionaries". Files, in dependency order:

- `kernels.jl`    unit-energy, unit-speed u-Laplace PSF and its shape derivatives
- `dictionary.jl` random spike locations with minimal separation Δ
- `model.jl`      A(x), residual, Jacobian, Hessian; variable-projection counterparts
- `fastmodel.jl`  loss and gradient on the atom supports (gradient descent)
- `constants.jl`  spectral constants σ_k, noise constants ω_k, tail correlations
- `bounds.jl`     Theorem 1 coefficients and radius, Theorem 2 ingredients, projected noise slope
- `sampling.jl`   seeded RNG streams, noise at a given SNR, progress meter, threaded map
- `solvers.jl`    Levenberg–Marquardt
- `io.jl`         self-describing CSV tables
"""
module PsfUnmixing

using LinearAlgebra, Random
using SpecialFunctions: gamma
using LeastSquaresOptim: LeastSquaresProblem, LevenbergMarquardt, optimize!

include("kernels.jl")
include("dictionary.jl")
include("model.jl")
include("fastmodel.jl")
include("constants.jl")
include("bounds.jl")
include("sampling.jl")
include("solvers.jl")
include("io.jl")

# kernels
export NormalizedLaplaceKernel, kernel_derivs, psf, width, arclength
# dictionary and model
export generate_spike_groups
export PsfProblem, nblocks, ncoef, blockranges, atoms, dictionary, block
export residual, loss, jacobian, hessian
export yhat, residual_vp, loss_vp, jacobian_vp, hessian_lifted, schur_x
export AtomWorkspace, support_halfwidth, loss_grad!, loss_vp_grad!
# constants and bounds
export block_norm_sup, spectral_constants, noise_constants
export correlation_tail, neighbor_sum
export ls_envelope, ls_radius, local_cr0, derivative_norm, arrow_norm, noise_slope
export coupling_beta
export vp_base_point
export residual_curvature, residual_first_order, theorem1_coefficients
# sampling, solvers, io
export seeded_rng, noise, Progress, tick!, tmap
export lm_ls, lm_vp
export save_table, load_table, select

end
