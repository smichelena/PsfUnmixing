# Refactor notes (branch `refactor`)

How the new library and scripts relate to the pre-refactor notebooks and scripts (last
state: commit `63cefdb`) and to the statements in `main.tex`. Sections A–B change or may
change figures; section C should not change them visibly.

## A. Bugs fixed (affected figures will change)

1. **LS analytical envelope** (`fig:ls-envelopes`, `fig:noisy-envelopes`). The old
   `empirical_basins.jl` used `c1 = c_{r,0}c_{r,1} + 2‖J⋆‖` and `c2 = (‖w‖ + c_{r,1})c_{r,2}`.
   That drops the `1 +` of c₂ (curvature term ‖ΔJ‖²) and puts `‖w‖c_{r,2}` on ρ² instead of ρ.
   The new code follows Thm. least-squares-basin, as `empirical_convergence_radius_vp.jl`
   already did: `c1 = 2‖J⋆‖ + c_{r,0}c_{r,1} + ‖w‖c_{r,2}`, `c2 = 1 + c_{r,1}c_{r,2}`
   (`ls_envelope_coefficients`). Measured effect (full run, analytical radius as
   ρ/‖θ⋆‖_ρ): noiseless unchanged (5.8e-6 for (2,1), 1.1e-6 for (5,5)); at 0 dB about 8×
   smaller (4.2e-6 → 5.1e-7 for (2,1), 9.7e-7 → 1.4e-7 for (5,5)). The red curve of
   `fig:noisy-envelopes` therefore falls below the plotted range (x ≥ 4e-7).
2. **σ₀ in the LS basin experiment** was computed from the first-derivative kernel (typo).
   σ₀ is now `√p maxᵢ sup‖Aᵢ‖` (Lemma thm:sigmas) everywhere. The convergence-radius script
   also omitted the √p.
3. **Noisy VP envelope figure** (`fig:varpro-noisy-envelopes`). The noiseless and 0 dB CSVs
   had different column layouts, so the black dash-dot "baseline" was the H_vp Weyl envelope
   instead of the lifted envelope. Fixed. The orange Weyl-envelope curve listed in the caption
   is now drawn: the old 0 dB file did not contain it.
4. **Convergence-regions legend.** The global legend swapped r_sc and r_conv relative to the
   panels and the caption, and labelled the band `r_{vp,u}, r_{vp,u}`. Fixed.
5. **Reproducibility.** Monte Carlo perturbations used the unseeded default RNG on each worker,
   so results could not be reproduced. Every job now has its own seeded stream.

## B. Code vs. paper — kept as in the submitted figures, needs a decision

Theorem 2 related:

1. **K in Lemma thm:projected-envelope.** `‖∇²_{yy}L⁻¹‖ = ‖(AᵀA)⁻¹‖ = σ_min(A(x))⁻²`, but the
   Lemma (and its proof) write σ_min(A(x))⁻¹. `coupling_K(P, x, z)` implements the pointwise
   K(x) with σ_min⁻². In the proof's Schur expansion, the difference of the cross terms
   involves both θ(x) and θ(x⋆), which is where a uniform (sup over Ω) K comes in.
2. **Thm. radii-comparison divides by c_vp; the submitted figure did not.** It plotted
   `√k_vp r_LS/‖x⋆‖` and `k_vp r_LS/‖x⋆‖`. At N = 10⁴, c_vp ranges from 6.6e3 to 6.1e4 over
   the 8 (u, p, q) panels, so dividing by it moves the analytical band 4–5 decades to the
   left of the empirical radii. Switch: `divide_by_cvp` in
   `gen_convergence_regions.jl`; r_LS, k_vp and c_vp are also stored in the CSV.
3. **σ̃_min = min_Ω σ_min(A(x))** is replaced by σ_min(A(x⋆)) (c_vp, VP stability bound).
4. **VP "analytical prediction"** in `fig:vp-envelopes` / `fig:varpro-noisy-envelopes` is
   `vp_curvature_envelope`: `2‖J⋆‖t + t²` with t the lifted ρ-distance. It contains neither K
   nor the residual-Hessian term, i.e. it is not Lemma thm:projected-envelope combined with
   Eq. rho-lift-bound. This is the natural place to plug the revised bound.

Other:

5. Thm. 1 in the figures uses ‖J(θ⋆)‖ and c_{r,0} evaluated at θ⋆ rather than
   `σ₁‖y⋆‖ + σ₀` and `σ₂‖y⋆‖ + 2σ₁` (keyword arguments of `ls_envelope_coefficients`).
6. Stability bounds use the RMS value `σ_w‖J‖_F` for ‖Jᵀw‖, α = σ_min(J)², and, for VP,
   σ_w where Lemma vp-stability has ‖w‖ (a factor √N smaller). See `gen_stability.jl`.
7. Coherence evaluates the correlation at exactly |m|Δ (paper: sup over |δ| ≥ |m|Δ) and
   truncates the sum to |m| ≤ M, with M = 2 for k ∈ {0, 1} and M = 3 for k ∈ {2, 3}.
8. Convergence success is the fixed tolerance `(ρ(θ̂, θ⋆)/‖θ⋆‖_ρ)² ≤ 10⁻²`. The paper says
   "within the stability tolerance predicted by Lemma vp-stability".
9. The paper says N = 10⁴ throughout; the basin experiments use N = 1000. Spikes and samples
   live in [−1, 1] (the paper writes [−T/2, T/2]).
10. Stability: x₀ is uniform on Ω, while the text says "initialized inside their basins".
11. VP basin experiment: perturbation directions in the positive orthant (`positive = true`);
    the convergence and trace experiments use Gaussian directions.
12. The solver-trace data are at 0 dB SNR; the paper does not state the SNR for that figure.

## C. Changes without expected visible effect

- **Dictionaries.** One per (p, q), shared by all experiments, as stated in Sec. V:
  `MersenneTwister(20250208 + 10_000p + q)` reproduces the dictionaries of the basin and
  trace figures bit for bit. Convergence regions (old seed 20250209) and stability (old seed
  1234 + …) now use the same dictionaries as the other experiments. Visible consequence for
  (p, q) = (5, 5) in the stability experiment: cond(J(θ⋆)) ≈ 55 and cond(J_vp(x⋆)) ≈ 1.2,
  where Sec. V-B quotes 45 and 1.7 (old dictionary); (2, 1) is unchanged (27.7 and 1.4). To use
  an old dictionary, pass `dict_rng` to `paper_problem` (see its docstring).
- **Noise.** A single model: ‖w‖ = ‖s‖·10^(−SNR/20) with a uniformly random direction. The
  stability and sphere experiments used i.i.d. Gaussian noise with the same expected norm, and
  the stability bounds use σ_w = ‖w‖/√N, equal to the old σ.
- Minimum eigenvalue and Weyl envelope are computed on the same perturbation samples (they
  were separate draws). In the convergence experiment, λ_min(H_vp) and LM success use the same
  initializations.
- GN/LM traces solve each step as a least-squares problem with pivoted QR instead of the
  normal equations: the same in exact arithmetic, and no longer crashes on rank-deficient J.
- Plot ribbons are opaque (colour blended with white) everywhere, and PDFs are written
  directly (no SVG + `rsvg-convert`). The noiseless LS Weyl envelope is dashed, as in the caption.

## D. Removed

All notebooks, the top-level experiment scripts, the Gaussian/Lorentzian kernels and the
ICASSP experiments (they used an API that no longer existed). They remain in git history
(commit `63cefdb`).

## Verification

- `test/runtests.jl`: kernel derivatives, unit-speed normalisation ‖∂ₓg‖_{L²} = 1, Jacobian,
  Hessian, VP gradient and VP Hessian against ForwardDiff; spike sampler; solvers; CSV I/O.
- Against the pre-refactor functions on identical inputs (N = 1000, (p, q) ∈ {(2,1), (5,5)}):
  A and its derivatives, J, H, the VP residual, Jacobian and Hessian, σ₁–σ₃ and μ₀–μ₃ agree
  to ≤ 1e-15 relative.
- Full-scale re-run of every experiment except convergence regions (20 threads: spheres 4 s,
  coherence 3 min, LS basins 2 min, VP basins 3 min, solver traces 29 min, stability 4 min).
  Figures compared side by side with the submitted PDFs:
  - coherence, coherence-decay, ls-envelopes, vp-envelopes: match up to Monte Carlo noise;
  - noisy-envelopes: matches except for the analytical curve (item A1);
  - varpro-noisy-envelopes: matches; it now also shows the Weyl curve and the corrected baseline (A3);
  - var-pro spheres: same geometry; the colouring depends on the noise draw (old draw unseeded);
  - stability: (2, 1) matches the old CSV; (5, 5) changes with the dictionary (section C);
  - optim-behavior: u = 5 matches. For u = 1/2, the mean VP Gauss–Newton gradient plateaus near
    1e-3 because 1 of the 10 realizations cycles (‖∇L‖ ≈ 0.06), while the other 9 reach 1e-13.
    The old normal-equation solve raises `SingularException` on that same realization. The
    mean over realizations is fragile here; a median would be robust.
