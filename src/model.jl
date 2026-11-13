# Separable PSF-unmixing model (Secs. II and IV, main.tex).
#
# Notation follows the paper: nonlinear shape parameters x ∈ Ω = [xmin, xmax]^p, linear
# weights y ∈ ℝ^d with d = Σᵢ qᵢ, observation z = A(x)y + w, residual r(θ) = z − A(x)y,
# loss L(θ) = ½‖r(θ)‖², θ = (x, y). Column j of A(x) is g(x_i, t − t_j) where i is the block
# (group) containing location t_j.

"""
    PsfProblem(kernel, t, locs, xmin, xmax)

PSF-unmixing instance: sampling grid `t` (length N), spike locations `locs[i]` of block
i = 1..p, and feasible set Ω = [xmin, xmax]^p for the shape parameters.
"""
struct PsfProblem{K}
    kernel::K
    t::Vector{Float64}
    locs::Vector{Vector{Float64}}
    xmin::Float64
    xmax::Float64
end

"Number of blocks p (= number of nonlinear parameters)."
nblocks(P::PsfProblem) = length(P.locs)

"Number of columns d of A(x) (= number of linear parameters)."
ncoef(P::PsfProblem) = sum(length, P.locs)

"Column ranges of the blocks of A(x)."
function blockranges(P::PsfProblem)
    stops = cumsum(length.(P.locs))
    return [(stop-length(l)+1):stop for (stop, l) in zip(stops, P.locs)]
end

"""
    atoms(P, x, Val(n)) -> (A, A₁, …, Aₙ)

Dictionary A(x) ∈ ℝ^{N×d} and its column-wise derivatives (n ≤ 3): column j of Aₖ is
∂ᵏ/∂x_iᵏ a_j(x_i), with i the block of column j. Computed in a single pass.
"""
function atoms(P::PsfProblem, x::AbstractVector, ::Val{n}) where {n}
    N, d = length(P.t), ncoef(P)
    mats = ntuple(_ -> Matrix{Float64}(undef, N, d), Val(n + 1))
    j = 0
    for (i, locs_i) in enumerate(P.locs), c in locs_i
        j += 1
        @inbounds for m in 1:N
            g = kernel_derivs(P.kernel, x[i], P.t[m] - c)
            for k in 1:(n+1)
                mats[k][m, j] = g[k]
            end
        end
    end
    return mats
end

"Dictionary matrix A(x)."
dictionary(P::PsfProblem, x) = atoms(P, x, Val(0))[1]

"""
    block(P, i, xi, k) -> ∂ₖAᵢ(xᵢ) ∈ ℝ^{N×qᵢ}

k-th derivative of the i-th column block (Lemma thm:sigmas).
"""
block(P::PsfProblem, i::Int, xi::Real, k::Int) =
    [kernel_derivs(P.kernel, xi, tm - c)[k+1] for tm in P.t, c in P.locs[i]]

# N×p matrix whose i-th column is Σ_{j ∈ block i} y_j M[:, j]  (i.e. (DA(x)[eᵢ]) y for M = A₁)
function blockcombine(P::PsfProblem, M::AbstractMatrix, y::AbstractVector)
    return reduce(hcat, [M[:, J] * y[J] for J in blockranges(P)])
end

# ---------------------------------------------------------------- least squares (θ = (x, y))

"Residual r(θ) = z − A(x)y  (Eq. residual)."
residual(P::PsfProblem, x, y, z) = z - dictionary(P, x) * y

"Loss L(θ) = ½‖z − A(x)y‖²  (Eq. lstq)."
loss(P::PsfProblem, x, y, z) = sum(abs2, residual(P, x, y, z)) / 2

"""
    jacobian(P, x, y) -> J(θ) ∈ ℝ^{N×(p+d)}

Jacobian of the residual, `J = −[(DA(x)[·])y, A(x)]`; columns ordered as θ = (x, y).
"""
function jacobian(P::PsfProblem, x, y)
    A, A1 = atoms(P, x, Val(1))
    return -hcat(blockcombine(P, A1, y), A)
end

"""
    hessian(P, x, y, z) -> H(θ) ∈ ℝ^{(p+d)×(p+d)}

Full Hessian of the loss, `H = JᵀJ + Σₗ rₗ ∇²rₗ` (proof of Thm. least-squares-basin).
"""
function hessian(P::PsfProblem, x, y, z)
    A, A1, A2 = atoms(P, x, Val(2))
    J = -hcat(blockcombine(P, A1, y), A)
    return J' * J + _residual_hessian(P, A1, A2, y, z - A * y)
end

"""
    residual_hessian(P, x, y, v) -> M_θ(v) = Σₗ vₗ ∇²rₗ(θ)

Residual part of the Hessian evaluated with an arbitrary vector `v` in place of the residual,
so that `hessian = JᵀJ + residual_hessian(P, x, y, r(θ))`. Its yy-block vanishes (the model is
linear in y).
"""
function residual_hessian(P::PsfProblem, x, y, v)
    _, A1, A2 = atoms(P, x, Val(2))
    return _residual_hessian(P, A1, A2, y, v)
end

function _residual_hessian(P, A1, A2, y, v)
    p = nblocks(P)
    M = zeros(p + ncoef(P), p + ncoef(P))
    for (i, J_i) in enumerate(blockranges(P))
        M[i, i] = -dot(v, A2[:, J_i] * y[J_i])
        for j in J_i
            M[i, p+j] = M[p+j, i] = -dot(v, view(A1, :, j))
        end
    end
    return M
end

# --------------------------------------------------------------- variable projection (x only)

"Optimal linear weights ŷ(x) = A(x)⁺z."
yhat(P::PsfProblem, x, z) = dictionary(P, x) \ z

"Projected residual (I − A(x)A(x)⁺)z."
residual_vp(P::PsfProblem, x, z) = (A = dictionary(P, x); z - A * (A \ z))

"Projected loss L_vp(x) = ½‖(I − A(x)A(x)⁺)z‖²  (Eq. projected-lstq)."
loss_vp(P::PsfProblem, x, z) = sum(abs2, residual_vp(P, x, z)) / 2

"""
    jacobian_vp(P, x, z) -> ℝ^{N×p}

Kaufman approximation of the projected-residual Jacobian, `−(I − AA⁺)(DA(x)[·])ŷ(x)`. It
yields the exact gradient `∇L_vp = jacobian_vpᵀ residual_vp`.
"""
function jacobian_vp(P::PsfProblem, x, z)
    A, A1 = atoms(P, x, Val(1))
    F = qr(A, ColumnNorm())   # pivoted: tolerates numerically rank-deficient A far from x⋆
    B = blockcombine(P, A1, F \ z)
    Q = Matrix(F.Q)
    return -(B - Q * (Q' * B))
end

"Full Hessian on the optimal-value surface, H(θ(x)) with θ(x) = (x, ŷ(x))."
hessian_lifted(P::PsfProblem, x, z) = hessian(P, x, yhat(P, x, z), z)

"""
    schur_x(H, p; reg = 1e-8) -> H_xx − H_xy (H_yy + reg·I)⁻¹ H_yx

Schur complement on the first `p` coordinates. Applied to `hessian_lifted` it gives the
projected Hessian H_vp(x) = Dθ(x)ᵀ H(θ(x)) Dθ(x)  (Eq. projected-hessian). H_yy = AᵀA; the
small shift `reg` keeps it invertible far from x⋆, where A(x) can be numerically rank deficient.
"""
function schur_x(H::AbstractMatrix, p::Int; reg = 1e-8)
    X, Y = 1:p, (p+1):size(H, 1)
    return H[X, X] - H[X, Y] * (Symmetric(H[Y, Y] + reg * I) \ H[Y, X])
end

"Projected Hessian H_vp(x)  (Eq. projected-hessian)."
hessian_vp(P::PsfProblem, x, z; reg = 1e-8) = schur_x(hessian_lifted(P, x, z), nblocks(P); reg)
