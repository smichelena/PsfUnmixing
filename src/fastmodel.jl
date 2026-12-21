# Fast loss and gradient for iterative solvers that need many evaluations (scripts/gen_iterations_setups.jl).
#
# Each atom and its first shape derivative are evaluated only on the grid points within a fixed multiple of its width
# (`support_halfwidth`; beyond it both are below ~1e-23 of their peak), into preallocated buffers, and the factors that
# depend on the shape only (width, amplitude) are computed once per column. For VP one solve of the d×d normal equations
# gives ŷ(x), the residual, the loss and the exact gradient ∇L_vp(x)_i = −Σ_{j∈block i} ŷ_j⟨∂a_j, r⟩: the Golub–Pereyra and
# Kaufman Jacobians give the same gradient, since the term Kaufman drops is orthogonal to r, so no Jacobian is formed.

"""
    support_halfwidth(K, s)

Half-width of the support used for the atoms of shape `s`: `w(s)·60^{1/u}` for the u-Laplace kernel, beyond which the atom
and its first shape derivative are below exp(−60)·poly ≈ 1e-23 of their peak. `Inf` (whole grid) for other kernels.
"""
support_halfwidth(_, _) = Inf
support_halfwidth(K::NormalizedLaplaceKernel, s) = width(K, s) * 60^(1 / K.u)

"""
    AtomWorkspace(P)

Buffers for `loss_grad!` and `loss_vp_grad!`: column j of A(x) is stored on its support `R[j]` (grid indices) as
`V0[1:length(R[j]), j]`, its shape derivative as `V1[…, j]`; both are zero elsewhere. One workspace per thread.
"""
struct AtomWorkspace
    R::Vector{UnitRange{Int}}
    V0::Matrix{Float64}
    V1::Matrix{Float64}
    blk::Vector{Int}          # block of each column
    r::Vector{Float64}        # residual
    G::Matrix{Float64}        # AᵀA (VP)
    b::Vector{Float64}        # Aᵀz (VP)
end
function AtomWorkspace(P::PsfProblem)
    N, d = length(P.t), ncoef(P)
    return AtomWorkspace(fill(1:0, d), zeros(N, d), zeros(N, d), [i for (i, l) in enumerate(P.locs) for _ in l],
                         zeros(N), zeros(d, d), zeros(d))
end

# value and first shape derivative of one atom (shape s, centre c) at the grid points t[R], into v0[1:length(R)], v1[…]
function _atom01!(v0, v1, K, s, c, t, R)
    @inbounds for (k, m) in enumerate(R)
        g = kernel_derivs(K, s, t[m] - c)
        v0[k], v1[k] = g[1], g[2]
    end
end
# normalized kernel: g = a·exp(−(|τ|/w)^u), ∂ₛg = g·c·(u(|τ|/w)^u − 1/2) with c = 2/√u (w' = cw, a' = −(c/2)a)
function _atom01!(v0, v1, K::NormalizedLaplaceKernel, s, c, t, R)
    u = K.u; cu = 2 / sqrt(u); w = K.wmin * exp(cu * s)
    a = K.scale / sqrt(2^(1 - 1 / u) * gamma(1 / u) / u * w); iw = 1 / w
    if u == 2
        @inbounds for (k, m) in enumerate(R)
            α = (t[m] - c) * iw; au = α * α; g = a * exp(-au)
            v0[k] = g; v1[k] = g * cu * (2au - 0.5)
        end
    else
        @inbounds for (k, m) in enumerate(R)
            au = (abs(t[m] - c) * iw)^u; g = a * exp(-au)
            v0[k] = g; v1[k] = g * cu * (u * au - 0.5)
        end
    end
end

function _atoms_support!(W::AtomWorkspace, P::PsfProblem, x)
    j = 0
    for (i, locs) in enumerate(P.locs)
        h = support_halfwidth(P.kernel, x[i])
        for c in locs
            j += 1
            R = isfinite(h) ? (searchsortedfirst(P.t, c - h):searchsortedlast(P.t, c + h)) : (1:length(P.t))
            W.R[j] = R
            _atom01!(view(W.V0, :, j), view(W.V1, :, j), P.kernel, x[i], c, P.t, R)
        end
    end
    return W
end

# ⟨column j of V, v⟩ over the support of column j
function _sdot(W::AtomWorkspace, V, j, v)
    s = 0.0
    @inbounds for (k, m) in enumerate(W.R[j])
        s += V[k, j] * v[m]
    end
    return s
end

# ⟨a_j, a_k⟩ over the overlap of the two supports
function _overlap(W::AtomWorkspace, j, k)
    Rj, Rk = W.R[j], W.R[k]
    lo, hi = max(first(Rj), first(Rk)), min(last(Rj), last(Rk))
    oj, ok = first(Rj) - 1, first(Rk) - 1
    s = 0.0
    @inbounds for m in lo:hi
        s += W.V0[m-oj, j] * W.V0[m-ok, k]
    end
    return s
end

# r = z − Σ_j y_j a_j
function _residual!(W::AtomWorkspace, z, y)
    r = copyto!(W.r, z)
    @inbounds for j in eachindex(W.R), (k, m) in enumerate(W.R[j])
        r[m] -= y[j] * W.V0[k, j]
    end
    return r
end

"""
    loss_grad!(W, P, x, y, z) -> (L, ∇L)

Loss L(θ) = ½‖z − A(x)y‖² and its gradient ∇L = J(θ)ᵀr = −[(Σ_{j∈block i} y_j⟨∂a_j, r⟩)_i ; (⟨a_j, r⟩)_j], evaluated on the atom
supports with the workspace `W = AtomWorkspace(P)`. Same values as `loss` and `jacobian(P, x, y)' * residual(P, x, y, z)`.
"""
function loss_grad!(W::AtomWorkspace, P::PsfProblem, x, y, z)
    _atoms_support!(W, P, x)
    r = _residual!(W, z, y)
    p, d = nblocks(P), ncoef(P)
    g = zeros(p + d)
    for j in 1:d
        g[W.blk[j]] -= y[j] * _sdot(W, W.V1, j, r)
        g[p+j] = -_sdot(W, W.V0, j, r)
    end
    return sum(abs2, r) / 2, g
end

"""
    loss_vp_grad!(W, P, x, z) -> (L_vp, ∇L_vp, ŷ)

Projected loss, its gradient and ŷ(x) from one evaluation of the atoms on their supports and one solve of the d×d normal
equations AᵀAŷ = Aᵀz (Cholesky; the pivoted QR of the dense A(x), as `yhat`, when κ(A) > 1e3). The gradient
∇L_vp(x)_i = −Σ_{j∈block i} ŷ_j⟨∂a_j, r⟩, r = z − Aŷ, is exact. Same values as `loss_vp`,
`jacobian_vp(P, x, z)' * residual_vp(P, x, z)` and `yhat` (for full-rank A(x)).
"""
function loss_vp_grad!(W::AtomWorkspace, P::PsfProblem, x, z)
    _atoms_support!(W, P, x)
    p, d = nblocks(P), ncoef(P)
    G, b = W.G, W.b
    for j in 1:d
        b[j] = _sdot(W, W.V0, j, z)
        for k in j:d
            G[j, k] = _overlap(W, j, k)
        end
    end
    # normal equations while A is well conditioned (error ~ κ(A)²·eps ≤ 1e-10); otherwise (degenerate widths) the pivoted QR
    # of the dense A(x), as `yhat`. κ(A) = κ(U) for AᵀA = UᵀU, estimated in the 1-norm.
    F = cholesky(Symmetric(G, :U); check = false)
    if issuccess(F) && LAPACK.trcon!('O', 'U', 'N', F.factors) > 1e-3
        ŷ = F \ b
    else
        A = zeros(length(P.t), d)
        for j in 1:d
            A[W.R[j], j] .= view(W.V0, 1:length(W.R[j]), j)
        end
        ŷ = A \ z
    end
    r = _residual!(W, z, ŷ)
    g = zeros(p)
    for j in 1:d
        g[W.blk[j]] -= ŷ[j] * _sdot(W, W.V1, j, r)
    end
    return sum(abs2, r) / 2, g, ŷ
end
