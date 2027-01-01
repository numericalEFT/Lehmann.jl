module Functional

using LinearAlgebra: norm, I
using Printf

using ..Discrete

const Float = BigFloat

include("kernel.jl")
include("findmax.jl")

mutable struct Basis
    Λ::Float
    rtol::Float

    N::Int # number of basis
    grid::Vector{Float} # grid for the basis
    residual::Vector{Float} # achieved error by each basis
    Q::Matrix{Float} # K = Q*R
    proj::Matrix{Float} # the overlap of basis functions <K(g_i), K(g_j)>

    candidate::Vector{Float}
    candidateResidual::Vector{Float}

    function Basis(Λ, rtol)
        _Q = Matrix{Float}(undef, (0, 0))
        return new(Λ, rtol, 0, [], [], _Q, similar(_Q), [], [])
    end
end

function addBasis!(basis, proj, g0::Float)
    basis.N += 1
    if basis.N == 1
        idx = 1
        basis.grid = [g0,]
        basis.Q = zeros(Float, (basis.N, basis.N))
        basis.Q[1, 1] = 1 / sqrt(proj(basis.Λ, g0, g0))
        basis.proj = projKernel(basis, proj)
    else
        idx = searchsortedlast(basis.grid, g0) + 1

        insert!(basis.grid, idx, g0)
        basis.proj = projKernel(basis, proj)
        _Q = copy(basis.Q)
        basis.Q = zeros(Float, (basis.N, basis.N))
        basis.Q[1:idx-1, 1:idx-1] = _Q[1:idx-1, 1:idx-1]
        basis.Q[1:idx-1, idx+1:end] = _Q[1:idx-1, idx:end]
        basis.Q[idx+1:end, 1:idx-1] = _Q[idx:end, 1:idx-1]
        basis.Q[idx+1:end, idx+1:end] = _Q[idx:end, idx:end]
        basis.Q[idx, :] = mGramSchmidt(basis, idx)
    end

    scanResidual!(basis, proj)
    insert!(basis.residual, idx, maximum(basis.candidateResidual)) # record error after the new grid is added
    return idx
end

function scanResidual!(basis, proj)
    grids = copy(basis.grid)
    if basis.grid[1] > Float(0)
        insert!(grids, 1, Float(0))
    end
    if basis.grid[end] < basis.Λ
        push!(grids, basis.Λ)
    end
    resize!(basis.candidate, length(grids) - 1)
    resize!(basis.candidateResidual, length(grids) - 1)

    for i = 1:length(grids)-1
        g = findCandidate(basis, proj, grids[i], grids[i+1])
        basis.candidate[i] = g
        basis.candidateResidual[i] = Residual(basis, proj, g)
    end
end

function printCandidate(basis, idx)
    lower = (idx == 1) ? 0 : basis.grid[idx-1]
    upper = (idx == basis.N) ? basis.Λ : basis.grid[idx+1]

    @printf("%3i : ω=%24.8f ∈ (%24.8f, %24.8f) -> error=%24.16g\n", basis.N, basis.grid[idx], lower, upper, basis.residual[idx])
end

function QR(Λ, rtol, proj, g0; N=nothing, verbose=false)
    basis = Basis(Λ, rtol)
    for g in g0
        idx = addBasis!(basis, proj, Float(g))
        verbose && printCandidate(basis, idx)
    end

    maxResidual, ωi = findmax(basis.candidateResidual)

    while isnothing(N) ? maxResidual > rtol / 10 : basis.N < N
        newω = basis.candidate[ωi]
        idx = addBasis!(basis, proj, newω)
        verbose && printCandidate(basis, idx)

        maxResidual, ωi = findmax(basis.candidateResidual)
    end
    if verbose
        println("Max orthogonalization error = ", maximum(abs, basis.Q * basis.proj * basis.Q' - I))
        @printf("residual = %.10e\n", maxResidual)
    end
    return basis
end

"""
    projqq(basis, q1::Vector{Float}, q2::Vector{Float})

return ``\\left<q1, q2\\right> = \\sum_{jk} c_j d_k \\left<K_j, K_k\\right>``
where ``q_1=\\sum_j c_j K_j`` and ``q_2=\\sum_k d_k K_k``
"""
projqq(basis, q1::Vector{Float}, q2::Vector{Float}) = q1' * basis.proj * q2

"""
    function projKernel(basis, proj)

``\\left<K(g_i), K(g_j)\\right>``
"""
function projKernel(basis, proj)
    K = zeros(Float, (basis.N, basis.N))
    for i = 1:basis.N
        for j = 1:basis.N
            K[i, j] = proj(basis.Λ, basis.grid[i], basis.grid[j])
        end
    end
    return K
end

"""
modified Gram-Schmidt process
"""
function mGramSchmidt(basis, idx)
    qnew = zeros(Float, basis.N)
    qnew[idx] = 1

    for qi = 1:basis.N
        if qi == idx
            continue
        end
        q = basis.Q[qi, :]
        qnew -= projqq(basis, q, qnew) .* q  # <q, qnew> q
    end
    return qnew / sqrt(projqq(basis, qnew, qnew))
end

function Residual(basis, proj, g::Float)
    # norm2 = proj(g, g) - \sum_i (<qi, K_g>)^2
    # qi=\sum_j Q_ij K_j ==> (<qi, K_g>)^2 = (\sum_j Q_ij <K_j, K_g>)^2 = \sum_jk Q_ij*Q_ik <K_j, K_g>*<K_k, Kg>

    KK = [proj(basis.Λ, gj, g) for gj in basis.grid]
    norm2 = proj(basis.Λ, g, g) - (norm(basis.Q * KK))^2

    return norm2 < 0 ? Float(0) : sqrt(norm2)
end

"""
    build(dlrGrid, print::Bool=true)

Construct the real-frequency, imaginary-time and Matsubara grids for
a DLR with particle-hole symmetry (`:ph`) or antisymmetry (`:pha`).
"""
function build(dlrGrid, print::Bool=true)
    print && println("Using the functional algorithm to build DLR ...")
    Λ = Float(dlrGrid.Λ)
    rtol = Float(dlrGrid.rtol)
    symmetry = dlrGrid.symmetry
    print && println("Building ω grid ... ")
    ωBasis = if symmetry == :ph
        QR(Λ, rtol, projPH_ω, [zero(Λ), Λ], verbose=print)
    elseif symmetry == :pha
        QR(Λ, rtol, projPHA_ω, [Λ], verbose=print)
    else
        error("Functional algorithm for the symmetry $symmetry has not yet been implemented!")
    end

    ωGrid = Float64.(ωBasis.grid)
    degree = 128
    τ = Discrete.τChebyGrid(dlrGrid, degree, print)
    kernel = Discrete.preciseKernelT(dlrGrid, τ, ωGrid, print)
    Discrete.testInterpolation(dlrGrid, τ, ωGrid, kernel, print)

    return Discrete._sample_grids(dlrGrid, ωGrid, τ, kernel, print)
end

end
