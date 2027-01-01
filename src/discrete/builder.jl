module Discrete
using Printf
using LinearAlgebra
using ..Spectral
using ..Interp
include("kernel.jl")

# Julia 1.6 uses Val(true) for column-pivoted QR.
const _column_pivot = isdefined(LinearAlgebra, :ColumnNorm) ? LinearAlgebra.ColumnNorm() : Val(true)

function ωQR(kernel, rtol, print::Bool=true)
    # Start at the numerical rank and test the trailing block of R.
    # See Golub and Van Loan, Matrix Computations (4th ed.), p. 487.
    Nτ, Nω = size(kernel)

    σ = svd(kernel).S
    rank, err = 1, 0.0
    for (si, s) in enumerate(σ)
        if s / σ[1] < rtol
            rank = si - 1
            err = s / σ[1]
            break
        end
    end
    print && println("Kernel ϵ-rank = ", rank, ", rtol ≈ ", err)

    _, R, p = qr(kernel, _column_pivot)
    for idx = rank:min(Nτ, Nω)
        s2 = svd(R[idx:end, idx:end]).S
        if s2[1] / σ[1] < rtol
            rank = idx
            err = s2[1] / σ[1]
            break
        end
    end
    print && println("DLR rank      = ", rank, ", rtol ≈ ", err)

    return p[1:rank]
end

function τnQR(kernel, rank, print::Bool=true)
    print && println("Calculating τ and ωn grid with kernel size $(size(kernel))")
    @assert rank == size(kernel,2)
    p = qr(transpose(kernel), _column_pivot).p
    return p[1:min(rank,length(p))]
end

"""
    build(dlrGrid, print::Bool=true)

Select real poles from the discretized kernel, then sample the resulting
basis in imaginary time and on the two Matsubara frequency grids.
"""
function build(dlrGrid, print::Bool=true)
    degree = 24 # number of Chebyshev nodes in each panel
    rtol = dlrGrid.rtol
    τ = τChebyGrid(dlrGrid, degree, print)
    ω = ωChebyGrid(dlrGrid, degree, print)

    print && println("minimal τ = $(minimum([(τ.grid[i]-τ.grid[i-1]) for i in 2:τ.ngrid]))")
    print && println("minimal ω = $(minimum([(ω.grid[i]-ω.grid[i-1]) for i in 2:ω.ngrid]))")

    print && println("τ grid size = $(τ.ngrid)")
    print && println("ω grid size = $(ω.ngrid)")

    kernel = preciseKernelT(dlrGrid, τ, ω, print)
    if dlrGrid.symmetry != :sym
        testInterpolation(dlrGrid, τ, ω, kernel, print)
    end
    ωIndex = ωQR(kernel, rtol, print)
    ωGrid = sort(ω.grid[ωIndex])
    return _sample_grids(dlrGrid, ωGrid, τ, kernel[:, ωIndex], print)
end

# Functional and discrete construction differ only in how the poles and
# their time kernel are obtained. Keep the sampling and row order common.
function _sample_grids(dlrGrid, ωGrid, τ, kernel, print)
    rank = length(ωGrid)
    τGrid = sort(τ.grid[τnQR(kernel, rank, print)])
    n, fermion, boson = preciseKernelΩn(dlrGrid, ωGrid, print)
    nFermiGrid = sort(n[τnQR(fermion, rank, print)])
    nBoseGrid = sort(n[τnQR(boson, rank, print)])

    print && @printf("%5s  %32s  %32s  %11s  %11s\n", "index", "real freq", "tau", "fermi ωn", "bose ωn")
    for r = 1:rank
        print && @printf("%5i  %32.17g  %32.17g  %16i %16i\n", r, ωGrid[r], τGrid[r], nFermiGrid[r], nBoseGrid[r])
    end

    return ωGrid, τGrid, nFermiGrid, nBoseGrid
end
end
