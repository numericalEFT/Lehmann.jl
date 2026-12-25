# Experimental common three-point sampling table. Load with include().
module Unified3

using Lehmann, DelimitedFiles, LinearAlgebra
import Lehmann: tau2matfreq, matfreq2tau, matfreq2matfreq
export FourierGrid

indices() = readdlm(joinpath(@__DIR__,"grid.csv"),',',Int; skipstart=1)
columns(g) = vec(prod(1 .+ g,dims=2)).^0.2

function weight(n,s)
    k,l = 2n[:,1] .+ s, 2n[:,2] .+ s
    transfer = abs.(k+l) .+ (s == 1)
    return max.(1,abs.(k),abs.(l)) .* max.(1,min.(abs.(k),abs.(l),transfer))
end

# Positive Fourier phase. For s=1/2 the exponentials on the vertices
# have phases 1, i and -1. No frequency difference vanishes in this case.
function kernel(n,g,s)
    s == 0 && return Lehmann._slr3_fourier(2n,g)
    s == 1 && return Lehmann._slr3_fourier(2n .+ 1,g)
    s == 0.5 || throw(ArgumentError("use shift 0, 1/2 or 1 in units of π/β"))
    D = Matrix{ComplexF64}(undef,size(n,1),size(g,1))
    for j in axes(g,1)
        a,b,c = g[j,1],g[j,2],g[j,3]
        ac = exp(-a)+exp(-c)
        bc = complex(exp(-c),exp(-b))
        for i in axes(n,1)
            k,l = 2n[i,1]+0.5, 2n[i,2]+0.5
            D[i,j] = (ac/complex(c-a,-π*(k+l)) - bc/complex(c-b,-π*l))/complex(b-a,-π*k)
        end
    end
    return D
end

"""
    FourierGrid(b::SLR3Basis; shift=0.5, count=1600)

Use one integer table n for both legs, with frequency labels m=2n+shift.
The default is a common auxiliary transform, independent of statistics.
Use 0 for physical BBB or 1 for physical FFB. Both time orders may have
independent complex weights. Only order=0 is covered by this experiment.
"""
struct FourierGrid
    b::SLR3Basis
    shift::Float64
    n::Matrix{Int}
    m::Matrix{Float64}
    D::Matrix{ComplexF64}
    fit::Lehmann._SLR3Fit
end

function FourierGrid(b::SLR3Basis; shift=0.5, count=1600)
    n = indices()
    count isa Integer && 2 <= count <= size(n,1) || throw(ArgumentError("invalid grid size"))
    return build(b,n[1:count,:],shift)
end

function build(b,n,s)
    b.order == 0 || throw(ArgumentError("use an SLR3Basis without prescribed jumps"))
    D = kernel(n,b.gaps,s)
    # The table need not be closed under negation. Solve one real matrix
    # against complex data using the reflected sum and difference channels.
    rows = (s == 0 ? 2 : 1):size(n,1)
    v = columns(b.gaps)
    A = [real(D[rows,:]) imag(D[rows,:])] .* transpose([v;v])
    w = sqrt.(weight(n[rows,:],s))
    fit = Lehmann._slr3_factor(A,w,zeros(2length(v),0),zeros(0,0),1e-10)
    fit.V .*= [v;v]
    return FourierGrid(b,s,n,2n .+ Float64(s),D,fit)
end

# Reflection t -> 1-t multiplies the conjugated kernel by exp(2π i s).
phase(p) = p.shift == 0.5 ? -1 : 1

function tau2matfreq(p::FourierGrid,y::AbstractVector)
    c = Lehmann._slr3_fit(p.b,y,nothing,true,p.shift == 0)
    return p.b.β^2 .* (p.D*c[:,1] + phase(p) .* conj.(p.D*conj.(c[:,2])))
end

# Matrix RHS for the column scans. The constant is recovered from the
# unique DC observation, first in this table, after fitting the nonzero rows.
function coefficients(p,Y)
    size(Y,1) == size(p.n,1) || throw(DimensionMismatch("wrong frequency sample count"))
    rows = (p.shift == 0 ? 2 : 1):size(Y,1)
    f = p.fit
    Z = Y[rows,:] ./ p.b.β^2
    solve(X) = f.V*((f.W*X) ./ f.σ)
    C = complex.(solve(real(Z)),solve(imag(Z)))
    d = length(p.b.dc)
    P,M = C[1:d,:],C[d+1:end,:]
    if p.shift == 0
        P[1:1,:] .+= 2 .* (Y[1:1,:] ./ p.b.β^2 - transpose(p.b.dc)*P)
    end
    return (P .- im .* M) ./ 2, phase(p) .* (P .+ im .* M) ./ 2
end

function matfreq2tau(p::FourierGrid,y::AbstractVector)
    a,b = coefficients(p,reshape(y,:,1))
    return vec(Lehmann._slr3_mul(p.b.T,[a b]))
end

"""Evaluate a fit from the common grid at requested physical odd or even pairs."""
function matfreq2matfreq(p::FourierGrid,y::AbstractVector,m::AbstractMatrix{<:Integer})
    a,b = coefficients(p,reshape(y,:,1))
    D = Lehmann._slr3_fourier(m,p.b.gaps)
    return p.b.β^2 .* vec(D*a + conj.(D*conj.(b)))
end

end
