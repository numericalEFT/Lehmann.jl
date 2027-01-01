"""
    SLRGrid(Euv, β, rtol; npoint=2, domain=(npoint == 4 ? :exp : :both))

Select a simplex grid for an n-point function with n-1 independent times.
Supply a physical energy cutoff Euv. The accuracy parameter sets an absolute
target for a normalized unit spectral column, with frequencies scaled by
β^(npoint-1). Read the selected table parameters from `g.Λ` and `g.atol`.

For four points, the default domain=:exp fits one ordered simplex.
Each row of g.τ contains four consecutive intervals summing to β and
each row of g.ω contains four physical gaps. Each row of g.m contains
three even labels in π/β units. Supply the integral on that order alone,
including β³, to matfreq2dlr or matfreq2tau. Output accepts any integer
triples. Use tau2dlr / matfreq2dlr and dlr2tau / dlr2matfreq to reuse
coefficients. One grid caches the two large factorizations independently.
The empirical targets 1e-8, 1e-10, 1e-12 and 1e-14 cover β Euv up to
2048, 512, 128 and 32 respectively. The last two use mixed precision.
Use eltype(g.τ) for measurements, including both parts of complex data.
Check the actual grid coordinates before reusing previously saved samples.
Frequency noise must decay with the external labels. See the manual.
For the earlier six-order input layout request domain=:both explicitly.

For direct four-point time measurements use `npoint=4, domain=:time`.
The time grid covers β Euv ≤ 16384 and absolute tolerance ≥ 1e-14.
At β Euv = 1024 and tolerance 1e-8, it uses 29,684 samples per order.
The two finest tiers use Float128. Each row of `g.τ` contains four intervals
summing to β. Use `tau2tau(g, values, Δτ)` on the same ordering.
This table has no Fourier grid.

For `domain=:both`, use `tau2matfreq(g, values)` and `matfreq2tau(g, samples)` on `g.τ` and
`g.ωn`. The default two-point grid uses even labels `g.m = 2g.n` including
DC. Pass `g.mf` explicitly for physical fermion samples.

The experimental three- and four-point grids in :both use auxiliary frequency
labels `g.m = 2g.n .+ 0.5` in units of π/β. For physical output pass
odd-odd or even-even integer pairs (three points) or integer triples
(four points) to `tau2matfreq` or `matfreq2matfreq`. These grids support
rtol ≥ 1e-8 and β Euv ≤ 1024 or 32, respectively. The L² targets are
empirical. Reuse the factorization for multiple inputs.

For the bandwidth-free real-frequency basis and known spectral coefficients,
use the two-argument form `SLRGrid(β,atol; npoint=2)`.
"""
function SLRGrid(Euv::Real, β::Real, rtol::Real; npoint::Integer=2, domain::Symbol=(npoint == 4 ? :exp : :both))
    domain === :exp && return _slr4exp(Euv, β, rtol, npoint)
    domain === :time && return _slr4time(Euv, β, rtol, npoint)
    domain === :both || throw(ArgumentError("domain must be :exp, :both or :time"))
    β = Float64(β)
    Λ = Float64(Euv) * β
    all(x -> isfinite(x) && x > 0, (Λ, β, rtol)) ||
        throw(ArgumentError("Euv, β, β Euv and rtol must be positive and finite"))
    npoint == 2 && return SLRBasis(Λ,rtol; β=β)
    npoint == 4 && return _slr4grid(β,Λ,rtol)
    npoint == 3 || throw(ArgumentError("npoint must be 2, 3 or 4"))
    Λ <= 1024 && rtol >= 1e-8 ||
        throw(ArgumentError("three-point SLR covers β Euv ≤ 1024 and rtol ≥ 1e-8"))
    gaps,τ,_,_,T,wt = _slr3_nodes(β,0)
    f = _slr3_factor(T,wt,zeros(size(T,2),0),zeros(0,0),1e-10)
    dc = vec(real(_slr3_fourier([0 0],gaps)))
    return _slr3grid(β,τ,gaps,T,dc,f,_slr3_indices(),0.5)
end

struct _SLR3Grid <: SLRGrid{3}
    β::Float64
    τ::Matrix{Float64}
    gaps::Matrix{Float64}
    T::Matrix{Float64}
    dc::Vector{Float64}
    timefit::_SLR3Fit
    shift::Float64
    n::Matrix{Int}
    m::Matrix{Float64}
    D::Matrix{ComplexF64}
    fit::_SLR3Fit
end

Base.length(g::_SLR3Grid) = size(g.τ,1)
function Base.show(io::IO, g::_SLR3Grid)
    print(io, "SLRGrid(β=$(g.β), npoint=3) with $(length(g)) time and ",
          "$(size(g.n,1)) Fourier pairs")
end

function Base.getproperty(g::SLRGrid{N}, key::Symbol) where N
    key === :npoint && return N
    key === :ωn && return g.m .* (π/g.β)
    if N == 2
        key === :m && return g.mb
        key === :n && return g.mb .÷ 2
    else
        key === :ω && return g.gaps ./ g.β
        N == 3 && key === :Λ && return 1024
        N == 3 && key === :atol && return 1e-8
    end
    return getfield(g,key)
end

function Base.propertynames(g::SLRGrid{N}, private::Bool=false) where N
    extra = N == 2 ? (:m,:n) : N == 3 ? (:ω,:Λ,:atol) : (:ω,)
    return (fieldnames(typeof(g))..., :npoint, :ωn, extra...)
end

# A complete even grid carries the constant mode. The existing m arguments
# still select either physical parity explicitly.
tau2matfreq(g::SLRBasis, y; axis=1) = tau2matfreq(g,y,g.mb; axis=axis)
matfreq2tau(g::SLRBasis, y; axis=1) = matfreq2tau(g,y,g.mb; axis=axis)
matfreq2tau(g::SLRBasis, y, τ::AbstractVector{<:AbstractFloat}; axis=1) =
    matfreq2tau(g,y,τ,g.mb; axis=axis)
matfreq2matfreq(g::SLRBasis, y, m::AbstractVector{<:Integer}; axis=1) =
    matfreq2matfreq(g,y,m,g.mb; axis=axis)

_slr3_indices() = Int.(_slr3_read("unified"))
_slr3_columns(g) = vec(prod(1 .+ g,dims=2)).^0.2

function _slr3_gridweight(n,s)
    k,l = 2n[:,1] .+ s, 2n[:,2] .+ s
    transfer = abs.(k+l) .+ (s == 1)
    return max.(1,abs.(k),abs.(l)) .* max.(1,min.(abs.(k),abs.(l),transfer))
end

# Positive Fourier phase. For s=1/2 the exponentials on the vertices
# have phases 1, i and -1. No frequency difference vanishes in this case.
function _slr3_kernel(n,g,s)
    s == 0 && return _slr3_fourier(2n,g)
    s == 1 && return _slr3_fourier(2n .+ 1,g)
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

function _slr3grid(β,τ,gaps,T,dc,timefit,n,s)
    D = _slr3_kernel(n,gaps,s)
    # The table need not be closed under negation. Solve one real matrix
    # against complex data using the reflected sum and difference channels.
    rows = (s == 0 ? 2 : 1):size(n,1)
    v = _slr3_columns(gaps)
    A = [real(D[rows,:]) imag(D[rows,:])] .* transpose([v;v])
    w = sqrt.(_slr3_gridweight(n[rows,:],s))
    fit = _slr3_factor(A,w,zeros(2length(v),0),zeros(0,0),1e-10)
    fit.V .*= [v;v]
    return _SLR3Grid(β,τ,gaps,T,dc,timefit,s,n,2n .+ Float64(s),D,fit)
end

# Reflection t -> 1-t multiplies the conjugated kernel by exp(2π i s).
_slr3_phase(p) = p.shift == 0.5 ? -1 : 1

function _slr3_forward(p,y,D,phase,bose)
    c = _slr3_timefit((p.timefit,p.timefit),y,bose)
    return p.β^2 .* (D*c[:,1] + phase .* conj.(D*conj.(c[:,2])))
end

tau2matfreq(p::_SLR3Grid,y::AbstractVector) =
    _slr3_forward(p,y,p.D,_slr3_phase(p),p.shift == 0)

function tau2matfreq(p::_SLR3Grid,y::AbstractVector,m::AbstractMatrix{<:Integer})
    D = _slr3_fourier(m,p.gaps)
    return _slr3_forward(p,y,D,1,iseven(first(m)))
end

# Matrix RHS for the column scans. The constant is recovered from the
# unique DC observation, first in this table, after fitting the nonzero rows.
function _slr3_coefficients(p,Y)
    size(Y,1) == size(p.n,1) || throw(DimensionMismatch("wrong frequency sample count"))
    rows = (p.shift == 0 ? 2 : 1):size(Y,1)
    f = p.fit
    Z = Y[rows,:] ./ p.β^2
    solve(X) = f.V*((f.W*X) ./ f.σ)
    C = complex.(solve(real(Z)),solve(imag(Z)))
    d = length(p.dc)
    P,M = C[1:d,:],C[d+1:end,:]
    if p.shift == 0
        P[1:1,:] .+= 2 .* (Y[1:1,:] ./ p.β^2 - transpose(p.dc)*P)
    end
    return (P .- im .* M) ./ 2, _slr3_phase(p) .* (P .+ im .* M) ./ 2
end

function matfreq2tau(p::_SLR3Grid,y::AbstractVector,τ::AbstractMatrix{<:Real}=p.τ)
    a,b = _slr3_coefficients(p,reshape(y,:,1))
    return _slr3_evaluate(p,[a b],τ)
end

"""Evaluate common three-point samples at physical odd-odd or even-even pairs."""
function matfreq2matfreq(p::_SLR3Grid,y::AbstractVector,m::AbstractMatrix{<:Integer})
    a,b = _slr3_coefficients(p,reshape(y,:,1))
    D = _slr3_fourier(m,p.gaps)
    return p.β^2 .* vec(D*a + conj.(D*conj.(b)))
end
