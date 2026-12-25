# No bandwidth parameter. The tables bound the error of the spectral span.
# They do not prescribe a stable inverse from time or Matsubara samples.
struct _SLRSpectrum{N} <: SLRGrid{N}
    β::Float64
    atol::Float64
    gaps::Matrix{Float64}
end

Base.length(g::_SLRSpectrum) = size(g.gaps,1)
Base.propertynames(g::_SLRSpectrum, private::Bool=false) = (:β,:atol,:Λ,:npoint,:ω,:gaps)
function Base.getproperty(g::_SLRSpectrum{N}, key::Symbol) where N
    key === :npoint && return N
    key === :Λ && return Inf
    if key === :ω
        u = g.gaps
        return N == 2 ? (u[:,2] .- u[:,1]) ./ g.β : u ./ g.β
    end
    key in (:τ,:n,:m,:ωn,:mf,:mb) && throw(ArgumentError(_slr_inf_sampling))
    return getfield(g,key)
end

function Base.show(io::IO,g::_SLRSpectrum{N}) where N
    print(io,"SLRGrid($(g.β), $(g.atol); npoint=$N) with $(length(g)) real-frequency nodes per order (Λ=∞)")
end

# For each tolerance the pair specifies the axis prefix and the threshold
# on products of survival bounds. See basis/slr_inf for the certificate.
const _slr_inf_rules = (
    ((32,0.0), (62,0.0), (98,0.0)),
    ((37,6.9e-10), (67,4.91e-14), (108,3.607e-18)),
    ((37,2.2e-10), (72,9.491e-15), (116,5.46e-19))
)

function _slr_inf_gaps(::Val{N},level) where N
    r,threshold = _slr_inf_rules[N-1][level]
    path = joinpath(@__DIR__,"..","basis","slr_inf","axis.csv")
    rows = split.(readlines(path)[2:r+1],',')
    u = [parse(Float64,row[3]) for row in rows]
    H = [1.0; [ldexp(Float64(parse(BigInt,row[4])),-224) for row in rows[1:end-1]]]
    if N == 2
        poles = sort!(u[2:end])
        return [reverse(poles) zeros(r-1); 0.0 0.0; zeros(r-1) poles]
    end
    # Insert a zero in each possible position of the first minimum. When
    # several minima coincide, only that first one may be the inserted zero.
    data = Float64[]
    for I in CartesianIndices(ntuple(_ -> r,N-1))
        prod(j -> H[j],Tuple(I)) >= threshold || continue
        for face in 1:N
            for j in 1:N
                push!(data,j == face ? 0.0 : u[I[j < face ? j : j-1]])
            end
            face < N && I[face] == 1 && break
        end
    end
    return permutedims(reshape(data,N,:))
end

"""
    SLRGrid(β, atol; npoint=2)

Construct the real-frequency SLR basis for all bandwidths. Select the
coarsest supported absolute L² tolerance at most `atol` (1e-4, 1e-6, 1e-8).
The bound concerns the best approximation of a single unit spectral column
on one time order. `g.ω` gives physical poles or energy-gap tuples.

Evaluate known coefficients with `dlr2tau(g,c,τ)` and `dlr2matfreq(g,c,m)`.
For two points use a vector. For three or four points use a matrix with
one row per gap tuple and one column per order, as listed in the manual.
The bandwidth-free basis has no native time or Matsubara sampling grid.
Use `SLRGrid(Euv,β,rtol; npoint)` for transforms of samples.
"""
function SLRGrid(β::Real,atol::Real; npoint::Integer=2)
    β = Float64(β)
    isfinite(β) && β > 0 && isfinite(atol) && atol > 0 ||
        throw(ArgumentError("β and atol must be positive and finite"))
    npoint in 2:4 || throw(ArgumentError("npoint must be 2, 3 or 4"))
    tolerances = (1e-4,1e-6,1e-8)
    level = findfirst(t -> t <= atol,tolerances)
    isnothing(level) && throw(ArgumentError("bandwidth-free SLR requires atol ≥ 1e-8"))
    N = Int(npoint)
    return _SLRSpectrum{N}(β,tolerances[level],_slr_inf_gaps(Val(N),level))
end

const _slr_inf_sampling = "SLRGrid(β,atol) supplies real-frequency nodes only. Use SLRGrid(Euv,β,rtol; npoint=...) for sampled transforms."
tau2matfreq(::_SLRSpectrum,y,args...; kwargs...) = throw(ArgumentError(_slr_inf_sampling))

function _slr_inf_coeff(g::_SLRSpectrum{N},c) where N
    expected = N == 2 ? (length(g),) : (length(g),factorial(N-1))
    size(c) == expected || throw(DimensionMismatch("expected coefficients of size $expected"))
    Base.require_one_based_indexing(c)
    return c
end

function dlr2tau(g::_SLRSpectrum{2},c::AbstractArray,τ::AbstractVector{<:Real})
    _slr_inf_coeff(g,c)
    all(t -> 0 <= t <= g.β,τ) || throw(ArgumentError("expected times in [0, β]"))
    return map(τ) do t
        left,right = (g.β-t)/g.β,t/g.β
        sum(c[j]*exp(-left*g.gaps[j,1]-right*g.gaps[j,2]) for j in eachindex(c))
    end
end

function dlr2matfreq(g::_SLRSpectrum{2},c::AbstractArray,m::AbstractVector{<:Integer})
    _slr_inf_coeff(g,c)
    x = g.gaps[:,2] - g.gaps[:,1]
    return [g.β*sum(c[j]*_slr_freq(k,x[j]) for j in eachindex(c)) for k in m]
end

dlr2tau(g::_SLRSpectrum{3},c::AbstractArray,τ::AbstractMatrix{<:Real}) =
    _slr3_times(g,_slr_inf_coeff(g,c),τ)
dlr2tau(g::_SLRSpectrum{4},c::AbstractArray,τ::AbstractMatrix{<:Real}) =
    _slr4_times(g,_slr_inf_coeff(g,c),τ)

function dlr2matfreq(g::_SLRSpectrum{3},c::AbstractArray,m::AbstractMatrix{<:Integer})
    _slr_inf_coeff(g,c)
    D = _slr3_fourier(m,g.gaps)
    return g.β^2 .* (D*c[:,1] + conj.(D*conj.(c[:,2])))
end

dlr2matfreq(g::_SLRSpectrum{4},c::AbstractArray,m::AbstractMatrix{<:Integer}) =
    _slr4_output(g,_slr_inf_coeff(g,c),m)
