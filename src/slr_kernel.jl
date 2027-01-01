# A basis for one ordered simplex. The bandwidth-free real poles and the
# sampled Fourier grids have separate semantics and remain SLRGrid types.
# With Julia 1.15 on 32-bit Linux the libgcc call in Quadmath 0.5
# can segfault even during constant folding of Float128(Int32(1)).
@static if Sys.islinux() && Sys.ARCH === :i686 && VERSION >= v"1.15.0-DEV"
    const _SLRWide = BigFloat
else
    using Quadmath: Float128
    const _SLRWide = Float128
end

abstract type _SLRKernel{N,T} end
Base.eltype(::_SLRKernel{N,T}) where {N,T} = T

struct SLRAnchoredBasis{N,T} <: _SLRKernel{N,T}
    β::Float64
    Euv::Float64
    Λ::Int
    atol::Float64
    modes::Vector{NTuple{N,UInt8}}
    signs::Vector{T}
    cheb::Array{T,3}
end

Base.length(b::_SLRKernel) = length(b.modes)
Base.propertynames(b::_SLRKernel, private::Bool=false) = (fieldnames(typeof(b))..., :npoint)
Base.getproperty(b::_SLRKernel{N}, key::Symbol) where N =
    key === :npoint ? N : getfield(b,key)
Base.show(io::IO, b::SLRAnchoredBasis{N}) where N =
    print(io, "SLRAnchoredBasis(Euv=$(b.Euv), β=$(b.β), Λ=$(b.Λ), atol=$(b.atol), npoint=$N) with $(length(b)) modes per order")

# The input cutoff and the design band have different jobs. Euv bounds
# actual gaps. Λ selects the common offline table for both representations.
const _kernel_bands = ntuple(i -> 1 << (i+3), 11)
const _kernel_tols = (1e-4,1e-6,1e-8,1e-10,1e-12,1e-14)
_kernel_precision(tol, wide=_SLRWide) = tol < 1e-10 ? wide : Float64

function _kernel_config(Euv, β, atol, npoint)
    npoint in (2,3,4) || throw(ArgumentError("npoint must be 2, 3 or 4"))
    Euv, β = Float64(Euv), Float64(β)
    L = Euv * β
    all(x -> isfinite(x) && x > 0, (Euv, β, L, atol)) ||
        throw(ArgumentError("Euv, β, β Euv and atol must be finite and positive"))
    # A rounded product can land on the lower band edge from above.
    # The exact product of the two stored inputs must fit the selected table.
    upper = fma(Euv, β, -L) > 0 ? nextfloat(L) : L
    h = findfirst(>=(upper), _kernel_bands)
    j = findfirst(<=(atol), _kernel_tols)
    (isnothing(h) || isnothing(j)) &&
        throw(ArgumentError("finite-band SLR bases require β Euv ≤ 16384 and atol ≥ 1e-14"))
    return Euv, β, _kernel_bands[h], _kernel_tols[j], Int(npoint), j
end

# Insert the constant in each possible position of a minimum gap. If several
# indices are zero, only the first zero is inserted. Shorter products use
# the zero-index slice of the same downwards closed three-axis set.
function _kernel_modes(::Val{N}, P) where N
    modes = NTuple{N,UInt8}[]
    for I in CartesianIndices(ntuple(_ -> P[1,1], N-1))
        i, j, k = ntuple(a -> a < N ? I[a] : 1, 3)
        k <= P[i,j] || continue
        for face in 1:N
            label = ntuple(a -> UInt8(a == face ? 0 : I[a < face ? a : a-1]-1), N)
            push!(modes, label)
            face < N && I[face] == 1 && break
        end
    end
    return sort!(modes)
end

"""
    SLRAnchoredBasis(Euv, β, atol; npoint=4)

Construct an anchored product basis for a unit Lehmann kernel on one
ordered simplex. Every nonconstant factor vanishes at zero, so a zero gap
or time interval selects the constant on its axis. Supports 2, 3 and 4
insertions. The selected bandwidth b.Λ is
at least β*Euv and b.atol is at most the requested absolute tolerance.
Tables cover β*Euv ≤ 16384 and atol ≥ 1e-14. The two finest tiers use
Float128 or BigFloat where Quadmath cannot provide fused multiply-add.
Use eltype(b) for coefficients, basis values and reconstruction.

Use slr_coefficients(b, gaps) for gaps in [0, Euv] with minimum zero.
Call b(Δτ) for the basis vector at nonnegative time intervals summing
to β, or dlr2tau(b, c, Δτ) to evaluate an expansion. Each tuple in
b.modes indexes a product of one-dimensional modes, with 0 the constant.
"""
function SLRAnchoredBasis(Euv::Real, β::Real, atol::Real; npoint::Integer=4)
    Euv, β, B, tol, n, j = _kernel_config(Euv, β, atol, npoint)
    dir = joinpath(@__DIR__, "..", "basis", "slr_kernel")
    P = readdlm(joinpath(dir, "p$(B)_$(2j+2).csv"), ',', Int)
    # Quadmath 0.5 disables fma on Windows. Keep the single rounding
    # in the Clenshaw recurrence by using MPFR for this basis only.
    T = _kernel_precision(tol, Sys.iswindows() ? BigFloat : _SLRWide)
    tab = if T !== Float64
        # Exact dyadic coefficients. Parse integers directly, without a Float64 round trip.
        q = readdlm(joinpath(dir, "axis$(B)_high.csv"), ',', Int128)
        ldexp.(T.(q), -96)
    else
        readdlm(joinpath(dir, "axis$B.csv"), ',', Float64)
    end
    labels = _kernel_modes(Val(n), P)
    # The first row stores the signs. The other rows are panel-major.
    m = P[1,1]-1
    cheb = reshape(tab[2:end,1:m], 45, :, m)
    return SLRAnchoredBasis{n,T}(β, Euv, B, tol, labels, tab[1,1:m], cheb)
end

function _kernel_axis!(F, b, i, x, spectral)
    F[1,i] = 1.0
    if iszero(x)
        # Preserve exact zeros on every minimum-gap face, including ties.
        fill!(view(F, 2:size(F,1), i), 0.0)
        return
    end
    # Coordinates on [0,1], [1,2], [2,4], ..., [Λ/2,Λ].
    panel = x < 1 ? 1 : min(exponent(x)+2, size(b.cheb,2))
    z = panel == 1 ? 2x-1 : 2*(ldexp(x, 2-panel)-1)-1
    for j in eachindex(b.signs)
        a = c = zero(eltype(F))
        for k in size(b.cheb,1):-1:2
            a, c = fma(2z, a, b.cheb[k,panel,j]-c), a
        end
        v = fma(z, a, b.cheb[1,panel,j]-c)
        F[j+1,i] = spectral ? b.signs[j]*v : v
    end
end

function _kernel_values!(out, F, b::_SLRKernel{N}, x, spectral) where N
    length(x) == N || throw(DimensionMismatch("expected $N coordinates"))
    Base.require_one_based_indexing(x)
    if spectral
        all(v -> 0 <= v <= b.Euv, x) && minimum(x) == 0 ||
            throw(ArgumentError("expected gaps in [0, Euv] with minimum zero"))
        return _kernel_encode!(out, F, b, x)
    end
    total = zero(eltype(F))
    for i in 1:N
        t = eltype(F)(x[i])
        0 <= t <= b.β || throw(ArgumentError("intervals must be in [0, β]"))
        total += t/b.β
        _kernel_time_axis!(F, b, i, t)
    end
    abs(total-1) <= 16eps(Float64) || throw(ArgumentError("time intervals must sum to β"))
    return _kernel_products!(out, F, b)
end

_kernel_time_axis!(F, b::SLRAnchoredBasis, i, t) =
    _kernel_axis!(F, b, i, b.Λ*(t/b.β), false)

function _kernel_encode!(out, F, b::SLRAnchoredBasis{N}, x) where N
    for i in 1:N
        _kernel_axis!(F, b, i, eltype(F)(x[i])*b.β, true)
    end
    return _kernel_products!(out, F, b)
end

function _kernel_products!(out, F, b::_SLRKernel{N}) where N
    for j in eachindex(out)
        label = b.modes[j]
        v = one(eltype(out))
        for i in 1:N
            v *= F[1+Int(label[i]),i]
        end
        out[j] = v
    end
    return out
end

_kernel_work(b::SLRAnchoredBasis{N,T}) where {N,T} =
    (Vector{T}(undef, length(b)), Matrix{T}(undef, length(b.signs)+1,N))

(b::_SLRKernel)(Δτ::AbstractVector{<:Real}) =
    _kernel_values!(_kernel_work(b)..., b, Δτ, false)

"""
    slr_coefficients(b, gaps)
    slr_coefficients(b, gaps, weights)

For SLRAnchoredBasis or SLREllipticBasis, expand a gap vector or weighted rows on one
ordered simplex. The minimum gap of each row must be zero. Include the
overall Boltzmann and exchange factors in the real or complex weights.
The approximation bound for a sum scales with sum(abs, weights).
"""
slr_coefficients(b::_SLRKernel, gaps::AbstractVector{<:Real}) =
    _kernel_values!(_kernel_work(b)..., b, gaps, true)

function slr_coefficients(b::_SLRKernel{N}, gaps::AbstractMatrix{<:Real},
                          weights::AbstractVector{<:Number}) where N
    size(gaps) == (length(weights), N) || throw(DimensionMismatch("expected one weight per $N-gap row"))
    c = zeros(promote_type(eltype(weights),eltype(b)), length(b))
    v, F = _kernel_work(b)
    for (g,w) in zip(eachrow(gaps), weights)
        _kernel_values!(v,F,b,g,true)
        @. c += w*v
    end
    return c
end

# A fixed reduction depth keeps the pointwise rounding budget independent
# of BLAS and threading. A leaf has at most 16 terms.
function _kernel_dot(v,c,lo,hi)
    if hi-lo < 16
        s = zero(promote_type(eltype(v),eltype(c)))
        @inbounds for j in lo:hi
            s += v[j]*c[j]
        end
        return s
    end
    mid = (lo+hi) ÷ 2
    return _kernel_dot(v,c,lo,mid) + _kernel_dot(v,c,mid+1,hi)
end

"""
    dlr2tau(b, c, Δτ)

Evaluate anchored or elliptic coefficients using physical time intervals (a vector or one row per
query). Repeated times are allowed. The chosen order fixes the one-sided limit.
"""
function dlr2tau(b::_SLRKernel, c::AbstractVector{<:Number}, Δτ::AbstractVector{<:Real})
    Base.require_one_based_indexing(c)
    length(c) == length(b) || throw(DimensionMismatch("one coefficient per mode required"))
    return _kernel_dot(b(Δτ),c,1,length(b))
end

function dlr2tau(b::_SLRKernel{N}, c::AbstractVector{<:Number}, Δτ::AbstractMatrix{<:Real}) where N
    Base.require_one_based_indexing(c)
    length(c) == length(b) || throw(DimensionMismatch("one coefficient per mode required"))
    size(Δτ,2) == N || throw(DimensionMismatch("expected $N intervals per row"))
    v,F = _kernel_work(b)
    y = Vector{promote_type(eltype(v),eltype(c))}(undef, size(Δτ,1))
    for (i,t) in enumerate(eachrow(Δτ))
        _kernel_values!(v,F,b,t,false)
        y[i] = _kernel_dot(v,c,1,length(b))
    end
    return y
end
