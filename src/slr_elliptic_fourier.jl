# exp[z₁,…,zₙ] with zⱼ = -βωⱼ + iπqⱼ. The integer partial sums q are
# sorted once per query. Equal q form contiguous real subproblems.
_elliptic_dc(ids::Tuple{Int}, x::Vector, f) = f[ids[1]]

function _elliptic_dc(ids::NTuple{N,Int}, x::Vector{T}, f) where {N,T}
    a = first(ids)
    width = x[last(ids)] - x[a]
    if width <= 1
        # Translate to the smallest gap. For a cluster, expand in complete
        # homogeneous polynomials h_k of the other (negated) offsets.
        s = w = inv(T(factorial(N-1)))
        iszero(width) && return f[a]*s
        d₁,d₂,d₃ = ntuple(j -> j < N ? x[a]-x[ids[j+1]] : zero(T), 3)
        h₁ = h₂ = h₃ = one(T)
        # Retain the binary64 and binary128 orders. For wider MPFR
        # arithmetic, extend the series to keep the tail below roundoff.
        order = T === Float64 ? 20 : max(35, cld(precision(T), 4))
        for k in 1:order
            h₁ *= d₁
            h₂ = h₁ + d₂*h₂
            h₃ = h₂ + d₃*h₃
            w /= k+N-1
            s += w*h₃
        end
        return f[a]*s
    end
    return (_elliptic_dc(Base.front(ids),x,f) - _elliptic_dc(Base.tail(ids),x,f))/width
end

_elliptic_dd(ids::Tuple{Int}, q, x::Vector, f) =
    complex(iseven(q[1]) ? f[ids[1]] : -f[ids[1]])

function _elliptic_dd(ids::NTuple{N,Int}, q, x::Vector{T}, f) where {N,T}
    if first(q) == last(q)
        sorted = Tuple(sort(SVector{N}(ids)))
        a = _elliptic_dc(sorted,x,f)
        return complex(iseven(first(q)) ? a : -a)
    end
    v = _elliptic_dd(Base.front(ids),Base.front(q),x,f) -
        _elliptic_dd(Base.tail(ids),Base.tail(q),x,f)
    # Integer subtraction precedes conversion, even for large cancelling
    # labels. |y| ≥ π. The squares fit for any machine-integer labels.
    d = x[last(ids)] - x[first(ids)]
    y = T(π)*T(last(q)-first(q))
    r = d*d+y*y
    return complex((d*real(v)-y*imag(v))/r, (d*imag(v)+y*real(v))/r)
end

# Accumulate in Int128 so even cancelling machine-sized labels are exact.
function _elliptic_phases(m,i,::Val{N}) where N
    sums = MVector{N,Int128}(undef)
    sums[1] = 0
    for j in 1:N-1
        sums[j+1] = sums[j] + Int(m[i,j])
    end
    return SVector(sums)
end

# The forward transform and the dense inverse design use the same row
# normalized to β=1. The forward transform can skip inactive modes.
function _elliptic_row!(dest,modes,active,sums::SVector{N},x,f) where N
    perm = sortperm(sums)
    q = ntuple(j -> sums[perm[j]], Val(N))
    for (k,index) in enumerate(active)
        mode = modes[index]
        ids = ntuple(j -> Int(mode[perm[j]])+1, Val(N))
        dest[k] = _elliptic_dd(ids,q,x,f)
    end
    return dest
end

"""
    dlr2matfreq(b::SLREllipticBasis, c, m)

Integrate an Elliptic EXP expansion on **one ordered simplex** with the
positive Fourier phase. Rows of m hold npoint-1 integer frequencies in
units of π/β, ordered by decreasing time. The corresponding intervals
in dlr2tau are (β-τ₁, τ₁-τ₂, …, τ_last). The result includes β^(npoint-1).
To assemble a full transform, permute the frequency labels for each order
and add its contribution with the appropriate exchange sign.

A vector m holds multiple labels for two points or one row for three
and four points. A matrix always returns one value per row. The result
uses the real precision of b. No inverse fit or Matsubara cutoff is used.
"""
function dlr2matfreq(b::SLREllipticBasis{N,T}, c::AbstractVector{<:Number},
                     m::AbstractMatrix{<:Integer}) where {N,T}
    Base.require_one_based_indexing(c,m)
    length(c) == length(b) || throw(DimensionMismatch("one coefficient per mode required"))
    size(m,2) == N-1 || throw(DimensionMismatch("expected $(N-1) frequency labels per row"))
    β = T(b.β)
    x = β .* b.axis
    f = exp.(-x)
    active = findall(!iszero,c)
    coefficients = Complex{T}.(c[active])
    work = similar(coefficients)
    result = Vector{Complex{T}}(undef,size(m,1))
    for i in axes(m,1)
        _elliptic_row!(work,b.modes,active,_elliptic_phases(m,i,Val(N)),x,f)
        result[i] = β^(N-1)*_kernel_dot(work,coefficients,1,length(active))
    end
    return result
end

dlr2matfreq(b::SLREllipticBasis{2}, c::AbstractVector{<:Number}, m::Integer) =
    only(dlr2matfreq(b,c,[m]))
dlr2matfreq(b::SLREllipticBasis{2}, c::AbstractVector{<:Number}, m::AbstractVector{<:Integer}) =
    dlr2matfreq(b,c,reshape(m,:,1))
dlr2matfreq(b::SLREllipticBasis{N}, c::AbstractVector{<:Number}, m::AbstractVector{<:Integer}) where N =
    only(dlr2matfreq(b,c,reshape(m,1,:)))
