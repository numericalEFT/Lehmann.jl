# The physical samples are projected onto a virtual Gauss-Chebyshev grid
# in the Jacobi coordinate. Only the latter needs a barycentric formula.
struct _JacobiTimeAxis
    m::Float128
    K::Float128
    z::Vector{Float128}
    s::Vector{Float128}
end

function _jacobi_time_axis(B,rule)
    n,a = rule
    m = Float128(B)/(Float128(B)+Float128(a))
    A,D = one(m),sqrt(1-m)
    while A-D > 4eps(one(m))
        A,D = (A+D)/2,sqrt(A*D)
    end
    πq = Float128(π)
    z = Vector{Float128}(undef,n)
    s = similar(z)
    for j in 1:cld(n,2)
        θ = πq*(2j-1)/(2n)
        k = n+1-j
        z[j] = j == k ? zero(m) : cos(θ)
        z[k],s[k] = -z[j],sin(θ)
        s[j] = s[k]
    end
    return _JacobiTimeAxis(m,πq/(2A),z,s)
end

struct _ProjectedAxis
    base::_JacobiTimeAxis
    x::Vector{Float128}
    fine::Matrix{Float128}
    low::Matrix{Float128}
    keep::BitVector
end

struct _JacobiTimeSlice{A}
    v::A
    w::A
    sparse::Bool
end

function _projected_axes(p, limit=14; nodes_only=false)
    path = joinpath(@__DIR__, "..", "basis", "slr_time", "axes$p.bin")
    open(path) do io
        read(io,8) == codeunits("SLR4AX01") || error("Unrecognized four-point axis table")
        map(-10:limit) do i
            n,k,M = Int.(read(io,3))
            scale = only(_time_numbers(io,1))
            x = Float128.(_time_numbers(io,n))
            ids = Int.(read(io,k))
            keep = falses(n)
            keep[ids] .= true
            if nodes_only
                skip(io,2*(n+k)*M*sizeof(Float64))
                position(io) <= filesize(io) || throw(EOFError())
                return (;x,keep)
            end
            base = _jacobi_time_axis(2.0^i,(M,scale))
            # Each matrix is the sum of two binary64 arrays. Add in binary128.
            projection(r) = Float128.(_time_numbers(io,r,M)) .+ _time_numbers(io,r,M)
            fine = projection(n)
            low = zeros(Float128,n,M)
            low[ids,:] = projection(k)
            _ProjectedAxis(base,x,fine,low,keep)
        end
    end
end

# Inputs here are dyadic scalings of exactly mirrored binary64 fractions.
function _time_band(x)
    iszero(x) && return -10
    f,e = frexp(Float64(x))
    return max(-10,e - (f == 0.5))
end

function _jacobi_time_grid(Euv,β,band,atol,j; nodes_only=false)
    T = _kernel_precision(atol)
    axes = _projected_axes(2j+2,trailing_zeros(band);nodes_only)
    x,slices = _jacobi_samples(T,β,band,axes)
    return nodes_only ? x : _SLR4TimeGrid(Euv,β,band,atol,x,last(axes),slices)
end

function _jacobi_samples(::Type{T},β,band,axes::Vector{A}) where {T,A}
    root = last(axes)
    localaxis(x) = axes[_time_band(band*x)+11]
    slices = _JacobiTimeSlice{A}[]
    nrows = 0
    for u in root.x
        v,w = localaxis(u),localaxis(1-u)
        omitted = count(!,v.keep)*count(!,w.keep)
        push!(slices,_JacobiTimeSlice(v,w,omitted>0))
        nrows += length(v.x)*length(w.x)-omitted
    end
    x = Matrix{T}(undef,nrows,4)
    off = 0
    for (i,p) in enumerate(slices)
        u = root.x[i]
        left,right = β*u,β*(1-u)
        for (a,v) in enumerate(p.v.x)
            x1,x2 = T(left*v),T(left*(1-v))
            for (b,w) in enumerate(p.w.x)
                !p.v.keep[a] && !p.w.keep[b] && continue
                off += 1
                x[off,1],x[off,2],x[off,3],x[off,4] = x1,x2,right*w,right*(1-w)
            end
        end
    end
    @assert off == nrows
    return x,slices
end

function _time_abscissa(q,x)
    iszero(x) && return one(x)
    x == 1 && return -one(x)
    c2 = 4x*(1-x)
    F = (1-2x)*_slr_rf(c2,1-q.m+q.m*c2,one(x))
    return clamp(sin(Float128(π)*F/(2*q.K)),-one(x),one(x))
end

function _jacobi_row(q,z)
    v = zeros(Float128,length(q.z))
    total,sign = zero(z),one(z)
    for j in eachindex(v)
        if z == q.z[j]
            fill!(v,0)
            v[j] = 1
            return v
        end
        v[j] = sign*q.s[j]/(z-q.z[j])
        total += v[j]
        sign = -sign
    end
    return v ./ total
end

_virtual_row(a,x) = _jacobi_row(a.base,_time_abscissa(a.base,x))

# At fixed v or w many outer slices use the same axis. Share the weights
# for this query only, keeping grid objects safe for concurrent use.
function _projected_rows(::Type{F}, x) where F
    rows = IdDict{_ProjectedAxis,Tuple{Vector{F},Vector{F}}}()
    return a -> get!(rows,a) do
        r = _virtual_row(a,x)
        F.(a.fine*r), F.(a.low*r)
    end
end

function _time_recover(::Type{F},g::_SLR4TimeGrid{T,_ProjectedAxis},y,Δτ) where {F,T}
    u,v,w = _time_coordinates(Float128,g,y,Δτ)
    R = F.(g.root.fine*_virtual_row(g.root,u))
    vrows,wrows = _projected_rows(F,v),_projected_rows(F,w)
    Y = eltype(y) <: Real ? F : Complex{F}
    result = zero(Y)
    off = 0
    for (i,p) in enumerate(g.slices)
        V,L = vrows(p.v)
        W,M = wrows(p.w)
        # H⊗L + L⊗H - L⊗L vanishes on pairs omitted at construction.
        part = zero(Y)
        for j in eachindex(V)
            inner = zero(Y)
            for k in eachindex(W)
                !p.v.keep[j] && !p.w.keep[k] && continue
                off += 1
                weight = p.sparse ? (V[j]-L[j])*M[k]+L[j]*W[k] : V[j]*W[k]
                inner += weight*Y(y[off])
            end
            part += inner
        end
        result += R[i]*part
    end
    return result
end
