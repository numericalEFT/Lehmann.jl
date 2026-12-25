# Ordered triangle τ₁>τ₂. Coordinates and gaps are dimensionless.
const _slr3_dir = joinpath(@__DIR__, "..", "basis", "slr3")
_slr3_read(name) = readdlm(joinpath(_slr3_dir, name * ".csv"), ',', Float64; skipstart=1)

function _slr3_time(x, gaps)
    return exp.(-(x * transpose(gaps)))
end

# d is exp(-a) - (-1)^m exp(-b). Take the derivative at a repeated node.
@inline function _slr3_pair(a,b,m,d)
    a == b && m == 0 && return complex(exp(-a))
    return d / complex(b-a,-π*m)
end
@inline _slr3_delta(a,b) = -sign(b-a)*exp(-min(a,b))*expm1(-abs(b-a))

# DC is a real second divided difference. With clustered arguments expand
# exp[0,-x,-y] as Σ h_n(-x,-y)/(n+2)! in complete homogeneous polynomials.
function _slr3_dc(a,b,c)
    lo,hi = minmax(a,b)
    lo,mid,hi = min(lo,c),clamp(c,lo,hi),max(hi,c)
    x,y = mid-lo,hi-lo
    if y < 0.5
        s,h,p,f = 0.5,1.0,1.0,0.5
        for n in 1:16
            p *= -x
            h = p-y*h
            f /= n+2
            s += f*h
        end
        return exp(-lo)*s
    end
    h1(t) = iszero(t) ? 1.0 : -expm1(-t)/t
    return exp(-lo)*(h1(x) - exp(-x)*h1(y-x))/y
end

function _slr3_isbose(m)
    size(m,2) == 2 && !isempty(m) || throw(ArgumentError("expected frequency pairs"))
    all(isodd,m) && return false
    all(iseven,m) && return true
    throw(ArgumentError("use either odd-odd (FFB) or even-even (BBB) pairs"))
end

# Second divided difference of exp at -a, -b+iπk, -c+iπ(k+l).
# Use a nonzero frequency difference as the outer denominator whenever possible.
function _slr3_fourier(m, gaps)
    bose = _slr3_isbose(m)
    D = Matrix{ComplexF64}(undef, size(m,1), size(gaps,1))
    for j in axes(gaps,1)
        a,b,c = gaps[j,1],gaps[j,2],gaps[j,3]
        ac = _slr3_delta(a,c)
        ab = bose ? _slr3_delta(a,b) : 0.0
        bc = bose ? _slr3_delta(b,c) : -(exp(-b)+exp(-c))
        for i in axes(m,1)
            k,l = m[i,1],m[i,2]
            if k != 0
                h = _slr3_pair(a,c,k+l,ac) - _slr3_pair(b,c,l,bc)
                D[i,j] = h / complex(b-a,-π*k)
            elseif l != 0
                h = _slr3_pair(a,b,0,ab) - _slr3_pair(b,c,l,bc)
                D[i,j] = h / complex(c-a,-π*l)
            else
                D[i,j] = _slr3_dc(a,b,c)
            end
        end
    end
    return D
end

# Edges are ordered by first time, second time, and diagonal. The reflected
# triangle reverses the diagonal jump and every first derivative.
_slr3_sign(edge,j,bose) = (bose || edge == 3 ? -1 : 1) * (-1)^j

function _slr3_boundary(gaps, z, order, sign, bose)
    q = length(z)
    B = Matrix{Float64}(undef,3q*order,size(gaps,1))
    for i in axes(gaps,1)
        a,b,c = gaps[i,1],gaps[i,2],gaps[i,3]
        edges = ((b,c,b-a),(a,b,b-c),(a,c,a-b))
        for j in 0:order-1, e in 1:3
            u,v,d = edges[e]
            s = sign*_slr3_sign(e,j,bose)
            for (k,t) in enumerate(z)
                B[(3j+e-1)*q+k,i] = (d/1024)^j *
                    (exp(-(1-t)*u-t*v) + s*exp(-t*u-(1-t)*v))/2
            end
        end
    end
    return B
end

# Factor the boundary observation before fitting the residual in its nullspace.
# Keep both projections factored to avoid cancellation in the truncated solve.
function _slr3_constraints(B)
    isempty(B) && return zeros(size(B,2),0), zeros(0,0)
    S = svd!(B)
    r = count(>(1e-9*S.S[1]), S.S)
    return Matrix(S.V[:,1:r]), Matrix(transpose(S.U[:,1:r])) ./ S.S[1:r]
end

struct _SLR3Fit
    Q::Matrix{Float64}
    L::Matrix{Float64}
    AQ::Matrix{Float64}
    V::Matrix{Float64}
    W::Matrix{Float64}
    σ::Vector{Float64}
end

function _slr3_factor(A, w, Q, L, cutoff)
    AQ = A*Q
    S = svd!((A - AQ*transpose(Q)) .* w)
    r = count(>(cutoff*S.S[1]), S.S)
    V = S.V[:,1:r]
    V -= Q*(transpose(Q)*V)
    W = transpose(S.U[:,1:r]) .* transpose(w)
    return _SLR3Fit(Q,L,AQ,V,W,S.S[1:r])
end

# Real matrix products stay on the BLAS path for complex observations.
_slr3_mul(A,x) = complex.(A*real(x), A*imag(x))

function _slr3_solve(f, y, z)
    h = f.L * [real(z) imag(z)]
    rhs = [real(y) imag(y)] - f.AQ*h
    c = f.Q*h + f.V*((f.W*rhs) ./ f.σ)
    return complex.(c[:,1],c[:,2])
end

struct _SLR3Channel
    cosine::Matrix{Float64}
    sine::Matrix{Float64}
    timefits::NTuple{2,_SLR3Fit}
    freqfits::NTuple{2,_SLR3Fit}
end

"""
    SLR3Basis(; β=1.0, order=0)

Experimental unamputated three-point basis for β Euv ≤ 1024. Both
statistics share the time pairs `b.τ` and the gap dictionary. Use `b.mff`
(two fermionic legs, also `b.m`) or `b.mbb` (all bosonic) for frequency
pairs in units of π/β. The last row of `b.mbb` is the unique DC sample.

Use order 0 without extra data, 1 with three known jump functions, or 2
with their first derivative jumps too. Sample the boundary data at `b.edge`.
The two endpoint jumps use sums for FFB and differences for BBB. See the
manual for the signs. Accuracy is empirical in the L² norm.

Construction factors the sampling matrices. Reuse the basis for many inputs.
"""
struct SLR3Basis
    β::Float64
    order::Int
    τ::Matrix{Float64}
    m::Matrix{Int}  # Original FFB spelling, aliases mff.
    mff::Matrix{Int}
    mbb::Matrix{Int}
    edge::Vector{Float64}
    gaps::Matrix{Float64}
    T::Matrix{Float64}
    dc::Vector{Float64}
    ff::_SLR3Channel
    bb::_SLR3Channel
end

function Base.show(io::IO, b::SLR3Basis)
    print(io, "SLR3Basis(β=$(b.β), order=$(b.order)) with $(size(b.τ,1)) time, ",
          "$(size(b.mff,1)) FFB and $(size(b.mbb,1)) BBB pairs")
end

function _slr3_weight(m,bose)
    k,l = m[:,1],m[:,2]
    # DC is fitted separately. Keep positive weights on all other zero lines.
    transfer = bose ? abs.(k+l) : 1 .+ abs.(k+l)
    small = min.(abs.(k),abs.(l),transfer)
    return max.(abs.(k),abs.(l)) .* max.(1,small)
end

function _slr3_channel(g,z,order,T,wt,m,bose,shared=nothing)
    D = _slr3_fourier(m,g)
    cosine, sine = real(D), imag(D)
    wf = sqrt.(_slr3_weight(m,bose))
    sides = map(s -> _slr3_constraints(_slr3_boundary(g,z,order,s,bose)), (1,-1))
    if isnothing(shared)
        positive = _slr3_factor(T,wt,sides[1]...,1e-10)
        negative = order == 0 ? positive : _slr3_factor(T,wt,sides[2]...,1e-10)
        shared = (positive,negative)
    end
    fc = order == 0 ? 1e-10 : 3e-10
    f = (_slr3_factor(cosine,wf,sides[1]...,fc), _slr3_factor(sine,wf,sides[2]...,fc))
    return _SLR3Channel(cosine,sine,shared,f)
end

function _slr3_nodes(β,order)
    g = _slr3_read("gaps")
    grid = _slr3_read("grid$order")
    x = grid[:,1:3]
    t = [x[:,2]+x[:,3] x[:,3]]
    m = Int.(grid[:,4:5])
    z = order == 0 ? Float64[] : vec(_slr3_read("edge$order"))
    T = _slr3_time(x,g)
    sorted = sort(x,dims=2)
    wt = sqrt.((sorted[:,1] .+ 1/1024) .* (sorted[:,2] .+ 1/1024))
    return g,β .* [t; 1 .- t],m,z,T,wt
end

function SLR3Basis(; β::Real=1.0, order::Integer=0)
    β = Float64(β)
    isfinite(β) && β > 0 || throw(ArgumentError("β must be positive and finite"))
    order in 0:2 || throw(ArgumentError("order must be 0, 1 or 2"))
    order = Int(order)
    g,τ,m,z,T,wt = _slr3_nodes(β,order)
    even = Int.(_slr3_read("bbb$order"))
    ff = _slr3_channel(g,z,order,T,wt,m,false)
    bb = _slr3_channel(g,z,order,T,wt,even,true,order == 0 ? ff.timefits : nothing)
    dc = vec(real(_slr3_fourier([0 0],g)))
    mff = [m; -m]
    return SLR3Basis(β,order,τ,mff,mff,[even; -even; 0 0],
                     β .* [z; 1 .- z],g,T,dc,ff,bb)
end

function _slr3_side(b,jumps,sign,bose)
    if b.order == 0
        isnothing(jumps) || throw(ArgumentError("order 0 takes no jumps"))
        return ComplexF64[]
    end
    q = length(b.edge) ÷ 2
    expected = (2q,3,b.order)
    !isnothing(jumps) && size(jumps) == expected ||
        throw(DimensionMismatch("expected jumps with size $expected"))
    z = Array{ComplexF64}(undef,q,3,b.order)
    for j in 0:b.order-1, e in 1:3
        s = sign*_slr3_sign(e,j,bose)
        z[:,e,j+1] = (b.β/1024)^j .* (jumps[1:q,e,j+1] + s*jumps[q+1:end,e,j+1]) ./ 2
    end
    return vec(z)
end

# The first gap triple is zero. Its symmetric combination is constant
# and invisible to all non-DC even pairs and periodic jumps.
function _slr3_timefit(fits, values, bose, zp=ComplexF64[], zm=ComplexF64[])
    n = size(fits[1].W,2)
    length(values) == 2n || throw(DimensionMismatch("expected $(2n) time samples"))
    a,c = values[1:n],values[n+1:end]
    y = a+c
    offset = bose ? y[1] : 0.0
    bose && (y .-= offset)
    plus = _slr3_solve(fits[1],y,zp)
    minus = _slr3_solve(fits[2],a-c,zm)
    bose && (plus[1] += offset)
    return [(plus+minus)/2 (plus-minus)/2]
end

function _slr3_fit(b, values, jumps, timeinput, bose=false)
    channel = bose ? b.bb : b.ff
    zp,zm = _slr3_side(b,jumps,1,bose),_slr3_side(b,jumps,-1,bose)
    timeinput && return _slr3_timefit(channel.timefits,values,bose,zp,zm)
    n = size(channel.cosine,1)
    expected = bose ? 2n+1 : 2n
    length(values) == expected || throw(DimensionMismatch("expected $expected samples"))
    a,c = values[1:n],values[n+1:2n]
    plus = _slr3_solve(channel.freqfits[1],(a+c)/(2*b.β^2),zp)
    minus = _slr3_solve(channel.freqfits[2],(a-c)/(2im*b.β^2),zm)
    bose && (plus[1] += 2*(values[end]/b.β^2 - dot(b.dc,plus)))
    return [(plus+minus)/2 (plus-minus)/2]
end

"""Transform samples on b.τ to FFB (default) or BBB pairs in units of π/β."""
function tau2matfreq(b::SLR3Basis, values::AbstractVector, m::AbstractMatrix{<:Integer}=b.m; jumps=nothing)
    bose = _slr3_isbose(m)
    c = _slr3_fit(b,values,jumps,true,bose)
    if m === b.mff || m === b.mbb
        channel = bose ? b.bb : b.ff
        plus = c[:,1]+c[:,2]
        u = _slr3_mul(channel.cosine,plus)
        v = im .* _slr3_mul(channel.sine,c[:,1]-c[:,2])
        result = [u+v; u-v]
        bose && push!(result,dot(b.dc,plus))
        return b.β^2 .* result
    end
    D = _slr3_fourier(m,b.gaps)
    return b.β^2 .* (D*c[:,1] + conj.(D)*c[:,2])
end

"""Reconstruct both time orders from native samples on m=b.mff or m=b.mbb."""
function matfreq2tau(b::SLR3Basis, values::AbstractVector, τ::AbstractMatrix{<:Real}=b.τ;
                     m=b.mff, jumps=nothing)
    bose = m == b.mbb
    bose || m == b.mff || throw(ArgumentError("frequency input must use b.mff or b.mbb in order"))
    c = _slr3_fit(b,values,jumps,false,bose)
    return _slr3_evaluate(b,c,τ)
end

function _slr3_evaluate(b,c,τ)
    τ === b.τ && return vec(_slr3_mul(b.T,c))
    return _slr3_times(b,c,τ)
end

function _slr3_times(b,c,τ)
    size(τ,2) == 2 && all(t -> 0 <= t <= b.β,τ) ||
        throw(ArgumentError("expected two times in [0, β] per row"))
    first = τ[:,1] .> τ[:,2]
    any(τ[:,1] .== τ[:,2]) && throw(ArgumentError("choose a side of the equal-time diagonal"))
    s,t = (ifelse.(first,τ[:,j] ./ b.β,1 .- τ[:,j] ./ b.β) for j in 1:2)
    H = _slr3_mul(_slr3_time([1 .- s s-t t],b.gaps),c)
    return ifelse.(first,H[:,1],H[:,2])
end
