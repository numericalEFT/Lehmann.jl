# Ordered triangle τ₁>τ₂. Coordinates and gaps are dimensionless.
const _slr3_dir = joinpath(@__DIR__, "..", "basis", "slr3")
_slr3_read(name) = readdlm(joinpath(_slr3_dir, name * ".csv"), ',', Float64; skipstart=1)

function _slr3_time(x, gaps)
    return exp.(-(x * transpose(gaps)))
end

# Second divided difference of exp at -a, -b+iπk, -c+iπ(k+l).
# k and l are odd. Only the first and last arguments can coalesce.
function _slr3_fourier(m, gaps)
    size(m,2) == 2 && all(isodd,m) || throw(ArgumentError("expected pairs of odd integers"))
    D = Matrix{ComplexF64}(undef, size(m,1), size(gaps,1))
    for j in axes(gaps,1)
        a,b,c = gaps[j,1], gaps[j,2], gaps[j,3]
        bc = exp(-b) + exp(-c)
        δ = c-a
        diff = -sign(δ) * exp(-min(a,c)) * expm1(-abs(δ))
        for i in axes(m,1)
            k,l = m[i,1],m[i,2]
            h = k == -l && δ == 0 ? exp(-a) : diff / complex(δ, -π*(k+l))
            D[i,j] = (h + bc / complex(c-b,-π*l)) / complex(b-a,-π*k)
        end
    end
    return D
end

# Edges are ordered by first time, second time, and diagonal. The reflected
# triangle reverses the diagonal jump and every first derivative.
_slr3_sign(edge,j) = (edge == 3 ? -1 : 1) * (-1)^j

function _slr3_boundary(gaps, z, order, sign)
    q = length(z)
    B = Matrix{Float64}(undef,3q*order,size(gaps,1))
    for i in axes(gaps,1)
        a,b,c = gaps[i,1],gaps[i,2],gaps[i,3]
        edges = ((b,c,b-a),(a,b,b-c),(a,c,a-b))
        for j in 0:order-1, e in 1:3
            u,v,d = edges[e]
            s = sign*_slr3_sign(e,j)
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

"""
    SLR3Basis(; β=1.0, order=0)

Experimental three-point basis for two independent fermionic times, β Euv ≤
1024. Both time orders and both frequency signs are sampled. Each row of
`b.τ` is a physical time pair, each row of `b.m` a pair of odd labels in
units of π/β. Use order 0 without extra data, 1 with three known jump
functions, or 2 with their first derivative jumps too. Sample the supplied
boundary data at `b.edge`. The accuracy is empirical in the L² norm.

Construction factors the sampling matrices. Reuse the basis for many inputs.
"""
struct SLR3Basis
    β::Float64
    order::Int
    τ::Matrix{Float64}
    m::Matrix{Int}
    edge::Vector{Float64}
    gaps::Matrix{Float64}
    T::Matrix{Float64}
    cosine::Matrix{Float64}
    sine::Matrix{Float64}
    timefits::NTuple{2,_SLR3Fit}
    freqfits::NTuple{2,_SLR3Fit}
end

function Base.show(io::IO, b::SLR3Basis)
    print(io, "SLR3Basis(β=$(b.β), order=$(b.order)) with $(size(b.τ,1)) sample pairs")
end

function SLR3Basis(; β::Real=1.0, order::Integer=0)
    β = Float64(β)
    isfinite(β) && β > 0 || throw(ArgumentError("β must be positive and finite"))
    order in 0:2 || throw(ArgumentError("order must be 0, 1 or 2"))
    order = Int(order)
    g = _slr3_read("gaps")
    grid = _slr3_read("grid$order")
    x = grid[:,1:3]
    t = [x[:,2]+x[:,3] x[:,3]]
    m = Int.(grid[:,4:5])
    z = order == 0 ? Float64[] : vec(_slr3_read("edge$order"))
    T = _slr3_time(x,g)
    D = _slr3_fourier(m,g)
    cosine, sine = real(D), imag(D)
    sorted = sort(x,dims=2)
    wt = sqrt.((sorted[:,1] .+ 1/1024) .* (sorted[:,2] .+ 1/1024))
    k,l = m[:,1],m[:,2]
    wf = sqrt.(max.(abs.(k),abs.(l)) .* min.(abs.(k),abs.(l),1 .+ abs.(k+l)))
    sides = map(s -> _slr3_constraints(_slr3_boundary(g,z,order,s)), (1,-1))
    positive = _slr3_factor(T,wt,sides[1]...,1e-10)
    negative = order == 0 ? positive : _slr3_factor(T,wt,sides[2]...,1e-10)
    fc = order == 0 ? 1e-10 : 3e-10
    f = (_slr3_factor(cosine,wf,sides[1]...,fc), _slr3_factor(sine,wf,sides[2]...,fc))
    return SLR3Basis(β,order,β .* [t; 1 .- t],[m; -m],β .* [z; 1 .- z],
                     g,T,cosine,sine,(positive,negative),f)
end

function _slr3_side(b,jumps,sign)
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
        s = sign*_slr3_sign(e,j)
        z[:,e,j+1] = (b.β/1024)^j .* (jumps[1:q,e,j+1] + s*jumps[q+1:end,e,j+1]) ./ 2
    end
    return vec(z)
end

function _slr3_fit(b, values, jumps, timeinput)
    n = size(b.T,1)
    length(values) == 2n || throw(DimensionMismatch("expected $(2n) samples"))
    a,c = values[1:n],values[n+1:end]
    y = timeinput ? (a+c,a-c) : ((a+c)/(2*b.β^2),(a-c)/(2im*b.β^2))
    fits = timeinput ? b.timefits : b.freqfits
    plus = _slr3_solve(fits[1],y[1],_slr3_side(b,jumps,1))
    minus = _slr3_solve(fits[2],y[2],_slr3_side(b,jumps,-1))
    return [(plus+minus)/2 (plus-minus)/2]
end

"""Transform three-point values on b.τ to odd frequency pairs, including the β² factor."""
function tau2matfreq(b::SLR3Basis, values::AbstractVector, m::AbstractMatrix{<:Integer}=b.m; jumps=nothing)
    c = _slr3_fit(b,values,jumps,true)
    if m === b.m
        u = _slr3_mul(b.cosine,c[:,1]+c[:,2])
        v = im .* _slr3_mul(b.sine,c[:,1]-c[:,2])
        return b.β^2 .* [u+v; u-v]
    end
    D = _slr3_fourier(m,b.gaps)
    return b.β^2 .* (D*c[:,1] + conj.(D)*c[:,2])
end

"""Reconstruct the two ordered triangles from both frequency signs on b.m."""
function matfreq2tau(b::SLR3Basis, values::AbstractVector, τ::AbstractMatrix{<:Real}=b.τ; jumps=nothing)
    c = _slr3_fit(b,values,jumps,false)
    τ === b.τ && return vec(_slr3_mul(b.T,c))
    size(τ,2) == 2 && all(t -> 0 <= t <= b.β,τ) ||
        throw(ArgumentError("expected two times in [0, β] per row"))
    first = τ[:,1] .> τ[:,2]
    any(τ[:,1] .== τ[:,2]) && throw(ArgumentError("choose a side of the equal-time diagonal"))
    s,t = (ifelse.(first,τ[:,j] ./ b.β,1 .- τ[:,j] ./ b.β) for j in 1:2)
    H = _slr3_mul(_slr3_time([1 .- s s-t t],b.gaps),c)
    return ifelse.(first,H[:,1],H[:,2])
end
