# Four insertions, with the last time fixed at zero. Rotating the three
# free labels generates three orders. Reflection supplies the other three.
const _slr4_root = complex(-0.5,sqrt(3.0)/2)
# The half shift gives the four vertex phases 1, i, -1, -i.
function _slr4_aux(n,g)
    D = Matrix{ComplexF64}(undef,size(n,1),size(g,1))
    @inbounds for j in axes(g,1)
        a,b,c,d=g[j,1],g[j,2],g[j,3],g[j,4]
        u,v,w,z=exp(-a),exp(-b),exp(-c),exp(-d)
        f,h,r=complex(u,-v),complex(w,v),complex(-w,z)
        for i in axes(n,1)
            k,l,m=2n[i,1]+0.5,2n[i,2]+0.5,2n[i,3]+0.5
            ab=f/complex(b-a,-π*k)
            bc=h/complex(c-b,-π*l)
            cd=r/complex(d-c,-π*m)
            abc=(ab-bc)/complex(c-a,-π*(k+l))
            bcd=(bc-cd)/complex(d-b,-π*(l+m))
            D[i,j]=(abc-bcd)/complex(d-a,-π*(k+l+m))
        end
    end
    return D
end

function _slr4_blocks(n,g)
    blocks=map(0:2) do j
        D=_slr4_aux(circshift(n,(0,-j)),g)
        [real(D) imag(D)]
    end
    a,b,c=blocks
    return a+b+c, complex.(a .- 0.5 .* (b .+ c),imag(_slr4_root) .* (b .- c))
end

# Cyclically invariant scale for the four legs and pair transfers.
function _slr4_weight(a,b,c)
    d=-a-b-c
    x=min(abs(a*b),abs(c*d))*max(1,abs(a+b))
    y=min(abs(a*c),abs(b*d))*max(1,abs(a+c))
    z=min(abs(a*d),abs(b*c))*max(1,abs(b+c))
    sqrt(min(x,y,z))
end

_slr4_weights(n) = [_slr4_weight(2a+0.5,2b+0.5,2c+0.5) for (a,b,c) in eachrow(n)]

# Factor the weighted matrix once. Retain all singular directions for
# evaluation, truncating only when solving for spectral weights.
struct _SLR4Map{T}
    U::Matrix{T}
    σ::Vector{Float64}
    Vt::Matrix{T}
    rows::Vector{Float64}
    cols::Vector{Float64}
    rank::Int
end

function _slr4_factor(A,rows,cols,cutoff)
    A .*= rows .* transpose(cols)
    S = svd!(A)
    r = count(>(cutoff*S.S[1]),S.S)
    return _SLR4Map(S.U,S.S,S.Vt,rows,cols,r)
end

function _slr4_solve(f,y)
    z = f.U' * (f.rows .* y)
    @views z[1:f.rank,:] ./= f.σ[1:f.rank]
    @views z[f.rank+1:end,:] .= 0
    return f.cols .* (f.Vt' * z)
end

_slr4_apply(f,c) = (f.U * (f.σ .* (f.Vt * (c ./ f.cols)))) ./ f.rows

struct _SLR4Grid <: SLRGrid{4}
    β::Float64
    Λ::Int
    atol::Float64
    τ::Matrix{Float64}
    gaps::Matrix{Float64}
    n::Matrix{Int}
    m::Matrix{Float64}
    time::_SLR4Map{Float64}
    zero::_SLR4Map{Float64}
    first::_SLR4Map{ComplexF64}
end

Base.length(g::_SLR4Grid) = size(g.τ,1)
function Base.show(io::IO,g::_SLR4Grid)
    print(io,"SLRGrid(β=$(g.β), npoint=4, Λ=$(g.Λ)) with $(length(g)) time and ",
          "$(size(g.n,1)) Fourier triples")
end

_slr4_read(name,L,T=Float64) = readdlm(joinpath(@__DIR__,"..","basis","slr4","$name$L.csv"),',',T)

# Both frequency tables end in the fixed points of the cyclic action.
function _slr4_rows(r)
    k = count(i -> !(r[i,1] == r[i,2] == r[i,3]),axes(r,1))
    base = r[1:k,:]
    return [base; circshift(base,(0,1)); circshift(base,(0,2)); r[k+1:end,:]], k
end

function _slr4grid(β,Λ,rtol)
    limits = (10,16,32)
    table = findfirst(L -> Λ <= L,limits)
    !isnothing(table) && rtol >= 1e-8 ||
        throw(ArgumentError("four-point SLR covers β Euv ≤ 32 and rtol ≥ 1e-8"))
    L = limits[table]
    g = _slr4_read("gaps",L)
    x = _slr4_read("time",L)
    r = _slr4_read("freq",L,Int)
    n,_ = _slr4_rows(r)
    t = [x[:,2]+x[:,3]+x[:,4] x[:,3]+x[:,4] x[:,4]]
    t = [t; circshift(t,(0,1)); circshift(t,(0,2))]
    v = vec(prod(g .+ 1,dims=2)).^0.18
    w = vec(prod(x .+ (L == 32 ? 0.025 : 0.08),dims=2)).^0.30
    time = _slr4_factor(exp.(-(x*g')),w,v,1e-11)
    A,B = _slr4_blocks(r,g)
    wf = _slr4_weights(r)
    zero = _slr4_factor(A,wf,[v;v],1e-11)
    first = _slr4_factor(B,wf,[v;v],1e-11)
    return _SLR4Grid(β,L,1e-8,β .* [t; 1 .- t],g,n,2n .+ 0.5,time,zero,first)
end

# The cyclic Fourier transform reduces six independent orderings to a
# real block, a complex block and its conjugate. No reality assumption on y.
function _slr4_cycle(x,inverse=false)
    a,b,c=eachcol(x)
    root = inverse ? _slr4_root : conj(_slr4_root)
    return [a+b+c a+root*b+conj(root)*c a+conj(root)*b+root*c]
end

function _slr4_timecoeff(g,y)
    length(y) == length(g) || throw(DimensionMismatch("expected $(length(g)) time samples"))
    return _slr4_solve(g.time,reshape(y,:,6))
end

function tau2matfreq(g::_SLR4Grid,y::AbstractVector)
    c = _slr4_timecoeff(g,y)
    a,b = c[:,1:3],c[:,4:6]
    # For the reflected tetrahedron the vertex phase is exp(3πi/2) = -i.
    z = _slr4_cycle([a-im*b; im*a-b])
    F = hcat(_slr4_apply(g.zero,z[:,1]), _slr4_apply(g.first,z[:,2]),
             conj.(_slr4_apply(g.first,conj.(z[:,3]))))
    k = (size(g.n,1)-size(F,1)) ÷ 2
    return (g.β^3/3) .* [vec(_slr4_cycle(F[1:k,:],true)); F[k+1:end,1]]
end

function _slr4_solve_cycles(y,k,zero,first; scale=1)
    # Fixed rows contribute only to the zero cyclic mode.
    F = [_slr4_cycle(reshape(y[1:3k],k,3)); 3 .* y[3k+1:end] zeros(length(y)-3k,2)]
    isone(scale) || (F ./= scale)
    z = hcat(_slr4_solve(zero,F[:,1]), _slr4_solve(first,F[:,2]),
             conj.(_slr4_solve(first,conj.(F[:,3]))))
    return _slr4_cycle(z,true)
end

function _slr4_freqcoeff(g,y)
    length(y) == size(g.n,1) || throw(DimensionMismatch("expected $(size(g.n,1)) Fourier samples"))
    k = (length(y)-length(g.zero.rows)) ÷ 2
    C = _slr4_solve_cycles(y,k,g.zero,g.first;scale=g.β^3) ./ 6
    d = size(g.gaps,1)
    u,v = C[1:d,:],C[d+1:end,:]
    return [u-im*v im*u-v]
end

function matfreq2tau(g::_SLR4Grid,y::AbstractVector,τ::AbstractMatrix{<:Real}=g.τ)
    c = _slr4_freqcoeff(g,y)
    τ === g.τ && return vec(_slr4_apply(g.time,c))
    return _slr4_times(g,c,τ)
end

function _slr4_times(g,c,τ)
    size(τ,2) == 3 && all(x -> 0 <= x <= g.β,τ) ||
        throw(ArgumentError("expected three times in [0, β] per row"))
    result = Vector{ComplexF64}(undef,size(τ,1))
    for (i,r) in enumerate(eachrow(τ))
        a,b,d = r ./ g.β
        (a == b || b == d || d == a) && throw(ArgumentError("choose a side of each equal-time plane"))
        j = (a>b>d || a<b<d) ? 1 : (b>d>a || b<d<a) ? 2 : 3
        s,t,u = j == 1 ? (a,b,d) : j == 2 ? (b,d,a) : (d,a,b)
        if s < t
            s,t,u = 1-s,1-t,1-u
            j += 3
        end
        value = 0.0im
        @inbounds for l in axes(c,1)
            h = (1-s)*g.gaps[l,1]+(s-t)*g.gaps[l,2]+(t-u)*g.gaps[l,3]+u*g.gaps[l,4]
            value += exp(-h)*c[l,j]
        end
        result[i] = value
    end
    return result
end

# Third divided difference at zero frequency. When all four gaps cluster,
# sum exp[0,-x,-y,-z] using the complete homogeneous polynomials.
function _slr4_dc(a,b,c,d)
    lo,hi = minmax(a,b)
    mid1,mid2 = minmax(c,d)
    lo,m = minmax(lo,mid1)
    n,hi = minmax(hi,mid2)
    x,y,z = m-lo,n-lo,hi-lo
    if z < 0.5
        h1,h2,h3 = 1.0,1.0,1.0
        f = s = 1/6
        for j in 1:16
            h1 *= -x
            h2 = h1-y*h2
            h3 = h2-z*h3
            f /= j+3
            s += f*h3
        end
        return exp(-lo)*s
    end
    return (_slr3_dc(lo,m,n)-_slr3_dc(m,n,hi))/z
end

# Sort by frequency so every repeated node is contained in one contiguous
# subproblem. A vanishing transfer can then be evaluated as a real integral.
@inline function _slr4_pair(a,b,k,l)
    diff = iseven(l-k) ? _slr3_delta(a,b) : exp(-a)+exp(-b)
    return (iseven(k) ? 1 : -1)*_slr3_pair(a,b,l-k,diff)
end

@inline function _slr4_physical(a,b,c,d,i,j,k,l)
    i == l && return complex(_slr4_dc(a,b,c,d))  # all partial sums are zero
    bc = _slr4_pair(b,c,j,k)
    abc = i == k ? (iseven(i) ? 1 : -1)*_slr3_dc(a,b,c) :
        (_slr4_pair(a,b,i,j)-bc)/complex(c-a,-π*(k-i))
    bcd = j == l ? (iseven(j) ? 1 : -1)*_slr3_dc(b,c,d) :
        (bc-_slr4_pair(c,d,k,l))/complex(d-b,-π*(l-j))
    return (abc-bcd)/complex(d-a,-π*(l-i))
end

function _slr4_output(g,C,m)
    size(m,2) == 3 || throw(ArgumentError("expected three frequency labels per row"))
    result = zeros(ComplexF64,size(m,1))
    for (r,labels) in enumerate(eachrow(m))
        phase = isodd(sum(labels)) ? -1 : 1
        for s in 1:3
            k,l,h = circshift(labels,1-s)
            q = [0,k,k+l,k+l+h]
            perm = sortperm(q)
            i,j,k,l = q[perm]
            p1,p2,p3,p4 = perm
            value = 0.0im
            @inbounds for t in axes(C,1)
                D = _slr4_physical(g.gaps[t,p1],g.gaps[t,p2],g.gaps[t,p3],g.gaps[t,p4],i,j,k,l)
                value += D*C[t,s] + phase*conj(D)*C[t,s+3]
            end
            result[r] += value
        end
    end
    return result .* g.β^3
end

tau2matfreq(g::_SLR4Grid,y::AbstractVector,m::AbstractMatrix{<:Integer}) =
    _slr4_output(g,_slr4_timecoeff(g,y),m)

matfreq2matfreq(g::_SLR4Grid,y::AbstractVector,m::AbstractMatrix{<:Integer}) =
    _slr4_output(g,_slr4_freqcoeff(g,y),m)
