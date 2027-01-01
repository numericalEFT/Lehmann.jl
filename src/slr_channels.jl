# Keep operator order fixed. First restore all signed incoming legs.
function _slrc_legs(s, a, b)
    if s === :ff
        return a,b,-a-b
    elseif s === :fb
        return a,-a-b,b
    elseif s === :bf
        return -a-b,b,a
    end
    throw(ArgumentError("expected :ff, :fb or :bf"))
end
function _slrc_legs(s, a, b, w)
    if s === :fff
        return a,b,w,-a-b-w
    elseif s === :ph
        return a,-a-w,b+w,-b
    elseif s === :xph
        return a,-b,b+w,-a-w
    elseif s === :pp
        return a,-b,w-a,b-w
    elseif s === :transfers
        all(iseven,(a,b,w)) || throw(ArgumentError("transfers must be even in π/β units"))
        x=(a+b+w)÷2
        return x,b-x,a-x,w-x
    end
    throw(ArgumentError("expected :fff, :ph, :xph, :pp or :transfers"))
end
function _slrc_coords(s, a, b, c)
    isodd(a) && isodd(b) || throw(ArgumentError("expected FFB legs"))
    s === :ff && return (a,b)
    s === :fb && return (a,c)
    s === :bf && return (c,b)
    throw(ArgumentError("unknown three-leg coordinates"))
end
function _slrc_coords(s, a, b, c, d)
    all(isodd,(a,b,c,d)) || throw(ArgumentError("expected FFFF legs"))
    s === :fff && return (a,b,c)
    s === :ph && return (a,-d,-a-b)
    s === :xph && return (a,-b,-a-d)
    s === :pp && return (a,-b,a+c)
    s === :transfers && return (a+c,a+b,a+d)
    throw(ArgumentError("unknown four-leg coordinates"))
end

"""
    channelgrid(m, from, to)

Relabel physical Matsubara rows in units of π/β, without changing their
order or the data vector. Use :ff, :fb, :bf for FFB and :fff, :ph, :xph,
:pp, :transfers for FFFF. All legs are signed incoming frequencies.
"""
function channelgrid(m::AbstractMatrix{<:Integer}, from::Symbol, to::Symbol)
    n,d=size(m)
    d in (2,3) && n>0 || throw(ArgumentError("expected nonempty pairs or triples"))
    out=Matrix{Int}(undef,n,d)
    for (i,r) in enumerate(eachrow(m))
        q=_slrc_legs(from, (Int128(Int(x)) for x in r)...)
        out[i,:].=_slrc_coords(to,q...)
    end
    out
end

# Generate a subgroup and its sign character from transpositions.
_slrc_permute(q,p) = map(i -> q[i],p)
function _slrc_group(::Val{N},generators) where N
    id=ntuple(identity,N)
    group=[id]
    signs=Dict(id=>1)
    for p in group, rule in generators
        rule isa Pair && first(rule) isa Tuple{Integer,Integer} && last(rule) isa Integer && last(rule) in (-1,1) ||
            throw(ArgumentError("expected ((i,j)=>sign, ...) with signs ±1"))
        (i,j),s=rule
        1<=i<=N && 1<=j<=N && i!=j ||
            throw(ArgumentError("invalid exchange $i ↔ $j for $N permutable legs"))
        q=ntuple(k -> p[k==i ? j : k==j ? i : k],N)
        sign=s*signs[p]
        if !haskey(signs,q)
            signs[q]=sign
            push!(group,q)
        end
        signs[q]==sign || throw(ArgumentError("inconsistent exchange signs"))
    end
    return group,signs
end

# Pull each rotated fit back to a single full grid. In an exchange sector,
# store one value per orbit and omit orbits with odd stabilizers.
function _slrc_rows(m,perms,subgroup,signs,::Val{N}) where N
    D=size(m,2)
    index=Dict{NTuple{N,Int},Int}()
    samples=NTuple{N,Int}[]
    rows=Matrix{Int}(undef,size(m,1),length(perms))
    for (j,p) in enumerate(perms)
        inv=Tuple(invperm(collect(p)))
        for (i,r) in enumerate(eachrow(m))
            q=ntuple(k -> k<=D ? r[k] : -sum(r),N)
            x=_slrc_permute(q,inv)
            if !haskey(index,x)
                forced=any(h -> signs[h]==-1 && _slrc_permute(x,h)==x,subgroup)
                forced || push!(samples,x)
                for h in subgroup
                    index[_slrc_permute(x,h)]=forced ? 0 : signs[h]*length(samples)
                end
            end
            rows[i,j]=index[x]
        end
    end
    return [x[j] for x in samples, j in 1:D],rows
end

# A time reversal reverses the gap tuple. Rotating a four-leg cycle by one
# position subtracts an odd label from all partial sums, giving a minus.
_slrc_action(p::NTuple{2,Int},s) = p[1]==1 ? (s,(1,2,3),1) : (3-s,(3,2,1),1)
function _slrc_action(p::NTuple{4,Int},s)
    orders=((1,2,3),(2,3,1),(3,1,2),(3,2,1),(1,3,2),(2,1,3))
    labels=(_slrc_permute(p,orders[s])...,p[4])
    shift=findfirst(==(4),labels)
    order=ntuple(i -> labels[mod1(i+shift,4)],3)
    t=findfirst(==(order),orders)
    ix=ntuple(i -> mod1(i+shift,4),4)
    s>3 && (ix=map(i -> 5-i,ix))
    t>3 && (ix=reverse(ix))
    return t,ix,(-1)^shift
end

# For each p, express the basis evaluated at q[p] in the original dictionary.
function _slrc_actions(gaps,perms,norders)
    ids=Dict(Tuple(u)=>i for (i,u) in enumerate(eachrow(gaps)))
    n=size(gaps,1)
    act=Matrix{Int}(undef,n*norders,length(perms))
    for (j,p) in enumerate(perms), s in 1:norders
        t,ix,sign=_slrc_action(p,s)
        for (i,u) in enumerate(eachrow(gaps))
            k=ids[_slrc_permute(u,ix)]
            act[i+(s-1)*n,j]=sign*(k+(t-1)*n)
        end
    end
    return act
end

"""
    SLRChannelBasis(β; npoint, crossing=:exact, exchange=())

Experimental physical Matsubara basis. FFB (npoint=3) uses a Λ=1024
dictionary. FFFF (npoint=4) uses Λ=10. Obtain input rows with channelgrid
and fit using fitfreq(b, y) in their common order.

:exact makes reconstruction equivariant under exchange of the first two
FFB legs, or under all 24 FFFF permutations. A fixed spin component need
not be antisymmetric. For a known scalar law, e.g. exchange=((1,3)=>-1,
(2,4)=>-1), only independent representatives are sampled and forced zeros
are omitted. :approximate uses a smaller dictionary and grid without enforcing
crossing. The approximation errors of both choices are empirical.
"""
struct SLRChannelBasis{N,C}
    β::Float64
    Λ::Int
    npoint::Int
    crossing::Symbol
    m::Matrix{Int}
    gaps::Matrix{Float64}
    core::C
    rows::Matrix{Int}
    actions::Matrix{Int}
end
Base.length(b::SLRChannelBasis)=size(b.m,1)
function Base.show(io::IO,b::SLRChannelBasis)
    print(io,"SLRChannelBasis(β=$(b.β), npoint=$(b.npoint), crossing=:$(b.crossing)) ",
          "with $(length(b)) samples and $(size(b.gaps,1)) gaps per time order")
end

function SLRChannelBasis(β::Real; npoint::Integer,crossing::Symbol=:exact,exchange=())
    β=Float64(β)
    isfinite(β) && β>0 || throw(ArgumentError("β must be positive and finite"))
    npoint in (3,4) || throw(ArgumentError("use npoint=3 or 4"))
    crossing in (:exact,:approximate) || throw(ArgumentError("crossing must be :exact or :approximate"))
    exact=crossing===:exact
    exact || isempty(exchange) || throw(ArgumentError("exchange requires crossing=:exact"))
    n=npoint==3 ? 2 : 4
    rules=exchange isa Pair ? (exchange,) : exchange
    sub,signs=_slrc_group(Val(n),rules)
    perms,_=_slrc_group(Val(n),exact ? Tuple((i,i+1)=>1 for i in 1:n-1) : ())
    if npoint==3
        r=Int.(_slr3_read("grid0")[:,4:5])
        m=[r;-r]
        cols=vec(readdlm(joinpath(_slr3_dir,"physical_columns.csv"),',',Int))
        g=_slr3_read("gaps")[cols,:]
        exact && (g=unique([g;reverse(g,dims=2)],dims=1))
        core=_slrc_three(r,g)
    else
        r=_slr4_read("physical_reps",10,Int)
        half,k=_slr4_rows(r)
        m=[half;-half]
        g=_slr4_read("gaps",10)
        exact && (g=_slrc_closed(g))
        core=_slrc_four(r,g,k)
    end
    samples,rows=_slrc_rows(m,perms,sub,signs,Val(n))
    actions=_slrc_actions(g,perms,npoint==3 ? 2 : 6)
    SLRChannelBasis{Int(npoint),typeof(core)}(β,npoint==3 ? 1024 : 10,Int(npoint),
        crossing,samples,g,core,rows,actions)
end

"""Physical sample rows in a chosen chart, preserving their common order."""
channelgrid(b::SLRChannelBasis,s::Symbol)=channelgrid(b.m,b.npoint==3 ? :ff : :fff,s)

function _slrc_three(r,g)
    D=_slr3_fourier(r,g)
    w=sqrt.(_slr3_weight(r,false))
    map(f -> _slr3_factor(f.(D),w,zeros(size(g,1),0),zeros(0,0),1e-10),(real,imag))
end

function _slrc_coeff(b::SLRChannelBasis{3},y)
    n=length(y)÷2
    a,d=y[1:n],y[n+1:end]
    u=_slr3_solve(b.core[1],(a+d)/(2*b.β^2),ComplexF64[])
    v=_slr3_solve(b.core[2],(a-d)/(2im*b.β^2),ComplexF64[])
    [(u+v)/2 (u-v)/2]
end

function _slrc_columns(m,g)
    D=Matrix{ComplexF64}(undef,size(m,1),size(g,1))
    for (i,(k,l,h)) in enumerate(eachrow(m))
        z=[0,k,k+l,k+l+h]
        p=sortperm(z)
        a,b,c,d=p
        w,x,y,t=z[p]
        @inbounds for j in axes(g,1)
            D[i,j]=_slr4_physical(g[j,a],g[j,b],g[j,c],g[j,d],w,x,y,t)
        end
    end
    D
end

# Close each selected gap under the rotations and reflections of the
# ordered simplex. Sorting within each orbit preserves the coefficient order.
function _slrc_closed(g)
    rows=NTuple{4,Float64}[]
    for i in _slr4_read("closed_seeds",10,Int)
        v=g[i,:]
        orbit=[Tuple(circshift(a,j)) for a in (v,reverse(v)) for j in 0:3]
        append!(rows,sort!(unique(orbit)))
    end
    return [q[j] for q in rows, j in 1:4]
end

_slrc_weight(r)=_slr4_weight(r...)

function _slrc_four(m,g,k)
    w=_slrc_weight.(eachrow(m))
    v=vec(prod(g .+ 1,dims=2)).^0.18
    w[k+1:end]./=sqrt(3)
    D=ntuple(i->_slrc_columns(circshift(m,(0,1-i)),g),3)
    root=_slr4_root
    function blocks(f)
        a,b,c=f.(D)
        a+b+c,a+root*b+conj(root)*c
    end
    M=(blocks(real)...,blocks(imag)...)
    tables=map(A->_slr4_factor(A,w,v,1e-11),M)
    return (;k,tables)
end

function _slrc_coeff(b::SLRChannelBasis{4},y)
    k=b.core.k
    solve(x,zero,first) = _slr4_solve_cycles(x,k,zero,first) ./ (3*b.β^3)
    n=length(y)÷2
    a,d=y[1:n],y[n+1:end]
    # A reflected simplex contributes -conj(D) for three odd free legs.
    u=solve((a+d)/2,b.core.tables[1],b.core.tables[2])
    v=solve((a-d)/(2im),b.core.tables[3],b.core.tables[4])
    return [u+v v-u] ./ 2
end

function _slrc_eval(b::SLRChannelBasis{3},c,s,m)
    q=channelgrid(m,s,:ff)
    out=Vector{ComplexF64}(undef,size(q,1))
    for i in 1:512:length(out)
        j=i:min(i+511,length(out))
        D=_slr3_fourier(view(q,j,:),b.gaps)
        out[j]=b.β^2 .* (D*c[:,1]+conj.(D*conj.(c[:,2])))
    end
    out
end
_slrc_eval(b::SLRChannelBasis{4},c,s,m)=_slr4_output(b,c,channelgrid(m,s,:fff))

"""
    G = fitfreq(b::SLRChannelBasis, y)
    G(:pp, m)

Fit physical samples in the common row order of channelgrid. Reuse the
result across all output charts. Exact mode averages transformed fits at
coefficient level, so each query uses a single spectral evaluation.
"""
function fitfreq(b::SLRChannelBasis,y::AbstractVector{<:Number})
    length(y)==length(b) || throw(DimensionMismatch("expected $(length(b)) samples"))
    Base.require_one_based_indexing(y)
    c=zeros(ComplexF64,size(b.gaps,1),b.npoint==3 ? 2 : 6)
    # Within one exchange sector, several pullbacks can have the same
    # right-hand side up to a sign. Solve each distinct one only once.
    done=falses(size(b.rows,2))
    for j in eachindex(done)
        done[j] && continue
        r=view(b.rows,:,j)
        values=ComplexF64[i==0 ? 0 : sign(i)*ComplexF64(y[abs(i)]) for i in r]
        a=_slrc_coeff(b,values)
        for l in j:length(done)
            done[l] && continue
            t=view(b.rows,:,l)
            σ = l==j || t==r ? 1 : all(i->r[i]==-t[i],eachindex(r)) ? -1 : 0
            σ==0 && continue
            done[l]=true
            for k in eachindex(a)
                i=b.actions[k,l]
                c[abs(i)]+=σ*sign(i)*a[k]
            end
        end
    end
    c ./= size(b.rows,2)
    (s,m) -> _slrc_eval(b,c,s,m)
end
