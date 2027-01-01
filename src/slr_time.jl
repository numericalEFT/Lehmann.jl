# Direct samples on a single ordered simplex. The outer coordinate is
# u = (Δτ₁ + Δτ₂)/β. The two inner coordinates split u and 1-u.
struct _TimeAxis
    ids::Vector{Int}
    coef::Array{Float64,3}   # degree, local node, panel
end

struct _TimeSlice
    levels::Vector{Tuple{_TimeAxis,_TimeAxis}}
    index::Matrix{Int}       # position in this slice, zero for unused pairs
    count::Int
end

struct _SLR4TimeGrid{T,A,S} <: SLRGrid{4}
    Euv::Float64
    β::Float64
    Λ::Int
    atol::Float64
    τ::Matrix{T}
    root::A
    slices::Vector{S}
end

Base.length(g::_SLR4TimeGrid) = size(g.τ,1)
Base.show(io::IO, g::_SLR4TimeGrid) =
    print(io, "SLRGrid(β=$(g.β), npoint=4, domain=:time, Λ=$(g.Λ), atol=$(g.atol)) with $(length(g)) samples per order")
Base.propertynames(g::_SLR4TimeGrid, private::Bool=false) =
    private ? (fieldnames(typeof(g))..., :npoint) : (:Euv, :β, :τ, :npoint, :Λ, :atol)
function Base.getproperty(g::_SLR4TimeGrid, k::Symbol)
    k === :npoint && return 4
    k in (:ω, :n, :m, :ωn, :gaps) &&
        throw(ArgumentError("domain=:time provides only time samples. Use domain=:exp for one order or :both for all six."))
    return getfield(g,k)
end

tau2matfreq(::_SLR4TimeGrid, y, args...; kwargs...) =
    throw(ArgumentError("domain=:time only supports tau2tau. Use domain=:exp for one order or :both for all six."))

function _time_numbers(io, dims...)
    a = read!(io, Array{Float64}(undef, dims...))
    if Base.ENDIAN_BOM != 0x04030201
        words = reinterpret(UInt64,a)
        map!(ltoh,words,words)
    end
    return a
end

# The EXP fit needs the physical nodes, but never uses the interpolation
# matrices. Keep the same table reader and row enumeration for both paths.
function _read_time_table(io, β; nodes_only=false)
    read(io, 8) == codeunits("SLR4TAU2") || error("Unrecognized four-point time table")
    byte() = Int(read(io, UInt8))
    function coefficients(n)
        nodes_only || return _time_numbers(io,21,n,20)
        skip(io,21*n*20*sizeof(Float64))
        return nothing
    end
    function axis()
        n = byte()
        ids = [byte() for _ in 1:n]
        return ids, coefficients(n)
    end
    nouter = byte()
    nrows = Int(ltoh(read(io,UInt32)))
    u = _time_numbers(io,nouter)
    root = coefficients(nouter)
    slices = _TimeSlice[]
    x = Matrix{Float64}(undef,nrows,4)
    # u and 1-u share a table with v and w exchanged.
    nodes = Tuple{Vector{Float64},Vector{Float64}}[]
    for k in 1:cld(nouter,2)
        nv, nw, depth = byte(), byte(), byte()
        push!(nodes,(_time_numbers(io,nv),_time_numbers(io,nw)))
        levels = Tuple{_TimeAxis,_TimeAxis}[]
        pos = zeros(Int,nv,nw)
        for _ in 1:depth
            v,V = axis()
            w,W = axis()
            pos[v,w] .= 1
            nodes_only || push!(levels,(_TimeAxis(v,V),_TimeAxis(w,W)))
        end
        n = 0
        for a in 1:nv, b in 1:nw
            iszero(pos[a,b]) && continue
            n += 1
            pos[a,b] = n
        end
        push!(slices,_TimeSlice(levels,pos,n))
    end
    # Seeking past a truncated final matrix also reports eof.
    position(io) == position(seekend(io)) || error("Invalid four-point time table length")
    off = 0
    for i in eachindex(u)
        k = min(i,nouter+1-i)
        V, W = nodes[k]
        s = slices[k]
        # Preserve the established sample coordinates for every β. This
        # one-time rounding is independent of the query arithmetic.
        left = β*Float128(u[i])
        right = β*Float128(1-u[i])
        for a in eachindex(V), b in eachindex(W)
            j = s.index[a,b]
            j == 0 && continue
            v,w = i == k ? (V[a],W[b]) : (W[b],V[a])
            x[off+j,:] .= (left*v,left*(1-v),right*w,right*(1-w))
        end
        off += s.count
    end
    off == size(x,1) || error("Invalid four-point time sample count")
    return nodes_only ? x : (x,root,slices)
end

function _slr4time(Euv, β, tol, npoint)
    npoint == 4 || throw(ArgumentError("domain=:time requires npoint=4"))
    Euv,β,band,_,_,j = _kernel_config(Euv,β,tol,npoint)
    return _time_grid(Euv,β,band,j)
end

function _time_grid(Euv,β,band,j; nodes_only=false)
    atol = _kernel_tols[j]
    if band <= 1024 && j <= 4
        name = "b$(band)e$(2j+2).bin"
        path = joinpath(@__DIR__, "..", "basis", "slr_time", name)
        data = open(io -> _read_time_table(io,β;nodes_only),path)
        return nodes_only ? data : _SLR4TimeGrid(Euv,β,band,atol,data...)
    end
    return _jacobi_time_grid(Euv,β,band,atol,j;nodes_only)
end

const _time_edges = let a = [0.; 2.0 .^ (-10:-1)]
    [a; 1 .- reverse(a[1:end-1])]
end

# Evaluate once per coordinate. Keep the recurrence and reduction order
# used in the binary64 rounding analysis, including at panel boundaries.
function _time_panel(t::F) where {F}
    j = clamp(searchsortedlast(_time_edges,t),1,20)
    a,b = _time_edges[j],_time_edges[j+1]
    x = (2*t-a-b)/(b-a)
    P = Vector{F}(undef,21)
    P[1],P[2] = 1,x
    for k in 3:21
        P[k] = 2*x*P[k-1]-P[k-2]
    end
    return j,P
end

function _time_row(C,panel)
    j,P = panel
    out = zeros(eltype(P),size(C,2))
    for i in eachindex(out), k in 1:21
        out[i] += P[k]*C[k,i,j]
    end
    return out
end

"""
    tau2tau(g, samples, Δτ)

Recover direct time samples on a four-point `domain=:time` grid. Supply
one real or complex value per row of `g.τ`. A query has four nonnegative
physical intervals summing to β. Multiple queries use one row each.
Zero intervals take the one-sided value in the supplied time order.
The returned real type matches eltype(g.τ). For the two finest tiers keep
the samples and query intervals in Float128 to avoid input rounding.
"""
tau2tau(g::_SLR4TimeGrid{T}, y::AbstractVector{<:Number}, Δτ::AbstractVector{<:Real}) where T =
    _time_recover(T, g, y, Δτ)

function _time_coordinates(::Type{F},g,y,Δτ) where {F}
    Base.require_one_based_indexing(y,Δτ)
    length(y) == length(g) || throw(DimensionMismatch("expected $(length(g)) time samples"))
    length(Δτ) == 4 || throw(DimensionMismatch("expected four time intervals"))
    a,b,c,d = F.(Δτ)
    total = (a+b)+(c+d)
    min(a,b,c,d) >= 0 && abs(total/g.β-1) <= 16eps(Float64) ||
        throw(ArgumentError("expected nonnegative time intervals summing to β"))
    return (a+b)/total, iszero(a+b) ? zero(a) : a/(a+b), iszero(c+d) ? zero(c) : c/(c+d)
end

# The same contraction with Float128 serves as an internal regression reference.
function _time_recover(::Type{F}, g::_SLR4TimeGrid{Float64,Array{Float64,3}}, y, Δτ) where {F}
    u0,v0,w0 = _time_coordinates(F,g,y,Δτ)
    R = _time_row(g.root,_time_panel(u0))
    v,w = _time_panel(v0),_time_panel(w0)
    T = eltype(y) <: Real ? F : Complex{F}
    val = zero(T)
    off = 0
    for i in eachindex(R)
        k = min(i,length(R)+1-i)
        s = g.slices[k]
        left,right = i == k ? (v,w) : (w,v)
        # Σ_j (T_j - T_{j-1}) ⊗ S_j on nested row sets.
        prev = zeros(F,size(s.index,1))
        z = zero(T)
        for (L,H) in s.levels
            lrow = _time_row(L.coef,left)
            hrow = _time_row(H.coef,right)
            for (r,p) in enumerate(L.ids)
                acc = zero(T)
                for (j,q) in enumerate(H.ids)
                    acc += hrow[j]*T(y[off+s.index[p,q]])
                end
                z += (lrow[r]-prev[p])*acc
                prev[p] = lrow[r]
            end
        end
        val += R[i]*z
        off += s.count
    end
    return T === F ? Float64(val) : ComplexF64(val)
end

function tau2tau(g::_SLR4TimeGrid, y::AbstractVector{<:Number}, Δτ::AbstractMatrix{<:Real})
    size(Δτ,2) == 4 || throw(DimensionMismatch("expected four time intervals per row"))
    return [tau2tau(g,y,t) for t in eachrow(Δτ)]
end

include("slr_time_jacobi.jl")
