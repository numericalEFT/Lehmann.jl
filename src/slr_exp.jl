# Single-order four-point EXP. Per tolerance, the columns are the elliptic
# order J and the two ridge parameters (time and normalized frequency).
# Rows run through the supported dyadic bands starting at Λ = 16.
const _exp_rules = (
    ((11,1.0e-8,6.5e-9), (13,1.0e-8,8e-9),
     (17,1.2e-8,2.4630394205793973e-7), (21,1.5e-8,4.594793419988141e-7),
     (24,2.0e-8,6.964404506368993e-7), (28,2.5e-8,1.0556063286183154e-6),
     (30,2.5e-8,9e-7), (34,2.0e-8,6e-7)),
    ((12,2e-10,8.000000000000001e-10), (15,2e-10,2.4e-9), (19,2e-10,7.200000000000001e-9),
     (24,2e-10,2.56e-8), (29,2e-10,5.12e-8), (34,2e-10,1.024e-7)),
    ((15,8e-12,2.5e-12), (19,8e-12,5e-12), (24,8e-12,1e-11), (30,1.6e-11,2e-11)),
    ((17,4e-12,1.25e-13), (21,6e-14,1.25e-13)),
)
const _exp_dir = joinpath(@__DIR__,"..","basis","slr_exp")

function _exp_parameters(B,tol)
    k = trailing_zeros(B)-3
    j = findfirst(==(tol),_kernel_tols)
    rules = _exp_rules[j-2]
    k <= length(rules) ||
        throw(ArgumentError("four-point EXP at atol=$tol requires β Euv ≤ $(8 << length(rules)). For time only use domain=:time. For known spectra use SLRKernelBasis."))
    J,time,freq = rules[k]
    a = _elliptic_presets[k][2][j][1]
    power = tol==1e-10 || (tol==1e-8 && B>=64) ? 1.2 : 1.0
    return (;a,J,time,freq,power)
end

# Each stored triple consists of gaps between sorted vertex labels in
# units of π/β. Reverse the gaps for reflection, then expand each S4 orbit.
# The common even shift fixing min(q)=0 has no effect on the integral.
function _exp_frequencies(B,p)
    rows = readdlm(joinpath(_exp_dir,"orbit$(B)_$p.csv"),',',Int)
    labels = Set{NTuple{4,Int}}()
    for (a,b,c,n) in eachrow(rows)
        before = length(labels)
        for v in ((0,a,a+b,a+b+c),(0,c,c+b,a+b+c)), perm in _exp_s4_perm
            push!(labels,ntuple(j -> v[perm[j]],4))
        end
        length(labels)-before == n || error("Invalid four-point frequency orbit")
    end
    tuples = sort!(collect(labels))
    ids = Dict(r=>i for (i,r) in enumerate(tuples))
    neg = [ids[ntuple(j -> maximum(r)-r[j],4)] for r in tuples]
    q = [r[j] for r in tuples, j in 1:4]
    return q,neg
end

# The widest EXP design includes mirrored time samples absent from :time.
# Orbit numbers use first occurrence in the completed measurement grid.
function _exp_time_rows(τ)
    T,P = _exp_complete(τ)
    kept = BitSet(vec(readdlm(joinpath(_exp_dir,"time2048_8.csv"),',',Int)))
    return T[findall(in(kept),_exp_orbit(P,1,1,1).index),:]
end

struct _SLR4ExpGrid{T} <: SLRGrid{4}
    Euv::Float64
    β::Float64
    Λ::Int
    atol::Float64
    τ::Matrix{T}
    basis::SLREllipticBasis{4,T}
    m::Matrix{Int}
    q::Matrix{Int}
    neg::Vector{Int}
    weight::Vector{Float64}
    guard::ReentrantLock
    timefit::Base.RefValue{Union{Nothing,_ExpFit}}
    freqfit::Base.RefValue{Union{Nothing,_ExpS4Fit}}
    highfreq::Base.RefValue{Union{Nothing,Matrix{NTuple{2,Float64}}}}
end

function _slr4exp(Euv,β,atol,npoint)
    npoint == 4 || throw(ArgumentError("domain=:exp requires npoint=4"))
    Euv,β,B,_,_,j = _kernel_config(Euv,β,atol,npoint)
    j = max(j,3)  # The coarsest EXP rule is 1e-8.
    tol = _kernel_tols[j]
    rule = _exp_parameters(B,tol)
    isfinite(β^3) && β^3 > 0 && isfinite(B/β) || throw(ArgumentError("β outside Float64 Fourier scaling range"))
    # Fix one normalized design per band. Input support is still Euv.
    T = _kernel_precision(tol)
    # The mixed-precision designs were calibrated on fixed binary64 nodes.
    # Promote before scaling and evaluating to retain the low bits of data.
    τ = T === Float64 ? _time_grid(Euv,β,B,j;nodes_only=true) :
        T.(Float64.(_time_grid(B,1.,B,j;nodes_only=true))) .* β
    B == 2048 && (τ = _exp_time_rows(τ))
    b = _elliptic_basis(Val(4),B/T(β),β,B,tol,rule.a,rule.J;node_type=Float64)
    q,neg = _exp_frequencies(B,2j+2)
    m = diff(q,dims=2)
    cache(T) = Ref{Union{Nothing,T}}(nothing)
    weight = _exp_iwn_weights(m)
    # More emphasis on the high-frequency rows permits a larger ridge
    # without sacrificing the values near equal-time vertices.
    rule.power != 1 && (weight .^= rule.power)
    _SLR4ExpGrid(Euv,β,B,tol,τ,b,m,q,neg,weight,ReentrantLock(),cache(_ExpFit),
                 cache(_ExpS4Fit),cache(Matrix{NTuple{2,Float64}}))
end

Base.length(g::_SLR4ExpGrid) = size(g.τ,1)
Base.propertynames(g::_SLR4ExpGrid, private::Bool=false) =
    ((private ? fieldnames(typeof(g)) : (:Euv,:β,:Λ,:atol,:τ,:m))..., :npoint,:ω,:n,:ωn)
function Base.getproperty(g::_SLR4ExpGrid, key::Symbol)
    key === :npoint && return 4
    key === :ω && return g.basis.ω
    key === :n && return g.m .÷ 2
    key === :ωn && return (eltype(g.τ)(π)/g.β) .* g.m
    getfield(g,key)
end
function Base.show(io::IO,g::_SLR4ExpGrid)
    print(io,"SLRGrid(β=$(g.β), npoint=4, domain=:exp, Λ=$(g.Λ), atol=$(g.atol)) with ",
          length(g)," times, ",length(g.basis)," real poles and ",size(g.m,1)," Matsubara triples per order")
end

# A unitary row rotation on (m,-m) maps each conjugate kernel pair
# to Re(K) ± Im(K). The measurements themselves may be complex.
function _exp_frequency_factor(g, G, alpha)
    order = [Tuple(sortperm(SVector{4}(row))) for row in eachrow(g.q)]
    function entry(_,i,H,j)
        @inbounds begin
            a,b,c,d = order[i]
            z = _slr4_physical(H[j,a],H[j,b],H[j,c],H[j,d],
                               g.q[i,a],g.q[i,b],g.q[i,c],g.q[i,d])
            return g.weight[i]*(real(z)+imag(z))
        end
    end
    _exp_s4_factor(Float64.(g.q),G,alpha,entry)
end
function _exp_plan(g,frequency)
    slot = frequency ? g.freqfit : g.timefit
    lock(g.guard) do
        if isnothing(slot[])
            rule = _exp_parameters(g.Λ,g.atol)
            G = Float64.(g.ω .* g.β)
            α = frequency ? rule.freq : rule.time
            # For the tightest tiers the QR is a preconditioner. Its ridge
            # can be larger than the target in the correction equation.
            if g.atol < 1e-10
                if frequency
                    α = g.atol == 1e-12 ? 4rule.freq : 1e-11
                elseif g.atol == 1e-14 && g.Λ == 32
                    α = 5e-12
                end
            end
            slot[] = frequency ? _exp_frequency_factor(g,G,α) : _exp_factor(Float64.(g.τ ./ g.β),G,α)
        end
        slot[]::Union{_ExpFit,_ExpS4Fit}
    end
end

function _exp_check(y,n)
    Base.require_one_based_indexing(y)
    size(y,1) == n || throw(DimensionMismatch("expected $n samples per column"))
    !isempty(y) && all(isfinite,y) || throw(ArgumentError("expected finite, nonempty samples"))
end

function tau2dlr(g::_SLR4ExpGrid,y::AbstractVecOrMat{<:Number})
    _exp_check(y,length(g))
    g isa _SLR4ExpGrid{_SLRWide} && return _exp_refine(g,y,false)
    _exp_solve(_exp_plan(g,false),y)
end

# Use the same inverse for known spectral atoms. The older cosine
# projector was calibrated for a larger dictionary, not these nodes.
slr_coefficients(g::_SLR4ExpGrid,gaps::AbstractVector{<:Real}) =
    slr_coefficients(g,reshape(gaps,1,:),[1.0])
function slr_coefficients(g::_SLR4ExpGrid,gaps::AbstractMatrix{<:Real},weights::AbstractVector{<:Number})
    Base.require_one_based_indexing(gaps,weights)
    size(gaps)==(length(weights),4) || throw(DimensionMismatch("expected one weight per four-gap row"))
    all(x -> 0<=x<=g.Euv,gaps) && all(r -> iszero(minimum(r)),eachrow(gaps)) ||
        throw(ArgumentError("expected gap rows in [0,Euv] with minimum zero"))
    y = zeros(promote_type(eltype(g.τ),eltype(weights)),length(g))
    for (z,w) in zip(eachrow(gaps),weights)
        y .+= w .* exp.(-(g.τ*z))
    end
    tau2dlr(g,y)
end

function matfreq2dlr(g::_SLR4ExpGrid,y::AbstractVecOrMat{<:Number})
    _exp_check(y,size(g.m,1))
    g isa _SLR4ExpGrid{_SLRWide} && return _exp_refine(g,y,true)
    a = ComplexF64.(y) ./ g.β^3
    r = y isa AbstractVector ? a[g.neg] : a[g.neg,:]
    z = g.weight .* ((0.5-0.5im).*a .+ (0.5+0.5im).*r)
    all(isfinite,z) || throw(ArgumentError("non-finite weighted Matsubara data"))
    _exp_solve(_exp_plan(g,true),z)
end

function matfreq2dlr(g::_SLR4ExpGrid,y::AbstractVecOrMat{<:Number},m::AbstractMatrix{<:Integer};kwargs...)
    isempty(kwargs) && m == g.m && return matfreq2dlr(g,y)
    g isa _SLR4ExpGrid{_SLRWide} && throw(ArgumentError("mixed-precision inverse fitting requires the grid's own Matsubara labels and regularization"))
    _exp_iwn_fit(g.basis,y,m;kwargs...)
end

function dlr2tau(g::_SLR4ExpGrid,c::AbstractVector{<:Number},t::AbstractVecOrMat{<:Real}=g.τ)
    t === g.τ && g isa _SLR4ExpGrid{_SLRWide} && return _exp_high_time(g,c)
    t === g.τ && return _exp_tensor(g.basis,g.τ,c)
    dlr2tau(g.basis,c,t)
end
function dlr2matfreq(g::_SLR4ExpGrid,c::AbstractVector{<:Number},m::AbstractVecOrMat{<:Integer}=g.m)
    if m === g.m && 24count(!iszero,c) > length(g.basis)
        g isa _SLR4ExpGrid{_SLRWide} && return _exp_high_fourier(g,c)
        return _exp_s4_fourier(g.basis,c,g.q)
    end
    dlr2matfreq(g.basis,c,m)
end
tau2tau(g::_SLR4ExpGrid,y::AbstractVector{<:Number},t::AbstractVecOrMat{<:Real}=g.τ) =
    dlr2tau(g,tau2dlr(g,y),t)
tau2matfreq(g::_SLR4ExpGrid,y::AbstractVector{<:Number},m::AbstractVecOrMat{<:Integer}=g.m) =
    dlr2matfreq(g,tau2dlr(g,y),m)
matfreq2tau(g::_SLR4ExpGrid,y::AbstractVector{<:Number},t::AbstractVecOrMat{<:Real}=g.τ) =
    dlr2tau(g,matfreq2dlr(g,y),t)
matfreq2matfreq(g::_SLR4ExpGrid,y::AbstractVector{<:Number},m::AbstractVecOrMat{<:Integer}) =
    dlr2matfreq(g,matfreq2dlr(g,y),m)
