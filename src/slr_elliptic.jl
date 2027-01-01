# One real exponential per mode. Rows are the certified (a,J) for each
# upper bandwidth, in order of absolute tolerance 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14.
const _elliptic_presets = (
    (16, ((4.5, 9), (6.0, 12), (8.0, 14), (9.5, 16), (13.5, 20), (15.5, 22))),
    (32, ((4.0, 11), (5.5, 14), (7.5, 17), (9.0, 20), (13.5, 25), (15.5, 27))),
    (64, ((3.5, 13), (5.0, 17), (6.5, 20), (8.0, 24), (12, 30), (14, 33))),
    (128, ((3.0, 15), (4.0, 20), (5.5, 24), (7.0, 28), (10.5, 36), (12, 39))),
    (256, ((2.5, 17), (3.5, 22), (4.5, 28), (5.5, 32), (9, 41), (10.5, 46))),
    (512, ((2.0, 19), (3.0, 25), (4.0, 31), (5.0, 37), (7.5, 47), (8.5, 53))),
    (1024, ((2.0, 21), (2.5, 28), (3.5, 34), (4.0, 41), (6.5, 53), (7.5, 59))),
    (2048, ((2.0, 23), (2.5, 30), (3.0, 38), (3.5, 45), (5.5, 59), (6.5, 66))),
    (4096, ((1.5, 25), (2.0, 33), (3.0, 41), (3.5, 49), (5, 65), (6, 72))),
    (8192, ((1.5, 26), (2.0, 36), (2.5, 45), (3.0, 53), (4.5, 70), (5, 79))),
    (16384, ((1.5, 28), (2.0, 38), (2.5, 48), (3.0, 57), (4, 76), (4.5, 85))),
)

struct SLREllipticBasis{N,T} <: _SLRKernel{N,T}
    β::Float64
    Euv::Float64
    Λ::Int
    atol::Float64
    a::Float64
    J::Int
    K::T
    axis::Vector{T}
    modes::Vector{NTuple{N,UInt8}}
    locations::Matrix{Vector{Int}}
    transform::NTuple{2,Matrix{T}}
    mask::Matrix{T}
end

Base.show(io::IO, b::SLREllipticBasis{N}) where N =
    print(io, "SLREllipticBasis(Euv=$(b.Euv), β=$(b.β), Λ=$(b.Λ), atol=$(b.atol), npoint=$N) with $(length(b)) exponentials per order")

# Materialize physical gap tuples only when the caller needs the poles.
Base.propertynames(b::SLREllipticBasis, private::Bool=false) = (fieldnames(typeof(b))..., :npoint, :ω)
function Base.getproperty(b::SLREllipticBasis{N}, key::Symbol) where N
    key === :npoint && return N
    key === :ω && return [b.axis[Int(m[i])+1] for m in b.modes, i in 1:N]
    return getfield(b, key)
end

# Carlson's symmetric elliptic integral for nonnegative x, positive y and z.
function _slr_rf(x,y,z)
    threshold = x isa Float64 ? 1e-10 : sqrt(eps(one(x))) / 8
    for step=1:40
        u,v,w=sqrt(x),sqrt(y),sqrt(z)
        h=u*v+u*w+v*w
        x,y,z=(x+h)/4,(y+h)/4,(z+h)/4
        # The first-order errors at the common mean cancel.
        max(x,y,z)-min(x,y,z) <= threshold*max(x,y,z) && break
    end
    1/sqrt((x+y+z)/3)
end

# Angle in units of pi. Avoid subtracting two close squared frequencies.
function _elliptic_angle(x,B,a,K)
    x==0 && return zero(K)
    x==B && return one(K)
    kp2=(a/(B+a))^2
    sn=sqrt(x*(x+2a))
    sn*_slr_rf(kp2*(B-x)*(B+x+2a),(1-kp2)*a^2,(1-kp2)*(a+x)^2)/K
end

function _elliptic_node(j,J,B,a,K)
    j==0 && return zero(K)
    j==J && return oftype(K,B)
    l,r=zero(K),oftype(K,B)
    θ=oftype(K,j)/J
    # Preserve the original binary64 nodes, including their last bits.
    for step=1:(K isa Float64 ? 65 : 144)
        x=(l+r)*0.5
        (x==l || x==r) && break
        if _elliptic_angle(x,B,a,K)<θ
            l=x
        else
            r=x
        end
    end
    (l+r)*0.5
end

"""
    SLRKernelBasis(Euv, β, atol; npoint=4)
    SLREllipticBasis(Euv, β, atol; npoint=4)

Use Elliptic EXP when each mode must be a single real exponential.
For one order of 2, 3 or 4 insertions, b.ω contains one physical gap
tuple per row, including for two points. The nodes are scaled to Euv.
The design band b.Λ is rounded up, and b.atol is rounded down.
Requires 0 < β*Euv ≤ 16384 and atol ≥ 1e-14. The two finest tiers use
Float128 for poles, coefficients, basis values and reconstruction.

Use slr_coefficients(b, gaps) and dlr2tau(b, c, Δτ) with the same physical
units as SLRAnchoredBasis. The pointwise bound applies to a unit spectral
column in exact arithmetic. Sampling and inverse fitting are separate.
"""
function SLREllipticBasis(Euv::Real, β::Real, atol::Real; npoint::Integer=4)
    Euv, β, B, tol, n, j = _kernel_config(Euv, β, atol, npoint)
    _, params = _elliptic_presets[findfirst(row -> row[1] == B, _elliptic_presets)]
    a, J = params[j]
    return _elliptic_basis(Val(n), Euv, β, B, tol, a, J)
end

function _elliptic_basis(::Val{N}, Euv, β, B, atol, a, J; node_type=_kernel_precision(atol)) where N
    T = _kernel_precision(atol)
    a = node_type(a)
    K = _slr_rf(zero(a), (a/(a+B))^2, one(a))
    axis = [T(_elliptic_node(j,J,B,a,K)/B)*Euv for j in 0:J]
    all(diff(axis) .> 0) || throw(ArgumentError("Euv too small for distinct nodes"))
    # The four-point projector retains modes with every pair sum below J.
    # Summing unused node axes sets their cosine indices to zero.
    mask = if N == 4
        reshape([T(max(i+j,j+k,i+k)<J) for i=0:J-1,j=0:J-1,k=0:J-1],J,J^2)
    elseif N == 3
        [T(i+j<J) for i=0:J-1,j=0:J-1]
    else
        zeros(T,0,0)
    end
    labels = NTuple{N,UInt8}[]
    ids = Dict{NTuple{N,UInt8},Int}()
    locations = Matrix{Vector{Int}}(undef,N,2)
    tables = ntuple(2) do p
        indices = (p-1):2:J
        for f in 1:N
            loc = Vector{Int}(undef,length(indices)^(N-1))
            for (z,I) in enumerate(CartesianIndices(ntuple(_ -> length(indices),N-1)))
                key = ntuple(d -> UInt8(d==f ? 0 : indices[I[d-(d>f)]]),N)
                loc[z] = get!(ids,key) do
                    push!(labels,key)
                    length(labels)
                end
            end
            locations[f,p] = loc
        end
        [(i==0 || i==J ? 1. : 2.)*(k==0 ? 1. : 2.)*cospi(T(mod(i*k,2*J))/J)
            for i in indices, k in 0:J-1]
    end
    SLREllipticBasis{N,T}(β,Euv,B,atol,Float64(a),J,K,axis,labels,locations,tables,mask)
end

# Apply a cosine transform on each active axis with the same parity.
_elliptic_project(b::SLREllipticBasis{2}, T, u) = T*u[1]
function _elliptic_project(b::SLREllipticBasis{3}, T, u)
    A,B = map(row -> T .* transpose(row),u)
    return vec(A * b.mask * transpose(B))
end
function _elliptic_project(b::SLREllipticBasis{4}, T, u)
    n,J = size(T)
    A,B,C = map(row -> T .* transpose(row),u)
    U = permutedims(reshape(A*b.mask,n,J,J),(2,3,1))
    V = permutedims(reshape(B*reshape(U,J,:),n,J,n),(2,3,1))
    return vec(permutedims(reshape(C*reshape(V,J,:),n,n,n),(2,3,1)))
end

_kernel_work(b::SLREllipticBasis{N,T}) where {N,T} =
    (Vector{T}(undef, length(b)), Matrix{T}(undef,b.J+1,N))

function _kernel_time_axis!(F, b::SLREllipticBasis, i, t)
    for j in eachindex(b.axis)
        F[j,i] = exp(-t*b.axis[j])
    end
end

function _kernel_encode!(out, F, b::SLREllipticBasis{N}, x) where N
    f = argmin(x)
    u = ntuple(N-1) do i
        z = b.Λ*(eltype(F)(x[i+(i>=f)])/b.Euv)
        θ = _elliptic_angle(z,b.Λ,eltype(F)(b.a),b.K)
        [cospi(k*θ) for k in 0:b.J-1]
    end
    fill!(out, 0.)
    for p in 1:2
        y = _elliptic_project(b, b.transform[p], u)
        out[b.locations[f,p]] .= y ./ (2*b.J^(N-1))
    end
    return out
end

# One default entry point, with no extra representation or wrapper.
const SLRKernelBasis = SLREllipticBasis
