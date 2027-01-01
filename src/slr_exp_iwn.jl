# Dense custom-label fit on a single ordered simplex. The data and row
# weights are normalized to β=1, so alpha has no physical units.
function _exp_iwn_rows(b::SLREllipticBasis{4,T}, m::AbstractMatrix{<:Integer}) where T
    Base.require_one_based_indexing(m)
    size(m,2) == 3 || throw(DimensionMismatch("expected one integer frequency triple per row"))
    x = T(b.β) .* b.axis
    f = exp.(-x)
    M = Matrix{Complex{T}}(undef,size(m,1),length(b))
    for i in axes(m,1)
        sums = _elliptic_phases(m,i,Val(4))
        _elliptic_row!(view(M,i,:),b.modes,eachindex(b.modes),sums,x,f)
    end
    M
end

# Sorted differences avoid artificially large weights when partial
# frequencies coincide, even when the external labels are all large.
function _exp_iwn_weights(m)
    map(axes(m,1)) do i
        q = sort(_elliptic_phases(m,i,Val(4)))
        prod(j -> hypot(1.0, π*Float64(q[j+1]-q[j])), 1:3)
    end
end

function _exp_iwn_fit(b::SLREllipticBasis{4,Float64}, y::AbstractVecOrMat{<:Number},
                      m::AbstractMatrix{<:Integer}; alpha::Real=1e-9, weights=nothing)
    Base.require_one_based_indexing(m,y)
    n = size(m,1)
    size(m,2) == 3 || throw(DimensionMismatch("expected one integer frequency triple per row"))
    size(y,1) == n || throw(DimensionMismatch("one value per frequency triple required"))
    n > 0 && !isempty(y) && all(isfinite,y) || throw(ArgumentError("expected finite, nonempty samples"))
    a = Float64(alpha)
    isfinite(a) && a > 0 || throw(ArgumentError("alpha must be finite and positive"))
    if !isnothing(weights)
        weights isa AbstractVector{<:Real} || throw(ArgumentError("weights must be a real vector"))
        Base.require_one_based_indexing(weights)
        length(weights) == n || throw(DimensionMismatch("one weight per frequency triple required"))
    end
    # Bound the explicit design matrix to 512 MiB. The SVD needs several
    # additional copies. Larger automatic grids use orbit blocks instead.
    n <= (1 << 25) ÷ length(b) ||
        throw(ArgumentError("custom Matsubara design exceeds the dense limit of 2^25 entries"))
    w = isnothing(weights) ? _exp_iwn_weights(m) : Float64.(weights)
    all(t -> isfinite(t) && t > 0,w) || throw(ArgumentError("weights must be finite and positive"))
    Y = w .* (ComplexF64.(y) ./ b.β^3)
    all(isfinite,Y) || throw(ArgumentError("non-finite normalized Matsubara data"))
    M = _exp_iwn_rows(b,m)
    M .*= w
    all(isfinite,M) || throw(ArgumentError("non-finite weighted Matsubara design"))
    F = svd!(M)
    d = hypot.(F.S, a)
    filter = (F.S ./ d) ./ d
    F.Vt' * (filter .* (F.U' * Y))
end
