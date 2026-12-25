# One-simplex Lehmann kernel. The physical Fourier transform is β times
# the integral on [0,1] with phase exp(iπmt). Use the removable value at DC.
function _slr_freq(m::Integer, x::T) where {T<:AbstractFloat}
    iszero(m) && iszero(x) && return complex(one(T))
    a = abs(x)
    d = isodd(m) ? 1 + exp(-a) : -sign(x) * expm1(-a)
    return d / complex(x, -T(π) * m)
end

const _slr_setup_lock = ReentrantLock()
const _slr_dir = joinpath(@__DIR__, "..", "basis", "slr")

function _slr_tables()
    return map(readlines(joinpath(_slr_dir, "tables.csv"))[2:end]) do line
        L, r, tol = split(line, ',')
        (Λ=parse(Int, L), r=parse(Int, r), atol=parse(Float64, tol))
    end
end

function _slr_nodes(L, r)
    rows = split.(readlines(joinpath(_slr_dir, "$(L)_$(r).csv"))[2:end], ',')
    p = [parse(Float64, row[1]) for row in rows]
    y = [parse(Int, row[2]) for row in rows]
    t = [parse(Int64, row[3]) / 2.0^44 for row in rows]
    return (p=[-reverse(p); 0.0; p], t=[t; 0.5; 1 .- reverse(t)],
            mf=[-reverse(y); y], mb=[-reverse(y) .- 1; 0; y .+ 1])
end

# The time samples are cardinal coordinates. Form the full map before rounding
# to Float64, since the intermediate exponential coefficients can be very large.
function _slr_from_time(nodes, target)
    w = transpose(BigFloat.(nodes.p) .* BigFloat(π))
    K = Spectral.kernelSymT.(BigFloat.(nodes.t), w, BigFloat(1))
    F = lu(transpose(K))
    project(A) = Matrix{Float64}(transpose(F \ transpose(A)))
    if eltype(target) <: Integer
        U = _slr_freq.(target, w)
        return complex.(project(real(U)), project(imag(U)))
    end
    return project(Spectral.kernelSymT.(target, w, BigFloat(1)))
end

# Solve on the real cosine and sine rows. Keep both signs for complex data.
# Odd frequencies use only the paired poles. The extra constant in the even
# system contributes exactly one to the zero-frequency sample and zero elsewhere.
function _slr_to_time(nodes, m, t)
    fermion = isodd(first(m))
    p = fermion ? filter(!iszero, nodes.p) : nodes.p
    w = transpose(BigFloat.(p) .* BigFloat(π))
    T = Spectral.kernelSymT.(t, w, BigFloat(1))
    positive = filter(>(0), m)
    U = _slr_freq.(positive, w)
    A = [real(U); imag(U)]
    if !fermion
        A = [A; real.(_slr_freq.(0, w))]
    end
    P = Float64.(T / A)
    h = length(positive)
    Z = complex.(P[:, 1:h], -P[:, h+1:2h]) ./ 2
    return [conj.(reverse(Z, dims=2)) P[:, 2h+1:end] Z]
end

"""
    SLRBasis(Λ, atol; β=1.0)

Shared one-dimensional simplex basis for noiseless two-point functions with
dimensionless bandwidth Λ = β Euv. Select the smallest available rank covering
the requested bandwidth and absolute tolerance. The tabulated bounds are for
one unit-amplitude exponential in exact arithmetic. The fields `Λ` and `atol`
are the selected table parameters. Treat all grid vectors as read-only.

Use `b.τ` for time samples, `b.ω` for the poles, and `b.mf` or `b.mb` for
fermionic or bosonic frequency inputs. An integer m means mπ/β, including
both signs, with no further conversion by the transform.
"""
struct SLRBasis <: SLRGrid{2}
    Λ::Int
    atol::Float64
    β::Float64
    τ::Vector{Float64}
    ω::Vector{Float64}
    mf::Vector{Int}
    mb::Vector{Int}
    tf::Matrix{ComplexF64}
    ft::Matrix{ComplexF64}
    tb::Matrix{ComplexF64}
    bt::Matrix{ComplexF64}
end

Base.length(b::SLRBasis) = length(b.τ)
function Base.show(io::IO, b::SLRBasis)
    print(io, "SLRBasis($(b.Λ), $(b.atol); β=$(b.β)) with $(length(b)) time nodes")
end

# Native matrices are tabulated at β=1 by basis/slr/build.jl. Only positive
# frequencies and the first half of time are stored, using reflection symmetry.
function _slr_native(io, h, even, β)
    half = h + 1
    s = even ? 1 : -1
    function block(n, k)
        x = read!(io, Matrix{ComplexF64}(undef, n, k))
        if !isone(ltoh(UInt64(1)))
            words = reinterpret(UInt64, x)
            map!(ltoh, words, words)
        end
        return x
    end
    A = block(h + Int(even), half)
    A = [A s .* conj.(A[:, h:-1:1])]
    forward = [conj.(A[end:-1:(1+Int(even)), :]); A]
    Z = block(half, h)
    Z = [Z; s .* conj.(Z[h:-1:1, :])]
    dc = ones(ComplexF64, 2h+1, Int(even))
    inverse = [conj.(reverse(Z, dims=2)) dc Z]
    forward .*= β
    inverse ./= β
    return forward, inverse
end

function SLRBasis(Λ::Real, atol::Real; β::Real=1.0)
    β = Float64(β)
    all(x -> isfinite(x) && x > 0, (Λ, atol, β)) ||
        throw(ArgumentError("Λ, atol and β must be finite and positive"))
    choices = filter(t -> t.Λ >= Λ && t.atol <= atol, _slr_tables())
    isempty(choices) && throw(ArgumentError("SLR tables cover Λ ≤ 100000 and atol ≥ 1e-12"))
    L, r, tol = choices[argmin([t.r for t in choices])]
    g = _slr_nodes(L, r)
    open(joinpath(_slr_dir, "$(L)_$(r).bin")) do io
        tf, ft = _slr_native(io, r ÷ 2, false, β)
        tb, bt = _slr_native(io, r ÷ 2, true, β)
        eof(io) || error("Unexpected trailing data in SLR table")
        SLRBasis(L, tol, β, g.t .* β, g.p .* (π/β), g.mf, g.mb, tf, ft, tb, bt)
    end
end

"""
    slr_matrix(b, source, target)

Matrix mapping samples on one of `b.τ`, `b.mf`, `b.mb` to a requested grid.
Floating-point vectors denote physical times, integer vectors denote multiples
of π/β. The matrix for a native Fourier transform is shared and read-only.
For custom outputs, save the returned matrix to reuse the high-precision setup.
"""
function slr_matrix(b::SLRBasis, source::AbstractVector, target::AbstractVector)
    fromtime = eltype(source) <: AbstractFloat
    totime = eltype(target) <: AbstractFloat
    # These four paths need no factorization or conversions.
    if source === b.τ
        target === b.mf && return b.tf
        target === b.mb && return b.tb
    elseif target === b.τ
        source === b.mf && return b.ft
        source === b.mb && return b.bt
    end
    if fromtime
        source == b.τ || throw(ArgumentError("time input must be on b.τ"))
    elseif !(eltype(source) <: Integer && (source == b.mf || source == b.mb))
        throw(ArgumentError("frequency input must be on b.mf or b.mb in the given order"))
    end
    if totime
        all(t -> 0 <= t <= b.β, target) || throw(DomainError(target, "times must lie in [0, β]"))
        if target == b.τ
            fromtime && return Matrix{Float64}(I, length(b), length(b))
            return source == b.mf ? b.ft : b.bt
        end
    elseif eltype(target) <: Integer
        if !fromtime
            return slr_matrix(b, b.τ, target) * slr_matrix(b, source, b.τ)
        end
        target == b.mf && return b.tf
        target == b.mb && return b.tb
    else
        throw(ArgumentError("use floating-point times or integer multiples of π/β"))
    end

    # Re-read the exact dimensionless nodes. In particular, rounding βω to
    # Float64 before the high-precision solve can destroy the cancellation.
    nodes = _slr_nodes(b.Λ, length(b)-1)
    function build()
        if !totime
            return _slr_from_time(nodes, target) .* b.β
        end
        t = BigFloat.(target) ./ b.β
        return fromtime ? _slr_from_time(nodes, t) : _slr_to_time(nodes, source, t) ./ b.β
    end
    return _slr_setup(build)
end

function _slr_setup(build)
    # Older Julia versions share the default precision across threads.
    # Serialize custom setup and restore any lower precision on return.
    return lock(_slr_setup_lock) do
        precision(BigFloat) >= 256 ? build() : setprecision(build, BigFloat, 256)
    end
end

function _slr_apply(b, green, source, target, axis)
    1 <= axis <= ndims(green) || throw(ArgumentError("invalid sample axis"))
    size(green, axis) == length(source) || throw(DimensionMismatch("wrong SLR sample count"))
    return _matrix_tensor_dot(slr_matrix(b, source, target), green, axis)
end

"""Transform SLR time samples to frequencies mπ/β, with integer vector m."""
tau2matfreq(b::SLRBasis, green, m::AbstractVector{<:Integer}; axis=1) =
    _slr_apply(b, green, b.τ, m, axis)

"""Reconstruct times from SLR frequency samples on m = b.mf or b.mb."""
matfreq2tau(b::SLRBasis, green, τ::AbstractVector{<:AbstractFloat}, m::AbstractVector{<:Integer}; axis=1) =
    _slr_apply(b, green, m, τ, axis)
matfreq2tau(b::SLRBasis, green, m::AbstractVector{<:Integer}; axis=1) =
    matfreq2tau(b, green, b.τ, m; axis=axis)

tau2tau(b::SLRBasis, green, τ::AbstractVector{<:AbstractFloat}; axis=1) =
    _slr_apply(b, green, b.τ, τ, axis)
matfreq2matfreq(b::SLRBasis, green, mout::AbstractVector{<:Integer}, m::AbstractVector{<:Integer}; axis=1) =
    _slr_apply(b, green, m, mout, axis)

# At fixed parity s = (-1)^m, M0 = G(0) - s G(β) and
# M1 = -G'(0) + s G'(β). Evaluate these rows in the time cardinal basis.
function _slr_moment_rows(b, s, order)
    H = zeros(order, length(b))
    H[1,1], H[1,end] = 1, -s
    if order == 2
        H[2,:] = _slr_setup() do
            nodes = _slr_nodes(b.Λ, length(b)-1)
            x = transpose(BigFloat.(nodes.p) .* BigFloat(π))
            K = Spectral.kernelSymT.(BigFloat.(nodes.t), x, BigFloat(1))
            row = x .* (exp.(min.(x, 0)) .- s .* exp.(-max.(x, 0)))
            vec(Float64.(row / K)) ./ b.β
        end
    end
    return H
end

"""
    slr_moments(b, source, target, order)

Build a two-point Fourier transform with one or two known physical moments.
Returns a named tuple `(grid, matrix)`. Sample the function on the reduced
`grid`, append M0 and optionally M1, then multiply by `matrix`. Use native
`b.τ`, `b.mf` or `b.mb` for the full source, and one output parity at a time.

For s = (-1)^m, M0 = G(0⁺) - s G(β⁻) and M1 = -G′(0⁺) + s G′(β⁻), where
the derivatives use physical time. Only supply independently known moments.
The unconstrained interpolation bounds do not cover these reduced grids.
"""
function slr_moments(b::SLRBasis, source::AbstractVector, target::AbstractVector, order::Integer)
    order in (1,2) || throw(ArgumentError("provide one or two known moments"))
    fromtime = eltype(source) <: AbstractFloat
    m, t = fromtime ? (target, source) : (source, target)
    eltype(t) <: AbstractFloat && eltype(m) <: Integer && !isempty(m) ||
        throw(ArgumentError("expected time and frequency grids"))
    odd = isodd(first(m))
    all(k -> isodd(k) == odd, m) || throw(ArgumentError("moments require a single parity"))
    A = slr_matrix(b, source, target)
    H = _slr_moment_rows(b, odd ? -1 : 1, order)
    if !fromtime
        H = H * slr_matrix(b, source, b.τ)
    end
    n = length(source)
    # Replace the final endpoint and then its neighbor in time, or the
    # outermost frequency and then its partner. Never remove the Bose DC row.
    dropped = order == 1 ? [n] : (fromtime ? [n-1,n] : [1,n])
    kept = setdiff(1:n, dropped)
    # Solve H * full = moments for the omitted entries, then compose with A.
    R = A[:,dropped] / H[:,dropped]
    return (grid=source[kept], matrix=[A[:,kept] - R*H[:,kept] R])
end
