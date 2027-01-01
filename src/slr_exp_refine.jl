# High-accuracy EXP fits. Keep the factorizations in binary64, but evaluate
# the forward map and form residuals before rounding the next right hand side.
# The S4 rotation needs just one real table entry per sorted q and pole.
# Store two components so repeated applications can use hardware FMA.
const _ExpPair = NTuple{2,Float64}
function _exp_split(x::Float128)
    h = Float64(x)
    isfinite(h) || throw(ArgumentError("EXP coefficient outside the mixed-precision working range"))
    (h, Float64(x-h))
end
_exp_split(x::Complex{Float128}) = (_exp_split(real(x)),_exp_split(imag(x)))

@inline function _exp_add(a::_ExpPair,b::_ExpPair)
    h = a[1]+b[1]
    t = h-a[1]
    h, ((a[1]-(h-t))+(b[1]-t))+(a[2]+b[2])
end
@inline _exp_sub(a::_ExpPair,b::_ExpPair) = _exp_add(a,(-b[1],-b[2]))
@inline function _exp_mul(a::_ExpPair,b::_ExpPair)
    h = a[1]*b[1]
    h, fma(a[1],b[1],-h)+(a[1]*b[2]+a[2]*b[1])
end

# One step of the Newton recurrence (a-b)*d. The second components of
# differences may dominate when e.g. two poles have nearly equal gaps.
@inline function _exp_difference(a,b,d)
    x,y = _exp_sub(a[1],b[1]),_exp_sub(a[2],b[2])
    (_exp_sub(_exp_mul(x,d[1]),_exp_mul(y,d[2])),
     _exp_add(_exp_mul(x,d[2]),_exp_mul(y,d[1])))
end

function _exp_high_rows(g,rows)
    x = g.basis.axis .* Float128(g.β)
    f = exp.(-x)
    poles = [ntuple(j -> Int(v[j])+1,4) for v in g.basis.modes]
    # Even labels give real exponentials. Reuse the two-point divided
    # differences and inverse spacings for each distinct frequency transfer.
    function pair(d,i,j)
        if d == 0 && i == j
            return _exp_split(complex(f[i])),_exp_split(complex(zero(Float128)))
        end
        z = inv(complex(x[j]-x[i],-Float128(π)*d))
        _exp_split((f[i]-f[j])*z),_exp_split(z)
    end
    tables = Dict{Int,Matrix{NTuple{2,NTuple{2,_ExpPair}}}}()
    function table(d)
        get!(tables,d) do
            [pair(d,i,j) for i in eachindex(x), j in eachindex(x)]
        end
    end
    K = Matrix{_ExpPair}(undef,length(poles),size(rows,2))
    for h in axes(rows,2)
        q = ntuple(j -> g.q[rows[1,h],j],4)
        a,b,c,d = q
        if a==c || b==d
            # Three or four equal frequencies need the confluent formula.
            for (k,p) in enumerate(poles)
                z = _elliptic_dd(p,q,x,f)
                K[k,h] = _exp_split(real(z)+imag(z))
            end
            continue
        end
        A,B,C = table(b-a),table(c-b),table(d-c)
        U,V,W = table(c-a),table(d-b),table(d-a)
        @inbounds for (k,(r,s,t,u)) in enumerate(poles)
            v = B[s,t][1]
            left = _exp_difference(A[r,s][1],v,U[r,t][2])
            right = _exp_difference(v,C[t,u][1],V[s,u][2])
            z = _exp_difference(left,right,W[r,u][2])
            K[k,h] = _exp_add(z[1],z[2])
        end
    end
    K
end

function _exp_high_freq_plan(g)
    rows = _exp_s4_rows(g.q)
    K = lock(g.guard) do
        isnothing(g.highfreq[]) && (g.highfreq[] = _exp_high_rows(g,rows))
        g.highfreq[]::Matrix{_ExpPair}
    end
    modes = g.basis.modes
    ids = Dict(r=>i for (i,r) in enumerate(modes))
    columns = [ids[ntuple(j -> r[p[j]],4)] for p in _exp_s4_perm, r in modes]
    return (;rows,K,columns)
end

function _exp_high_rotated(plan,c)
    # Reuse the same row for every simultaneous permutation of q and ω.
    C = _exp_split.(Float128.(c))[plan.columns]
    sums = fill((0.0,0.0),size(C,1))
    result = Vector{Float128}(undef,maximum(plan.rows))
    @inbounds for h in axes(plan.K,2)
        fill!(sums,(0.0,0.0))
        for k in axes(C,2)
            z = plan.K[k,h]
            @simd for p in axes(C,1)
                sums[p] = _exp_add(sums[p],_exp_mul(z,C[p,k]))
            end
        end
        for p in axes(C,1)
            result[plan.rows[p,h]] = Float128(sums[p][1])+sums[p][2]
        end
    end
    result
end

function _exp_high_fourier(g,c)
    _exp_check(c,length(g.basis))
    plan = _exp_high_freq_plan(g)
    u = _exp_high_rotated(plan,real.(c))
    v = eltype(c)<:Real ? u : complex.(u,_exp_high_rotated(plan,imag.(c)))
    r = v[g.neg]
    return (Float128(g.β)^3/2) .* ((v.+r) .+ im.*(v.-r))
end

# Preconditioner M = (A'A + αpre² I)^-1. Eliminate the unmeasured
# time-orbit rows in the same Schur complement as the direct fit.
_exp_precondition(f::_ExpS4Fit,c) = _exp_s4_inverse(f,c)
function _exp_precondition(f::_ExpFit,c)
    z = zeros(f.npoles,1)
    missing = zeros(size(f.schur,1),1)
    for b in f.blocks
        u = _exp_tri!(b.factor,_exp_reduce(b.poles,c),true)
        _exp_expand!(missing,b.time,b.factor.Q*u,f.n)
        _exp_expand!(z,b.poles,_exp_tri!(b.factor,u))
    end
    if !isempty(missing)
        ldiv!(f.schur,missing)
        for b in f.blocks
            y = _exp_reduce(b.time,missing,f.n)
            _exp_expand!(z,b.poles,_exp_qr_solve(b.factor,y))
        end
    end
    return vec(z)
end

# Preconditioned CG on the ridge equations. F = M A' is the existing
# regularized fit. Form M(A'r-α²c) as F*r - α² M*c, avoiding a rounded
# normal matrix. Compute the inner product with A'r via the forward map.
function _exp_refined_cg(f,apply,y,α,steps)
    c = Float128.(_exp_solve(f,y))
    r = y-apply(c)
    d,u = zero(c),zero(r)
    old = zero(Float128)
    for _ in 1:steps
        z = _exp_solve(f,r) .- α^2 .* _exp_precondition(f,Float64.(c))
        t = apply(Float128.(z))
        γ = dot(t,r) - α^2 * dot(z,c)
        γ > 0 || break
        β = iszero(old) ? zero(γ) : γ/old
        d .= z .+ β .* d
        u .= t .+ β .* u
        η = γ/(dot(u,u) + α^2 * dot(d,d))
        c .+= η .* d
        r .-= η .* u
        old = γ
    end
    return c
end

# Two ridge solves at 1e-12. At 1e-14 and Λ=16 the minimax
# residual polynomial t*U_{j-1}(2t-1)/j needs only two prior iterates.
function _exp_refined_time(g,f,plan,y,α)
    apply(c) = _exp_high_time_apply(plan,c)
    if g.atol==1e-14 && g.Λ==32
        return _exp_refined_cg(f,apply,y,α,36)
    end
    c = Float128.(_exp_solve(f,y))
    if g.atol==1e-12
        return c .+ _exp_solve(f,y-apply(c))
    end
    prev = zero(c)
    for j in 2:22
        z = _exp_solve(f,y-apply(c))
        t = Float128(j-2)/j
        prev,c = c, c .+ t .* (c.-prev) .+ (2*(1+t)) .* z
    end
    return c
end

function _exp_refine(g,y,frequency)
    f = _exp_plan(g,frequency)
    rule = _exp_parameters(g.Λ,g.atol)
    plan = frequency ? _exp_high_freq_plan(g) : _exp_high_time_plan(g)
    apply(c) = g.weight .* _exp_high_rotated(plan,c)
    steps = g.atol==1e-14 ? 24 : g.Λ==128 ? 2 : 4
    function solve(x)
        all(iszero,x) && return zeros(Float128,length(g.basis))
        frequency ? _exp_refined_cg(f,apply,x,rule.freq,steps) :
                    _exp_refined_time(g,f,plan,x,rule.time)
    end
    function column(x)
        if frequency
            a = Complex{Float128}.(x) ./ Float128(g.β)^3
            r = a[g.neg]
            x = (g.weight ./ 2) .* ((a.+r) .- im.*(a.-r))
        end
        eltype(x)<:Real && return solve(Float128.(x))
        return complex.(solve(Float128.(real.(x))),solve(Float128.(imag.(x))))
    end
    y isa AbstractVector ? column(y) : reduce(hcat,map(column,eachcol(y)))
end
