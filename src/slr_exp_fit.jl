# One ordered four-point function. Pair swaps and pair exchange generate D4.
# Complete the sample orbits for the factorization only. The missing values are free
# variables, eliminated by a Schur complement before returning coefficients.
const _exp_swaps = ((1,2,3,4), (2,1,3,4), (1,2,4,3), (2,1,4,3),
                    (3,4,1,2), (3,4,2,1), (4,3,1,2), (4,3,2,1))

function _exp_complete(X::Matrix{Float64})
    size(X,2) == 4 && size(X,1) > 0 || throw(DimensionMismatch("expected four columns"))
    all(isfinite, X) || throw(ArgumentError("nonfinite four-point grid"))
    rows = [ntuple(j -> X[i,j] == 0 ? 0.0 : X[i,j], 4) for i in axes(X,1)]
    ids = Dict(row => i for (i,row) in enumerate(rows))
    length(ids) == length(rows) || throw(ArgumentError("duplicate four-point grid rows"))
    perm(x,p) = ntuple(k -> x[p[k]],4)
    for i in axes(X,1), p in _exp_swaps
        r = perm(rows[i],p)
        if !haskey(ids,r)
            push!(rows,r)
            ids[r] = length(rows)
        end
    end
    P = [ids[perm(r,p)] for p in _exp_swaps, r in rows]
    Y = [r[j] for r in rows, j in 1:4]
    Y, P
end

# In each symmetry sector an original coordinate has at most one nonzero
# entry in the change of basis. Zero index denotes an absent orbit.
struct _ExpOrbit
    index::Vector{Int}
    weight::Vector{Float64}
    reps::Vector{Int}
end

function _exp_orbit(P,a,b,h)
    n = size(P,2)
    idx, w, reps = zeros(Int,n), zeros(n), Int[]
    signs = (1,a,b,a*b,h,h*a,h*b,h*a*b)
    ops = 1:(h==0 ? 4 : 8)
    for i in 1:n
        # Keep one representative. An odd stabilizer kills the projection.
        any(k -> P[k,i] < i || (P[k,i] == i && signs[k] < 0),ops) && continue
        push!(reps,i)
        norm = sqrt(count(k -> P[k,i] == i,ops)/length(ops))
        for k in ops
            idx[P[k,i]] = length(reps)
            w[P[k,i]] = signs[k]*norm
        end
    end
    _ExpOrbit(idx,w,reps)
end

function _exp_sectors(P)
    # The two mixed-parity sectors share one QR. Use matching orbit order.
    q = [_exp_orbit(P,a,a,h) for (a,h) in ((1,1),(1,-1),(-1,1),(-1,-1))]
    v = _exp_orbit(P,1,-1,0)
    swap = P[5,:]
    push!(q, v, _ExpOrbit(v.index[swap],v.weight[swap],swap[v.reps]))
    sum(length(c.reps) for c in q) == size(P,2) || error("incomplete orbit basis")
    q
end

@inline function _exp_time_entry(X,i,G,j)
    @inbounds z = (X[i,1]*G[j,1] + X[i,2]*G[j,2]) + (X[i,3]*G[j,3] + X[i,4]*G[j,4])
    exp(-z)
end

# Assemble one column per time orbit for locality, then transpose for QR.
# By symmetry a single time representative gives all projected entries.
function _exp_block(X,U,G,V,alpha,kernel::F) where F
    A = zeros(length(V.reps),length(U.reps))
    active = findall(!iszero,V.index)
    @inbounds for (k,i) in enumerate(U.reps)
        for j in active
            A[V.index[j],k] += V.weight[j]*kernel(X,i,G,j)
        end
        @views A[:,k] ./= U.weight[i]
    end
    _exp_qr!(copy(transpose(A)),alpha)
end

struct _ExpBlock
    time::_ExpOrbit
    poles::_ExpOrbit
    factor::_ExpQR
end

struct _ExpFit
    n::Int
    npoles::Int
    blocks::Vector{_ExpBlock}
    schur::Cholesky{Float64,Matrix{Float64}}
end

# Subtract the missing/missing part of the fitted-value map, forming its
# Gram matrix only on distinct orbits that intersect the missing set.
function _exp_schur!(S,b,n)
    U = b.time
    ids = U.index[n+1:end]
    sel = unique(filter(!iszero,ids))
    isempty(sel) && return
    H = b.factor.Q[sel,:]
    D = H*transpose(H)
    loc = zeros(Int,length(U.reps))
    loc[sel] = eachindex(sel)
    @inbounds for j in eachindex(ids)
        ids[j]==0 && continue
        r = loc[ids[j]]
        for i in j:length(ids)
            ids[i]==0 && continue
            S[i,j] -= U.weight[n+i]*D[loc[ids[i]],r]*U.weight[n+j]
        end
    end
end

# kernel must be a real scalar invariant under simultaneous pair swaps.
function _exp_factor(X::Matrix{Float64}, G::Matrix{Float64}, alpha::Float64,
                     kernel=_exp_time_entry)
    isfinite(alpha) && alpha > 0 || throw(ArgumentError("expected positive regularization"))
    T,P = _exp_complete(X)
    Y,Q = _exp_complete(G)
    size(Y)==size(G) || throw(ArgumentError("incomplete real-frequency pole orbits"))
    U,V = _exp_sectors(P),_exp_sectors(Q)
    n = size(X,1)
    m = size(T,1)-n
    blocks = _ExpBlock[]
    for k in 1:5
        (isempty(U[k].reps) || isempty(V[k].reps)) && continue
        factor = _exp_block(T,U[k],Y,V[k],alpha,kernel)
        push!(blocks,_ExpBlock(U[k],V[k],factor))
        k==5 && push!(blocks,_ExpBlock(U[6],V[6],factor))
    end
    S = Matrix{Float64}(I,m,m)
    for b in blocks
        _exp_schur!(S,b,n)
    end
    _ExpFit(n,size(G,1),blocks,cholesky!(Symmetric(S,:L)))
end

function _exp_reduce(U,y,off=0)
    z = zeros(length(U.reps),size(y,2))
    @inbounds for j in axes(y,2), i in axes(y,1)
        k = U.index[i+off]
        k==0 || (z[k,j] += U.weight[i+off]*y[i,j])
    end
    z
end

function _exp_expand!(out,U,z,off=0)
    @inbounds for j in axes(out,2), i in axes(out,1)
        k = U.index[i+off]
        k==0 || (out[i,j] += U.weight[i+off]*z[k,j])
    end
end

function _exp_input(y,n)
    Base.require_one_based_indexing(y)
    size(y,1)==n || throw(DimensionMismatch("expected $n values per column"))
    Y = eltype(y) <: Real ? Matrix{Float64}(reshape(y,n,size(y,2))) : Float64[real.(y) imag.(y)]
    all(isfinite,Y) || throw(ArgumentError("nonfinite values"))
    Y
end

function _exp_output(C,y)
    r = size(y,2)
    c = eltype(y) <: Real ? C : complex.(view(C,:,1:r),view(C,:,r+1:2r))
    y isa AbstractVector ? vec(c) : c
end

function _exp_project!(out,f,Y,src,dst)
    for b in f.blocks
        Q = b.factor.Q
        obs = transpose(Q)*_exp_reduce(b.time,Y,src)
        _exp_expand!(out,b.time,Q*obs,dst)
    end
end

function _exp_solve(f::_ExpFit,y::AbstractVecOrMat{<:Number})
    Y = _exp_input(y,f.n)
    m = size(f.schur,1)
    if m>0
        # P is the complete fitted-value map. The optimal artificial
        # observations z obey (I-P_mm)z = P_mo y, hence add zero loss.
        z = zeros(m,size(Y,2))
        _exp_project!(z,f,Y,0,f.n)
        ldiv!(f.schur,z)
        Y = vcat(Y,z)
    end
    C = zeros(f.npoles,size(Y,2))
    for b in f.blocks
        obs = _exp_reduce(b.time,Y)
        _exp_expand!(C,b.poles,_exp_qr_solve(b.factor,obs))
    end
    _exp_output(C,y)
end

# Apply the original observation operator without regularization.
function _exp_apply(f::_ExpFit,c::AbstractVecOrMat{<:Number})
    C = _exp_input(c,f.npoles)
    Y = zeros(f.n,size(C,2))
    for b in f.blocks
        modes = _exp_reduce(b.poles,C)
        _exp_expand!(Y,b.time,_exp_qr_apply(b.factor,modes))
    end
    _exp_output(Y,c)
end

# Transpose the fitted inverse. A query column K maps to its recovery
# weights on the original samples, including the eliminated orbit rows.
function _exp_adjoint(f::_ExpFit,K::AbstractVecOrMat{<:Number})
    C = _exp_input(K,f.npoles)
    m = size(f.schur,1)
    Y = zeros(f.n+m,size(C,2))
    for b in f.blocks
        modes = _exp_reduce(b.poles,C)
        _exp_expand!(Y,b.time,_exp_qr_adjoint(b.factor,modes))
    end
    if m>0
        z = ldiv!(f.schur,Y[f.n+1:end,:])
        Y = Y[1:f.n,:]
        _exp_project!(Y,f,z,f.n,0)
    end
    _exp_output(Y,K)
end
