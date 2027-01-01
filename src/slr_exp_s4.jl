# All 24 permutations are present on the ordered-frequency grid. Each
# irreducible representation needs one QR, shared by its d components.
const _exp_s4_perm = [(a,b,c,10-a-b-c) for a=1:4 for b=1:4 for c=1:4
                       if a!=b && b!=c && c!=a]

function _exp_s4_reps()
    # Helmert contrasts on four vertices and on the three pair partitions.
    helmert(n) = [(j<=i ? 1 : j==i+1 ? -i : 0)/sqrt(i*(i+1)) for i=1:n-1,j=1:n]
    H,L = helmert(4),helmert(3)
    map(_exp_s4_perm) do p
        s = isodd(sum(p[i]>p[j] for i=1:3 for j=i+1:4)) ? -1.0 : 1.0
        R = H[:,invperm(collect(p))]*transpose(H)
        pair = [xor(p[1]-1,p[j]-1) for j=2:4]
        (ones(1,1), R, s*R, fill(s,1,1), L[:,invperm(pair)]*transpose(L))
    end
end

function _exp_s4_rows(X)
    size(X,2)==4 && size(X,1)>0 || throw(DimensionMismatch("expected four columns"))
    labels = [ntuple(j -> X[i,j]+0.0,4) for i in axes(X,1)]
    ids = Dict(r=>i for (i,r) in enumerate(labels))
    length(ids)==length(labels) || throw(ArgumentError("duplicate grid rows"))
    reps = findall(issorted,labels)
    rows = Int[get(ids,ntuple(k -> labels[i][p[k]],4),0) for p in _exp_s4_perm, i in reps]
    length(unique(vec(rows)))==length(labels) && all(>(0),rows) ||
        throw(ArgumentError("grid must contain every permutation"))
    rows
end

struct _ExpS4Sector
    index::Matrix{Int}             # permutation × multiplicity
    weight::Array{Float64,3}       # last dimension is component
    rep::Vector{Int}
    lift::Matrix{Float64}
end

function _exp_s4_sector(rows,D)
    d = size(first(D),1)
    rep = Int[]
    modes = Vector{Float64}[]
    scale = Float64[]
    for (j,r) in enumerate(eachcol(rows))
        # The stabilizer average projects onto its invariant vectors.
        stab = findall(==(r[1]),r)
        E = eigen(Symmetric(sum(D[k] for k in stab)/length(stab)))
        for k in findall(>(0.5),E.values)
            push!(rep,j)
            push!(modes,E.vectors[:,k])
            push!(scale,sqrt(d*length(stab)/24))
        end
    end
    W = zeros(24,length(rep),d)
    L = zeros(length(rep),d)
    for i in eachindex(rep)
        L[i,:] = modes[i]/scale[i]
        # A repeated row in the 24 group elements gets weight 1/|stab|.
        for j in 1:24
            W[j,i,:] = (D[j]*modes[i])*(d/(24*scale[i]))
        end
    end
    _ExpS4Sector(rows[:,rep],W,rep,L)
end

struct _ExpS4Block
    X::_ExpS4Sector
    G::_ExpS4Sector
    factor::_ExpQR
end

struct _ExpS4Fit
    n::Int
    npoles::Int
    blocks::Vector{_ExpS4Block}
end

function _exp_s4_factor(X::Matrix{Float64},G::Matrix{Float64},alpha::Float64,kernel::F) where F
    isfinite(alpha) && alpha>0 || throw(ArgumentError("expected positive regularization"))
    A,B = _exp_s4_rows(X),_exp_s4_rows(G)
    # Only evaluate the sorted sample representatives. Keep original indices.
    R = Matrix{Float64}(undef,size(G,1),size(A,2))
    @inbounds for i in axes(A,2), j in axes(G,1)
        R[j,i] = kernel(X,A[1,i],G,j)
    end
    blocks = _ExpS4Block[]
    reps = _exp_s4_reps()
    for k in 1:5
        D = [m[k] for m in reps]
        U,V = _exp_s4_sector(A,D),_exp_s4_sector(B,D)
        (isempty(U.rep) || isempty(V.rep)) && continue
        M = zeros(length(V.rep),length(U.rep))
        @inbounds for q in axes(U.lift,2), i in eachindex(U.rep)
            a = U.lift[i,q]
            iszero(a) && continue
            for j in eachindex(V.rep)
                t = 0.0
                @simd for h in 1:24
                    t += V.weight[h,j,q]*R[V.index[h,j],U.rep[i]]
                end
                M[j,i] += a*t
            end
        end
        push!(blocks,_ExpS4Block(U,V,_exp_qr!(copy(transpose(M)),alpha)))
    end
    _ExpS4Fit(size(X,1),size(G,1),blocks)
end

function _exp_s4_mul(f,x,op)
    Y = _exp_input(x,op === :solve ? f.n : f.npoles)
    poles_out = op === :solve || op === :inverse
    C = zeros(poles_out ? f.npoles : f.n,size(Y,2))
    for b in f.blocks
        u = op === :solve ? b.X : b.G
        v = poles_out ? b.G : b.X
        d = size(u.weight,3)
        H = zeros(length(u.rep),d*size(Y,2))
        @inbounds for j in axes(Y,2), q in 1:d, i in eachindex(u.rep), h in 1:24
            H[i,(j-1)*d+q] += u.weight[h,i,q]*Y[u.index[h,i],j]
        end
        Z = if op === :inverse
            _exp_tri!(b.factor,_exp_tri!(b.factor,H,true))
        elseif op === :solve
            _exp_qr_solve(b.factor,H)
        elseif op === :forward
            _exp_qr_apply(b.factor,H)
        else
            _exp_qr_adjoint(b.factor,H)
        end
        @inbounds for j in axes(Y,2), q in 1:d, i in eachindex(v.rep), h in 1:24
            C[v.index[h,i],j] += v.weight[h,i,q]*Z[i,(j-1)*d+q]
        end
    end
    _exp_output(C,x)
end

_exp_solve(f::_ExpS4Fit,y) = _exp_s4_mul(f,y,:solve)
_exp_apply(f::_ExpS4Fit,c) = _exp_s4_mul(f,c,:forward)
_exp_adjoint(f::_ExpS4Fit,k) = _exp_s4_mul(f,k,:adjoint)
_exp_s4_inverse(f::_ExpS4Fit,k) = _exp_s4_mul(f,k,:inverse)

# Forward synthesis on the entire grid can reuse the same kernel row
# for all permutations of q. A tile fits in memory even at Λ=1024.
# No inverse factorization is needed. A common even shift costs no phase.
function _exp_s4_fourier(b,c,q)
    Base.require_one_based_indexing(c)
    length(c)==length(b) || throw(DimensionMismatch("one coefficient per mode required"))
    rows = _exp_s4_rows(q)
    ids = Dict(r=>i for (i,r) in enumerate(b.modes))
    coeff = [ComplexF64(c[ids[ntuple(j -> r[p[j]],4)]]) for r in b.modes, p in _exp_s4_perm]
    x = b.β .* b.axis
    f = exp.(-x)
    result = Vector{ComplexF64}(undef,size(q,1))
    block = Matrix{ComplexF64}(undef,length(b),32)
    for a in 1:32:size(rows,2)
        chunk = a:min(a+31,size(rows,2))
        D = view(block,:,1:length(chunk))
        for (l,u) in enumerate(chunk)
            freq = ntuple(j -> q[rows[1,u],j],4)
            for k in eachindex(b.modes)
                mode = b.modes[k]
                I = ntuple(j -> Int(mode[j])+1,4)
                D[k,l] = _elliptic_dd(I,freq,x,f)
            end
        end
        F = transpose(coeff)*D
        for (l,u) in enumerate(chunk), p in axes(rows,1)
            result[rows[p,u]] = b.β^3 * F[p,l]
        end
    end
    result
end
