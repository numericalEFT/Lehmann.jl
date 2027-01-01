# Compress only exactly equal ordered pairs. Keep the full row map so even
# duplicate pairs, including repeated four-tuples, retain separate outputs.
function _exp_pair_ids(pairs)
    axis = unique(pairs)
    ids = Dict(t => i for (i,t) in enumerate(axis))
    return axis, [ids[t] for t in pairs]
end

_exp_pair_kernel(T,G) = [exp(-(x[1]*g[1]+x[2]*g[2])) for x in T, g in G]

# Split modes by parity and by which pair contains the first zero.
# The unconstrained pair is the long axis, contracted first.
function _exp_panel(b,j)
    rows = findall(b.modes) do m
        1 + isodd(maximum(m)) + 2*(m[1]!=0 && m[2]!=0) == j
    end
    long,short = j<=2 ? (3,1) : (1,3)
    pair(i,k) = ntuple(h -> b.axis[Int(b.modes[i][k+h-1])+1],2)
    G,a = _exp_pair_ids([pair(i,long) for i in rows])
    H,d = _exp_pair_ids([pair(i,short) for i in rows])
    @assert length(rows) == length(G)*length(H)
    index = Matrix{Int}(undef,length(G),length(H))
    for i in eachindex(rows)
        index[a[i],d[i]] = rows[i]
    end
    return G,H,index
end

# Synthesis on a four-interval measurement grid, in physical units.
function _exp_tensor(b::SLREllipticBasis{4,Float64}, X::AbstractMatrix{Float64},
                     c::AbstractVector{<:Number})
    Base.require_one_based_indexing(c,X)
    length(c)==length(b) || throw(DimensionMismatch("one coefficient per mode required"))
    size(X,2)==4 || throw(DimensionMismatch("expected four intervals per row"))
    T = promote_type(Float64,eltype(c))
    y = zeros(T,size(X,1))
    panels = ntuple(4) do j
        G,H,index = _exp_panel(b,j)
        (G,H,T.(c[index]))
    end
    # Nearby rows of the measurement table share many coordinates. Tiling
    # also bounds temporary storage when a slice contains many distinct pairs.
    for rows in Iterators.partition(axes(X,1),512)
        L,l = _exp_pair_ids([(X[i,1],X[i,2]) for i in rows])
        R,r = _exp_pair_ids([(X[i,3],X[i,4]) for i in rows])
        for (j,(G,H,C)) in enumerate(panels)
            A,a,B,d = j<=2 ? (R,r,L,l) : (L,l,R,r)
            Z = (_exp_pair_kernel(A,G)*C)*transpose(_exp_pair_kernel(B,H))
            for (i,t) in enumerate(rows)
                y[t] += Z[a[i],d[i]]
            end
        end
    end
    return y
end

# Cache pair exponentials across the residual iterations of one fit.
# The high-precision tables need only Nlong × Npairs elements, never
# the full (time samples × poles) matrix.
function _exp_high_time_plan(g)
    X = g.τ
    L,l = _exp_pair_ids([(X[i,1],X[i,2]) for i in axes(X,1)])
    R,r = _exp_pair_ids([(X[i,3],X[i,4]) for i in axes(X,1)])
    table(G,A) = [_exp_split(exp(-u*x-v*y)) for (u,v) in G, (x,y) in A]
    ntuple(4) do j
        G,H,index = _exp_panel(g.basis,j)
        A,a,B,d = j<=2 ? (R,r,L,l) : (L,l,R,r)
        (;index=permutedims(index),a,d,U=table(G,A),V=table(H,B))
    end
end

function _exp_high_time_apply(plan,c)
    coeff = _exp_split.(_SLRWide.(c))
    y = fill((0.,0.),length(first(plan).a))
    for p in plan
        C = coeff[p.index]
        Z = fill((0.,0.),size(C,1),size(p.U,2))
        @inbounds for i in axes(Z,2), k in axes(C,2)
            x = p.U[k,i]
            @simd for j in axes(C,1)
                Z[j,i] = _exp_add(Z[j,i],_exp_mul(C[j,k],x))
            end
        end
        @inbounds for i in eachindex(y)
            a,d = p.a[i],p.d[i]
            z = y[i]
            for j in axes(Z,1)
                z = _exp_add(z,_exp_mul(Z[j,a],p.V[j,d]))
            end
            y[i] = z
        end
    end
    [_SLRWide(h)+l for (h,l) in y]
end

function _exp_high_time(g,c)
    _exp_check(c,length(g.basis))
    plan = _exp_high_time_plan(g)
    y = _exp_high_time_apply(plan,real.(c))
    eltype(c)<:Real ? y : complex.(y,_exp_high_time_apply(plan,imag.(c)))
end
