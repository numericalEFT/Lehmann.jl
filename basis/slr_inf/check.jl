# Run from the package root with julia --project=. basis/slr_inf/check.jl
using Lehmann

const B = big(1) << 224
const D = big(1) << 72
const SCALE = big(1) << 96
encode(x) = BigInt(ldexp(x,96))

# On a root-free interval the logarithmic derivative in log(v) is
# decreasing. Float64 locates the maximum. Exact signs certify the bracket.
function prefix_bound(poles)
    w = sort([SCALE + encode(u) for u in poles])
    t = Float64.(w) ./ Float64(SCALE)
    n = length(w)
    upper = big(0)
    derivative(x) = sum(fld(4x*s*D,(x-s)*(x+s)) for s in w) - D
    for i in 1:n
        a,b = w[i],i < n ? w[i+1] : (4n+3)*last(w)
        lo,hi = t[i],i < n ? t[i+1] : (4n+3)*last(t)
        for _ in 1:48
            x = (lo+hi)/2
            if sum(4x*s/((x-s)*(x+s)) for s in t) > 1
                lo = x
            else
                hi = x
            end
        end
        pad = max(big(1),(b-a)>>44)
        l,r = max(a,encode(lo)-pad),min(b,encode(hi)+pad)
        @assert l < r && (l == a || derivative(l) >= 0)
        @assert (i < n && r == b) || derivative(r)+n <= 0
        bound = cld(B*SCALE,l)
        for s in w
            v = s <= l ? r : l
            bound = cld(bound*(v-s)^2,(v+s)^2)
        end
        upper = max(upper,bound)
    end
    return upper
end

# Check the actual returned gap set, including all faces with tied minima.
function check_grid(axis,H,::Val{N},digits) where N
    g = SLRGrid(1.,10.0^(-digits); npoint=N)
    index = Dict(x=>i for (i,x) in enumerate(axis))
    points = Set(ntuple(j->index[row[j]],N) for row in eachrow(g.gaps))
    @assert length(points) == length(g)
    @assert all(I->minimum(I)==1,points)
    mass = big(0)
    for I in points
        for j in 1:N
            @assert I[j]==1 || Base.setindex(I,I[j]-1,j) in points
            @assert ntuple(k->I[mod1(k+j,N)],N) in points
        end
        if I[1] == 1
            mass += prod(H[i]-H[i+1] for i in Base.tail(I))
        end
    end
    d = N-1
    bound2 = 739*(B^d-mass)//(100*2^d*B^d)
    @assert 0 <= bound2 <= 1//big(10)^(2digits)
    println("npoint=$N, atol=$(g.atol), nodes=$(length(g)), bound ≈ ",sqrt(Float64(bound2)))
end

function check()
    rows = split.(readlines(joinpath(@__DIR__,"axis.csv"))[2:end],',')
    axis = [parse(Float64,row[3]) for row in rows]
    @assert first(axis)==0 && allunique(axis) && all(>=(0),axis)
    H = [B; [parse(BigInt,row[4]) for row in rows]]
    @assert issorted(H,rev=true) && last(H)>=0
    for i in eachindex(axis)
        @assert min(H[i],prefix_bound(axis[1:i])) <= H[i+1]
    end
    for N in 2:4, d in (4,6,8)
        check_grid(axis,H,Val(N),d)
    end
end
check()
