# From the package root run julia --project=. basis/slr4/generate.jl OUTPUT_DIR
using Lehmann, LinearAlgebra, DelimitedFiles
BLAS.set_num_threads(4)

function gaps(L,k)
    axis = [(1-cospi(i/k))*L/2 for i in 0:k]
    return reduce(vcat,[[a b c d] for a in axis for b in axis for c in axis
                        for d in axis if min(a,b,c,d)==0])
end

function times(k,p)
    coords = reduce(vcat,[[a b c k-a-b-c] for a in 0:k for b in 0:k-a for c in 0:k-a-b])
    x = (coords .+ 0.32).^p
    return x ./ sum(x,dims=2)
end

function select_time(L,ng,nt)
    x = L == 32 ? times(26,1.85) : times(22,1.55)
    u = gaps(L,L == 32 ? 14 : 12)
    w = vec(prod(x .+ (L == 32 ? 0.025 : 0.08),dims=2)).^0.30
    v = vec(prod(u .+ 1,dims=2)).^0.18
    K = exp.(-(x*u')) .* w .* v'
    g = u[qr!(K,Val(true)).p[1:ng],:]
    T = exp.(-(x*g')) .* w
    return g,x[qr!(Matrix(T'),Val(true)).p[1:nt],:]
end

function select_freq(g,h,rows,both)
    # One representative per nonconstant cyclic orbit. All four auxiliary
    # indices lie in the box because n₄ = -1 - n₁ - n₂ - n₃.
    n = reduce(vcat,[[i j k] for i in -h:h-1 for j in i:h-1 for k in i+1:h-1
                      if -h <= -1-i-j-k <= h-1])
    w = Lehmann._slr4_weights(n)
    v = vec(prod(g .+ 1,dims=2)).^0.18
    A,B = Lehmann._slr4_blocks(n,g)
    pivots(M) = qr!(Matrix((M .* w .* [v;v]')'),Val(true)).p[1:rows]
    sel = pivots(B)
    both && (sel = unique([sel;pivots(A)]))
    return [n[sel,:]; repeat(collect(-h:h-1),1,3)]
end

function generate(out,L,ng,nt,h,rows)
    g,x = select_time(L,ng,nt)
    n = select_freq(g,h,rows,L == 32)
    for (name,table) in (("gaps",g),("time",x),("freq",n))
        writedlm(joinpath(out,"$name$L.csv"),table,',')
    end
    println("Λ=$L, $(size(g,1)) gaps, $(size(x,1)) time rows, $(size(n,1)) frequency orbits")
end

out = mkpath(only(ARGS))
generate(out,10,690,780,12,1250)
generate(out,16,1050,1160,14,1850)
generate(out,32,1740,1900,16,3250)
