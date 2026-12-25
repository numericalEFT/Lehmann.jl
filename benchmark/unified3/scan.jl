# julia --project=. benchmark/unified3/scan.jl [--stress] [--short | --compact]
include("../slr3_scan.jl")
include("unified.jl")
using .Unified3, Random

function stress()
    rng = MersenneTwister(871334615)
    r = expm1.(log(1025.)*rand(rng,720,2))
    extra = [0.0,1e-12,0.03,0.9,3.2,5.88,9.2,13.55,21.11,134.,567.,674.,697.,903.,1024.]
    a = collect(550.:20:990)
    pairs = [r; reduce(vcat,[[x y; y x] for x in a for y in extra]);[a a.+1e-10]]
    return reduce(vcat,[circshift([zeros(size(pairs,1)) pairs],(0,j)) for j in 0:2])
end

# One QR on the weighted truth and the dictionary preserves all the
# quadrature norms. In particular there is no subtraction of squared norms.
function geometry(g,u)
    X,w = quadrature()
    R = qr!(exp.(-(X*transpose([g;u]))) .* sqrt.(w)).R
    ix = 1:size(g,1)
    edges = [circshift([t,1-t,0.],j) for t in range(0,1,length=101) for j in 0:2]
    x = transpose(reduce(hcat,edges))
    return R[:,ix],R[:,last(ix)+1:end],Lehmann._slr3_time(x,g),Lehmann._slr3_time(x,u)
end

function scan(p,u,geo)
    A,B,H,K = geo
    # Unit weight on the upper triangle, zero on the reflected triangle.
    # The reflected column has identical errors by conjugation and reflection.
    G = Unified3.kernel(p.n,u,p.shift)
    f = p.b.ff.timefits[1]
    n = size(p.b.T,1)
    t = p.b.τ[1:n,:]
    T = Lehmann._slr3_time([1 .- t[:,1] t[:,1]-t[:,2] t[:,2]],u)
    solve(X) = f.V*((f.W*X) ./ f.σ)
    minus = solve(T)
    plus = minus
    if p.shift == 0
        # Match the periodic transform's exact constant correction.
        offset = T[1:1,:]
        plus = solve(T .- offset)
        plus[1:1,:] .+= offset
    end
    e = sum(abs2,A*minus-B,dims=1)
    p.shift == 0 && (e = (e + sum(abs2,A*plus-B,dims=1))/2)
    ef = sqrt(maximum(e))
    sampled = complex.(real(p.D)*plus,imag(p.D)*minus)
    fnative = maximum(abs,sampled-G)
    function errors(data)
        err = zeros(size(u,1))
        edge = 0.
        for i in 1:512:size(u,1)
            js = i:min(i+511,size(u,1))
            c,d = Unified3.coefficients(p,data[:,js])
            # Include leakage to the reflected triangle.
            local re
            for (j,v) in enumerate((real(c),imag(c),real(d),imag(d)))
                e = A*v
                h = H*v
                if j == 1
                    e .-= B[:,js]
                    h .-= K[:,js]
                end
                err[js] .+= vec(sum(abs2,e,dims=1))
                if isodd(j)
                    re = h
                else
                    edge = max(edge,maximum(hypot.(re,h)))
                end
            end
        end
        return sqrt(maximum(err)),edge
    end
    inv,edge = errors(G)
    back = p.shift == 0.5 ? first(errors(sampled)) : missing
    println(join((size(u,1),size(p.n,1),p.shift,length(p.fit.σ),ef,inv,fnative,edge,back),","))
    flush(stdout)
    return ef,inv
end

function main()
    BLAS.set_num_threads(4)
    b = SLR3Basis()
    u = "--stress" in ARGS ? stress() : gaps3(38)
    counts = "--compact" in ARGS ? (1520,1580,1580) : "--short" in ARGS ? (1550,1550,1550) : (1600,1600,1600)
    println("columns,pairs,shift,rank,forward_l2,inverse_L2,frequency_peak,edge_peak,roundtrip_L2")
    geo = geometry(b.gaps,u)
    for (s,count) in zip((0.5,0,1),counts)
        ef,inv = scan(FourierGrid(b;shift=s,count=count),u,geo)
        "--short" in ARGS || @assert max(ef,inv) < 1e-8
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
