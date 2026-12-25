# Run from the project root with an output directory. The stored tables are
# the reference, since BLAS/LAPACK versions may break pivot ties differently.
using Lehmann, LinearAlgebra, FastGaussQuadrature, DelimitedFiles

# One representative of each pair (k,l), (-k,-l). DC is always added later.
function candidates()
    y = [0]
    for d in 0:10
        a = 2^d
        append!(y,unique([2*round(Int,a+(a-1)*0.5*(1-cospi((i+0.5)/4))) for i in 0:3]))
    end
    points = unique([(k,l) for a in y for b in y for (k,l) in ((a,b),(a+b,-a),(a,-a-b))
                     if k>0 || (k==0 && l>0)])
    return reduce(vcat,[collect(t)' for t in points])
end

# Build a triangular factor with the L² geometry of the simplex dictionary.
function timefactor(g)
    z,w = gausslegendre(7)
    edges = [0.; 2.0 .^ (-9:0)]
    pts = [((b-a)*(z[i]+1)/2+a,(b-a)*w[i]/2)
           for (a,b) in zip(edges,edges[2:end]) for i in eachindex(z)]
    rows = [(circshift([1.,s,t],j) ./ (1+s+t),u*v/(1+s+t)^3)
            for (s,u) in pts for (t,v) in pts for j in 0:2]
    x = transpose(reduce(hcat,first.(rows)))
    wt = last.(rows)
    return qr!(Lehmann._slr3_time(x,g) .* sqrt.(wt)).R
end

function features(R,g,order,sign,r)
    if order == 0
        S = svd(R)
        return S.V[:,1:r] ./ transpose(S.S[1:r].^0.88)
    end
    z = vec(Lehmann._slr3_read("edge$order"))
    Q,_ = Lehmann._slr3_constraints(Lehmann._slr3_boundary(g,z,order,sign,true))
    S = svd!(R-(R*Q)*Q')
    V = S.V[:,1:r]
    return (V-Q*(Q'*V)) ./ transpose(S.S[1:r].^0.88)
end

function generate(dir)
    mkpath(dir)
    g = Lehmann._slr3_read("gaps")
    m = candidates()
    R = timefactor(g)
    D = Lehmann._slr3_fourier(m,g)
    w = Lehmann._slr3_weight(m,true).^0.43
    for (order,r,n) in ((0,775,831),(1,715,770),(2,665,730))
        U = features(R,g,order,1,r)
        V = order == 0 ? U : features(R,g,order,-1,r)
        H = [real(D)*U imag(D)*V] .* w
        p = qr!(permutedims(H),Val(true)).p
        open(joinpath(dir,"bbb$order.csv"),"w") do io
            println(io,"k,l")
            writedlm(io,m[p[1:n],:],',')
        end
    end
end

length(ARGS) == 1 || error("supply an output directory")
BLAS.set_num_threads(3)
generate(only(ARGS))
