# julia --project=. benchmark/slr3.jl > three.csv
using Lehmann, LinearAlgebra, FastGaussQuadrature, Statistics
BLAS.set_num_threads(1)

# The two triangles have independent complex weights, normalized jointly.
const U3 = [1024. 0 1024; 0 .3 5.2; 20 0 .3; 0 0 0; 4 3 0; .1 0 .7; 0 12 456; 0 641 641]
const weights3 = [1. 0; .3im 0; .1-.3im 0; .4+.3im 0; .2im 0; 0 .7+.3im; 0 -.4im; 0 .8-.2im]
const C3 = weights3 ./ sum(abs,weights3)

function sample3(b,m,bose)
    f = map(eachrow(b.τ)) do row
        s,t = row ./ b.β
        j = s > t ? 1 : 2
        if j == 2
            s,t = 1-s,1-t
        end
        sum(exp.(-(U3 * [1-s,s-t,t])) .* C3[:,j])
    end
    D = Lehmann._slr3_fourier(m,U3)
    g = (D*C3[:,1] + conj.(D)*C3[:,2]) .* b.β^2
    b.order == 0 && return f,g,nothing
    J = zeros(ComplexF64,length(b.edge),3,b.order)
    for (i,(a,v,c)) in enumerate(eachrow(U3)), j in 0:b.order-1
        for (e,(r,s,d)) in enumerate(((v,c,v-a),(a,v,v-c),(a,c,a-v)))
            p = (-1)^j*(bose || e==3 ? -1 : 1)
            t = b.edge ./ b.β
            u = exp.(-r .* (1 .- t) - s .* t)
            w = exp.(-s .* (1 .- t) - r .* t)
            J[:,e,j+1] .+= (d/b.β)^j .* (u .* C3[i,1] + p .* w .* C3[i,2])
        end
    end
    return f,g,J
end

# Integrate the two triangles via the three sectors of largest barycentric
# coordinate, with the Jacobian (1+s+t)^(-3). No frequency truncation.
function quadrature()
    z,w = gausslegendre(7)
    edges = [0.; 2.0 .^ (-10:0)]
    pts = [((b-a)*(z[i]+1)/2+a,(b-a)*w[i]/2)
           for (a,b) in zip(edges,edges[2:end]) for i in eachindex(w)]
    rows = [(circshift([1.,s,t],j) ./ (1+s+t),u*v/(1+s+t)^3)
            for (s,u) in pts for (t,v) in pts for j in 0:2]
    x = transpose(reduce(hcat,first.(rows)))
    wt = last.(rows)
    @assert abs(sum(wt)-0.5) < 1e-12
    return x,wt
end

function measure3(b,setup,bose)
    m = bose ? b.mbb : b.mff
    f,g,J = sample3(b,m,bose)
    cf = Lehmann._slr3_fit(b,f,J,true,bose)
    cg = Lehmann._slr3_fit(b,g,J,false,bose)
    x,w = quadrature()
    err = zeros(2)
    peak = zeros(2)
    for j in 1:384:length(w)
        ix = j:min(j+383,length(w))
        T = exp.(-(x[ix,:]*transpose(b.gaps)))
        exact = exp.(-(x[ix,:]*transpose(U3)))*C3
        for (k,c) in enumerate((cf,cg))
            d = T*c-exact
            err[k] += sum(transpose(w[ix])*abs2.(d))
            peak[k] = max(peak[k],maximum(abs,d))
        end
    end
    forward() = tau2matfreq(b,f,m;jumps=J)
    inverse() = matfreq2tau(b,g;m=m,jumps=J)
    p = maximum(abs,forward()-g)
    q = maximum(abs,inverse()-f)
    tn = median([@elapsed forward() for _ in 1:11])
    nt = median([@elapsed inverse() for _ in 1:11])
    row=(bose ? "BBB" : "FFB",b.order,length(f),length(g),isnothing(J) ? 0 : length(J),sqrt.(err)...,peak...,p,q,
         setup,Base.summarysize(b)/2^20,tn*1000,nt*1000)
    println(join(row,",")); flush(stdout)
    @assert maximum(sqrt.(err)) < 1e-8
end

if abspath(PROGRAM_FILE)==@__FILE__
    println("statistics,order,time_pairs,frequency_pairs,boundary,forward_l2,inverse_L2,time_fit_peak,freq_fit_peak,native_freq_peak,native_time_peak,build_s,MiB,forward_ms,inverse_ms")
    for order in 0:2
        setup = @elapsed b=SLR3Basis(order=order)
        measure3(b,setup,false)
        measure3(b,setup,true)
    end
end
