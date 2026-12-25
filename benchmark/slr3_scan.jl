# Independent unit columns on all three gap faces. Reflection gives the other order.
# julia --project=. benchmark/slr3_scan.jl > scan.csv
include("slr3.jl")

function gaps3(q)
    a = expm1.(log(1025.0)/2 .* (1 .- cospi.((0:q)./q)))
    a[end] = 1024
    g = unique([Tuple(circshift([0.,u,v],s)) for u in a for v in a for s in 0:2])
    return reduce(vcat,[collect(t)' for t in g])
end

function scan3(b,bose,u)
    order = b.order
    m = bose ? b.mbb : b.mff
    n = size(u,1)
    T = zeros(size(b.τ,1),n)
    for j in 1:n
        a,v,c = u[j,:]
        for i in axes(T,1)
            r,s = b.τ[i,:]
            r > s && (T[i,j] = exp(-a*(1-r)-v*(r-s)-c*s))
        end
    end
    D = Lehmann._slr3_fourier(m,u)
    coeff = [zeros(size(b.gaps,1),2n) for _ in 1:2]
    for j in 1:n
        a,v,c = u[j,:]
        J = nothing
        if order > 0
            J = zeros(length(b.edge),3,order)
            for (e,(w,y,d)) in enumerate(((v,c,v-a),(a,v,v-c),(a,c,a-v)))
                J[:,e,1] = exp.(-w .* (1 .- b.edge) .- y .* b.edge)
                order == 2 && (J[:,e,2] = d .* J[:,e,1])
            end
        end
        for (i,data) in enumerate((T,D))
            C = Lehmann._slr3_fit(b,data[:,j],J,i==1,bose)
            @assert maximum(abs,imag(C)) < 1e-14
            coeff[i][:,[j,n+j]] = real(C)
        end
    end
    X,w = quadrature()
    # Extra zero-weight samples on one-sided edges for the peak diagnostic.
    edges = [circshift([t,1-t,0.],j) for t in range(0,1,length=101) for j in 0:2]
    X = [X;transpose(reduce(hcat,edges))]
    w = [w; zeros(length(edges))]
    err,peak = zeros(n,2),zeros(2)
    for j in 1:512:length(w)
        ix = j:min(j+511,length(w))
        A = exp.(-(X[ix,:] * transpose(b.gaps)))
        exact = exp.(-(X[ix,:] * transpose(u)))
        for i in 1:2
            E = A*coeff[i]
            E[:,1:n] .-= exact
            peak[i] = max(peak[i],maximum(abs,E))
            error = transpose(abs2.(E))*w[ix]
            err[:,i] .+= error[1:n] + error[n+1:end]
        end
    end
    worst = sqrt.(vec(maximum(err,dims=1)))
    println(join((bose ? "BBB" : "FFB",order,n,size(b.τ,1),size(m,1),3order*length(b.edge),worst...,peak...),","))
    flush(stdout)
    @assert maximum(worst) < 1e-8
end

if abspath(PROGRAM_FILE)==@__FILE__
    println("statistics,order,columns,time_pairs,frequency_pairs,boundary,forward_l2,inverse_L2,time_fit_peak,freq_fit_peak")
    "--dense" in ARGS && BLAS.set_num_threads(3)
    u = gaps3("--dense" in ARGS ? 38 : 12)
    for order in 0:2
        b = SLR3Basis(order=order)
        for bose in (false,true)
            scan3(b,bose,u)
        end
    end
end
