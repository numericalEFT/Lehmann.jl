# julia --project=. benchmark/slr_moments.jl > moments.csv
using Lehmann, LinearAlgebra
BLAS.set_num_threads(1)
function check_moments(L, tol, odd)
    b = SLRBasis(L,tol)
    m = odd ? b.mf : b.mb
    z = 10. .^ range(-5,log10(L),length=512)
    z[end] = L
    x = transpose([0.;z;-z])
    time(t) = exp.(-max.(x,0).*t .- max.(-x,0).*(1 .- t))
    d = odd ? 1 .+ exp.(-abs.(x)) : -sign.(x).*expm1.(-abs.(x))
    freq(k,u,a) = k == u == 0 ? 1.0+0im : a/(u-im*π*k)
    frequency(grid) = freq.(grid,x,d)
    T, F = time(b.τ), frequency(m)
    for p in 0:2
        M = [d; d.*x][1:p,:]
        if p == 0
            f = tau2matfreq(b,T,m)
            g = matfreq2tau(b,F,m)
        else
            a = slr_moments(b,b.τ,m,p)
            c = slr_moments(b,m,b.τ,p)
            f = a.matrix * [time(a.grid); M]
            g = c.matrix * [frequency(c.grid); M]
        end
        tn,nt = maximum(abs,f-F),maximum(abs,g-T)
        row=(L,tol,odd ? "F" : "B",p,length(b)-p,length(m)-p,tn,nt,max(tn,nt)<tol)
        println(join(row,",")); flush(stdout)
    end
end
println("Lambda,goal,statistics,moments,time_samples,frequency_samples,tn_abs,nt_abs,pass")
for (L,r,tol) in Lehmann._slr_tables(), odd in (true,false)
    check_moments(L,tol,odd)
end
