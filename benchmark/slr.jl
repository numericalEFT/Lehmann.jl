# julia --project=. benchmark/slr.jl [output-directory]
using Lehmann, LinearAlgebra, Statistics
BLAS.set_num_threads(1)

# One unit-amplitude SLR pole. Both directions get analytic inputs independently.
timepole(t,x) = exp(-max(x,0)*t - max(-x,0)*(1-t))
function freqpole(m,x)
    m == x == 0 && return 1.0+0im
    (timepole(0,x) - (-1.0)^m * timepole(1,x)) / (x - im*π*m)
end
function wall(f, count)
    start = time_ns()
    for _ in 1:count
        f()
    end
    return (time_ns()-start)/1e3/count
end
# Warm compilation, calibrate each group to ~1 ms, take the median of 11 groups.
function median_us(f)
    f()
    n = clamp(ceil(Int, 1000 / max(wall(f, 3), 0.01)), 1, 2000)
    return median([wall(f, n) for _ in 1:11])
end

function outputs(L, f)
    v = 10. .^ range(-12, log10(0.5), length=80)
    t = sort(unique([v; 1 .- v; range(0,1,length=161)]))
    j = unique([0:63; round.(Int, 10. .^ range(log10(64),log10(100L),length=96))])
    n = f ? [-reverse(j) .- 1; j] : [-reverse(j[2:end]); j]
    x = 10. .^ range(-1,log10(L),length=256)
    x[end] = L
    return t, n, transpose([5.88; 0.; x; -x])
end

# A fair second baseline with both DLR operators composed once in Float64.
function dlr_maps(d, t, n)
    S = Lehmann.Spectral
    T(grid) = S.kernelT(Float64,Val(d.isFermi),Val(d.symmetry),grid,d.ω,d.β,true)
    N(grid) = S.kernelΩ(Float64,Val(d.isFermi),Val(d.symmetry),grid,d.ω,d.β,true)
    return N(n) / T(d.τ), T(t) / N(d.n)
end

function compare(acc, times, L, tol, f, method, requested)
    slr = method == :slr
    make() = slr ? SLRBasis(L,requested) : DLRGrid(Float64(L),1.,requested,f,method)
    d = make()
    setup = median_us(make)
    t, n, x = outputs(L,f)
    m = 2 .* n .+ Int(f)
    ms = slr ? (f ? d.mf : d.mb) : 2 .* d.n .+ Int(f)
    gt, gn = timepole.(d.τ,x), freqpole.(ms,x)
    ft, fn = timepole.(t,x), freqpole.(m,x)
    tag = (L,tol,f ? "F" : "B",method,requested,d.Λ,length(d.ω),length(d.τ),length(ms))
    # Shared dense output grids. Time each non-native matrix setup after warmup.
    if slr
        mats() = (slr_matrix(d,d.τ,m), slr_matrix(d,ms,t))
        A,B = mats()
        build = median([wall(mats,1) for _ in 1:3])
        G,N = B*gn,A*gt
        ctl = (slr_matrix(d,d.τ,ms),slr_matrix(d,ms,d.τ))
        prepare = 0.0  # already loaded in the constructor
    else
        dlr() = dlr_maps(d,t,n)
        A,B = dlr()
        build = median_us(dlr)
        G,N = matfreq2tau(d,gn,t),tau2matfreq(d,gt,n)
        ctl = dlr_maps(d,d.τ,d.n)
        prepare = median_us(() -> dlr_maps(d,d.τ,d.n))
    end
    @assert size(ctl[1]) == (length(ms),length(d.τ))
    @assert size(ctl[2]) == reverse(size(ctl[1]))
    err = abs.(G-ft)
    # For bosons the static pole has zero non-DC coefficients.
    relative = f ? maximum(abs,N ./ fn .- 1) : NaN
    arow = (tag...,maximum(abs,N-fn),maximum(err),maximum(err[[1,end],:]),relative,
            maximum(abs,A*gt-fn),maximum(abs,B*gn-ft),build)
    println(acc,join(arow,",")); flush(acc)
    println(join(arow[1:11]," ")); flush(stdout)
    native_tn = maximum(abs,ctl[1]*gt - gn)
    native_nt = maximum(abs,ctl[2]*gn - gt)
    for batch in (1,32)
        # Native public calls versus matched, precomposed matrix products.
        ix = batch == 1 ? 1 : (1:batch)
        u, v = gt[:,ix], gn[:,ix]
        forward = slr ? (() -> tau2matfreq(d,u,ms)) : (() -> tau2matfreq(d,u))
        backward = slr ? (() -> matfreq2tau(d,v,ms)) : (() -> matfreq2tau(d,v))
        tn, nt = median_us(forward),median_us(backward)
        bytes = (@allocated forward()) + (@allocated backward())
        pretn = median_us(() -> ctl[1]*u)
        prent = median_us(() -> ctl[2]*v)
        dense_tn = median_us(() -> A*u)
        dense_nt = median_us(() -> B*v)
        row = (tag...,batch,setup,prepare,tn,nt,bytes,pretn,prent,dense_tn,dense_nt,native_tn,native_nt)
        println(times,join(row,",")); flush(times)
    end
    return max(maximum(abs,N-fn),maximum(err))
end

function runbench(folder)
    mkpath(folder)
    println("Julia ",VERSION," / ",Sys.CPU_NAME," / ",BLAS.vendor()," / threads ",BLAS.get_num_threads())
    open(joinpath(folder,"accuracy.csv"),"w") do acc
        open(joinpath(folder,"timing.csv"),"w") do times
            key = "Lambda,goal,statistics,method,requested,table_Lambda,poles,time_nodes,freq_nodes"
            println(acc,key,",tn_abs,nt_abs,endpoint_abs,tn_relative_F,prepared_tn_abs,prepared_nt_abs,custom_setup_us")
            println(times,key,",batch,setup_us,extra_native_setup_us,tn_us,nt_us,bytes_both,prepared_tn_us,prepared_nt_us,dense_tn_us,dense_nt_us,prepared_native_tn_abs,prepared_native_nt_abs")
            for (L,tol) in [(10000,1e-6),(1024,1e-8),(10000,1e-8),(100000,1e-12)]
                for f in (true,false)
                    for method in (:none,:sym,:slr)
                        compare(acc,times,L,tol,f,method,tol)
                    end
                    if L==10000 && tol==1e-6
                        # Scan tighter stock tables until both dense errors pass.
                        for method in (:none,:sym)
                            for k in 7:12
                                compare(acc,times,L,tol,f,method,10.0^(-k)) <= tol && break
                            end
                        end
                    end
                end
            end
        end
    end
end

runbench(isempty(ARGS) ? joinpath(pwd(),"slr-results") : ARGS[1])
