# From the package root run julia --project=. benchmark/slr4.jl [10 16 32]
using Lehmann, LinearAlgebra, FastGaussQuadrature, Random, Printf
BLAS.set_num_threads(4)

# Positive quadrature on one tetrahedron under (u,v,w) -> (u,uv,uvw).
function simplex4(k)
    a,b = gausslegendre(k)
    nodes = collect(zip((a .+ 1)./2,b./2))
    rows = reduce(vcat,[[1-u u*(1-v) u*v*(1-w) u*v*w h*j*l*u^2*v]
        for (u,h) in nodes for (v,j) in nodes for (w,l) in nodes])
    return rows[:,1:4],sqrt.(rows[:,5])
end

function probes4(L)
    a = [(1-cospi(i/5))*L/2 for i in 0:5]
    grid = reduce(vcat,[[i j k l] for i in a for j in a for k in a for l in a if min(i,j,k,l)==0])
    rng = MersenneTwister(4347)
    u = L .* rand(rng,380,4)
    for row in eachrow(u)
        row[rand(rng,1:4)] = 0
    end
    edge = reduce(vcat,[circshift([0. x y z],(0,p)) for p in 0:3
        for x in (0.,0.01,0.25,0.75,1.25,1.75,2.5,3.5,5.,9.,L-0.1,L)
        for (y,z) in ((0.,0.),(x,0.),(x,x),(L,0.),(L,L),(x+1e-12,0.)) if y <= L])
    return unique([grid;u;edge],dims=1)
end

function scan4(g,u)
    p = size(g.gaps,1)
    n = length(g.zero.rows)
    k = (size(g.n,1)-n) ÷ 2
    indices = [g.n[1:k,:];g.n[3k+1:end,:]]
    t = g.τ[1:length(g)÷6,:]/g.β
    x = [1 .- t[:,1] t[:,1]-t[:,2] t[:,2]-t[:,3] t[:,3]]
    z,w = simplex4(22)
    K = exp.(-(z*g.gaps')) .* w
    Y = exp.(-(z*u')) .* w
    normsq(Z) = vec(sum(abs2,Z,dims=1))
    # One ordered unit column. Reflection and cyclic rotation preserve the
    # norm. Parseval gives the full forward Fourier error from the time fit.
    a = Lehmann._slr4_solve(g.time,exp.(-(x*u')))
    forward = sqrt(maximum(normsq(K*a-Y)))
    # Start the inverse from exact frequency integrals, never from the fit.
    # C3 Parseval and the sum/difference pair give a factor 1/(3*2).
    # The two nontrivial modes are conjugates at the level of the real blocks.
    A,B = Lehmann._slr4_blocks(indices,u)
    d = size(u,1)
    err = zeros(d)
    for (mode,D) in enumerate((A,B,conj(B)))
        rhs = D[:,1:d] + im .* D[:,d+1:end]
        C = mode == 1 ? Lehmann._slr4_solve(g.zero,rhs) :
            mode == 2 ? Lehmann._slr4_solve(g.first,rhs) : conj.(Lehmann._slr4_solve(g.first,conj.(rhs)))
        err .+= normsq(K*C[1:p,:]-Y) + normsq(K*C[p+1:end,:]-im .* Y)
    end
    return forward,sqrt(maximum(err)/6)
end

function bench4(L)
    setup = @elapsed g = SLRGrid(L/2,2.,1e-8; npoint=4)
    u = probes4(L)
    @show g Base.summarysize(g) setup size(u,1)
    flush(stdout)
    y = exp.(-(g.τ * [1.5,1.,0.75])/g.β)
    F = tau2matfreq(g,y)
    roundtrip = maximum(abs,matfreq2tau(g,F)-y)
    ft = minimum(@elapsed(tau2matfreq(g,y)) for j in 1:5)
    inv = minimum(@elapsed(matfreq2tau(g,F)) for j in 1:5)
    @show ft inv roundtrip
    flush(stdout)
    f,b = scan4(g,u)
    @printf("Λ=%d forward_L2=%.6e inverse_L2=%.6e\n",L,f,b)
    flush(stdout)
    @assert max(f,b) < g.atol
end
for L in (isempty(ARGS) ? [10,16,32] : parse.(Int,ARGS))
    bench4(L)
end
