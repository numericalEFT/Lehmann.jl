using Lehmann, Test, LinearAlgebra

@testset "Physical node order when skipping time interpolation matrices" begin
    # Check both table formats, independently of the EXP grid selection policy.
    for (B,atol) in ((16,1e-10),(1024,1e-8),(2048,1e-8))
        E,β,L,tol,_,j = Lehmann._kernel_config(0.95B/2.5,2.5,atol,4)
        nodes = Lehmann._time_grid(E,β,L,j;nodes_only=true)
        @test nodes == SLRGrid(E,β,atol;npoint=4,domain=:time).τ
    end
end

@testset "Direct four-point time samples" begin
    g = SLRGrid(1024.,1.,1e-8; npoint=4,domain=:time)
    @test g isa SLRGrid{4} && g.npoint == 4 && g.Λ == 1024 && g.atol == 1e-8
    @test length(g) == 29684 && size(g.τ) == (29684,4)
    @test length(unique(eachrow(g.τ))) == length(g)
    @test minimum(g.τ) >= 0 && maximum(abs,sum(g.τ,dims=2) .- 1) < 4eps()
    @test !hasproperty(g,:ωn) && !hasproperty(g,:ω)
    @test occursin("29684",sprint(show,g))
    @test_throws ArgumentError tau2matfreq(g,ones(length(g)))
    @test_throws ArgumentError matfreq2tau(g,ones(length(g)))

    # Exact rational coordinates and 144-bit Arb reference for the frozen
    # operator. Non-spectral sample values expose even an ordering mistake.
    @test g.τ[[1,14842,end],:] == [
        1.7646270801418456e-6 4.4669695284810305e-5 4.200001581339631e-5 0.9999115656618216
        0.22985969907896303 0.27014030092103697 0.4999601071635248 3.989283647520825e-5
        0.9999115656618216 4.200001581339631e-5 4.4669695284810305e-5 1.7646270801418456e-6]
    y = [((j%47)-23)/32 + im*((j%31)-15)/16 for j in 1:length(g)]
    X = [1 1 1 1; 1 0 0 0; 3 11 18 3000; 145 251 271 333]
    X = X .// sum(X,dims=2)
    ref = [-0.7656435421034583-0.7158679731408978im, 0.4716281517651748+0.6670637343307941im,
           0.06644761450675112-0.3793982171507473im, 0.0995256341970555-0.3707196319941926im]
    @test maximum(abs,tau2tau(g,y,X)-ref) < 1e-13
    @test tau2tau(g,real.(y),X[1,:]) ≈ real(ref[1]) atol=1e-14
    @test_throws DimensionMismatch tau2tau(g,y[2:end],X[1,:])
    @test_throws DimensionMismatch tau2tau(g,y,ones(3))
    @test_throws DimensionMismatch tau2tau(g,y,ones(3,3))
    for t in ([0.,0.,0.,0.], [2.,-1.,0.,0.], [NaN,0.,0.,1.])
        @test_throws ArgumentError tau2tau(g,y,t)
    end

    # Physical units, both outer vertices, interior, face, and panel edges.
    β = 2.0
    b = SLRGrid(512.,β,2e-8; npoint=4,domain=:time)
    @test b.τ == β*g.τ && b.atol == 1e-8
    gaps = [1024 32 488 0; 0 1 6 1024; 2 0 7 0; 7 4 1 0; 0 0 0 0] ./ β
    c = [0.34,-0.25im,0.16+0.06im,0.13im,0.10]
    @test sum(abs,c) <= 1
    Z = [0 0 0 1; 1 0 0 0; 1 1 1 1; 3 11 18 3000; 3000 5 7 3; 1 2 5 26;
         3 7 0 0; 0 5 9 8; 1 0 511 512; 255 257 0 512]
    τ = β .* Z ./ sum(Z,dims=2)
    noisy = exp.(-b.τ*gaps')*c .+ 9.9e-12 .* cis.(1:length(b))
    got = tau2tau(b,noisy,τ)
    @test eltype(got) == ComplexF64
    @test maximum(abs,got-exp.(-τ*gaps')*c) < 1e-8
    @test got == [Lehmann._time_recover(Float64,b,noisy,t) for t in eachrow(τ)]
    reference = [Lehmann._time_recover(Lehmann._SLRWide,b,noisy,t) for t in eachrow(τ)]
    @test maximum(abs,got-reference) < 1e-12
    @test tau2tau(b,real.(noisy),[-0.,0.,0.,β]) ≈ real(got[1]) atol=1e-14

    # The default spectral basis and time grid span different domains.
    # Use exact exponential columns at selected elliptic poles as data.
    spec = SLRKernelBasis(512.,β,1e-8; npoint=4)
    @test spec isa SLREllipticBasis && length(spec) == 41107
    idx = [1, 923, 6400, 25531, length(spec)]
    poles = spec.ω[idx,:]
    coeff = zeros(ComplexF64,length(spec))
    coeff[idx] = c
    exact = exp.(-τ*poles')*c
    samples = exp.(-b.τ*poles')*c
    @test maximum(abs,dlr2tau(spec,coeff,τ)-exact) < 1e-13
    @test maximum(abs,tau2tau(b,samples,τ)-exact) < 1e-8
    @test_throws ArgumentError SLRGrid(1.,1.,1e-8; npoint=3,domain=:time)
    @test_throws ArgumentError SLRGrid(1.,1.,1e-8; npoint=4,domain=:unknown)
    for args in ((0,1,1e-8),(1,-1,1e-8),(1,1,prevfloat(1e-14)),(1,NaN,1e-8),
                 (nextfloat(16384.),1.,1e-8),(nextfloat(8192.),prevfloat(2.),1e-8))
        @test_throws ArgumentError SLRGrid(args...; npoint=4,domain=:time)
    end
end

@testset "Four-point time parameter selection and reconstruction" begin
    counts = [506 986 1551 2315; 900 1820 2936 4492; 1630 3195 5410 8469;
              2736 5637 10054 15427;
              4354 9424 16514 26544;
              6476 14458 25780 42542; 9235 20782 29684 66742]
    for (k,B) in enumerate(2 .^ (4:10)), (j,tol) in enumerate((1e-4,1e-6,1e-8,1e-10))
        g = SLRGrid(B/2,2.,tol; npoint=4,domain=:time)
        @test (g.Λ,g.atol,length(g)) == (B,tol,counts[k,j])
        @test size(g.τ) == (length(g),4)
        @test minimum(g.τ) > 0
        @test maximum(abs,sum(g.τ,dims=2) .- 2) <= 8eps()
        y = exp.(-B/2 .* g.τ[:,1])
        y .+= (tol/1000) .* ifelse.(isodd.(1:length(g)),0.99,-0.99)
        for x in ([0.,0.,0.,2.],[1/B,0.,1.,1-1/B],[0.5,0.5,0.5,0.5])
            @test abs(tau2tau(g,y,x)-exp(-B/2*x[1])) < tol
        end
    end
    # The even outer grids have two distinct central slices.
    g = SLRGrid(1.,1.,1e-4; npoint=4,domain=:time)
    y = [((j%47)-23)/32 + im*((j%31)-15)/16 for j in 1:length(g)]
    @test abs(tau2tau(g,y,fill(0.25,4))-(0.11655576463897659-1.2164818417264085im)) < 1e-13
    for (x,b,r,B,tol) in ((nextfloat(512.),prevfloat(2.),1e-8,2048,1e-8),
                            (7.,2.,1e-9,16,1e-10),(100.,1.,1e-11,128,1e-12),
                            (1.,1.,1e-13,16,1e-14))
        g = SLRGrid(x,b,r; npoint=4,domain=:time)
        @test (g.Λ,g.atol) == (B,tol)
        T = eltype(g.τ)
        @test T == (tol >= 1e-10 ? Float64 : Lehmann._SLRWide)
        @test maximum(abs,sum(g.τ,dims=2) .- T(b)) <= 8eps(T)*T(b)
        y = exp.(-T(x) .* g.τ[:,1])
        z = complex.(y,zero(T))
        z .+= complex(zero(T),T(tol)/1100)
        X = T[0 0 0 1; 1 0 0 0; 1 4 2 1; 0 1 2 4]
        X = T(b).*X./sum(X,dims=2)
        vals = tau2tau(g,z,X)
        @test eltype(vals) == Complex{T}
        @test maximum(abs,vals-exp.(-T(x).*X[:,1])) < tol
        @test vals == [tau2tau(g,z,t) for t in eachrow(X)]
        # Recovery at a physical sample also obeys the model error bound.
        @test abs(tau2tau(g,y,g.τ[1,:])-y[1]) < tol
    end
end

@testset "Projected four-point time rules" begin
    # A local band exactly on a power of two must not round up or down.
    @test Lehmann._time_band(0.0) == -10
    @test Lehmann._time_band(0.5) == -1
    @test Lehmann._time_band(nextfloat(0.5)) == 0
    for (B,tol,n) in ((2048,1e-4,18107), (16384,1e-10,265331),
                      (1024,1e-12,116579), (1024,1e-14,165395))
        g = SLRGrid(B,1.,tol; npoint=4,domain=:time)
        T = eltype(g.τ)
        @test length(g) == n
        @test any(p->p.sparse,g.slices)
        B == 2048 && @test any(p->!p.sparse,g.slices)
        # The removable singularities occur on the virtual grid.
        q = g.root.base
        for j in (1,length(q.z)÷2,length(q.z))
            row = Lehmann._jacobi_row(q,q.z[j])
            @test row[j] == 1 && count(!iszero,row) == 1
        end
        # Opposite gap orientations require both reflected channels.
        gaps = T[B,0,1,B÷4]
        y = exp.(-g.τ*gaps)
        y .+= (T(tol)/1100) .* ifelse.(isodd.(1:n),1,-1)
        X = T[0 1 0 0; 1 1 2 4; 1 0 2 0]
        X[2,:] ./= 8
        X[3,:] ./= B
        X[3,2] = 1 - T(3)/B
        @test maximum(abs,tau2tau(g,y,X) - exp.(-X*gaps)) < tol
    end
end
