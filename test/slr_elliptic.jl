using Lehmann, Test, Random, LinearAlgebra

@testset "Elliptic EXP on one ordered simplex" begin
    rng = MersenneTwister(34589)
    for N in 2:4, L in 2 .^ (4:14), tol in (1e-4,1e-6,1e-8,1e-10)
        b = SLREllipticBasis(L/2,2.0,tol; npoint=N)
        @test b.Λ == L && b.atol == tol
        e,o = div(b.J,2)+1,cld(b.J,2)
        @test length(b) == e^N-(e-1)^N+N*o^(N-1)
        @test issorted(b.axis) && first(b.axis)==0 && last(b.axis)==L/2
        u = rand(rng,N)*(L/2)
        u[rand(rng,1:N)] = 0.
        T = randexp(rng,2,N)
        T ./= sum(T;dims=2)
        T[1,:] .*= 1/L
        T[1,argmin(u)] += 1-1/L
        T = 2 .* [T; Matrix{Float64}(I,N,N)]
        c = slr_coefficients(b,u)
        @test sum(abs,c) < 38.321
        @test maximum(abs.(dlr2tau(b,c,T) - exp.(-(T*u)))) < tol
    end

    # Verify the coefficient marginal, including both even and odd J.
    for (L,tol) in ((32.,1e-4), (1024.,1e-8))
        b4 = SLREllipticBasis(L,1.,tol)
        for N in (2,3)
            b = SLREllipticBasis(L,1.,tol; npoint=N)
            u = rand(rng,N)*L
            u[end] = 0.
            c = slr_coefficients(b,u)
            full = slr_coefficients(b4,[u;zeros(4-N)])
            indices = Dict(key=>i for (i,key) in enumerate(b.modes))
            proj = zeros(length(b))
            for (m,v) in zip(b4.modes,full)
                iszero(v) && continue
                proj[indices[ntuple(j->m[j],N)]] += v
            end
            @test maximum(abs.(c-proj)) < 1e-13
            @test sum(abs,c) <= sum(abs,full) + 1e-12
        end
    end

    for N in 2:4
        b = SLREllipticBasis(210.,3.7,2e-8; npoint=N)
        @test length(b) == (69,1786,41107)[N-1]
        @test b.Λ==1024 && b.atol==1e-8 && hasproperty(b,:ω)
        @test occursin("SLREllipticBasis",sprint(show,b))
        poles = b.ω
        @test size(poles)==(length(b),N) && allunique(b.modes)
        @test all(x->0<=x<=210., poles) && all(iszero,minimum(poles;dims=2))
        g = fill(210.,N,N)
        g[diagind(g)] .= 0.
        G = [g; zeros(1,N); rand(rng,1,N)*210]
        G[end,1:2] .= 0.
        w = randn(rng,ComplexF64,N+2)
        w ./= sum(abs,w)
        T = 3.7 .* Matrix{Float64}(I,N,N)
        t = collect(1.:N)
        t .*= 3.7/sum(t)
        T = [T; transpose(t)]
        @test b(t) ≈ exp.(-(poles*t)) atol=1e-13
        for u in eachrow(G)
            c = slr_coefficients(b,u)
            @test count(!iszero,c) <= 18^(N-1)+17^(N-1)
            @test maximum(abs.(dlr2tau(b,c,T)-exp.(-(T*u)))) < b.atol
        end
        c = slr_coefficients(b,G,w)
        @test maximum(abs.(dlr2tau(b,c,T)-exp.(-(T*transpose(G)))*w)) < b.atol
        @test dlr2tau(b,c,t) == dlr2tau(b,c,T)[end]
        @test_throws DimensionMismatch slr_coefficients(b,G,w[1:end-1])
        @test_throws DimensionMismatch dlr2tau(b,c[2:end],t)
        @test_throws ArgumentError slr_coefficients(b,fill(1.,N))
        @test_throws ArgumentError slr_coefficients(b,[211.;zeros(N-1)])
        @test_throws ArgumentError b(t./2)
        @test_throws ArgumentError b([3.71;zeros(N-1)])
    end
    for args in ((-1,1,1e-8),(1,0,1e-4),(Inf,1,1e-4),(16385,1,1e-6),(1,1,1e-15),(1,1,NaN))
        @test_throws ArgumentError SLREllipticBasis(args...)
    end
    @test_throws ArgumentError SLREllipticBasis(16,1,1e-8; npoint=5)
end

@testset "Identical finite-band SLR input conventions" begin
    @test SLRKernelBasis === SLREllipticBasis
    for C in (SLRAnchoredBasis, SLREllipticBasis)
        for (Euv, β, tol, B, target) in ((0.3, 0.5, 1e-3, 16, 1e-4),
                                       (10., 2., 1e-7, 32, 1e-8),
                                       (256., 1.5, 2e-6, 512, 1e-6),
                                       (nextfloat(512.), 2., 1e-8, 2048, 1e-8),
                                       (4000., 3., 1e-9, 16384, 1e-10))
            b = C(Euv, β, tol; npoint=3)
            @test all(k -> hasproperty(b,k), (:Euv,:β,:Λ,:atol,:npoint))
            @test (b.Euv,b.β,b.Λ,b.atol,b.npoint) == (Euv,β,B,target,3)
            @test_throws ArgumentError slr_coefficients(b, [0., 0., nextfloat(Euv)])
            @test_throws ArgumentError slr_coefficients(b, [0., NaN, 0.])
            @test_throws ArgumentError b(zeros(3))
            g = [Euv, 0., Euv/2]
            t = β / (1+β*Euv)
            x = [t, β-t, 0.]
            c = slr_coefficients(b,g)
            @test abs(dlr2tau(b,c,x)-exp(-dot(x,g))) < target
        end
        # The exact binary product is slightly above a power of two.
        @test C(0.1,10240.,1e-14;npoint=2).Λ == 2048
        @test_throws ArgumentError C(0.1,163840.,1e-14)
        @test_throws ArgumentError C(nextfloat(16384.),1.,1e-8)
        @test_throws ArgumentError C(10.,1.,prevfloat(1e-14))
        @test_throws ArgumentError C(-10.,-1.,1e-8)
    end
end

@testset "High precision on a finite band" begin
    for C in (SLRKernelBasis, SLRAnchoredBasis)
        @test eltype(C(16.,1.,1e-10;npoint=2)) === Float64
        for (requested,tol) in ((1e-11,1e-12),(1e-13,1e-14)), n in 2:4
            b = C(6.,2.5,requested;npoint=n)
            @test (b.Λ,b.atol,b.npoint) == (16,tol,n)
            @test precision(eltype(b)) >= 113
            expected = Sys.iswindows() && C === SLRAnchoredBasis ? BigFloat : Lehmann._SLRWide
            @test eltype(b) === expected
            # The anchored Clenshaw step requires one rounding even on Windows.
            if C === SLRAnchoredBasis
                δ = eps(eltype(b))
                @test fma(1+δ, 1-δ, -one(δ)) == -δ^2
            end
            G = zeros(3,n)
            G[1,1] = 6.
            G[2,end] = 0.125
            w = [0.5+0im, -0.25im, 0.25]
            T = [2.5 .* Matrix{Float64}(I,n,n); fill(2.5/n,1,n)]
            c = slr_coefficients(b,G,w)
            @test eltype(c) == Complex{eltype(b)}
            y = dlr2tau(b,c,T)
            @test eltype(y)==eltype(c)
            @test y[end]==dlr2tau(b,c,T[end,:])
            @test maximum(abs.(y - exp.(-(T*G'))*w)) < tol
        end
        b = C(8192.,2.,1e-14)
        @test length(b) == (C === SLRKernelBasis ? 625133 : 255839)
        g = [0.,8192.,prevfloat(8192.),0.2]
        c = slr_coefficients(b,g)
        @test eltype(c)==eltype(b)
        @test abs(dlr2tau(b,c,[2.,0.,0.,0.])-1) < b.atol
        # Short intervals resolve the boundary layer at the largest supported cutoff.
        t = 2.0^-14
        @test abs(dlr2tau(b,c,[2-2t,t,t,0.])-exp(-t*(g[2]+g[3]))) < b.atol
        if C === SLRKernelBasis
            @test sum(abs,c)<45
            @test b.axis[1]==0 && b.axis[end]==b.Euv
        else
            @test count(!iszero,slr_coefficients(b,zeros(4)))==1
        end
    end
end
