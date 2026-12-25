using Lehmann, Test

# Independent single-pole inputs. The positive-time convention agrees with :sym.
slr_time(t,x) = exp(-max(x,0)*t - max(-x,0)*(1-t))
function slr_fourier(m,x)
    x == m == 0 && return 1.0 + 0im
    return (slr_time(0,x) - (-1.0)^m * slr_time(1,x)) / (x-im*π*m)
end

@testset "One-simplex basis" begin
    @testset "Native tables and both parity sectors" begin
        for (L, r, tol) in Lehmann._slr_tables()
            b = SLRBasis(L,tol)
            @test length(b) == r+1 == length(b.τ) == length(b.mb)
            @test length(b.mf) == r
            @test all(isodd, b.mf) && all(iseven, b.mb)
            @test issorted(b.ω) && b.ω[r÷2+1] == 0
            @test b.τ[1] == 0 && b.τ[end] == 1 && b.τ == 1 .- reverse(b.τ)
            x = transpose([-L, -7.3, -0.42, 0.0, 0.18, 4.7, L/2, L])
            gt = slr_time.(b.τ,x)
            for m in (b.mf,b.mb)
                gn = slr_fourier.(m,x)
                @test maximum(abs, tau2matfreq(b,gt,m) - gn) < tol
                @test maximum(abs, matfreq2tau(b,gn,m) - gt) < tol
            end
            @test matfreq2tau(b, Float64.(iszero.(b.mb)), b.mb) == ones(length(b))
        end
    end

    @testset "Custom outputs, β scaling, complex weights and tensor axes" begin
        β = 3.7
        b = SLRBasis(980, 2e-8; β=β)
        @test (b.Λ,b.atol) == (1024,1e-8)
        x = transpose([-7.6, 0., 5.88])
        w = [0.2+0.1im,0.3-0.4im,-0.15im]
        gt = slr_time.(b.τ ./ β,x)*w
        freq(m) = β .* (slr_fourier.(m,x)*w)
        out = [-2000,-7,-2,0,1,2,19,10000]
        t = [0.,0.01,0.75,1.81,β]
        exact = slr_time.(t ./ β,x)*w
        @test tau2matfreq(b,gt,out) ≈ freq(out) atol=β*b.atol
        @test tau2tau(b,gt,t) ≈ exact atol=b.atol
        @test slr_matrix(b,b.τ,b.τ)*gt == gt
        for m in (b.mf,b.mb)
            gn = freq(m)
            @test matfreq2tau(b,gn,t,m) ≈ exact atol=b.atol
            @test matfreq2matfreq(b,gn,out,m) ≈ freq(out) atol=β*b.atol
            @test tau2matfreq(b,gt,m) ≈ gn atol=β*b.atol
            data = reshape(gt,1,:,1) .* reshape([1,2im,-1,0.5],2,1,2)
            projected = reshape(gn,1,:,1) .* reshape([1,2im,-1,0.5],2,1,2)
            @test tau2matfreq(b,data,m;axis=2) ≈ projected atol=4β*b.atol
            @test matfreq2tau(b,transpose(gn),m;axis=2) ≈ transpose(gt) atol=8b.atol
        end
        @test Lehmann._slr_freq(0,0.0) == 1
        @test Lehmann._slr_freq(2,1e-18) ≈ 1e-18im/(2π) rtol=1e-15
        @test Lehmann._slr_freq(0,-1e-18) ≈ 1
    end

    @testset "Stored maps agree with direct construction" begin
        b = SLRBasis(300,1e-4)
        setprecision(BigFloat, 80) do
            A = slr_matrix(b,b.τ,[-1,0,1])
            @test A*ones(length(b)) ≈ [2/(im*π),1,-2/(im*π)] atol=1e-14
            @test precision(BigFloat) == 80
        end
        for m in (b.mf,b.mb)
            # Extra output nodes force construction without the native fast path.
            F = slr_matrix(b,copy(b.τ),[m; 939])
            T = slr_matrix(b,copy(m),[b.τ; 0.239])
            @test F[1:end-1,:] ≈ slr_matrix(b,b.τ,m) rtol=1e-14
            @test T[1:end-1,:] ≈ slr_matrix(b,m,b.τ) rtol=1e-14
            @test slr_matrix(b,copy(b.τ),copy(m)) == slr_matrix(b,b.τ,m)
            @test slr_matrix(b,copy(m),copy(b.τ)) == slr_matrix(b,m,b.τ)
        end
    end

    @testset "Invalid inputs" begin
        @test_throws ArgumentError SLRBasis(1e6,1e-6)
        @test_throws ArgumentError SLRBasis(20,1e-14)
        @test_throws ArgumentError SLRBasis(20,1e-4;β=0)
        b = SLRBasis(300,1e-6)
        @test_throws DimensionMismatch tau2matfreq(b,zeros(1),b.mf)
        @test_throws ArgumentError matfreq2tau(b,ones(length(b)),reverse(b.mb))
        @test_throws DomainError slr_matrix(b,b.mf,[-0.5])
        @test_throws ArgumentError tau2matfreq(b,zeros(length(b)),b.mf;axis=2)
    end
end

@testset "SLR with known moments" begin
    b = SLRBasis(10_000,1e-6; β=2.3)
    ω = [-3.7,0.,0.8,7.2]
    x = b.β .* ω
    c = ComplexF64[0.2im,-0.15,0.3-0.1im,0.05]
    gt(t) = slr_time.(t./b.β,x')*c
    gn(m) = b.β .* (slr_fourier.(m,x')*c)
    for (m,s) in ((b.mf,-1),(b.mb,1)), p in 1:2
        d = slr_time.(0,x) - s*slr_time.(1,x)
        moments = [sum(c.*d), sum(c.*d.*ω)][1:p]
        f = slr_moments(b,b.τ,m,p)
        g = slr_moments(b,m,b.τ,p)
        @test length(f.grid) == length(b.τ)-p
        @test length(g.grid) == length(m)-p
        @test (0 in g.grid) == (s==1)
        @test maximum(abs, f.matrix * [gt(f.grid);moments] - gn(m)) < b.β*b.atol
        v = g.matrix * [gn(g.grid);moments]
        @test maximum(abs, v - gt(b.τ)) < b.atol
        @test v[1]-s*v[end] ≈ moments[1] atol=1e-12
    end
    @test_throws ArgumentError slr_moments(b,b.τ,[0,1],1)
    @test_throws ArgumentError slr_moments(b,b.mb,b.τ,3)
    @test_throws ArgumentError slr_moments(b,b.τ,b.τ,1)
end
