using Lehmann, Test, FastGaussQuadrature, LinearAlgebra

@testset "SLRGrid selection and two-point transforms" begin
    for x in (0.0,-1.0,Inf,NaN)
        @test_throws ArgumentError SLRGrid(x,2,1e-8)
        @test_throws ArgumentError SLRGrid(512,x,1e-8)
        @test_throws ArgumentError SLRGrid(512,2,x)
    end
    @test_throws ArgumentError SLRGrid(512,2,1e-8; npoint=5)
    @test_throws ArgumentError SLRGrid(513,2,1e-8; npoint=3)
    @test_throws ArgumentError SLRGrid(512,2,1e-9; npoint=3)
    @test_throws ArgumentError SLRGrid(50001,2,1e-8)
    @test_throws MethodError SLRGrid(512,2,1e-8; count=42)
    g = SLRGrid(512,2,1e-8)
    @test g isa SLRGrid{2} && g isa SLRBasis && g.npoint == 2
    @test g.Λ == 1024 && g.β == 2 && g.atol == 1e-8
    @test g.τ == SLRGrid(512,2,1e-8; npoint=2).τ == SLRBasis(1024,1e-8; β=2).τ
    @test g.m === g.mb && g.m == 2g.n
    @test g.ωn ≈ g.m .* (π/2)
    @test all(k -> hasproperty(g,k), (:npoint,:τ,:ω,:n,:m,:ωn))
    y = exp.(-1.3 .* g.τ)
    f = tau2matfreq(g,y)
    @test f == tau2matfreq(g,y,g.mb)
    @test maximum(abs,matfreq2tau(g,f)-y) < 1e-8
    @test maximum(abs,matfreq2tau(g,f,[0.3,1.7])-exp.(-1.3 .* [0.3,1.7])) < 1e-8
    @test maximum(abs,matfreq2matfreq(g,f,g.mf)-tau2matfreq(g,y,g.mf)) < 1e-8
    F = tau2matfreq(g,[y 2y]'; axis=2)
    @test maximum(abs,matfreq2tau(g,F; axis=2)-[y 2y]') < 1e-8
end

@testset "SLRGrid three-point auxiliary and physical transforms" begin
    β = 2.0
    g = SLRGrid(512,β,1e-8; npoint=3)
    @test g isa SLRGrid{3} && g.npoint == 3
    @test all(k -> hasproperty(g,k), (:npoint,:τ,:ω,:n,:m,:ωn,:Λ,:atol))
    @test g.Λ == 1024 && g.atol == 1e-8
    @test length(g) == 1720 && size(g.τ) == (1720,2)
    @test size(g.ω) == (1837,3) && g.ω .* β == g.gaps
    @test size(g.n) == (1600,2) && g.m == 2g.n .+ 0.5
    @test g.ωn ≈ g.m .* (π/β)
    # A separable exponential has a closed integral on the whole square.
    a,v = 1.31,2.75
    y(t) = (0.25+0.18im) .* exp.(-(a.*t[:,1] + v.*t[:,2]) ./ β)
    exact(m,z) = [(0.25+0.18im)*β^2*(1-z*exp(-a))*(1-z*exp(-v)) /
                  ((a-im*π*k)*(v-im*π*l)) for (k,l) in eachrow(m)]
    t = y(g.τ)
    f = tau2matfreq(g,t)
    ref = exact(g.m,im)
    @test norm(f-ref)/β^2 < 1e-8
    @test maximum(abs,matfreq2tau(g,f)-t) < 5e-5
    # Integrate both time orders on an independent quadrature grid.
    x,w = gausslegendre(24)
    x = (x .+ 1)./2
    w ./= 2
    times = β .* [repeat(x,inner=24) kron(x,x)]
    weights = repeat(w.*x,inner=24) .* repeat(w,outer=24)
    times = [times; β .- times]
    err = matfreq2tau(g,ref,times) - y(times)
    @test sqrt(dot([weights;weights],abs2.(err))) < 1e-8
    for (m,z) in (([1 -1; -3 -1; 13 5],-1), ([0 0; 0 6; -4 0; 2 -2; 14 8],1))
        @test norm(tau2matfreq(g,t,m)-exact(m,z))/β^2 < 1e-8
        @test norm(matfreq2matfreq(g,ref,m)-exact(m,z))/β^2 < 1e-8
    end
    @test_throws ArgumentError tau2matfreq(g,t,[1 2])
    @test_throws ArgumentError matfreq2tau(g,f,[0.3 0.3])
    @test_throws DimensionMismatch tau2matfreq(g,t[2:end])
    @test_throws DimensionMismatch matfreq2tau(g,f[2:end])
end
