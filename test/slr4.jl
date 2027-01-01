using Lehmann, Test, LinearAlgebra, FastGaussQuadrature

@testset "Four-point simplex transforms" begin
    β = 2.3
    @test_throws ArgumentError SLRGrid(17,2,1e-8; npoint=4,domain=:both)
    @test_throws ArgumentError SLRGrid(1,2,1e-9; npoint=4,domain=:both)
    g = SLRGrid(4,β,1e-8; npoint=4,domain=:both)
    @test g isa SLRGrid{4} && g.npoint == 4 && g.Λ == 10 && g.atol == 1e-8
    @test size(g.τ) == (4680,3) && length(g) == 4680
    @test size(g.ω) == (690,4) && g.ω .* β ≈ g.gaps
    @test size(g.n) == (3774,3) && length(unique(eachrow(g.n))) == 3774
    @test g.m == 2g.n .+ 0.5 && g.ωn ≈ g.m .* (π/β)
    @test all(k -> hasproperty(g,k), (:npoint,:τ,:ω,:n,:m,:ωn,:Λ,:atol))

    # Six independent complex amplitudes. The exponential of a bidiagonal
    # matrix gives the exact simplex integral, including all confluent cases.
    orders = [(1,2,3),(2,3,1),(3,1,2),(3,2,1),(1,3,2),(2,1,3)]
    gaps = [0. 0 0 0; 0 1e-13 0 1e-13; 1.3 0 4.2 1.3;
            0 9.2 0.3 9.2; 3.5 0 0 0; 0 0.01 0.23 0.31]
    amps = [0.1+0.03im,-0.12im,0.17-0.04im,0.1im,0.13+0.1im,-0.09]
    function value(row)
        j = findfirst(p -> row[p[1]] > row[p[2]] > row[p[3]],orders)
        s,t,u = (row[l]/β for l in orders[j])
        return amps[j]*exp(-dot([1-s,s-t,t-u,u],gaps[j,:]))
    end
    function exact(m)
        map(eachrow(m)) do r
            β^3 * sum(eachindex(orders)) do j
                q = [0.;cumsum([r[l] for l in orders[j]])]
                z = -gaps[j,:] + im*π .* q
                amps[j]*exp(diagm(0 => z,1 => ones(3)))[1,4]
            end
        end
    end
    y = value.(eachrow(g.τ))
    f = tau2matfreq(g,y)
    ref = exact(g.m)
    @test norm(f-ref)/β^3 < 1e-8
    @test maximum(abs,matfreq2tau(g,f)-y) < 1e-5
    @test maximum(abs,matfreq2tau(g,ref)-y) < 1e-5
    # Independent quadrature includes every order and leakage between them.
    x,w = gausslegendre(13)
    nodes = collect(zip((x .+ 1)./2,w./2))
    rows = reduce(vcat,[[s s*t s*t*u a*b*c*s^2*t] for (s,a) in nodes
                       for (t,b) in nodes for (u,c) in nodes])
    τ = β .* reduce(vcat,[rows[:,collect(p)] for p in orders])
    err = matfreq2tau(g,ref,τ)-value.(eachrow(τ))
    @test sqrt(dot(repeat(rows[:,4],6),abs2.(err))) < 1e-8

    for m in ([1 -1 1; -1 -1 1; 5 -3 3; 1 3 5],
              [0 0 0; 0 0 2; 2 -2 0; 0 -2 2; -2 4 0; 2 2 -4],
              [1 0 -1; 0 3 2; 1 -1 0; -2 -1 3])
        target = exact(m)
        @test norm(tau2matfreq(g,y,m)-target)/β^3 < 1e-8
        @test norm(matfreq2matfreq(g,ref,m)-target)/β^3 < 1e-8
    end
    @test tau2matfreq(g,ones(length(g)),[0 0 0; 0 2 0; 2 -2 0]) ≈ [β^3,0,0] atol=1e-8
    @test_throws ArgumentError tau2matfreq(g,y,[1 1])
    @test_throws ArgumentError matfreq2tau(g,f,[0.2 0.2 0.6])
    @test_throws ArgumentError matfreq2tau(g,f,[0.2 2.4 0.6])
    @test_throws DimensionMismatch tau2matfreq(g,y[2:end])
    @test_throws DimensionMismatch matfreq2tau(g,f[2:end])
end

@testset "Confluent four-point integrals" begin
    for u in ([0.,0.,0.,0.], [0.,1e-14,0.,1e-15], [0.1,0.3,0.,0.1],
              [0.,0.5,0.5,0.], [0.,0.1,0.3,32.])
        for q in ([0,0,0,0], [-2,-2,-2,0], [0,1,1,1], [-1,-1,0,0], [-1,0,0,3])
            ref = exp(diagm(0 => -u+im*π .* q,1 => ones(3)))[1,4]
            @test abs(Lehmann._slr4_physical(u...,q...)-ref) < 3e-15
        end
    end
end
