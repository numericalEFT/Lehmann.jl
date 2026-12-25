using Lehmann, Test, FastGaussQuadrature

@testset "Ordered simplex Fourier columns" begin
    z,w = gausslegendre(36)
    z = (z .+ 1)./2
    w ./= 2
    points = [1 -1; 3 -3; -1 -3; -3 5; 3 1]
    gaps = [0. 0 0; 1.2 0 1.2; 0 2 1e-17; 0 0 1.5; 1 3 0]
    D = Lehmann._slr3_fourier(points,gaps)
    for (i,(k,l)) in enumerate(eachrow(points)), (j,(a,v,c)) in enumerate(eachrow(gaps))
        # Independent quadrature of t₁ = u and t₂ = u * v on the triangle.
        exact = sum(w[r]*w[s]*z[r] * exp(-a*(1-z[r]) - v*z[r]*(1-z[s]) -
                   c*z[r]*z[s] + im*π*z[r]*(k+l*z[s])) for r in eachindex(z), s in eachindex(z))
        @test D[i,j] ≈ exact atol=3e-15
    end
    @test_throws ArgumentError Lehmann._slr3_fourier([0 1],gaps)
    @test_throws ArgumentError SLR3Basis(order=3)
    @test_throws ArgumentError SLR3Basis(β=-1)
end

@testset "Three-point transforms and boundary traces" begin
    # Independent analytic integral with a nonzero diagonal jump.
    β = 2.3
    a,v = 1.31,2.75
    A,B = 0.25+0.18im,-0.22+0.05im
    timevalue(t,s) = (t>s ? A : B)*exp(-(a*t+v*s)/β)
    function freqvalue(k,l)
        u,y = a-im*π*k,v-im*π*l
        q = -expm1(-a-v)/(u+y)
        return β^2 * (A*((1+exp(-a))/u-q)/y + B*((1+exp(-v))/y-q)/u)
    end
    for (order,n,q) in ((0,1720,0),(1,1560,44),(2,1480,40))
        b = SLR3Basis(β=β,order=order)
        @test size(b.τ) == size(b.m) == (n,2)
        @test length(b.edge) == q
        f = timevalue.(b.τ[:,1],b.τ[:,2])
        g = freqvalue.(b.m[:,1],b.m[:,2])
        jumps = nothing
        if order > 0
            @test_throws DimensionMismatch tau2matfreq(b,f)
            J = zeros(ComplexF64,q,3,order)
            t = b.edge ./ β
            J[:,1,1] = (A*exp(-a)+B) .* exp.(-v.*t)
            J[:,2,1] = (A+B*exp(-v)) .* exp.(-a.*t)
            J[:,3,1] = (A-B) .* exp.(-(a+v).*t)
            if order == 2
                J[:,:,2] = J[:,:,1] .* ([a -v -a] ./ β)
            end
            jumps = J
        end
        # Check both native and external grids. Peak time errors can exceed L².
        G = tau2matfreq(b,f; jumps=jumps)
        F = matfreq2tau(b,g; jumps=jumps)
        @test maximum(abs,G-g)/β^2 < 1e-8
        @test maximum(abs,F-f) < 2e-5
        m = [1 -1; -1 1; 37 -37; -13 5; 197 305]
        t = β .* [0.253 0.627; 0.713 0.174; 0.22 0.221]
        @test maximum(abs,tau2matfreq(b,f,m; jumps=jumps)-freqvalue.(m[:,1],m[:,2]))/β^2 < 1e-8
        @test maximum(abs,matfreq2tau(b,g,t; jumps=jumps)-timevalue.(t[:,1],t[:,2])) < 1e-6
        @test_throws ArgumentError matfreq2tau(b,g,[0.6 0.6]; jumps=jumps)
        @test_throws DimensionMismatch tau2matfreq(b,f[1:end-1]; jumps=jumps)
    end
end
