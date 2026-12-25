using Lehmann, Test, FastGaussQuadrature

@testset "Ordered simplex Fourier columns" begin
    z,w = gausslegendre(36)
    z = (z .+ 1)./2
    w ./= 2
    gaps = [0. 0 0; 1.2 0 1.2; 0 2 1e-17; 0 0 1.5; 1 3 0;
            0 0.22 0.22; 1e-15 0 1e-15; 0.4 0.4 0.4; 0 2 2]
    for points in ([1 -1; 3 -3; -1 -3; -3 5; 3 1], [0 0; 0 2; -4 0; 2 -2; -4 6; 2 2])
        D = Lehmann._slr3_fourier(points,gaps)
        for (i,(k,l)) in enumerate(eachrow(points)), (j,(a,v,c)) in enumerate(eachrow(gaps))
            # Independent quadrature of t₁ = u and t₂ = u * v on the triangle.
            exact = sum(w[r]*w[s]*z[r] * exp(-a*(1-z[r]) - v*z[r]*(1-z[s]) -
                       c*z[r]*z[s] + im*π*z[r]*(k+l*z[s])) for r in eachindex(z), s in eachindex(z))
            @test D[i,j] ≈ exact atol=3e-15
        end
    end
    @test_throws ArgumentError Lehmann._slr3_fourier([1 1; 2 2],gaps)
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
        s = isodd(k) ? 1 : -1
        return β^2 * (A*((1+s*exp(-a))/u-q)/y + B*((1+s*exp(-v))/y-q)/u)
    end
    for (order,n,q,nb) in ((0,1720,0,1663),(1,1560,44,1541),(2,1480,40,1461))
        b = SLR3Basis(β=β,order=order)
        @test size(b.τ) == size(b.m) == (n,2)
        @test length(b.edge) == q
        f = timevalue.(b.τ[:,1],b.τ[:,2])
        @test b.m === b.mff
        @test size(b.mbb) == (nb,2)
        @test all(iseven,b.mbb)
        @test length(unique(eachrow(b.mbb))) == nb
        @test b.mbb[end,:] == [0,0]
        @test b.mbb[1:nb÷2,:] == -b.mbb[nb÷2+1:end-1,:]
        if order == 0
            @test b.ff.timefits === b.bb.timefits
            # A complex constant has exactly one nonzero Fourier coefficient.
            dc = tau2matfreq(b,fill(1.0-2im,n),b.mbb)
            @test all(iszero,dc[1:end-1])
            @test dc[end] == β^2*(1-2im)
            @test matfreq2tau(b,dc;m=b.mbb) ≈ fill(1-2im,n) atol=1e-14
            @test_throws DimensionMismatch matfreq2tau(b,dc[1:end-1];m=b.mbb)
            @test_throws ArgumentError matfreq2tau(b,dc;m=reverse(b.mbb,dims=1))
            @test_throws ArgumentError tau2matfreq(b,f,[1 0])
            # Each periodic function on the square has support on just one
            # of the three zero-frequency lines. No spectral kernel is used.
            x,y = b.τ[:,1]/β,b.τ[:,2]/β
            k,l = b.mbb[:,1],b.mbb[:,2]
            for (r,h,zero) in ((x,k,l),(y,l,k),(mod.(x-y,1),k,k+l))
                wave = exp.(-a .* r)
                exact = β^2 .* (zero .== 0) .* (-expm1(-a) ./ (a .- im*π .* h))
                @test maximum(abs,tau2matfreq(b,wave,b.mbb)-exact)/β^2 < 1e-8
                @test maximum(abs,matfreq2tau(b,exact;m=b.mbb)-wave) < 5e-5
            end
        end
        for (m,s) in ((b.mff,1),(b.mbb,-1))
            g = freqvalue.(m[:,1],m[:,2])
            jumps = nothing
            if order > 0
                @test_throws DimensionMismatch tau2matfreq(b,f,m)
                J = zeros(ComplexF64,q,3,order)
                t = b.edge ./ β
                J[:,1,1] = (A*exp(-a)+s*B) .* exp.(-v.*t)
                J[:,2,1] = (A+s*B*exp(-v)) .* exp.(-a.*t)
                J[:,3,1] = (A-B) .* exp.(-(a+v).*t)
                if order == 2
                    J[:,:,2] = J[:,:,1] .* ([a -v -a] ./ β)
                end
                jumps = J
            end
            G = tau2matfreq(b,f,m; jumps=jumps)
            F = matfreq2tau(b,g; m=m,jumps=jumps)
            @test maximum(abs,G-g)/β^2 < 1e-8
            @test maximum(abs,F-f) < 2e-5
            if s == 1
                @test G == tau2matfreq(b,f; jumps=jumps)
                @test F == matfreq2tau(b,g; jumps=jumps)
            end
            out = s == 1 ? [1 -1; -1 1; 37 -37; -13 5; 197 305] :
                           [0 0; 0 4; -6 0; 38 -38; -14 4; 198 304]
            t = β .* [0.253 0.627; 0.713 0.174; 0.22 0.221]
            exact = freqvalue.(out[:,1],out[:,2])
            @test maximum(abs,tau2matfreq(b,f,out;jumps=jumps)-exact)/β^2 < 1e-8
            @test maximum(abs,matfreq2tau(b,g,t;m=m,jumps=jumps)-timevalue.(t[:,1],t[:,2])) < 1e-6
        end
        @test_throws ArgumentError matfreq2tau(b,zeros(n),[0.6 0.6]; jumps=order == 0 ? nothing : zeros(q,3,order))
        @test_throws DimensionMismatch tau2matfreq(b,f[1:end-1])
    end
end
