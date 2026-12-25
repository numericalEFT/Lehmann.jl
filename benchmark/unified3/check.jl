using Lehmann, Test, LinearAlgebra, FastGaussQuadrature
include("unified.jl")
using .Unified3
BLAS.set_num_threads(4)

@testset "Common Fourier nodes" begin
    N = Unified3.indices()
    @test size(N) == (1600,2)
    @test length(unique(eachrow(N))) == 1600
    @test N[1,:] == [0,0]
    @test_throws ArgumentError Unified3.kernel(N,zeros(1,3),0.25)
    # Numerical simplex integration independent of the difference formula.
    x,w = gausslegendre(32)
    x = (x .+ 1)./2
    w ./= 2
    n = [0 0; -1 0; -1 2; 2 -1; 0 -1; -1 -1; 1 2]
    g = [0. 0 0; 0 0 1e-13; 0.4 0 0.4; 0.3 2.2 0; 0 5.5 1.3]
    for s in (0,0.5,1)
        D = Unified3.kernel(n,g,s)
        for (i,(k,l)) in enumerate(eachrow(2n .+ s)), (j,(a,b,c)) in enumerate(eachrow(g))
            ref = sum(w[h]*w[r]*x[h] * exp(-a*(1-x[h])-b*x[h]*(1-x[r])-c*x[h]*x[r] +
                        im*π*x[h]*(k+l*x[r])) for h in eachindex(x), r in eachindex(x))
            @test abs(D[i,j]-ref) < 3e-15
        end
    end
    β = 2.3
    b = SLR3Basis(β=β)
    a,v = 1.31,2.75
    A,B = 0.25+0.18im,-0.22+0.05im
    y = [(t>r ? A : B)*exp(-(a*t+v*r)/β) for (t,r) in eachrow(b.τ)]
    @test_throws ArgumentError FourierGrid(b;count=1601)
    for (s,n) in ((0.5,1600),(0,1600),(1,1600),(0.5,1520),(0,1580),(1,1580))
        p = FourierGrid(b;shift=s,count=n)
        @test p.m == 2N[1:n,:] .+ s
        # Analytic integrals for independent complex amplitudes on the triangles.
        z = cispi(s)
        exact = map(eachrow(p.m)) do (k,l)
            h,j = a-im*π*k,v-im*π*l
            q = (1-z^2*exp(-a-v))/(h+j)
            β^2*(A*((1-z*exp(-a))/h-q)/j + B*((1-z*exp(-v))/j-q)/h)
        end
        freq = tau2matfreq(p,y)
        err = maximum(abs,freq-exact)/β^2
        peak = maximum(abs,matfreq2tau(p,exact)-y)
        back = maximum(abs,matfreq2tau(p,freq)-y)
        println("pairs=$n   shift=$s   forward_peak=$err   inverse_peak=$peak   roundtrip_peak=$back")
        @test err < 1e-8
        @test peak < 5e-5
        @test back < 5e-5
        @test_throws DimensionMismatch matfreq2tau(p,exact[2:end])
        if s == 0.5
            # Transfer auxiliary samples directly to each physical lattice.
            for out in ([1 -1; -3 -1; 13 5], [0 0; 0 6; -4 0; 2 -2; 14 8])
                sign = iseven(out[1,1]) ? 1 : -1
                ref = map(eachrow(out)) do (k,l)
                    h,j = a-im*π*k,v-im*π*l
                    q = -expm1(-a-v)/(h+j)
                    β^2*(A*((1-sign*exp(-a))/h-q)/j + B*((1-sign*exp(-v))/j-q)/h)
                end
                @test maximum(abs,matfreq2matfreq(p,exact,out)-ref)/β^2 < 1e-8
            end
        end
        if s == 0
            dc = tau2matfreq(p,fill(1.0-2im,length(y)))
            @test dc[1] == β^2*(1-2im)
            @test all(iszero,dc[2:end])
            @test maximum(abs,matfreq2tau(p,dc) .- (1-2im)) < 1e-14
        end
    end
end
