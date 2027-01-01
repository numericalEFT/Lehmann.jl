using Lehmann, Test, FastGaussQuadrature, LinearAlgebra

@testset "SLR grids without a bandwidth cutoff" begin
    counts = [63 123 195; 835 3055 7771; 6211 38371 147365]
    for n in 2:4, (j,tol) in enumerate((1e-4,1e-6,1e-8))
        g = SLRGrid(1.,tol; npoint=n)
        @test g isa SLRGrid{n} && g.Λ==Inf && g.npoint==n && g.atol==tol
        @test size(g.gaps) == (counts[n-1,j],n)
        @test length(g) == size(g.ω,1)
        @test all(iszero,minimum(g.gaps,dims=2))
        @test hasproperty(g,:ω) && !hasproperty(g,:τ) && !hasproperty(g,:n)
    end
    for x in (0.,-1.,NaN,Inf)
        @test_throws ArgumentError SLRGrid(x,1e-8)
        @test_throws ArgumentError SLRGrid(2.,x)
    end
    @test_throws ArgumentError SLRGrid(2.,1e-9)
    @test_throws ArgumentError SLRGrid(2.,1e-8; npoint=5)
    @test SLRGrid(1.,2e-5).atol == 1e-6
    @test SLRGrid(1.,1e-8).npoint == 2
    g = SLRGrid(2.,1e-8; npoint=4)
    @test g.ω .* 2 == SLRGrid(1.,1e-8; npoint=4).ω
    @test_throws ArgumentError tau2matfreq(g,[1.])
    @test_throws ArgumentError matfreq2tau(g,[1.])
    @test_throws DimensionMismatch dlr2tau(g,zeros(length(g),3),[0.2 0.5 1.0])
    @test_throws DimensionMismatch dlr2matfreq(g,zeros(2,6),[1 -1 3])
end

@testset "Evaluation from bandwidth-free SLR coefficients" begin
    β = 2.5
    g = SLRGrid(β,1e-4)
    @test issorted(g.ω) && g.ω == -reverse(g.ω)
    c = zeros(ComplexF64,length(g))
    z = findfirst(iszero,g.ω)
    c[z-1:z+1] = [1+im,0.4,-0.2im]
    t = [0.,0.2,2.,β]
    f(s) = c[z-1]*exp((β-s)*g.ω[z-1]) + c[z] + c[z+1]*exp(-s*g.ω[z+1])
    @test dlr2tau(g,c,t) ≈ f.(t)
    a,b = gausslegendre(32)
    x,w = (a .+ 1)./2,b./2
    m = [-2,-1,0,1,3]
    @test dlr2matfreq(g,c,m) ≈ [β*sum(w.*f.(β.*x).*cispi.(k.*x)) for k in m]
    @test_throws DimensionMismatch dlr2tau(g,[0.],t)
    @test_throws ArgumentError dlr2tau(g,c,[3.])

    # A pole on each time order. Compute its transform independently by
    # simplex quadrature, with the reflected orders evaluated in real time.
    for n in 3:4
        s = SLRGrid(β,1e-4; npoint=n)
        d = n-1
        r = factorial(d) ÷ 2
        j = findfirst(axes(s.gaps, 1)) do i
            1 < s.gaps[i, end] < 4 && all(iszero, @view s.gaps[i, 1:end-1])
        end
        coeff = zeros(ComplexF64,length(s),2r)
        amps = [complex(0.2*i,0.1-i/5) for i in 1:2r]
        coeff[j,:] = amps
        q = s.gaps[j,end]
        z = n==3 ? [0.8,0.3] : [0.8,0.4,0.3]
        times = reduce(vcat,[transpose(circshift(z,i)) for i in 0:r-1])
        @test dlr2tau(s,coeff,β .* [times; 1 .- times]) ≈ exp(-q*z[end]) .* amps
        nodes = collect(zip(x,w))
        rows = n==3 ? reduce(vcat,[[u u*v u*h*l] for (u,h) in nodes for (v,l) in nodes]) :
            reduce(vcat,[[u u*v u*v*b u^2*v*h*l*k] for (u,h) in nodes for (v,l) in nodes for (b,k) in nodes])
        U = rows[:,1:d]
        y = rows[:,end] .* exp.(-q .* U[:,end])
        for freq in (ones(Int,1,d),zeros(Int,1,d),reshape(collect(2:2:2d),1,:))
            ref = sum(1:2r) do i
                Y = circshift(U,(0,mod(i-1,r)))
                i > r && (Y = 1 .- Y)
                amps[i]*dot(y,cispi.(Y*vec(freq)))
            end
            @test only(dlr2matfreq(s,coeff,freq)) ≈ β^d*ref atol=2e-13
        end
    end
end
