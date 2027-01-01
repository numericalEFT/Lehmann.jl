using Lehmann, LinearAlgebra, Test, Random

@testset "Physical SLR channel coordinates" begin
    @test channelgrid([1 -3;3 -3],:ff,:fb)==[1 2;3 0]
    @test channelgrid([1 7 2],:ph,:fff)==[1 -3 9]
    @test channelgrid([1 7 2],:ph,:xph)==[1 3 6]
    @test channelgrid([1 7 2],:ph,:pp)==[1 3 10]
    @test channelgrid([1 7 2],:ph,:transfers)==[10 -2 -6]
    @test_throws ArgumentError channelgrid([1 1],:fb,:ff)
    @test_throws ArgumentError channelgrid([1 2],:ff,:fb)
    @test_throws ArgumentError channelgrid([2 2 0],:transfers,:ph)
    @test_throws ArgumentError channelgrid([1 3 2],:pp,:ff)
    @test_throws ArgumentError SLRChannelBasis(0;npoint=3)
    @test_throws ArgumentError SLRChannelBasis(2;npoint=2)
    @test_throws ArgumentError SLRChannelBasis(2;npoint=4,crossing=:unknown)
    @test_throws ArgumentError SLRChannelBasis(2;npoint=3,crossing=:approximate,exchange=(1,2)=>1)
    @test_throws ArgumentError SLRChannelBasis(2;npoint=3,exchange=(1,3)=>1)
    @test_throws ArgumentError SLRChannelBasis(2;npoint=4,exchange=((1,2)=>1,(2,3)=>-1))
    @test_throws ArgumentError SLRChannelBasis(2;npoint=4,exchange=(1,2)=>0)
end

@testset "Exact and approximate channel fits" begin
    β=2.25
    rng=MersenneTwister(911)
    for n in 3:4
        d=n-1
        channels=n==3 ? (:ff,:fb,:bf) : (:fff,:ph,:xph,:pp,:transfers)
        chart=first(channels)
        probe=n==3 ? [1 -1; 23 31; -13 5; 127 -93] :
            [1 -1 3; 27 -1 -5; -11 9 -9; 19 7 13]
        # Independent Fourier integral of a separable signal. Distinct
        # exponents and complex amplitude prevent spurious leg symmetries.
        u=[0.73,1.1,2.1][1:d]
        ref(m)=[(1-0.3im)*prod(β .* (1 .+ exp.(-u)) ./ (u .- im*π.*x)) for x in eachrow(m)]
        for mode in (:approximate,:exact)
            b=SLRChannelBasis(β;npoint=n,crossing=mode)
            @test length(b)==(n==3 ? (mode==:exact ? 2052 : 1720) : (mode==:exact ? 8576 : 6368))
            @test length(unique(eachrow(b.m)))==length(b)
            if n==4 && mode==:exact
                @test size(b.gaps)==(775,4)
                @test length(unique(eachrow(b.gaps)))==size(b.gaps,1)
            end
            @test_throws DimensionMismatch fitfreq(b,zeros(length(b)-1))
            G=fitfreq(b,ref(b.m))
            for name in channels
                @test channelgrid(channelgrid(b,name),name,chart)==b.m
                v=G(name,channelgrid(probe,chart,name))
                @test norm(v-ref(probe))/norm(ref(probe))<1e-6
            end
            mode==:exact || continue
            # Check the signed coefficient action itself, including rotations
            # through the fourth leg and all reflected orders.
            perms=n==3 ? [(1,2),(2,1)] : first(Lehmann._slrc_group(Val(4),
                ((1,2)=>1,(2,3)=>1,(3,4)=>1)))
            @test length(perms)==(n==3 ? 2 : 24)
            q=n==3 ? probe : [probe -sum(probe,dims=2)]
            rows=n==3 ? b.m : [b.m -sum(b.m,dims=2)]
            samples=Set(Tuple.(eachrow(b.m)))
            C=randn(rng,ComplexF64,size(b.gaps,1),factorial(d))
            for (j,p) in enumerate(perms)
                cols=collect(p)[1:d]
                @test all(x -> Tuple(x) in samples,eachrow(rows[:,cols]))
                mapcol=b.actions[:,j]
                @test sort(abs.(mapcol))==collect(1:length(C))
                rot=similar(C)
                rot[abs.(mapcol)]=sign.(mapcol).*vec(C)
                @test Lehmann._slrc_eval(b,rot,chart,probe) ≈
                      Lehmann._slrc_eval(b,C,chart,q[:,cols]) rtol=1e-12
            end
            # The reconstruction must commute with crossing even when the
            # given component has no exchange parity.
            for i in 1:(n==3 ? 1 : 3)
                p=collect(1:size(q,2))
                p[i],p[i+1]=p[i+1],p[i]
                R=fitfreq(b,ref(rows[:,p[1:d]]))
                @test R(chart,probe) ≈ G(chart,q[:,p[1:d]]) rtol=2e-10
            end
        end
        laws=n==3 ? ((1,2)=>1,) : ((1,3)=>-1,(2,4)=>-1)
        b=SLRChannelBasis(β;npoint=n,exchange=laws)
        @test length(b)==(n==3 ? 1033 : 2014)
        q=n==3 ? probe : [probe -sum(probe,dims=2)]
        y=if n==3
            ref(b.m)+ref(reverse(b.m,dims=2))
        else
            full=[b.m -sum(b.m,dims=2)]
            @test all(full[:,1].!=full[:,3]) && all(full[:,2].!=full[:,4])
            ref(b.m)-ref(full[:,[3,2,1]])-ref(full[:,[1,4,3]])+ref(full[:,[3,4,1]])
        end
        G=fitfreq(b,y)
        @test norm(G(chart,probe))>1e-10
        for ((i,j),s) in laws
            p=collect(1:size(q,2))
            p[i],p[j]=p[j],p[i]
            @test G(chart,q[:,p[1:d]]) ≈ s*G(chart,probe) rtol=2e-10
        end
        if n==4
            @test maximum(abs,G(:fff,[1 3 1; 1 3 -7]))<1e-12
        end
    end
end
