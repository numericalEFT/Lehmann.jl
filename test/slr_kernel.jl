using Lehmann, Test, Random, LinearAlgebra

@testset "Anchored SLR product basis" begin
    # Numbers count modes on a single order, including the constant once.
    ranks = (
        [17 21 25 29;
         21 25 31 35;
         23 31 37 43;
         27 35 43 49;
         33 41 51 59;
         35 47 55 67;
         39 51 63 75;
         41 57 71 83;
         47 63 77 91;
         53 71 85 101;
         55 75 95 111],
        [133 205 286 385;
         166 292 418 562;
         232 406 589 802;
         313 535 793 1072;
         397 679 1015 1417;
         505 862 1264 1783;
         583 1039 1522 2227;
         691 1243 1930 2713;
         829 1483 2290 3253;
         973 1777 2698 3814;
         1123 2038 3175 4477],
        [621 1257 2175 3329;
         971 2063 3625 5689;
         1453 3189 5737 9165;
         2055 4659 8543 13915;
         2773 6465 12103 20023;
         3879 8809 16489 27567;
         4931 11503 21381 37115;
         6225 14749 28553 48731;
         7675 18599 36483 62707;
         9389 23095 45743 79147;
         11355 28357 56615 98191],
    )
    rng = MersenneTwister(354)
    β = 2.0
    for n in 2:4, (i,B) in enumerate(2 .^ (4:14))
        prev = Set{NTuple{n,UInt8}}()
        for (j,ε) in enumerate((1e-4,1e-6,1e-8,1e-10))
            b = SLRAnchoredBasis(B/β, β, ε; npoint=n)
            @test b.Λ == B && b.atol == ε && b.β == β
            @test length(b) == ranks[n-1][i,j]
            @test issorted(b.modes) && allunique(b.modes)
            labels = Set(b.modes)
            @test issubset(prev, labels)
            @test all(m -> 0 in m && reverse(m) in labels, b.modes)
            prev = labels

            T = rand(rng, 7, n)
            T ./= sum(T; dims=2)
            T = β * [T; Matrix{Float64}(I,n,n)]
            c0 = slr_coefficients(b, zeros(n))
            @test c0[1] == 1 && count(!iszero,c0) == 1
            @test all(==(1), dlr2tau(b,c0,T))
            for f in 1:n
                u = B .^ rand(rng,n)
                u[mod1(f+1,n)] = B
                u[f] = 0
                g = u / β
                c = slr_coefficients(b,g)
                y = dlr2tau(b,c,T)
                @test maximum(abs.(y - exp.(-(T*g)))) <= ε
                @test y[1] == dlr2tau(b,c,T[1,:])
                # BLAS reduction order varies with array length and vendor.
                # Use a high-precision reference for the stored Float64 terms.
                v = b(T[1,:])
                ref = sum(BigFloat(v[i])*BigFloat(c[i]) for i in eachindex(c) if !iszero(c[i]))
                @test abs(ref-y[1]) <= 5e-15
            end
        end
    end

    # Arbitrary physical units, ties, the dyadic panel boundaries, and a complex sum.
    b = SLRAnchoredBasis(210.0, 3.7, 2e-8)
    @test b.Λ == 1024 && b.atol == 1e-8
    @test occursin("21381",sprint(show,b))
    G = [0.0 0 200 1; 3 1 0 12; 0 0 0 0]
    w = [0.2, im, 1-2im]
    c = slr_coefficients(b,G,w)
    T = [0.0 0 0 3.7; 0.001 0.8 2.899 0]
    @test maximum(abs.(dlr2tau(b,c,T) - exp.(-(T*G'))*w)) <= b.atol * sum(abs,w)
    @test dlr2tau(b,c,T[2,:]) == dlr2tau(b,c,T)[2]
    a = SLRAnchoredBasis(512.,2.,1e-8)
    @test startswith(sprint(show,a),"SLRAnchoredBasis(")
    # A zero gap and the complementary time vertex leave only the constant.
    @test a([2.,0.,0.,0.]) .* slr_coefficients(a,[0.,499.,499.,499.]) ==
          slr_coefficients(a,zeros(4))
    g = [512.,512.,428.9032558055137/2,0.]
    for m in 0:10, x in (prevfloat(2.0^m),2.0^m,nextfloat(2.0^m))
        s = min(1.,x/1024)
        t = 2 .* [s,0.,0.,1-s]
        @test abs(dlr2tau(a,slr_coefficients(a,g),t)-exp(-dot(t,g))) < a.atol
    end
    for args in ((0,1,1e-6),(16385,1,1e-8),(1,Inf,1e-4),(1,-1,1e-5),
                 (1,1,1e-15),(1,1,NaN))
        @test_throws ArgumentError SLRAnchoredBasis(args...)
    end
    @test_throws ArgumentError SLRAnchoredBasis(1,1,1e-8; npoint=5)
    for u in ([1,1,1,1],[0,0,513,0],[-1,1,0,0],[0,0,NaN,0])
        @test_throws ArgumentError slr_coefficients(a,u)
    end
    @test_throws ArgumentError a([1,1,1,0])
    @test_throws ArgumentError a([1,1,-1,1])
    @test_throws DimensionMismatch a([0,1,1])
    @test_throws DimensionMismatch slr_coefficients(a,G,w[1:2])
    @test_throws DimensionMismatch dlr2tau(a,c[1:2],T)
    @test_throws DimensionMismatch dlr2tau(a,c,T[:,1:3])
end
