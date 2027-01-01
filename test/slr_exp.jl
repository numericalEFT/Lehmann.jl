using Test, Lehmann, LinearAlgebra
using Quadmath: Float128

@testset "Four-point EXP grid selection" begin
    # Frozen single-order layouts (times, poles, frequencies). Each sample
    # count is capped at ceil(1.2 × poles) for these particular designs.
    layouts = ((1e-8, [(1551,1535,1835), (2936,2477,2965), (5410,5381,6449),
                       (10054,9965,11947), (16514,14737,17673), (25780,23185,27817),
                       (29684,28411,34083), (45216,41107,49327)]),
               (1e-10,[(2315,1969,2353), (4492,3743,4481), (8469,7439,8923),
                       (15427,14737,17673), (26544,25709,30841), (42542,41107,46851)]),
               (1e-12,[(4200,3743,4457), (7873,7439,8899), (15746,14737,17637),
                       (28840,28411,33215)]),
               (1e-14,[(5842,5381,6451), (10988,9965,11949)]))
    for (atol, counts) in layouts, (i, expected) in enumerate(counts)
        B = 16 << (i-1)
        g = SLRGrid(B/2,2.,atol;npoint=4)
        nt,nw,nm = length(g),size(g.ω,1),size(g.m,1)
        @test (nt,nw,nm) == expected
        @test nw <= min(nt,nm) && max(nt,nm) <= cld(6nw,5)
        @test g isa SLRGrid{4}
        @test eltype(g.τ) == eltype(g.ω) == (atol < 1e-10 ? Float128 : Float64)
        @test all(k -> hasproperty(g,k), (:npoint,:τ,:ω,:n,:m,:ωn,:Λ,:atol))
        @test (g.npoint,g.Λ,g.atol) == (4,B,atol)
        @test (size(g.τ),size(g.ω),size(g.m)) == ((nt,4),(nw,4),(nm,3))
        @test minimum(g.τ) >= 0 && maximum(abs, sum(g.τ,dims=2) .- g.β) < 1e-14
        @test all(iszero,minimum(g.ω,dims=2)) && maximum(g.ω) <= B/g.β
        @test g.ωn ≈ (π/2).*g.m && 2g.n==g.m
        @test length(unique(eachrow(g.m)))==nm && count(r -> all(iszero,r),eachrow(g.m))==1
        @test g.m[g.neg,:] == -g.m && g.neg[g.neg] == 1:nm
        @test diff(g.q,dims=2)==g.m && all(iseven,g.q)
        # A swap and a four-cycle generate every vertex permutation.
        rows = Tuple.(eachrow(g.q))
        vertices = Set(rows)
        @test issorted(rows) && all(r -> minimum(r)==0, rows)
        @test all(r -> (r[2],r[1],r[3],r[4]) in vertices &&
                       (r[2],r[3],r[4],r[1]) in vertices, rows)
        if B == 2048
            # The reduced time layout contains complete D₄ orbits and
            # requires no missing samples. Check non-dyadic β as well.
            s = SLRGrid(750.,2.5,atol;npoint=4)
            @test first(Lehmann._exp_complete(s.τ)) == s.τ
            @test maximum(abs,s.τ - 1.25g.τ) < 2e-15
        end
        @test g.timefit[] === g.freqfit[] === g.highfreq[] === nothing
        @test all(w -> isfinite(w) && w > 0,g.weight)
        @test occursin("domain=:exp",sprint(show,g))
    end
    loose=SLRGrid(16.,1.,1e-4;npoint=4,domain=:exp)
    @test loose.atol==1e-8
    @test loose.τ==SLRGrid(16.,1.,1e-8;npoint=4,domain=:exp).τ
    @test SLRGrid(nextfloat(16.),1.,1e-8;npoint=4).Λ==32
    @test_throws ArgumentError SLRGrid(nextfloat(2048.),1.,1e-8;npoint=4)
    @test_throws ArgumentError SLRGrid(256.,1.,prevfloat(1e-10);npoint=4)
    @test SLRGrid(128.,1.,prevfloat(1e-10);npoint=4).atol == 1e-12
    @test SLRGrid(32.,1.,prevfloat(1e-12);npoint=4).atol == 1e-14
    @test_throws ArgumentError SLRGrid(nextfloat(32.),1.,1e-14;npoint=4)
    @test_throws ArgumentError SLRGrid(16.,1.,prevfloat(1e-14);npoint=4)
    @test_throws ArgumentError SLRGrid(1.,1.,1e-8;npoint=3,domain=:exp)
end

@testset "One spectrum from time, poles and Matsubara measurements" begin
    β=2.3
    g=SLRGrid(6.5,β,1e-8;npoint=4)
    E=[0. 1.2 0.07 4.2; 3.01 0 5.1 1.1; 0 0 0 0; 6.5 6.5 6.5 0]
    a=[0.12+0.14im,-0.13im,.17-.04im,-.29]
    t=β.*[1. 0 0 0; 0 0 0 1; 0 .01 .45 .54; .36 .09 .37 .18; .25 .25 .25 .25]
    m=[0 0 0; 2 -2 0; 1 -1 1; 1 0 -1; -3 3 5; 101 2 -101]
    # Independent ordered integral, including all coincident vertex limits.
    exact(labels) = β^3 * sum(eachindex(a)) do j
        z = -β*E[j,:]+im*π.*[0;cumsum(labels)]
        a[j]*exp(diagm(0=>z,1=>ones(3)))[1,4]
    end
    y0=exp.(-g.τ*E')*a
    y=y0 .+ 9.9e-12 .* cis.(1:length(g))
    τref=exp.(-t*E')*a
    mref=exact.(eachrow(m))
    c=tau2dlr(g,y)
    @test g.timefit[] !== nothing && g.freqfit[] === nothing
    @test length(c)==size(g.ω,1)
    @test maximum(abs,dlr2tau(g,c,t)-τref)<1e-8
    @test maximum(abs,dlr2tau(g,c)-y0)<1e-8
    @test maximum(abs,dlr2tau(g,c,t)-exp.(-t*g.ω')*c)<1e-13
    @test maximum(abs,dlr2matfreq(g,c,m)-mref)<β^3*1e-8/6
    @test abs(tau2matfreq(g,y,m[3,:])-mref[3])<β^3*1e-8/6
    @test abs(tau2tau(g,y,t[2,:])-τref[2])<1e-8
    @test maximum(abs,dlr2tau(g,slr_coefficients(g,E,a),t)-τref)<1e-8
    @test maximum(abs,dlr2tau(g,slr_coefficients(g,E[1,:]),t)-exp.(-t*E[1,:]))<1e-8
    @test size(tau2dlr(g,[y conj.(y)])) == (length(c),2)
    # Independent physical inputs. A complex spectrum need not obey
    # y(-m)=conj(y(m)), even though each scalar kernel does.
    h=exact.(eachrow(g.m))
    scale=vec(1 ./prod(hypot.(1.,π.*g.m),dims=2))
    noisy=h .+ (β^3*9.9e-12).*scale.*cis.(1:length(h))
    d=matfreq2dlr(g,noisy)
    @test maximum(abs,dlr2tau(g,d,t)-τref)<1e-8
    @test maximum(abs,matfreq2tau(g,noisy,t)-τref)<1e-8
    @test maximum(abs,matfreq2matfreq(g,noisy,m)-mref)<β^3*1e-8/6
    @test maximum(abs,matfreq2tau(g,tau2matfreq(g,y))-y0)<1e-8
    @test maximum(abs,dlr2matfreq(g,c)-h)<β^3*1e-8/6
    probe=cis.(1:length(c))./length(c)
    @test β^3 .* (Lehmann._exp_iwn_rows(g.basis,m)*probe) ≈ dlr2matfreq(g,probe,m) atol=1e-14
    ix=round.(Int,range(1,size(g.m,1),length=7))
    @test maximum(abs,dlr2matfreq(g,probe)[ix]-dlr2matfreq(g,probe,g.m[ix,:]))<1e-14
    @test maximum(abs,dlr2matfreq(g,real.(probe))[ix]-dlr2matfreq(g,real.(probe),g.m[ix,:]))<1e-14
    @test maximum(abs,dlr2tau(g,matfreq2dlr(g,noisy,g.m),t)-τref)<1e-8
    @test size(matfreq2dlr(g,[h noisy]))==(length(c),2)
    @test maximum(abs,Lehmann._exp_apply(g.timefit[],c)-y0)<1e-8
    # The row rotation must be inverted when evaluating an adjoint gain.
    row=g.weight .* Lehmann._exp_adjoint(g.freqfit[],exp.(-g.ω*t[1,:]))
    w=(0.5-0.5im).*row .+ (0.5+0.5im).*row[g.neg]
    @test abs(sum(w.*noisy)/β^3-dlr2tau(g,d,t[1,:]))<1e-12
    @test sum(abs,w.*scale) < 67
    worst=h .+ (β^3*9.9e-12).*scale.*conj.(sign.(w))
    @test abs(matfreq2tau(g,worst,t[1,:])-τref[1])<1e-8
    custom = matfreq2dlr(g,mref,m)
    @test size(custom) == (length(c),)
    @test maximum(abs,dlr2matfreq(g,custom,m)-mref) < β^3*1e-12
    @test_throws DimensionMismatch matfreq2dlr(g,h[2:end])
    @test_throws DimensionMismatch tau2dlr(g,y[2:end])
    @test_throws ArgumentError tau2dlr(g,fill(Inf,length(g)))
    @test_throws ArgumentError matfreq2dlr(g,fill(NaN,length(h)))
    @test_throws ArgumentError matfreq2dlr(g,fill(floatmax(Float64),length(h)))
    @test_throws ArgumentError matfreq2dlr(g,mref,m;alpha=0)
    @test_throws ArgumentError matfreq2dlr(g,mref,m;weights=zeros(length(mref)))
    @test_throws ArgumentError slr_coefficients(g,[0.,0,0,6.6])
    @test_throws ArgumentError slr_coefficients(g,ones(4))
    @test_throws DimensionMismatch dlr2tau(g,c,fill(0.,3))
    @test_throws DimensionMismatch dlr2matfreq(g,c,zeros(Int,2,4))
end

@testset "Four-point EXP tight tolerance" begin
    @test_throws ArgumentError SLRGrid(nextfloat(512.),1.,1e-9;npoint=4)
    g=SLRGrid(8.,2.,1e-9;npoint=4)
    @test g.atol==1e-10
    y=exp.(-g.τ*[0.,8.,.07,7.]) .* (.6-.8im)
    h=tau2matfreq(g,y .+ 9e-14.*cis.(1:length(y)))
    scale=vec(prod(hypot.(1.,π .*g.m),dims=2))
    h .+= (g.β^3*9e-14).*cis.(1:length(h))./scale
    c=matfreq2dlr(g,h)
    @test maximum(abs,dlr2tau(g,c)-y)<g.atol
    @test maximum(abs,dlr2tau(g,c)-dlr2tau(g.basis,c,g.τ))<1e-12
    @test maximum(abs,Lehmann._exp_apply(g.timefit[],c)-y)<g.atol
end

@testset "Augmented QR against dense ridge SVD" begin
    # Include a zero column, a duplicate, a short last panel and a wide block.
    for (m,n) in ((173,135),(91,132))
        A=[cos(.7*i*j)+sin(.9*i+.3*j) for i=1:m,j=1:n]
        A[:,1].=0.
        A[:,3].=A[:,2]
        y=[sin(i*j) for i=1:m,j=1:3]
        z=[cos(i*j) for i=1:n,j=1:3]
        a=0.02
        f=Lehmann._exp_qr!(copy(A),a)
        F=svd(A)
        V=F.Vt'
        d=F.S./(F.S.^2 .+ a^2)
        @test Lehmann._exp_qr_solve(f,y) ≈ V*(d.*(F.U'*y)) rtol=1e-9
        @test Lehmann._exp_qr_adjoint(f,copy(z)) ≈ F.U*(d.*(F.Vt*z)) rtol=1e-9
        @test Lehmann._exp_qr_apply(f,copy(z)) ≈ A*z rtol=1e-12
    end
end
