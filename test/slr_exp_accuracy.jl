module ExpAccuracy
using Test, Lehmann, LinearAlgebra

# The public grid itself is the compressed design. Keep the three reference
# frequency regularizers independent of the package when predicting gains.
# Run the largest case separately with --large to bound CI memory use.

# Independent Hermite divided difference of exp, evaluated before rounding to
# the grid precision. Integer phases are even, including at coincident knots.
function spectrum(g, E)
    T = eltype(g.τ)
    setprecision(BigFloat,T === Float64 ? 128 : 192) do
        # Convert the normalized input once. Older Quadmath releases
        # access private MPFR storage when converting Float128 directly.
        e = T === Float64 ? BigFloat.(E) : parse.(BigFloat,string.(E))
        function rounded(x)
            hi = Float64(x)
            T === Float64 ? hi : T(hi) + T(Float64(x-hi))
        end
        val = exp.(-e)
        map(eachrow(g.m)) do m
            q = [0; cumsum(m)]
            order = sortperm(1:4,by=i -> (q[i],E[i]))
            z = [-e[i]+im*big(π)*q[i] for i in order]
            d = Complex{BigFloat}.(val[order])
            for k in 1:3, i in 1:4-k
                d[i] = z[i+k] == z[i] ? val[order[i]]/factorial(k) :
                    (d[i+1]-d[i])/(z[i+k]-z[i])
            end
            T(g.β)^3 * complex(rounded(real(d[1])),rounded(imag(d[1])))
        end
    end
end

# Exercise the mixed-precision solver on original measurements and a second
# fit after Fourier synthesis. Neither input is rounded to ComplexF64.
function mixed_case(B,tol)
    β = 2.5
    g = SLRGrid(0.99B/β,β,tol;npoint=4)
    T = eltype(g.τ)
    E = T[0, B, (B==16 ? 0.97 : 0.43)*B, B]
    # The design band extends above the input cutoff. Stay inside it.
    E .*= T(0.98)
    x = T[1 0 0 0; 0 0 1 0; .25 .25 .25 .25; 0 .875 .125 0; .125 0 .25 .625]
    w = complex(T(0.5),T(0.75))
    y = w .* exp.(-g.τ*(E/β))
    target = w .* exp.(-x*E)
    h = w .* spectrum(g,E)
    σ = T(tol)/1000
    δt = σ .* cis.(sqrt(2.) .* eachindex(y))
    δh = (σ*T(β)^3) .* cis.(sqrt(3.) .* eachindex(h)) ./
         vec(prod(hypot.(1.,π .* g.m),dims=2))
    c = tau2dlr(g,y+δt)
    @test eltype(c) == Complex{T}
    @test maximum(abs,dlr2tau(g,c,x.*β)-target) < tol
    @test maximum(abs,dlr2tau(g,c)-y) < tol
    H = dlr2matfreq(g,c)
    @test eltype(H) == Complex{T}
    @test maximum(abs,H-h)/β^3 < tol/6
    # Compare the cached, permuted sum to direct high-precision rows.
    ix = [1,7,length(h)÷2,length(h)-1]
    @test maximum(abs,H[ix]-dlr2matfreq(g,c,g.m[ix,:])) < T(1e-23)
    d = matfreq2dlr(g,hcat(h+δh,H+δh),g.m)
    @test size(d)==(length(c),2)
    for column in eachcol(d)
        @test maximum(abs,dlr2tau(g,column,x.*β)-target) < tol
    end
    @test_throws ArgumentError matfreq2dlr(g,h[ix],g.m[ix,:])
    @test_throws ArgumentError matfreq2dlr(g,h,g.m;alpha=tol)
end

# The time-noise row for a round trip includes the frequency refit.
# Apply I - α² (F'F + α² I)^-1 in each symmetry sector. Forming the
# two maps separately and multiplying loses precision in the weak modes.
function refit(f, k, α)
    out = copy(k)
    for b in f.blocks
        u = b.G
        z = zeros(length(u.rep),size(u.weight,3))
        for j in axes(z,2), i in axes(z,1), l in 1:24
            z[i,j] += u.weight[l,i,j]*k[u.index[l,i]]
        end
        Lehmann._exp_tri!(b.factor,Lehmann._exp_tri!(b.factor,z,true))
        for j in axes(z,2), i in axes(z,1), l in 1:24
            out[u.index[l,i]] -= α^2*z[i,j]*u.weight[l,i,j]
        end
    end
    out
end

function check_point(g, α, E, x, limits)
    σ = g.atol/1000
    t = g.β .* x
    y = exp.(-g.τ * (E/g.β))
    h = spectrum(g,E)
    target = exp(-dot(x,E))
    k = exp.(-g.ω*t)
    time = Lehmann._exp_plan(g,false)
    f = Lehmann._exp_plan(g,true)
    rt = Lehmann._exp_adjoint(time,k)
    rc = Lehmann._exp_adjoint(time,refit(f,k,α))
    # Transpose the actual complex rotation. Noise depends on the physical
    # frequency triple, not on the fit's sorted vertex spacings.
    z = g.weight .* Lehmann._exp_adjoint(f,k)
    r = (0.5-0.5im).*z .+ (0.5+0.5im).*z[g.neg]
    decay = 1 ./ vec(prod(hypot.(1.0,π .* g.m),dims=2))
    gf = norm(r .* decay,1)
    gt = norm(rt,1)
    gc = norm(rc,1)+gf
    @test gt < limits.time
    @test gf < limits.freq
    @test gc < limits.both
    @test norm(r .* decay) < limits.rms

    # Attain |bias| + σ*gain at this same point, including β³ in the data.
    dh = (g.β^3*σ) .* decay .* conj.(sign.(r))
    function replay(estimate, gain)
        err = estimate(0) - target
        predicted = abs(err)+σ*gain
        actual = abs(estimate(iszero(err) ? 1 : sign(err))-target)
        @test predicted < g.atol
        @test actual < g.atol
        @test abs(actual-predicted) < 2e-13
    end
    replay(s -> tau2tau(g,y .+ (s*σ).*sign.(rt),t),gt)
    replay(s -> matfreq2tau(g,h .+ s.*dh,t),gf)
    replay(s -> matfreq2tau(g,tau2matfreq(g,y .+ (s*σ).*sign.(rc)) .+ s.*dh,t),gc)

    # Flat errors have a different operator norm. Test the prediction on zero
    # signal, allowing future improvements instead of requiring a large error.
    flat = g.β^3*σ .* conj.(sign.(r))
    @test abs(matfreq2tau(g,flat,t)) ≈ σ*norm(r,1) rtol=1e-4
    @test norm(r,1) < limits.flat
end

@testset "Compressed EXP pointwise error and noise" begin
    if "--mixed" in ARGS
        for (B,tol) in ((16,1e-14),(32,1e-14),(32,1e-12),(64,1e-12),(128,1e-12))
            @testset "Λ=$B atol=$tol" begin
                mixed_case(B,tol)
            end
            GC.gc()
        end
    elseif "--large" in ARGS
        @testset "Λ=1024 edge and high frequency pair" begin
            α = 9e-7
            g = SLRGrid(512.0,2.,1e-8; npoint=4)
            @test Lehmann._exp_parameters(g.Λ,g.atol).freq == α
            limits = (time=105,freq=25,both=125,rms=0.8,flat=1.3e12)
            check_point(g,α,[1024.,33.9801865216,0.,1024.],
                        [0.,0.23680429650141732,0.7631957034985827,0.],limits)
            check_point(g,α,[519.4142927911961,519.4142927911961,519.4276047911961,0.],
                        [0.,6.318970287855278e-12,0.,0.999999999993681],limits)
            # A single conjugate pair produced 0.3683 on the zero signal.
            # Compare with its adjoint prediction. Smaller gains are welcome.
            i = only(findall(j -> Tuple(g.m[j,:]) == (4584,-1528,-1528),axes(g.m,1)))
            j = g.neg[i]
            x = [g.β,0.,0.,0.]
            z = g.weight .* Lehmann._exp_adjoint(g.freqfit[],exp.(-g.ω*x))
            ri = (0.5-0.5im)*z[i] + (0.5+0.5im)*z[j]
            h = zeros(ComplexF64,size(g.m,1))
            h[i] = g.β^3*1e-11*conj(sign(ri))
            h[j] = conj(h[i])
            observed = abs(matfreq2tau(g,h,x))
            @test observed ≈ 2e-11*abs(ri) rtol=1e-4
            @test observed < 0.38
        end
    else
        @testset "Mixed-precision time and Fourier fits" begin
            mixed_case(16,1e-12)
        end
        @testset "Λ=16 vertices and repeated gaps" begin
            α = 6.5e-9
            g = SLRGrid(8.0,2.,1e-8; npoint=4)
            @test Lehmann._exp_parameters(g.Λ,g.atol).freq == α
            limits = (time=21,freq=66.60,both=88.01,rms=3.4,flat=3.1e6)
            a = 15.43859649122807
            check_point(g,α,[0.,a,a,a],[1.,0.,0.,0.],limits)
            check_point(g,α,[15.39,15.39,15.39,0.],[0.,0.,0.,1.],limits)
            # Independent forward reference at a nonzero frequency.
            E = [0.,0.,16.,16.]
            y = exp.(-g.τ*(E/g.β))
            integral(e) = exp(diagm(0 => -e .+ im*π .* [0,0,-6,-6],1 => ones(3)))[1,4]
            ref = integral(E)
            row = Lehmann._exp_adjoint(g.timefit[],integral.(eachrow(g.β .* g.ω)))
            @test norm(row,1) < 0.25
            forward(v) = tau2matfreq(g,v,[0,-6,0])/g.β^3
            bias = forward(y)-ref
            δ = (g.atol/1000)*sign(bias) .* conj.(sign.(row))
            actual = abs(forward(y .+ δ)-ref)
            @test actual < 2e-11
            @test actual ≈ abs(bias)+(g.atol/1000)*norm(row,1) atol=2e-14
        end
        @testset "Λ=32 tight edge between samples" begin
            α = 2.4e-9
            g = SLRGrid(16.0,2.,1e-10; npoint=4)
            @test Lehmann._exp_parameters(g.Λ,g.atol).freq == α
            limits = (time=24,freq=17,both=37,rms=0.7,flat=2.1e8)
            check_point(g,α,[16.909959351512914,0.,13.349075790051076,16.901459171868364],
                        [0.,0.10851991108295293,0.8914800889170471,0.],limits)
        end
    end
end
end
