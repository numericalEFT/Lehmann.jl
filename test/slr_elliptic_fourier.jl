using Lehmann, Test, LinearAlgebra

@testset "Elliptic EXP Fourier integral on a single order" begin
    # Independent evaluation by a triangular matrix exponential. The
    # superdiagonal entry includes all repeated-node limits.
    function integral(gaps, labels, β)
        q = [0; cumsum(labels)]
        A = diagm(0 => -β .* gaps .+ (im*π) .* q, 1 => ones(length(labels)))
        return β^length(labels) * exp(A)[1,end]
    end
    β = 2.
    labels = [0 0 0; 1 -1 1; 0 2 -2; 3 0 -3; -1 1 0; 1 -2 -1; 2 2 2]
    for N in 2:4, tol in (1e-8,1e-14)
        b = SLRKernelBasis(8.,β,tol;npoint=N)
        T = eltype(b)
        m = labels[:,1:N-1]
        c = zeros(T,length(b))
        @test all(iszero,dlr2matfreq(b,c,m))
        c[1] = 1
        dc = T(β)^(N-1)/factorial(N-1)
        @test dlr2matfreq(b,c,m)[1] ≈ dc rtol=8eps(T)
        @test all(iszero,dlr2matfreq(b,c,fill(2,1,N-1)))
        if N == 2
            @test dlr2matfreq(b,c,m[:,1]) == dlr2matfreq(b,c,m)
            hi = typemax(Int)
            @test dlr2matfreq(b,c,hi) ≈ 2im*T(β)/(T(π)*T(hi)) rtol=8eps(T)
        else
            @test dlr2matfreq(b,c,m[1,:]) == dlr2matfreq(b,c,m)[1]
        end

        y = complex.(c,-c)/4
        y[end] = T(1)/8 + im*T(3)/8
        y[2] = -T(1)/16
        poles = Float64.(b.ω)
        exact = [sum(ComplexF64(y[j])*integral(poles[j,:],r,β)
                     for j in (1,2,length(b))) for r in eachrow(m)]
        vals = dlr2matfreq(b,y,m)
        @test eltype(vals) == Complex{T}
        @test maximum(abs,vals-exact) < 4e-14 * dc
        @test maximum(abs,dlr2matfreq(b,conj.(y),-m)-conj.(vals)) < 100eps(T)*dc

        # Off-grid unit spectral column. Absolute Fourier errors scale
        # with simplex volume, including for odd and mixed labels.
        gaps = [0.0, 0.3, 2.5, 0.3][1:N]
        encoded = slr_coefficients(b,gaps)
        sampled = dlr2matfreq(b,encoded,m)
        ref = [integral(gaps,r,β) for r in eachrow(m)]
        @test maximum(abs,sampled-ref) < dc*max(2e-14,tol)
        @test_throws DimensionMismatch dlr2matfreq(b,c[2:end],m)
        @test_throws DimensionMismatch dlr2matfreq(b,c,zeros(Int,2,N))
    end

    # All three partial sums are computed before floating conversion.
    b = SLREllipticBasis(1.0,1.0,1e-12;npoint=4)
    T = eltype(b)
    c = zeros(T,length(b))
    c[1] = 1
    u = typemax(Int)
    # q = (0,u,2u,u). The two simple poles cancel by symmetry.
    # The double pole at iπu contributes -1/(πu)^2 for odd u.
    m = [u,u,-u]
    z = dlr2matfreq(b,c,m)
    @test z ≈ -inv((T(π)*u)^2) rtol=32eps(T)
    @test dlr2matfreq(b,c,-m) ≈ conj(z) rtol=32eps(T)
end
