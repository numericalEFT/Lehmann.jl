using FastGaussQuadrature
using CompositeGrids
using LinearAlgebra
using Random
include("../src/SDLR/grid.jl")

SemiCircle(dlr, grid, type) = Sample.SemiCircle(dlr, type, grid, degree=24, regularized=true)
MultiPole(dlr, grid, type, poles, weight) =
    Sample.MultiPole(dlr, type, poles, grid, weight; regularized=true)

@testset "Operation Utility" begin
    ########## test _matrix_tensor_dot  #################
    # middle
    a = rand(5, 4)
    b = rand(3, 4, 6)
    c = Lehmann._matrix_tensor_dot(a, b, 2)
    @inferred Lehmann._matrix_tensor_dot(a, b, 2)

    @test size(c) == (3, 5, 6)

    _b, psize = Lehmann._tensor2matrix(b, Val(2))
    _c = a * _b
    _c = Lehmann._matrix2tensor(_c, psize, Val(2))

    @test c ≈ _c

    # left
    a = rand(5, 4)
    b = rand(4, 3, 6)
    c = Lehmann._matrix_tensor_dot(a, b, 1)
    @inferred Lehmann._matrix_tensor_dot(a, b, 1)

    @test size(c) == (5, 3, 6)

    _b, psize = Lehmann._tensor2matrix(b, Val(1))
    _c = a * _b
    _c = Lehmann._matrix2tensor(_c, psize, Val(1))

    @test c ≈ _c

    # right
    a = rand(5, 4)
    b = rand(3, 6, 4)
    c = Lehmann._matrix_tensor_dot(a, b, 3)
    @inferred Lehmann._matrix_tensor_dot(a, b, 3)

    @test size(c) == (3, 6, 5)

    _b, psize = Lehmann._tensor2matrix(b, Val(3))
    _c = a * _b
    _c = Lehmann._matrix2tensor(_c, psize, Val(3))

    @test c ≈ _c
end

@testset "Correlator Representation" begin
    function check_correlator(case, isFermi, symmetry, Euv, tol)
        dlr = DLRGrid(Euv, 1.0, tol, isFermi, symmetry)
        τ = fine_τGrid_test(Euv, 64, 1.5)
        if case == MultiPole
            Random.seed!(8)
            poles = (2 .* rand(5) .- 1) .* dlr.Euv
            weight = rand(5)
            weight ./= sum(abs, weight)
            args = (poles, weight)
        else
            args = ()
        end
        Gτ = case(dlr, dlr.τ, :τ, args...)
        Gn = case(dlr, dlr.n, :n, args...)
        reference = case(dlr, τ, :τ, args...)

        # Preserve the historical L2 criterion for DLR. Evaluate the time
        # output on independent quadrature nodes and frequency on dlr.n.
        time_error(y) = sqrt(Interp.integrate1D(abs2.(reference - y), τ))
        @test time_error(dlr2tau(dlr, tau2dlr(dlr, Gτ), τ)) < 25 * tol
        @test norm(Gn - dlr2matfreq(dlr, matfreq2dlr(dlr, Gn), dlr.n)) < 25 * tol
        @test norm(Gn - tau2matfreq(dlr, Gτ, dlr.n)) < 25 * tol
        @test time_error(matfreq2tau(dlr, Gn, τ)) < 25 * tol
    end

    for symmetry in (:none, :sym), case in (SemiCircle, MultiPole),
        Λ in (1e3, 1e4, 1e5, 1e6), tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12), fermion in (true, false)
        @testset "$case, Λ=$Λ, tol=$tol, fermion=$fermion, symmetry=$symmetry" begin
            check_correlator(case, fermion, symmetry, Λ, tol)
        end
    end
end

@testset "Tensor ↔ Matrix Mapping" begin
    a = rand(3)
    acopy = deepcopy(a)
    b, psize = Lehmann._tensor2matrix(a, Val(1))
    anew = Lehmann._matrix2tensor(b, psize, Val(1))
    @test acopy ≈ anew

    a = rand(3, 4)
    acopy = deepcopy(a)
    for axis = 1:2
        b, psize = Lehmann._tensor2matrix(a, Val(axis))
        anew = Lehmann._matrix2tensor(b, psize, Val(axis))
        @test acopy ≈ anew
    end

    a = rand(3, 4, 5)
    acopy = deepcopy(a)
    for axis = 1:3
        b, psize = Lehmann._tensor2matrix(a, Val(axis))
        anew = Lehmann._matrix2tensor(b, psize, Val(axis))
        @test acopy ≈ anew
    end

    #### _tensor2matrix and _matrix2tensor type stability ############
    a = rand(5)
    _a, psize = Lehmann._tensor2matrix(a, Val(1))
    __a = Lehmann._matrix2tensor(_a, psize, Val(1))
    @test a ≈ __a
    @inferred Lehmann._tensor2matrix(a, Val(1))
    @inferred Lehmann._matrix2tensor(_a, psize, Val(1))

    a = rand(3, 4, 5)
    _a, psize = Lehmann._tensor2matrix(a, Val(2))
    __a = Lehmann._matrix2tensor(_a, psize, Val(2))
    @test a ≈ __a
    @inferred Lehmann._tensor2matrix(a, Val(2))
    @inferred Lehmann._matrix2tensor(_a, psize, Val(2))

    _a, psize = Lehmann._tensor2matrix(a, Val(1))
    __a = Lehmann._matrix2tensor(_a, psize, Val(1))
    @test a ≈ __a
    @inferred Lehmann._tensor2matrix(a, Val(1))
    @inferred Lehmann._matrix2tensor(_a, psize, Val(1))

    _a, psize = Lehmann._tensor2matrix(a, Val(3))
    __a = Lehmann._matrix2tensor(_a, psize, Val(3))
    @test a ≈ __a
    @inferred Lehmann._tensor2matrix(a, Val(3))
    @inferred Lehmann._matrix2tensor(_a, psize, Val(3))

end

@testset "Tensor DLR" begin
    tol = 1e-10
    dlr = DLRGrid(1.0, 1000.0, tol, true, :none)
    weight = π / 2
    Gτ = SemiCircle(dlr, dlr.τ, :τ)
    Gn = SemiCircle(dlr, dlr.n, :n)
    @inferred tau2matfreq(dlr, copy(Gτ))
    @inferred matfreq2tau(dlr, copy(Gn))

    # Copies must not alias the reference when checking for input mutation.
    a = [0.75 -0.25 0.125im; 0.5 0.25 -0.375]
    tensorGτ = a .* reshape(Gτ, 1, 1, :)
    tensorGn = a .* reshape(Gn, 1, 1, :)
    for constrained in (false, true)
        y, h = copy(Gτ), copy(Gn)
        rule = constrained ? weight : nothing
        @test maximum(abs, tau2matfreq(dlr, y; sumrule=rule) - Gn) < 1000 * tol
        @test y == Gτ
        @test maximum(abs, matfreq2tau(dlr, h; sumrule=rule) - Gτ) < 1000 * tol
        @test h == Gn

        Y, H = copy(tensorGτ), copy(tensorGn)
        rules = constrained ? weight .* a : nothing
        @test maximum(abs, tau2matfreq(dlr, Y; axis=3, sumrule=rules) - tensorGn) < 1000 * tol
        @test Y == tensorGτ
        @test maximum(abs, matfreq2tau(dlr, H; axis=3, sumrule=rules) - tensorGτ) < 1000 * tol
        @test H == tensorGn
    end

    # Each sample column has its own complex sum rule. Check both the
    # coefficients and the diagnostic (no cross-column comparisons).
    rules = weight .* a
    for (fit, data) in ((tau2dlr, tensorGτ), (matfreq2dlr, tensorGn))
        c = @test_logs fit(dlr, data; axis=3, sumrule=rules)
        @test dropdims(sum(c,dims=3),dims=3) ≈ rules atol=tol
    end
end

@testset "Least square fitting" begin
    Gτ = [6.0, 5.0, 7.0, 10.0]
    kernel = zeros(4, 2)
    kernel[:, 1] = [1.0, 1.0, 1.0, 1.0]
    kernel[:, 2] = [1.0, 2.0, 3.0, 4.0]
    dlrGrid = DLRGrid(β=10.0, isFermi=true)
    coeff = Lehmann._weightedLeastSqureFit(dlrGrid, Gτ, nothing, kernel, nothing)
    @test coeff ≈ [3.5, 1.4]
end

@testset "Functional DLR construction without stored tables" begin
    for symmetry in (:ph, :pha)
        g = DLRGrid(10., 1., 1e-6, true, symmetry; rebuild=true, algorithm=:functional)
        @test issorted(g.ω) && length(g.ω) == length(unique(g.ω)) > 1
        @test iszero(first(g.ω)) == (symmetry == :ph)
        @test length(g.ω) == length(g.τ) == length(g.n)
        @test g.ωn ≈ (2g.n .+ 1) .* π
    end
end

@testset "DLR io" begin
    mktempdir() do folder
        Euv, β, tol = 1.5, 110.0, 4.3e-8
        dlr = DLRGrid(Euv, β, tol, true; rebuild=true, folder=folder)
        @test count(name -> endswith(name, ".dlr"), readdir(folder)) == 1
        dlr_load = DLRGrid(Euv, β, tol, true; rebuild=false, folder=folder)
        @test dlr_load.τ ≈ dlr.τ
        @test dlr_load.n ≈ dlr.n
        @test dlr_load.ω ≈ dlr.ω
        @test dlr_load.ωn ≈ dlr.ωn
        @test dlr_load.Euv ≈ dlr.Euv
        @test dlr_load.β ≈ dlr.β
        @test dlr_load.rtol ≈ dlr.rtol
        @test dlr_load.Λ ≈ dlr.Λ
    end
end

@testset "JLD2 IO" begin
    mktempdir() do folder
        dlr = DLRGrid(isFermi=true, beta=10.0)
        path = joinpath(folder, "test.jld2")
        save(path, Dict("dlr" => dlr), compress=true)
        dlr_new = load(path)["dlr"]
        @test dlr.isFermi == dlr_new.isFermi
        @test dlr.Euv ≈ dlr_new.Euv
        @test dlr.β ≈ dlr_new.β
        @test dlr.τ ≈ dlr_new.τ
        @test dlr.n ≈ dlr_new.n
        @test dlr.ωn ≈ dlr_new.ωn
        @test dlr.symmetry == dlr_new.symmetry
    end
end
