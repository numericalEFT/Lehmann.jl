# Standalone integration test for compressed files on released Julia.
using Lehmann, Test
using JLD2, CodecZlib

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
