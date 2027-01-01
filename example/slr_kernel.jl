using Lehmann, LinearAlgebra

# One time order, with physical units. Euv bounds the largest gap after shifting.
b = SLRKernelBasis(512.0, 2.0, 1e-8; npoint=4)
gaps = [512.0, 512.0, 214.45162790275685, 0.0]
Δτ = [0.002, 0.004, 0.024, 1.970]  # successive intervals around the thermal circle
c = slr_coefficients(b, gaps)
value = dlr2tau(b, c, Δτ)
@assert abs(value - exp(-dot(gaps, Δτ))) < b.atol
@assert b isa SLREllipticBasis && size(b.ω) == (41107,4)
@assert b(Δτ) ≈ exp.(-(b.ω * Δτ))
println(b)
println("one column  ", value, "   absolute error  ", abs(value-exp(-dot(gaps,Δτ))))

# A sum of spectral lines, including complex weights and a repeated minimum.
G = [gaps'; 0.0 0.0 5.0 0.3]
w = [0.3, -0.4im]
T = [Δτ'; 0.0 0.2 0.0 1.8]
C = slr_coefficients(b, G, w)
values = dlr2tau(b, C, T)
@assert maximum(abs.(values - exp.(-(T*G'))*w)) <= b.atol*sum(abs,w)
println("sum of two columns  ", values)

# The smaller anchored basis uses the same calls. Re-encode the original lines.
ba = SLRAnchoredBasis(512.0, 2.0, 1e-8; npoint=4)
ca = slr_coefficients(ba, G, w)
@assert (ba.Euv, ba.β, ba.Λ, ba.atol, ba.npoint) == (b.Euv, b.β, b.Λ, b.atol, b.npoint)
@assert length(ba) == 21381 && count(!iszero,slr_coefficients(ba,gaps)) <= 6122
@assert maximum(abs.(dlr2tau(ba,ca,T) - exp.(-(T*G'))*w)) < ba.atol*sum(abs,w)
println(ba)

# At the two finest tolerances keep the returned precision throughout.
for Basis in (SLRKernelBasis, SLRAnchoredBasis)
    fine = Basis(512.0, 2.0, 1e-14; npoint=4)
    cf = slr_coefficients(fine, gaps)
    @assert eltype(cf) === eltype(fine)
    exact = exp(-dot(eltype(fine).(gaps), eltype(fine).(Δτ)))
    @assert abs(dlr2tau(fine,cf,Δτ) - exact) < fine.atol
    println(fine)
end
