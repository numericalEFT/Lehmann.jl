using Lehmann

# One time order with τ₁ ≥ τ₂ ≥ τ₃ ≥ 0. The fourth time is fixed at zero.
# At this bandwidth 1e-8, 1e-10, 1e-12 and 1e-14 select all three grids.
g = SLRGrid(8., 2., 1e-8; npoint=4)
println(g)
T = eltype(g.τ)                            # Float128 for the two tightest tiers
gap = T[0., 2.2, 4.5, 0.3]
values = exp.(-g.τ * gap)
c = tau2dlr(g, values)                     # coefficients of the rows of g.ω
m = [0 0 0; 1 -1 1; 1 0 -1]
ordered = dlr2matfreq(g, c, m)              # labels in units of π/β
h = dlr2matfreq(g, c)                      # ordered integrals on g.ωn
d = matfreq2dlr(g, h)                      # h includes the factor β³
t = T[0.1, 0.7, 0.9, 0.3]
@assert length(c) == size(g.ω, 1)
@assert abs(dlr2tau(g, d, t) - exp(-sum(t .* gap))) < g.atol
@assert maximum(abs, matfreq2tau(g, h) - values) < g.atol
@assert maximum(abs, matfreq2matfreq(g, h, m) - ordered) < g.β^3 * g.atol / 6
println("maximum time error = ", maximum(abs, dlr2tau(g, d) - values))
