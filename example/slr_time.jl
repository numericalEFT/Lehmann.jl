using Lehmann

# The four columns are successive physical intervals in one time ordering.
function time_example(Euv, β, tol)
    g = SLRGrid(Euv, β, tol; npoint=4, domain=:time)
    T = eltype(g.τ)
    gaps = T(Euv) .* T[1, 1/16, 1/4, 0]
    y = exp.(-g.τ * gaps)
    # Inject a bounded correlated perturbation without converting to Float64.
    y .+= T(g.atol) / 1100
    x = T[1, 3, 0, 4] .* (T(β)/8)
    result = tau2tau(g,y,x)
    err = abs(result - exp(-sum(gaps .* x)))
    @assert err < g.atol
    println(g, " / ", T, " / absolute error ", Float64(err))
end

time_example(512., 2., 1e-8)
time_example(20., 2., 1e-11)  # rounds to Λ=64, atol=1e-12
