# Four-point time-ordered trace for a two-site Hubbard model.
# Run julia --project=. benchmark/slr4_dimer.jl
using Lehmann, LinearAlgebra, FastGaussQuadrature
BLAS.set_num_threads(4)

function dimer4()
    c = [zeros(16,16) for j in 1:4]
    for j in 1:4, s in 0:15
        bit = 1 << (j-1)
        iszero(s & bit) && continue
        c[j][s-bit+1,s+1] = (-1)^count_ones(s & (bit-1))
    end
    a,b,d,e = [f'*f for f in c]
    H = -sum(c[j]'*c[j+2]+c[j+2]'*c[j] for j in 1:2)
    H += 4*(a*b+d*e) - 1.8*(a+b+d+e) + 0.35*(a+b-d-e) + 0.13*(a-b+d-e)
    E,V = eigen(Symmetric(H))
    E = 10 .* (E .- minimum(E)) ./ (maximum(E)-minimum(E))
    ops = [V'*op*V for op in (c[1],c[1]',c[2],c[2]')]
    Z = sum(exp.(-E))
    function trace4(t)
        i,j,k = sortperm(t,rev=true)
        s,u,v = t[i],t[j],t[k]
        sign = (i,j,k) in ((1,2,3),(2,3,1),(3,1,2)) ? 1 : -1
        block(x,l) = exp.(-x .* E) .* ops[l]
        return sign*tr(block(1-s,i)*block(s-u,j)*block(u-v,k)*block(v,4))/Z
    end
    return trace4
end

function compare4()
    value = dimer4()
    g = SLRGrid(10,1.,1e-8; npoint=4)
    y = value.(eachrow(g.τ))
    F = tau2matfreq(g,y)
    m = [1 -1 3]
    # Independent Duffy quadrature of the full physical Fourier integral.
    z,w = gausslegendre(16)
    nodes = collect(zip((z .+ 1)./2,w./2))
    rows = reduce(vcat,[[s s*u s*u*v a*b*c*s^2*u] for (s,a) in nodes
                        for (u,b) in nodes for (v,c) in nodes])
    t = reduce(vcat,[rows[:,[i,j,6-i-j]] for i in 1:3 for j in 1:3 if i!=j])
    weights = repeat(rows[:,4],6)
    exact = value.(eachrow(t))
    ref = dot(weights,exact .* cispi.(t*vec(m)))
    direct = only(tau2matfreq(g,y,m))
    via_aux = only(matfreq2matfreq(g,F,m))
    l2 = sqrt(dot(weights,abs2.(matfreq2tau(g,F,t)-exact)))
    @show ref abs(direct-ref) abs(via_aux-ref) l2
    @assert maximum((abs(direct-ref),abs(via_aux-ref),l2)) < g.atol
end

compare4()
