# julia --project=. benchmark/unified3/generate.jl /tmp/grid.csv
using Lehmann, LinearAlgebra, DelimitedFiles
include("unified.jl")

function candidates()
    y = [0]
    for d in 0:10
        a = 2^d
        append!(y,unique([round(Int,a+(a-1)*0.5*(1-cospi((i+0.5)/4))) for i in 0:3]))
    end
    pts = unique([(k,l) for a in y for b in y for (k,l) in ((a,b),(a+b,-a),(a,-a-b))
                  if k>0 || (k==0 && l>0)])
    p = reduce(vcat,[collect(t)' for t in pts])
    return [p; -p; 0 0]
end

function generate(path)
    g = Lehmann._slr3_read("gaps")
    n = candidates()
    # No test spectra or separate FFB/BBB selections are used here.
    H = Unified3.kernel(n,g,0.5) .* transpose(Unified3.columns(g)) .* Unified3.weight(n,0.5).^0.62
    perm = qr!(permutedims([real(H) imag(H)]),Val(true)).p
    dc = findfirst(i->iszero(n[i,1]) && iszero(n[i,2]),perm)
    pushfirst!(perm,splice!(perm,dc))
    open(path,"w") do io
        println(io,"n1,n2")
        writedlm(io,n[perm[1:1600],:],',')
    end
end

length(ARGS) == 1 || error("provide an output file")
BLAS.set_num_threads(4)
generate(only(ARGS))
