# Run with julia --project=. basis/slr/build.jl from the package root.
using Lehmann
function writeblock(io, A)
    write(io, htol.(reinterpret(UInt64, A)))
end
setprecision(256) do
    for (L, r, _) in Lehmann._slr_tables()
        g = Lehmann._slr_nodes(L, r)
        h = r ÷ 2
        t = BigFloat.(g.t[1:h+1])
        open(joinpath(@__DIR__, "$(L)_$(r).bin"), "w") do io
            for m in (g.mf, g.mb)
                u = m[h+1:end]
                F = Lehmann._slr_from_time(g, u)
                T = Lehmann._slr_to_time(g, m, t)
                writeblock(io, F[:, 1:h+1])
                writeblock(io, T[:, end-h+1:end])
            end
        end
        println("Generated ", L, "_", r)
        flush(stdout)
    end
end
