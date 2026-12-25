# Inverse-only prefix comparison on a smaller set, enriched near the UV edge.
include("scan.jl")
BLAS.set_num_threads(4)
function sweep()
    a = [0.,.1,1.,5.88,9.,13.,67.,128.,450.,521.,580.,620.,640.,650.,675.,725.,800.,850.,925.,1024.]
    extra = [circshift([0. v w],(0,j)) for v in a for w in a for j in 0:2]
    u = unique([gaps3(12); reduce(vcat,extra)],dims=1)
    b = SLR3Basis()
    A,B,_,_ = geometry(b.gaps,u)
    println("columns,pairs,shift,rank,inverse_L2,a,b,c")
    for (s,sizes) in ((0.5,[1440,1480,1500,1520,1540,1550]),
                      (0,[1560,1570,1580,1590,1600]),(1,[1550,1560,1570,1580,1590]))
        for n in sizes
            p = FourierGrid(b;shift=s,count=n)
            y = Unified3.kernel(p.n,u,s)
            c,d = Unified3.coefficients(p,y)
            e = vec(sum(abs2,A*real(c)-B,dims=1))
            for v in (imag(c),real(d),imag(d))
                e .+= vec(sum(abs2,A*v,dims=1))
            end
            i = argmax(e)
            println(join((size(u,1),n,s,length(p.fit.σ),sqrt(e[i]),u[i,:]...),","))
            flush(stdout)
        end
    end
end
sweep()
