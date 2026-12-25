# Only the benchmark varies the shift and the number of retained rows.
module Unified3
using Lehmann
export FourierGrid

const indices = Lehmann._slr3_indices
const kernel = Lehmann._slr3_kernel
const columns = Lehmann._slr3_columns
const weight = Lehmann._slr3_gridweight
const coefficients = Lehmann._slr3_coefficients

function FourierGrid(b::SLR3Basis; shift=0.5, count=1600)
    b.order == 0 || throw(ArgumentError("use an SLR3Basis without prescribed jumps"))
    n = indices()
    count isa Integer && 2 <= count <= size(n,1) || throw(ArgumentError("invalid grid size"))
    return Lehmann._slr3grid(b.β,b.τ,b.gaps,b.T,b.dc,b.ff.timefits[1],n[1:count,:],shift)
end

end
