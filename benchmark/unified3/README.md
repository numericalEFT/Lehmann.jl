# One Fourier grid for three-point SLR

This experiment uses the existing 1720 time pairs and 1837 gap triples for
order 0, with β times the gap cutoff at most 1024.
`SLRGrid(Euv, β, rtol; npoint=3)` uses all 1600 auxiliary pairs. The
benchmark helper below varies the prefix length and shift for comparisons.

```julia
using Lehmann
include("benchmark/unified3/unified.jl")
using .Unified3

b = SLR3Basis(β=2.0)
p = FourierGrid(b; count=1520)
y = exp.(-b.τ[:,1] - 0.4 .* b.τ[:,2])
aux = tau2matfreq(p,y)
back = matfreq2tau(p,aux)
ff = matfreq2matfreq(p,aux,[1 -1; -3 1])
bb = matfreq2matfreq(p,aux,[0 0; -2 2])
@assert maximum(abs,back-y) < 5e-5

# For measurements directly on physical frequencies, use the same
# integer indices and the physical shift. Supply samples in pff.m order.
pff = FourierGrid(b; shift=1, count=1580)
pbb = FourierGrid(b; shift=0, count=1580)
@assert pff.n == pbb.n
physical = tau2matfreq(pff,y)
@assert maximum(abs,matfreq2tau(pff,physical)-y) < 5e-5
```

## Sampling conventions

A row n of [unified.csv](../../basis/slr3/unified.csv) selects a pair of frequencies
(2n + s)π/β. Each shift uses the same scalar s on both legs. The unshifted
integer pair (0,0) is first. The order of the remaining rows matters.

- The auxiliary grid uses s = 1/2. The same physical coordinates and
  factorization serve both statistics. Use it when evaluating transforms
  from times or when auxiliary coefficients can be supplied.
- Physical FFB uses s = 1 and BBB uses s = 0. The index table is shared,
  while the input values and the two inverse factorizations differ.
  Samples at one shift cannot be relabeled as another shift.
- The default count is 1600. The compact tests use the first 1520
  auxiliary pairs or the first 1580 physical pairs. These are empirical
  choices. Sample counts include every supplied value, with no
  conjugation assumption and no implicit copies.

The selection uses pivoted QR on 9361 candidates at the intermediate
shift. The real and imaginary parts of the ordered Fourier kernel are
concatenated. Each column for gaps g is scaled by ∏(1+gᵢ)^0.2. The
selection uses row weights w^0.62, where w is the product of a large
frequency and the smallest of the three leg magnitudes, floored at one
as specified in `weight`. The fit uses w^0.5 and a relative singular
value cutoff of 1e-10. The weights were selected experimentally.
The stored table defines the rule, as pivot sequences can vary with BLAS.

Let D be the Fourier integral of the upper triangle and let a,b be
independent complex coefficient vectors. Time reflection gives the
lower triangle kernel η conj(D), where η = exp(2πi s). Hence

    D a + η conj(D) b = Re(D) (a+ηb) + Im(D) i(a−ηb).

This identity lets one real matrix solve both time orders without
requiring opposite pairs of indices. The BBB constant is recovered from
its single DC observation after fitting the nonzero frequencies.

The Fourier series at any fixed s is an orthonormal basis on the unit
square by multiplication by a unit phase. Parseval thus transfers an
L² time error to the full ℓ² coefficient error, after dividing physical
Fourier values by β². Finite sampling accuracy still depends on the
inverse. In the scans the errors are absolute, per unit spectral column.
The observed maxima do not certify continuous gap or pointwise bounds.

## Reproduction

Run from the Lehmann.jl root with Julia 1.11.5 and the project dependencies.
The generator is optional. The tests use the stored table.

```sh
julia --project=. benchmark/unified3/check.jl
julia --project=. benchmark/unified3/scan.jl --compact
julia --project=. benchmark/unified3/scan.jl --compact --stress
julia --project=. benchmark/unified3/scan.jl
julia --project=. benchmark/unified3/scan.jl --stress
julia --project=. benchmark/unified3/scan.jl --short
julia --project=. benchmark/unified3/sweep.jl
julia --project=. benchmark/unified3/generate.jl /tmp/unified3-grid.csv
```

The main scan uses 4447 energy triples, with 17787 quadrature points per
triangle and 303 extra one-sided edge checks. The stress scan uses 4299
columns including random, near-degenerate and large gaps. A single QR of
the weighted truth and dictionary preserves the discrete integration norm.
The inverse uses exact frequency inputs. The auxiliary round trip is a
separate test using frequencies computed from time samples.
The 1550-point control (`--short`) deliberately includes a failing BBB case.
The sweep uses 1603 columns and varying prefixes. Neither test searches
for a globally minimal number of samples.
