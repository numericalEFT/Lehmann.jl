# One-dimensional simplex Lehmann representation

Use one `SLRBasis` to sample two-point functions at a physical inverse
temperature `β`. The dimensionless cutoff is `Λ = β * Euv`. The time samples
are the coefficients in a cardinal basis, so no intermediate vector of
ill-conditioned exponential weights is needed.

```julia
using Lehmann

β = 2.0
b = SLRBasis(10_000, 1e-6; β=β)
gτ = exp.(-5.88 .* b.τ ./ β)       # one unit-amplitude SLR pole
gf = tau2matfreq(b, gτ, b.mf)
gb = tau2matfreq(b, gτ, b.mb)
t = [0.0, β/3, β]
from_f = matfreq2tau(b, gf, t, b.mf)
from_b = matfreq2tau(b, gb, t, b.mb)
@assert maximum(abs, from_b - exp.(-5.88 .* t ./ β)) < 1e-6

# On the native time grid the shorter form uses a stored matrix.
recovered = matfreq2tau(b, gb, b.mb)
interpolated = tau2tau(b, gτ, t)
```

This example projects one test function onto two Fourier grids. Each physical
correlator has its own spectral weights and boundary conditions.

## Conventions

- `b.τ` runs from 0 to β, including the one-sided limits. `b.ω` contains the
  physical poles, including zero. Treat the basis and its vectors as read-only.
- **SLR uses the integer m in mπ/β.** Convert DLR indices n to `2 .* n .+ 1`
  for fermions and `2 .* n` for bosons. The forward integral uses a positive
  Fourier phase and includes β. Supply both signs for complex data.
- Input must be on `b.τ`, `b.mf` (odd) or `b.mb` (even, including zero).
  A constant in time has only a DC component on the Bose grid. Omitting this
  sample loses information. The fermion fit uses the paired nonzero poles.
- Use `axis` to transform one dimension of an array. Use floating-point
  vectors for time outputs and integer vectors for frequency outputs.
  `matfreq2matfreq(b, gf, m_out, b.mf)` uses the shared time coordinates.

## Repeated transforms

The constructor loads both directions for both statistics. For a different
output grid, the first matrix construction can be much more expensive.
Save the matrix for a loop. Each custom transform call would otherwise build
it again. Native matrices returned by `slr_matrix` share the basis storage.

```julia
m = collect(-199:2:199)
A = slr_matrix(b, b.τ, m)
F = A * hcat(gτ, 2gτ)
B = slr_matrix(b, b.mb, t)
G = B * gb
```

## Accuracy and scope

For t = τ/β and x = βω, the kernel is
`K(t,x) = exp(-t max(x,0) - (1-t) max(-x,0))`.
Its dimensionless Fourier coefficient is
`(K(0,x) - (-1)^m K(1,x)) / (x - iπm)`, with value one at m = x = 0.
The first moment of the high-frequency expansion therefore depends on the
two endpoint values and the frequency parity.

The constructor selects the lowest tabulated rank covering both requested
parameters. Check `b.Λ` and `b.atol` for the actual parameters. For example,
a request for Λ = 10000 and 1e-8 currently uses the Λ = 100000 table.
The 16 tables cover 0 < Λ ≤ 100000 and absolute tolerances ≥ 1e-12.
The table bounds refer to exact-arithmetic interpolation of one unit
exponential over the full time interval, from each of the three input grids.
They also bound absolute errors of Fourier coefficients divided by β. For
a spectral sum, multiply by the sum of absolute weights. The estimates do
not cover relative cancellation, measurement noise or floating-point error.

Native matrices are generated with 256-bit BigFloat arithmetic and rounded
once to ComplexF64. Custom maps use at least 256 BigFloat bits. When the caller has set a lower
process-wide precision, build these maps before starting other BigFloat work
on concurrent threads. The input grid is fixed. For noisy fits, constrained fits and
particle-hole reductions use the existing DLR interface.
