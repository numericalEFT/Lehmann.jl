# Simplex Lehmann representations

## Choosing the grid

The high-precision tiers below normally use `Quadmath.Float128`.
On 32-bit Linux x86 with Julia 1.15 or newer, Quadmath 0.5 can crash
during integer conversion. There the same algorithms use `BigFloat`.
On Windows, only the high-precision `SLRAnchoredBasis` uses `BigFloat`
because Quadmath disables fused multiply-add on that platform.
Keep at least 113 bits of MPFR precision throughout construction and
evaluation on these paths. Use `eltype(b)` for basis coefficients and
`eltype(g.τ)` for samples. The fallback uses more memory.

| Starting data | Constructor | Available operations |
|---|---|---|
| Physical gaps and spectral weights | `SLRKernelBasis(Euv, β, atol; npoint=4)` | Default Elliptic EXP with explicit real poles, `dlr2tau` and `dlr2matfreq` |
| Physical gaps and a smaller coefficient vector | `SLRAnchoredBasis(Euv, β, atol; npoint=4)` | Evaluate products with exact zeros at the anchor |
| Known spectral coefficients | `SLRGrid(β, atol; npoint=2)` | Read `g.ω`, evaluate at specified times or physical frequency labels |
| Physical FFB or FFFF frequency samples | `SLRChannelBasis(β; npoint, crossing=:exact)` | Fit once and query multiple frequency charts |
| Time, real poles or ordered integrals for one four-point order | `SLRGrid(Euv, β, atol; npoint=4)` | Full EXP, both directions on one ordered simplex |
| Direct time samples on one four-point order | `SLRGrid(Euv, β, atol; npoint=4, domain=:time)` | `tau2tau` at arbitrary ordered intervals |
| Time or Fourier samples | `SLRGrid(Euv, β, rtol; npoint=2)` | Use the finite-band time and Fourier grids in both directions |

### Full EXP on one four-point order

The default four-point grid uses **one ordered simplex**. Existing code
that passes the three absolute times of **all six orders** or shifted
auxiliary frequencies must now specify `domain=:both`.

For a single order, fix the fourth time at zero and choose
`β ≥ t₁ ≥ t₂ ≥ t₃ ≥ 0`. Each row of `g.τ` holds the physical intervals
`(β-t₁, t₁-t₂, t₂-t₃, t₃)`. Equal times use the limit on this order.
Each row of `g.ω` holds four physical gaps. One coefficient multiplies
one exponential `exp(-sum(Δτ .* ω))`. No frequency or time fitting is
needed to use a coefficient vector already written in these poles.

```julia
using Lehmann
g = SLRGrid(8., 2., 1e-8; npoint=4)
y = exp.(-g.τ * [0., 2.2, 4.5, 0.3])
c = tau2dlr(g, y)
h = dlr2matfreq(g, c)
d = matfreq2dlr(g, h)
@assert maximum(abs, dlr2tau(g, d) - y) < 1e-8
ordered = tau2matfreq(g, y, [1 -1 1; 0 0 0; 0 -1 1])
```

Each row of `g.m` gives three even integer labels, including signs,
in decreasing time order. The associated frequencies are
`g.ωn = (π/β) .* g.m` and `g.m = 2g.n`. The default inverse requires the
integral over this one simplex with phase
`exp(iπ(m₁t₁+m₂t₂+m₃t₃)/β)`, including the physical factor `β³`.
A full correlator sampled on the same Matsubara grid combines six
integrals. Feeding that sum to this inverse gives the wrong problem.
For full physical output, evaluate each time order with the corresponding
permutation of the external labels, include any exchange signs and sum.
Output labels can be even, odd or mixed. Contact distributions require
separate treatment.

Use `tau2dlr(g, y)` or `matfreq2dlr(g, h)` for one vector or multiple
right-hand sides in columns. Use a single coefficient vector for evaluation.
`dlr2tau` and `dlr2matfreq` default to the complete output grid. The
optional third argument selects a single query vector or a matrix of rows.
`tau2tau`, `tau2matfreq`, `matfreq2tau` and `matfreq2matfreq` compose these
operations. Use `slr_coefficients(g, gaps, weights)` for a physical line list
on this same grid. It samples the signal and applies the time fit.
With known spectral data, the independent `SLRKernelBasis` constructor
retains its larger pointwise-certified direct encoder. Its coefficients
have a different length and ordering.

At 1e-8 and 1e-10, for a small user-supplied measurement matrix, `matfreq2dlr(g, h, m; alpha,
weights)` uses a dense regularized fit with integer labels. The entries of
`weights` multiply residuals, with the sorted vertex-gap product below as
the default. The custom ridge defaults to 1e-9. The dense kernel is limited
to 2^25 entries. Both rank and noise sensitivity depend on those input
labels. Passing exactly `g.m` without keywords uses the automatic solver.

#### Compressed single-order grids

The target is rounded down to the nearest supported tolerance, with
1e-8 used for looser requests. The design band rounds up. Unsupported
pairs raise an error. Check `g.Λ` and `g.atol`. Physical input gaps must
lie in [0, `g.Euv`]. Numerical poles may extend to `g.Λ/g.β`.

| Target | Design β Euv | Time rows | Real poles | Matsubara triples |
|---:|---:|---:|---:|---:|
| 1e-8 | 16 | 1,551 | 1,535 | 1,835 |
| 1e-8 | 32 | 2,936 | 2,477 | 2,965 |
| 1e-8 | 64 | 5,410 | 5,381 | 6,449 |
| 1e-8 | 128 | 10,054 | 9,965 | 11,947 |
| 1e-8 | 256 | 16,514 | 14,737 | 17,673 |
| 1e-8 | 512 | 25,780 | 23,185 | 27,817 |
| 1e-8 | 1024 | 29,684 | 28,411 | 34,083 |
| 1e-8 | 2048 | 45,216 | 41,107 | 49,327 |
| 1e-10 | 16 | 2,315 | 1,969 | 2,353 |
| 1e-10 | 32 | 4,492 | 3,743 | 4,481 |
| 1e-10 | 64 | 8,469 | 7,439 | 8,923 |
| 1e-10 | 128 | 15,427 | 14,737 | 17,673 |
| 1e-10 | 256 | 26,544 | 25,709 | 30,841 |
| 1e-10 | 512 | 42,542 | 41,107 | 46,851 |
| 1e-12 | 16 | 4,200 | 3,743 | 4,457 |
| 1e-12 | 32 | 7,873 | 7,439 | 8,899 |
| 1e-12 | 64 | 15,746 | 14,737 | 17,637 |
| 1e-12 | 128 | 28,840 | 28,411 | 33,215 |
| 1e-14 | 16 | 5,842 | 5,381 | 6,451 |
| 1e-14 | 32 | 10,988 | 9,965 | 11,949 |

Each design uses at most `ceil(1.2 * size(g.ω,1))` samples of either kind.
This describes the stored designs. It gives no general rank bound.

**Migrating saved samples.** Keep coordinates alongside your data.
All earlier single-order EXP frequency grids have changed. Match rows
by the full signed label tuple `g.m[i,:]` at the same β and time order.
At 1e-10, the pole dictionary has changed too. Refit the coefficients
from samples. At Λ = 2048 the new time layout reuses 44,279 of the old
rows and adds 937 mirror rows. Measure the missing rows before fitting.
The independent `domain=:time` layout remains unchanged.

The time and frequency fits build independent, cached QR factorizations
on first use. Reuse the grid object and treat its coordinates as read-only.
Large designs need several GiB for both factors and temporary storage.
Synthesis from known coefficients skips both factorizations.

**Mixed precision.** For 1e-12 and 1e-14 use the grid's element type
when generating and storing samples. The inverse requires the default
frequency labels and regularization. Forward evaluation still accepts
arbitrary integer labels. The two high-precision tiers use a binary64
factorization as a preconditioner, two-component kernel sums and Float128
residuals. At Λ = 128 and 1e-12 a full frequency evaluation or fit caches
about 716 MB of additional kernel data. Converting an already rounded
ComplexF64 sample to a wider type cannot recover the discarded digits.

```julia
g = SLRGrid(8., 2., 1e-12; npoint=4)
T = eltype(g.τ)
y = exp.(-g.τ * T[0, 2, 4, 8])
h = tau2matfreq(g, y)
@assert eltype(h) == Complex{T}
@assert maximum(abs, matfreq2tau(g, h) - y) < g.atol
```

#### Accuracy and noise model

The empirical pointwise absolute error target is `g.atol` per order
for a real or complex spectral measure of total variation at most one
after subtracting the minimum gap and absorbing its Boltzmann weight.
Set `σ = g.atol / 1000`. The time tests allow an error of σ per observation.
The Matsubara tests allow correlated errors bounded by
`σ / prod(hypot.(1, π .* m))` **after dividing by β³**. This assumption
is stronger than a flat absolute bound. The tests cover finite sets of
gaps and times. They give no uniform guarantee for the fitted EXP model,
its amplitudes, or a chain of transformations.

The 1e-8 and 1e-10 fits minimize the weighted squared data residual
plus `alpha^2 * sum(abs2, c)`. The ridge depends on the grid. Time rows
have unit weight. For a frequency row sort `q = [0; cumsum(m)]` and
use `prod(hypot.(1, π .* diff(q)))` as the base weight. The 1e-8 designs
at Λ ≥ 64 and all 1e-10 designs raise this weight to the power 1.2.
The noise budget above always uses the physical labels in their original
order. Flat absolute errors at large frequencies can exceed the target
by many orders of magnitude.

Permuting vertex labels splits the frequency problem into five real
blocks. The rotation of each opposite-frequency pair preserves complex
data. The time fit completes pair-swap orbits algebraically and eliminates
unmeasured rows. At 1e-12 and 1e-14, the time fit uses residual corrections
and the frequency fit uses preconditioned conjugate gradients. Finite
iterations can depend on the right-hand side. The linear noise-gain tests
for the direct solvers therefore do not transfer to the iterative tiers.

If coefficients are already available, evaluate new queries directly.
Each extra direct frequency fit attenuates a singular direction of the
weighted matrix by `s^2 / (s^2 + alpha^2)`. Even exact samples can lose
information along poorly resolved directions through repeated fits.

### Direct four-point time measurements

Select `domain=:time` to interpolate one time order from direct measurements.
Choose a positive β Euv up to 16384 and an absolute tolerance of 1e-14
or larger. The constructor rounds bandwidth up and tolerance down to the
same 11 × 6 parameter grid as the finite-band spectral bases. Inspect
`g.Λ`, `g.atol`, `length(g)` and `eltype(g.τ)` before sampling.

```julia
using Lehmann
g = SLRGrid(512., 2., 1e-8; npoint=4, domain=:time)
@assert size(g.τ) == (29684,4)
# Replace the synthetic data with one measurement per row.
values = exp.(-g.τ * [512., 16., 244., 0.])
center = tau2tau(g, values, fill(0.5,4))
points = tau2tau(g, values, [0. 0. 0. 2.; 0.5 0.5 0.5 0.5])
@assert abs(points[1]-1) < 1e-8
```

Each row contains **four nonnegative intervals** around the thermal circle,
including the last interval. They sum to β. Use the same order for inputs and
queries, including one-sided values at coincident times. A vector query gives
one value and a matrix gives one per row. The sample vector can be real or
complex. Reuse the grid across components. A different table requires new
measurements at its own coordinates.

### Measurements per time order

| Λ | 1e-4 | 1e-6 | 1e-8 | 1e-10 | 1e-12 | 1e-14 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 506 | 986 | 1,551 | 2,315 | 4,200 | 5,842 |
| 32 | 900 | 1,820 | 2,936 | 4,492 | 7,873 | 10,988 |
| 64 | 1,630 | 3,195 | 5,410 | 8,469 | 15,746 | 20,932 |
| 128 | 2,736 | 5,637 | 10,054 | 15,427 | 28,840 | 39,280 |
| 256 | 4,354 | 9,424 | 16,514 | 26,544 | 48,024 | 68,416 |
| 512 | 6,476 | 14,458 | 25,780 | 42,542 | 77,345 | 112,272 |
| 1024 | 9,235 | 20,782 | 29,684 | 66,742 | 116,579 | 165,395 |
| 2048 | 18,107 | 38,586 | 69,851 | 110,234 | 163,539 | 236,192 |
| 4096 | 24,779 | 54,777 | 98,244 | 153,752 | 228,546 | 326,466 |
| 8192 | 32,679 | 69,590 | 123,818 | 202,567 | 309,367 | 438,836 |
| 16384 | 40,230 | 86,445 | 158,860 | 265,331 | 405,996 | 594,660 |

The 28 entries with Λ ≤ 1024 and atol ≥ 1e-10 use compact sparse
tables. The other 38 reuse one-dimensional projection matrices across
slices. A projection recovers a finer virtual grid in the Jacobi
coordinate from physical samples. Only rows of `g.τ` require measurements.
Both implementations give sufficient counts for the specified noise
budget. A smaller grid may also meet that budget.

**Migration.** This update changes the nodes for Λ > 1024 or atol ≤ 1e-10.
The 21 smaller grids stay unchanged, including the 29,684-point grid.
If you use a previous 28,963-point grid, it also needs resampling.
Save the sample coordinates with the values and compare to `g.τ`
before reuse.

### Accuracy for direct time measurements

Assume a shifted spectrum supported in [0, Euv] with total variation
at most one. Allow an absolute complex error at most `g.atol / 1000`
in each reading, including positioning and input conversion. Errors
can be correlated. Under the arithmetic assumptions in the repository's
`basis/slr_time/README.md`,
the pointwise error including interpolation and query rounding stays
below `g.atol`. At Λ = 1024 and atol = 1e-8 the bound is 8.498e-9
for noise 1e-11, or 9.702e-9 for noise 1.5e-11. At the same bandwidth
the following bounds use the standard noise allowance. The upper bounds
include evaluation roundoff and apply to the whole ordered simplex.

| atol | Maximum input error per reading | Upper bound on output error | Sample type |
|---:|---:|---:|---|
| 1e-10 | 1e-13 | 9.800e-11 | Float64 |
| 1e-12 | 1e-15 | 4.314e-13 | Float128 |
| 1e-14 | 1e-17 | 5.493e-15 | Float128 |

The output uses the real precision of `g.τ`. At 1e-12 and 1e-14 use
`T = eltype(g.τ)` for samples and queries, and `Complex{T}` for complex
data. Converting low-precision inputs afterward cannot recover lost
digits. A matrix with four columns and 594,660 Float128 rows takes
about 36.3 MiB before sample storage. Reuse the grid across calls.

The elliptic real-energy nodes remain available via
`SLRKernelBasis(Euv, β, atol; npoint=4).ω`. The two grids can be used
together. For example, sample a single elliptic mode in time and recover it
at the center of the simplex.

```julia
using Lehmann
b = SLRKernelBasis(512., 2., 1e-8; npoint=4)
g = SLRGrid(512., 2., 1e-8; npoint=4, domain=:time)
gap = b.ω[923, :]
samples = exp.(-g.τ * gap)
t = fill(0.5, 4)
@assert abs(tau2tau(g, samples, t) - exp(-sum(t .* gap))) < 1e-8
```

This recovers a time value. A single set of 29,684 measurements cannot
uniquely determine 41,107 unrestricted elliptic coefficients. With known
coefficients, evaluate them directly with `dlr2tau`.

For the default ordered time and Matsubara transforms use `domain=:exp`.
The earlier six-order Fourier option uses `domain=:both`. That
grid takes three time coordinates per row across six orders, supports
β Euv up to 32, and has an empirical L² target. It uses a different input
layout. Known spectral lines can be evaluated directly with the bases below.

### Choosing a basis for known gaps

`SLRKernelBasis` is an alias for `SLREllipticBasis` (Elliptic EXP).
Use `SLRAnchoredBasis` explicitly for the anchored product basis, including
any coefficients saved with the earlier anchored default. Both take the same physical inputs and
support 2, 3 and 4 insertions. Keep the coefficient vector with the basis
that produced it. To switch, re-encode the original spectral lines.
Neither constructor fits time or Matsubara samples.

The same choices of bandwidth and accuracy apply to both constructors.
Use `b.Euv`, `b.β`, `b.npoint`, `b.Λ`, `b.atol` and `length(b)` with either basis.
The dimensionless bandwidth is `b.β * b.Euv`. The design band `b.Λ` rounds
this product up to the next available power of two from 16 through 16384.
The product of the stored Float64 inputs is checked before rounding, even
when a slight overshoot rounds to the boundary in Float64 arithmetic.
The selected `b.atol` rounds down to 1e-4, 1e-6, 1e-8, 1e-10, 1e-12 or 1e-14.
For example, a request of 1e-11 selects 1e-12. The first four tiers use
Float64. The last two use Quadmath.Float128 for the basis, coefficients and
evaluation. This costs more time and doubles storage per real entry.
Use `eltype(b)` to inspect the working type, including when preallocating.
Keep the returned precision when evaluating. Real and complex weights are supported.
Both reject larger bandwidths and stricter tolerances. Only gaps from
zero to the requested `Euv` are valid, including when the table is wider.

For an old EXP sum, prefer the original gap rows and spectral weights.
If only the old physical pole rows and coefficients remain, pass those to
`slr_coefficients(b, G, w)`. The additional approximation error is bounded
by `b.atol * sum(abs, w)` before rounding. Large cancelling coefficients
can make this bound loose. The new coefficients use a different basis.
Rebuild cached vectors after a change in the selected band or mode list.

| At β Euv = 1024 and atol = 1e-8, per time order | Two points | Three points | Four points |
|---|---:|---:|---:|
| Anchored product | 63 | 1522 | 21381 |
| Elliptic EXP | 69 | 1786 | 41107 |

| At β Euv = 1024, per time order | Two points | Three points | Four points |
|---|---:|---:|---:|
| Elliptic EXP, 1e-12 | 107 | 4294 | 153197 |
| Anchored product, 1e-12 | 89 | 3118 | 63147 |
| Elliptic EXP, 1e-14 | 119 | 5311 | 210719 |
| Anchored product, 1e-14 | 93 | 3949 | 92605 |

### Anchored product basis

The anchor is zero. Every nonconstant univariate factor vanishes there.
A zero gap or time interval therefore selects only the constant on that
axis.

On one ordered simplex, let `Δτ` be all successive intervals around the
thermal circle, including the wrap-around interval. The entries are
nonnegative and sum to `β`. A unit column is `exp(-dot(gaps, Δτ))`.
Subtract the smallest energy from every entry of each energy tuple.
Absorb the factor `exp(-β * minimum(energies))`, operator matrix elements
and exchange signs into its spectral weight. The largest shifted energy
must be at most `Euv`.

```julia
using Lehmann

b = SLRAnchoredBasis(512.0, 2.0, 1e-8; npoint=4)
u = [512.0, 512.0, 214.45162790275685, 0.0]
Δτ = [0.002, 0.004, 0.024, 1.970]
c = slr_coefficients(b, u)
@assert length(b) == 21381
@assert abs(dlr2tau(b, c, Δτ) - exp(-sum(u .* Δτ))) < b.atol
```

`b(Δτ)` returns the time basis vector. For a sum, pass the gap rows
and their real or complex weights to `slr_coefficients(b, G, w)`.
Then call `dlr2tau(b, c, T)` with one row of intervals per query.
Coincident times use the one-sided limit of the chosen order.
The time ordering fixes which energy goes with which interval.
Keep each order separate.

Within each band, the anchored mode sets are nested separately within
the four Float64 tiers and within the two Float128 tiers. Switching
precision changes the underlying functions. The following counts use 1e-8.

| Band | Two points | Three points | Four points |
|---:|---:|---:|---:|
| 16 | 25 | 286 | 2175 |
| 32 | 31 | 418 | 3625 |
| 64 | 37 | 589 | 5737 |
| 128 | 43 | 793 | 8543 |
| 256 | 51 | 1015 | 12103 |
| 512 | 55 | 1264 | 16489 |
| 1024 | 63 | 1522 | 21381 |
| 2048 | 71 | 1930 | 28553 |
| 4096 | 77 | 2290 | 36483 |
| 8192 | 85 | 2698 | 45743 |
| 16384 | 95 | 3175 | 56615 |

The pointwise absolute error budget applies to one unit column on the
whole closed simplex. It includes table conversion and binary64 or binary128
evaluation under round-to-nearest, gradual underflow, correctly rounded FMA and
the built-in pairwise reduction. Treat labels and tables as read-only.
For mixtures the approximation error scales with `sum(abs,w)`, with
additional floating-point error from accumulating and evaluating the sum.
Each mode is a product of tabulated univariate functions. Counts measure
the size of a coefficient vector. Use the finite-band `SLRGrid` transforms
below when starting from sampled data or requesting a Fourier transform.

### Elliptic EXP

Each mode is a single exponential. The rows of `b.ω` are physical,
nonnegative gap tuples, including for two points. The same time interval
convention and spectral weights as above apply.

```julia
using Lehmann

b = SLRKernelBasis(512.0, 2.0, 1e-8; npoint=4)
u = [512.0, 512.0, 214.45162790275685, 0.0]
Δτ = [0.002, 0.004, 0.024, 1.970]
c = slr_coefficients(b, u)
@assert size(b.ω) == (41107, 4)
@assert b(Δτ) ≈ exp.(-(b.ω * Δτ))
@assert abs(dlr2tau(b, c, Δτ) - exp(-sum(u .* Δτ))) < b.atol
```

Nodes are rescaled to the requested `Euv`. The pointwise bound for each
unit column assumes exact arithmetic. Both evaluation precisions are tested
numerically. The two finest tiers have an additional rounding budget under
the arithmetic and elementary-function assumptions in the research archive.
The error of a mixture scales with the sum of absolute
spectral weights, before rounding.

### Fourier integrals of Elliptic EXP

With coefficients for **one ordered simplex**, use `dlr2matfreq` for
2, 3 or 4 insertions. The frequency labels are integers in units of π/β,
ordered by decreasing physical time. For four points the gaps are
`[β-τ₁, τ₁-τ₂, τ₂-τ₃, τ₃]`. Use the positive Fourier phase. The
integral includes the factor β^(npoint-1). Zero and repeated partial
sums are allowed. The implementation evaluates divided differences
of the exponential with their confluent limits.

```julia
using Lehmann
b = SLRKernelBasis(512., 2., 1e-8; npoint=4)
c = slr_coefficients(b, [0., 17., 50., 2.])
m = [1 -1 1; 0 2 -2; 0 0 0]
single_order = dlr2matfreq(b, c, m)
@assert length(single_order) == 3
@assert single_order[1] == dlr2matfreq(b, c, [1,-1,1])
```

Use a matrix for multiple frequency rows. For two points a vector of
labels gives multiple outputs. A scalar label gives a single output.
For three and four points a vector of labels gives a single output.

For a full transform, permute the labels together with the time order
and sum over orders. Include exchange signs once. If the time error on
each order is at most η, the exact integral error divided by β^d, where
d = npoint - 1, is at most η/d! for one order and η for the full sum.
The same single-order estimate applies with η equal to the sum of
absolute coefficient perturbations since each mode has magnitude at
most one. These statements concern exact integration of the stored
expansion. Input generation and floating-point roundoff require
additional allowances.

This method takes known spectral coefficients. The sampled transform
on `domain=:both` has its own range and error metric. A uniform error
per physical frequency can be strongly amplified by the inverse.
In particular, `domain=:time` is a direct time grid and does not supply
a stable inverse from noisy frequency samples.

### Real-frequency basis without a cutoff

Omitting the cutoff selects the same dimensionless gaps at every β.
The physical poles or gaps in `g.ω` scale as 1/β. The constructor selects
the coarsest tabulated tolerance at least as accurate as requested.
For example, a request for 2e-5 selects the 1e-6 table.

| Absolute target | Two-point poles | Three-point triples | Four-point quadruples |
|---:|---:|---:|---:|
| 1e-4 | 63 | 835 | 6211 |
| 1e-6 | 123 | 3055 | 38371 |
| 1e-8 | 195 | 7771 | 147365 |

Each count is the number of spectral coefficients **per time order**.
The tolerance bounds the best approximation of any unit spectral column
on one ordered simplex in dimensionless absolute L², in exact arithmetic.
Errors for a spectral mixture scale with total variation. The bound does
not cover floating-point cancellation, individual point values or recovery
of coefficients from samples. There is no native `g.τ` or `g.n` on this
grid. Use the finite-band constructor below when starting from samples.

```julia
using Lehmann

s = SLRGrid(2.0, 1e-8; npoint=4)
@assert s.Λ == Inf && size(s.ω) == (147365, 4)
c = zeros(length(s), 6)
c[1, :] .= 1.0                    # zero gaps in all six orders
t = dlr2tau(s, c, [0.5 1.0 1.5])
f = dlr2matfreq(s, c, [0 0 0; 2 0 0])
@assert t ≈ [1.0] && f ≈ [s.β^3, 0.0]
```

For two points use a coefficient vector in signed pole order. For three
or four points use one row per gap tuple and one column per time order.
In the following list a word gives the time labels in decreasing order.

- Three points use 12 and 21.
- Four points use 123, 231, 312, 321, 132 and 213.

The second half of the columns uses reflected coordinates. For column
321, for example, form the ordered times (1−t₁,1−t₂,1−t₃) from t = τ/β
before taking the successive gaps. Include exchange signs in the coefficients.
Specify physical time rows in [0,β] away from ties. Use integer frequency
labels in units of π/β. Three-point outputs take odd-odd or even-even pairs,
and four-point outputs take triples. The fourth label is fixed by conservation.

### Sampled transforms with a cutoff

`SLRGrid(Euv, β, rtol; npoint=2)` takes the physical cutoff and forms
Λ = β Euv. For `domain=:both`, after fixing the last insertion at time zero, each sample has
`npoint - 1` time or frequency coordinates. A three-point row is a pair
of coordinates, so 1600 rows require 1600 sampled values.

```julia
using Lehmann

g2 = SLRGrid(512, 2.0, 1e-8)
g3 = SLRGrid(512, 2.0, 1e-8; npoint=3)
@assert g2.npoint == 2 && size(g3.τ) == (1720, 2)
@assert size(g3.ω) == (1837, 3) && size(g3.n) == (1600, 2)

y = exp.(-g3.τ[:,1] - 0.4 .* g3.τ[:,2])
aux = tau2matfreq(g3, y)
back = matfreq2tau(g3, aux)
ff = matfreq2matfreq(g3, aux, [1 -1; -3 1])
bb = tau2matfreq(g3, y, [0 0; -2 2])
@assert maximum(abs, back - y) < 5e-5
```

For `domain=:both`, the sampled grids have the following layout.

| Property | Two points (default) | Three points | Four points |
|---|---|---|---|
| `g.τ` | Physical times | Time pairs in both orders | Time triples in all six orders |
| `g.ω` | Physical poles | Energy-gap triples | Energy-gap quadruples |
| `g.n` | Integer indices | Integer pairs | Integer triples |
| `g.m` | Even labels `2g.n` | `2g.n .+ 0.5` | `2g.n .+ 0.5` |
| `g.ωn` | `g.m .* (π/β)` | `g.m .* (π/β)` | `g.m .* (π/β)` |

The two-argument transforms map between `g.τ` and `g.ωn`. Two points
use the even grid by default, including the constant mode. Pass `g2.mf`
explicitly in both directions for physical fermionic data.
Three and four points each use a shifted basis shared by both statistics. Its
coefficients cannot be relabeled as physical Matsubara samples. Request
three-point physical output using odd-odd (FFB) or even-even (BBB) integer pairs
in units of π/β, as shown above. For physical three-point input or known
jumps, use `SLR3Basis` below.

The accuracy argument `rtol` selects an absolute target per unit spectral
column, with Fourier integrals divided by `β^(npoint-1)` when assessing error.
`g.Λ` and `g.atol` describe the selected table. The three-point case has
one table for β Euv ≤ 1024 and rtol ≥ 1e-8. Four points have three tables
up to β Euv = 32 and rtol ≥ 1e-8. Both L² targets are empirical.
Errors at individual points can be larger. Reuse the grid to amortize
factorization. Unsupported orders and parameters raise `ArgumentError`.

## Two-point functions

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

### Conventions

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

### Repeated transforms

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

### Accuracy and scope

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

### Supplying one or two known two-point moments

For the time convention used here, write s = (-1)^m. The leading moments
are M₀ = G(0⁺) − s G(β⁻) and M₁ = −G′(0⁺) + s G′(β⁻), where the derivative
uses physical time. With the positive Fourier phase the tail is
`-M₀/(iν) - M₁/(iν)^2 + …`. A spectrum with a known total mass can supply
one constraint for fermions. Bosons use the endpoint difference. A
frequency-independent contact term must be handled separately.

```julia
using Lehmann

b = SLRBasis(10_000, 1e-6; β=2.0)
ω = 1.25
M0 = 1 + exp(-b.β*ω)
M1 = ω*M0
plan = slr_moments(b,b.mf,b.τ,2)
gm = M0 ./ (ω .- im*π .* plan.grid ./ b.β)
gt = plan.matrix * [gm; M0; M1]
@assert maximum(abs,gt - exp.(-ω .* b.τ)) < b.atol
```

Use a full input grid when creating the plan and sample only `plan.grid`.
Append the moments along the sample dimension. For a batch, each column
of the augmented input holds one function. Reverse the arguments to
`slr_moments(b,b.τ,b.mf,2)` for a forward map. Use a single frequency
parity, including for custom outputs. The map eliminates the missing
entries from the moment equations before transforming the data.
For time inputs, one moment removes β and two remove its neighbor too.
For frequency inputs, one removes the largest positive label and two
remove the outermost pair. The Bose DC sample is always kept.

Each independent moment saves one measured sample at fixed basis size.
Noisy or estimated moments can introduce bias. The bounds on the original
grids do not automatically hold for these constrained maps.

## Three-point functions on two time triangles

`SLR3Basis` is experimental. It handles unamputated three-point functions
with the third insertion fixed at zero. Choose two fermionic legs (FFB)
or two bosonic legs (BBB) as the independent times. For FFB place the
bosonic leg at zero and include any operator exchange sign in the samples.
The gap cutoff in units of temperature is 1024, and the target is an
empirical absolute L² error near 1e-8 per unit spectral column. Larger
pointwise errors can occur close to edges. It is not an amputated vertex
solver. Construct a basis once and reuse it.

```julia
using Lehmann
b3 = SLR3Basis(β=2.0)
t1,t2 = b3.τ[:,1],b3.τ[:,2]
g = exp.(-t1 - 0.4 .* t2)
f = tau2matfreq(b3,g,b3.mff)       # also the default
h = tau2matfreq(b3,g,b3.mbb)
t = [0.4 0.7; 1.5 0.3]
g2 = matfreq2tau(b3,f,t)
g3 = matfreq2tau(b3,h,t; m=b3.mbb)
custom = tau2matfreq(b3,g,[1 -1; -3 1])
@assert maximum(abs,g2 - exp.(-t[:,1] - 0.4 .* t[:,2])) < 1e-6
@assert maximum(abs,g3 - exp.(-t[:,1] - 0.4 .* t[:,2])) < 1e-6
```

Both transforms here use the same input function to illustrate the two
Fourier conventions. In an application each correlator supplies its own
values at the physical time pairs in `b3.τ`. Each row of `b3.mff` or
`b3.mbb` holds signed integers (k,l) giving kπ/β and lπ/β. The third
frequency is fixed by conservation. The original `b3.m` aliases `b3.mff`.

Forward outputs can be any matrix of odd-odd pairs or any matrix of
even-even pairs. For the inverse, provide the complete native grid in
order, including both signs. The keyword `m=b3.mbb` selects BBB.
The last BBB row is (0,0), included once. Outputs are physical Fourier integrals with the factor β².
The two triangles may have independent complex coefficients. The caller
includes all operator exchange signs in the input. To evaluate a time
on the diagonal, choose a one-sided limit.

For t₁ > t₂ in units of β, the simplex coordinates are
(1−t₁,t₁−t₂,t₂). Reflect both times by t → 1−t on the other triangle.
For gaps (a,b,c), the ordered Fourier integral is the second divided
difference of the exponential at −a, −b+iπk and −c+iπ(k+l). At k+l=0
and a=c, a derivative supplies the confluent value. For BBB the same
rule applies on k=0 and l=0. Near a triple coincidence at (0,0) a series
avoids cancellation. The constant on both triangles is invisible to all
nonzero even pairs. The inverse therefore restores its coefficient from
the DC sample after fitting the other modes. The common dictionary
has 1,837 gap triples. The factorization separates the even and odd
combinations of the two reflected triangles, uses a truncated SVD of any
known boundary observations, and solves weighted least squares in the
remaining subspace.

### Known boundary data

| Constructor setting | Shared time pairs | FFB frequency pairs | BBB frequency pairs | Extra 1D values |
|---|---:|---:|---:|---:|
| `order=0` | 1720 | 1720 | 1663 | 0 |
| `order=1` | 1560 | 1560 | 1541 | 132 |
| `order=2` | 1480 | 1480 | 1461 | 240 |

Use only the grid for the input domain. With no supplied jumps the
two channels share a time factorization. With jumps they use the same
nodes but project different boundary conditions.

For order 1 or 2 pass `jumps=J` in either direction. The required shape
is `(length(b3.edge),3,b3.order)`. For each physical time u on `b3.edge`,
the first slice contains these three functions in order. Set s = +1 for
FFB and s = −1 for BBB.

1. G(β⁻,u) + s G(0⁺,u)
2. G(u,0⁺) + s G(u,β⁻)
3. G(u⁺,u) − G(u⁻,u)

The second slice, if requested, uses the same three combinations applied to
−∂₁G, +∂₂G and +∂₁G, respectively. Each derivative is taken within a triangle
with respect to physical time. At the ends of each edge take the limit along
that edge. The code scales the derivatives internally. Known zero jumps must
be supplied explicitly. These data constrain the fit through a truncated
projection, so boundary identities need not hold exactly after compression.

```julia
b3 = SLR3Basis(β=2.0, order=2)
# A constant function has two endpoint sums of 2 and no diagonal jump.
J = zeros(length(b3.edge),3,2)
J[:,1:2,1] .= 2
g = ones(size(b3.τ,1))
f = tau2matfreq(b3,g; jumps=J)
back = matfreq2tau(b3,f; jumps=J)
@assert maximum(abs,back .- 1) < 2e-5

# A constant is periodic. All three BBB jumps and their derivatives vanish.
J .= 0
h = tau2matfreq(b3,g,b3.mbb; jumps=J)
@assert all(iszero,h[1:end-1]) && h[end] == b3.β^2
back = matfreq2tau(b3,h; m=b3.mbb,jumps=J)
@assert maximum(abs,back .- 1) < 1e-12
```

The 1D input cost matters. With both sets of boundary data the time
input cost is 1480 + 240 = 1720. For BBB the frequency input cost
is 1461 + 240 = 1701, compared with 1663 without boundary data.
Use these variants when the boundary functions are already known,
cheaper to evaluate, or important for controlling errors near edges.

## Four-point functions

For `domain=:both`, `npoint=4` handles an unamputated correlator with the fourth insertion
fixed at zero. Supply one real or complex value per row of `g.τ`. Include
all exchange signs in the samples. The six open time orders can carry
independent weights. For a requested time on an equal-time plane choose
a one-sided limit. Contact terms or known high-frequency tails require
separate treatment.

```julia
using Lehmann

g4 = SLRGrid(5, 2.0, 1e-8; npoint=4, domain=:both)
y4 = exp.(-(g4.τ * [1.5, 1.0, 0.75]) / g4.β)
aux4 = tau2matfreq(g4, y4)
back4 = matfreq2tau(g4, aux4)
t4 = [0.2 0.7 1.5; 1.7 0.4 1.3]
custom4 = matfreq2tau(g4, aux4, t4)

ffff = matfreq2matfreq(g4, aux4, [1 -1 3; 3 1 -1])
bbbb = tau2matfreq(g4, y4, [0 0 0; 2 -2 0])
mixed = tau2matfreq(g4, y4, [1 -1 0])
@assert maximum(abs, back4 - y4) < 1e-5
@assert maximum(abs, custom4 - exp.(-(t4 * [1.5, 1.0, 0.75])/g4.β)) < 1e-6
```

For physical output, each row contains three signed integer labels in
units of π/β. The fourth label is minus their sum. For example, the row
`[1 -1 3]` gives the four fermionic labels (1,−1,3,−3). The forward integral
uses a positive phase and includes β³. The inverse requires all auxiliary
triples in the order of `g.ωn`. Its half-integer frequencies differ from
the physical Matsubara frequencies. For physical input use the separate
`SLRChannelBasis` grid described below.

| Selected Λ | Time triples | Auxiliary triples | Gap quadruples per order | Grid storage |
|---:|---:|---:|---:|---:|
| 10 | 4680 | 3774 | 690 | 90 MB |
| 16 | 6960 | 5578 | 1050 | 198 MB |
| 32 | 11400 | 12785 | 1740 | 700 MB |

The constructor uses the smallest table covering β Euv. The times and
frequencies are lists of triples, so a single correlator uses vectors of
the indicated lengths. The gap dictionary has one zero entry or more per
row. On a reflected order its coordinates refer to the reflected times.
Grid storage is the retained size from `Base.summarysize`. Construction
needs additional temporary memory for the factorizations. Reuse the grid.

The target is absolute L² error per unit spectral column. Finite scans
include gaps at the cutoff, repeated gaps and random gaps. Peak errors
can exceed 1e-8. No uniform bound over the continuous gap domain, noisy
data, relative errors or amputated vertices follows from these checks.

## Physical channel bases and crossing

Use `SLRChannelBasis` to fit a physical FFB or FFFF correlator in frequency
space. This basis has its own integer input grid. Choose `crossing=:exact`
(the default) to preserve covariance under permutations of the first two
FFB legs or all four FFFF legs. Choose `crossing=:approximate` when the input
budget or repeated fit cost matters more than exact exchange identities.

```julia
using Lehmann

b = SLRChannelBasis(8.0; npoint=4)
ph = channelgrid(b, :ph)
pp = channelgrid(b, :pp)
@assert channelgrid(ph, :ph, :pp) == pp

# Analytic samples of a separable time exponential, for demonstration.
q = channelgrid(b, :fff)
u = [0.8, 1.1, 1.7]
y = [prod(b.β .* (1 .+ exp.(-u)) ./ (u .- im*π .* r)) for r in eachrow(q)]
G = fitfreq(b, y)
v = G(:pp, [1 3 0; -1 5 4])
w = G(:xph, [1 3 0; -1 5 4])
@assert v ≈ G(:ph, channelgrid([1 3 0; -1 5 4], :pp, :ph))

small = SLRChannelBasis(64.0; npoint=3, crossing=:approximate)
ff = channelgrid(small, :ff)
fb = channelgrid(small, :fb)
@assert fb == [ff[:,1] -vec(sum(ff,dims=2))]
```

Each row of `channelgrid(b, chart)` asks for one physical value. All
charts label the same rows in the same order. Keep the data vector when
only changing labels. For other rows, call `fitfreq(b, y)` once, then
reuse the result across query charts. It fits one complex or real vector
in the basis's input order. Fitting arbitrary sample locations and filling
a missing transfer dimension from one fixed slice are outside this API.

| External legs | Λ table | Mode | Gap tuples per order | Samples per component |
|---|---:|---|---:|---:|
| FFB | 1024 | exact | 1,170 | 2,052 |
| FFB | 1024 | approximate | 1,024 | 1,720 |
| FFFF | 10 | exact | 775 | 8,576 |
| FFFF | 10 | approximate | 690 | 6,368 |

`length(b)` is the number of inputs. The spectral dictionaries have two
time orders for FFB and six for FFFF. Their column counts differ from both
the number of observations and the retained numerical rank. The dictionary
cutoffs are dimensionless. Check `β Euv ≤ b.Λ` for the desired spectral window.
Both modes are experimental and use fixed tables with empirical accuracy.
Apply them to correlators with external propagators attached. Handle
contact terms and nondecaying tails separately.

### Leg and channel conventions

All inputs are integers in units of π/β. With every frequency signed
incoming and the operator order held fixed, the rows have these meanings.

| Chart | Row | Ordered incoming legs |
|---|---|---|
| `:ff` | (a,b) | (a,b,−a−b) |
| `:fb` | (a,w) | (a,−a−w,w) |
| `:bf` | (w,b) | (−w−b,b,w) |
| `:fff` | (a,b,c) | (a,b,c,−a−b−c) |
| `:ph` | (a,b,w) | (a,−a−w,b+w,−b) |
| `:xph` | (a,b,w) | (a,−b,b+w,−a−w) |
| `:pp` | (a,b,w) | (a,−b,w−a,b−w) |
| `:transfers` | (p,h,x) | (z,h−z,p−z,x−z), z=(p+h+x)/2 |

For `:transfers` the three entries must be even and z odd. Double the
three labels if your source uses units of 2π/β. Relabeling the PH reducible
contribution in PP coordinates still gives the PH reducible contribution.

### When a component has a known exchange law

By default, exact mode makes reconstruction commute with permuting the
frequency labels of the samples. Apply the associated spin, orbital,
operator and fermionic sign changes to the components as required by
your convention. No scalar symmetry is imposed by default.

If swapping two legs returns **the same component** times a known sign,
supply `exchange` at construction. Leg numbers refer to the ordered incoming
legs above. The grid keeps one representative per orbit and skips forced
zeros. Only use these options when the corresponding identities hold.

```julia
even3 = SLRChannelBasis(64.0; npoint=3, exchange=(1,2)=>1)
same4 = SLRChannelBasis(8.0; npoint=4, exchange=((1,3)=>-1, (2,4)=>-1))
@assert length(even3) == 1033 && length(same4) == 2014
ph = channelgrid(same4, :ph)
```

The four-leg example assumes identical incoming fermions on 1 and 3,
and identical outgoing fermions on 2 and 4. A mixed-spin component need
not have either parity. Approximate mode rejects exchange constraints.

The exact dictionary is closed under the signed action of each permutation.
The fit averages the permuted reconstructions in coefficient space.
This gives exact covariance in exact arithmetic even after the internal
singular-value truncation. Floating-point cancellation, interpolation
errors and noise amplification are separate effects. The approximate method
has no uniform crossing-defect bound.
