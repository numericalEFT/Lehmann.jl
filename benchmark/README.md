# Comparing SLR with DLR

From the package root use `julia --project=. benchmark/slr.jl slr-results`.
The script uses only the package and Julia standard libraries. It writes two
CSV files, with times in microseconds. The tests use one BLAS thread and β=1.

## Accuracy

For each cutoff, the 514 independent unit-amplitude poles include zero, 5.88
and both signs of 256 logarithmically spaced magnitudes from 0.1 to Λ.
Time and frequency inputs are evaluated analytically on each method's own
grid. Both directions are checked on identical external targets for a given
cutoff and statistics. These include the two time endpoints, logarithmic
endpoint neighborhoods, low frequencies and both signs out to index 100Λ.

`accuracy.csv` records maximum absolute errors of the forward and inverse
maps. `tn_relative_F` gives the pointwise relative forward error for fermions.
A constant has zero non-DC Bose coefficients, so that metric is omitted for
bosons. The peak error metric differs from the existing integrated DLR tests.
At Λ=10000 and goal 1e-6 the script scans tighter DLR settings to the first
passing pair of errors per method and statistics. This does not establish
optimal rank. Table cutoff and requested cutoff can differ.

## Efficiency

`timing.csv` separates the following costs.

- `setup_us` measures basis construction with warm file caches, excluding JIT.
  SLR loads both statistics in one call. DLR constructs one grid and later
  builds its kernels lazily.
- `tn_us` and `nt_us` measure warmed package calls on native grids with a
  vector or 32 columns. The timings are per call for the entire input.
- `prepared_*` measures just matrix products for both methods. The control
  precomposes DLR operators in Float64 via right division, reusing them
  across calls. The SLR constructor includes its native maps. DLR's extra
  native preparation cost is recorded separately. These controls may differ
  from the package solves in finite precision, especially for rectangular
  grids. Their errors are also reported.
- `dense_*` times multiplication by prepared matrices on the common dense
  targets. `custom_setup_us` in the accuracy file includes preparing both
  directions. SLR uses BigFloat there. Store the result of `slr_matrix`
  to amortize the cost.

Timings are medians of 11 warmed batches, with three individual repeats for
the expensive custom SLR setups. CPU and Julia version are printed at startup.

## Known moments and three-point experiments

```sh
julia --project=. benchmark/slr_moments.jl > moments.csv
julia --project=. benchmark/slr3.jl > three.csv
julia --project=. benchmark/slr3_scan.jl > scan.csv
julia --project=. benchmark/slr3_scan.jl --dense > dense.csv
```

- `slr_moments.jl` uses 1025 unit columns per one-dimensional table, including
  the static pole and both signs from 1e-5 through Λ. It compares the maximum
  absolute errors on the original output grids for zero, one and two
  independently provided moments. Fewer input samples do not change the
  size of the underlying basis.
- `slr3.jl` fits an eight-pole complex example with both time orders and
  jointly normalized weights. It times eleven warmed native transforms per
  direction, reporting the median. FFB and BBB share a single basis for
  each order, so its construction time and memory size repeat on both
  rows. Construction times can include compilation.
- `slr3_scan.jl` samples a 13 by 13 grid of log-Chebyshev extrema on each
  of the three faces, giving 469 distinct nonnegative gap triples after
  deduplication. Each column occupies one triangle. Reflection gives the
  other triangle. Evaluation includes leakage into the unoccupied triangle.
  Extra zero-weight points on each edge check one-sided peaks. The optional
  `--dense` run uses 39 by 39 nodes per face (4447 distinct columns) and
  three BLAS threads. The default scan and timings use one BLAS thread.

In each run the two statistics use identical time nodes. Frequency counts
include the positive and negative representatives, plus one DC sample for
BBB. Extra boundary values are counted separately. Both scans assert
that the two norms fall below 1e-8 for each channel and order.

For both three-point tests the forward error is a full Matsubara ℓ² error
computed by Parseval from the time fit. The inverse is a time L² error.
The integral over both triangles uses 17,787 interior quadrature points
per triangle. The separate peak columns are sampled absolute time errors
for the two fits. No continuous worst-case guarantee follows from the scans.

## Common three-point Fourier grid

The [unified grid experiment](unified3/README.md) shares a single
integer table across FFB, BBB and a common auxiliary transform.
It includes the selected points, generator, analytic checks, and a
comparison of several prefix lengths. The three-point `SLRGrid` constructor
uses the full 1600-row table at the auxiliary shift.

## Four-point checks

```sh
julia --project=. benchmark/slr4.jl
julia --project=. benchmark/slr4_dimer.jl
```

The [four-point scan](slr4.jl) uses 1295 gap quadruples per table,
including Chebyshev grids, random gaps, coincident gaps and boundary
probes. The quadrature uses 22³ points per tetrahedron. The forward
error is the time fit error, equal by Parseval to the normalized full
Fourier ℓ² error in exact arithmetic. The inverse starts from analytic
Fourier samples. The error includes leakage into all other orders using
Parseval on the three cyclic modes. This is a finite scan of normalized
columns. It gives no worst-case guarantee over continuous parameters.

| Λ | Maximum forward error | Maximum inverse error | Peak time error on a separable round trip |
|---:|---:|---:|---:|
| 10 | 5.24e-11 | 5.44e-10 | 4.18e-8 |
| 16 | 4.68e-11 | 9.63e-10 | 1.11e-7 |
| 32 | 9.62e-11 | 4.01e-9 | 4.36e-7 |

The peak column uses a separate test with β = 2 and a separable exponential
on the whole cube. It reports the largest absolute error at a time node.
All values above were obtained with Julia 1.11.5 and four BLAS threads.

The [Hubbard dimer](slr4_dimer.jl) uses a direct thermal trace with hopping
1, interaction 4 and the full energy span scaled to 10. All six orders
include the fermionic exchange sign. At (1,−1,3,−3)π/β independent
16³-point quadrature per order gives −0.018311778044687 + 0.002814164981047i
in dimensionless units. Absolute errors were 1.37e-13 for direct output
and 2.63e-13 via the auxiliary grid. The time round trip had L² error
4.91e-11 on the independent quadrature grid.
