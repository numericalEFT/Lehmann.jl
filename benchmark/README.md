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
