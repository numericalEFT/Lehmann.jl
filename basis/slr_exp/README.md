# Four-point EXP sampling tables

These integer tables define the default single-order `SLRGrid` layout.
The [manual](../../docs/src/manual/slr.md#compressed-single-order-grids)
lists all 20 designs. The tables contain no coefficient fits or test outputs.

## Frequency orbits

Each row of `orbitB_p.csv` stores three adjacent gaps `a,b,c` between
sorted vertex phases in units of π, followed by the number of distinct
frequency rows in that orbit. Here B is the upper design band and the
target is 10^(-p). Expand both `(0,a,a+b,a+b+c)` and its reflection
`(0,c,c+b,a+b+c)` under all four-vertex permutations. Deduplicate and
sort the full set of vertex tuples lexicographically. Each signed
measurement label is then `m = diff(q)` in that order. The physical
frequency is πm/β. Use the original three signed labels to evaluate the
input noise envelope, even when adjacent vertex phases coincide.

## Time samples and poles

The time nodes come from [the time tables](../slr_time/README.md).
Only the widest rule changes the layout. Complete the 2048, 1e-8
time grid under swaps within each pair and exchange of the two pairs.
Number the orbits by first occurrence starting at one. Keep the orbits
listed in `time2048_8.csv` in completed grid order.

The elliptic scale comes from the known-spectrum design for each band
and tolerance. The fit uses its own order J and regularization from
[`slr_exp.jl`](../../src/slr_exp.jl). At 1e-12 and 1e-14, the normalized
time and pole coordinates are frozen at binary64 precision. The grid
promotes these coordinates before scaling and evaluating the kernels.

When changing a layout, check the public transforms on independent
spectral inputs, including near-boundary error peaks and noise aligned
with the recovery rows. Run the standard tests and both larger suites.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. test/slr_exp_accuracy.jl --large
julia --project=. test/slr_exp_accuracy.jl --mixed
```
