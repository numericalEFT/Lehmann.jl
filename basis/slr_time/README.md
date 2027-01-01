# Direct four-point time sampling

Use `SLRGrid(Euv, β, atol; npoint=4, domain=:time)` and `tau2tau`.
Each row of `g.τ` is a set of four successive intervals in one fixed
time order. See the [manual](../../docs/src/manual/slr.md#direct-four-point-time-measurements)
for the complete matrix of point counts and the [example](../../example/slr_time.jl)
for real-valued data. Julia has no Python runtime dependency.

## Compact tables

For the seven dyadic bandwidths 16 through 1024 and the four tolerances
1e-4, 1e-6, 1e-8, 1e-10 the package includes 28 frozen rules. Each uses a Jacobi
elliptic map with calibrated phase corrections. Write the normalized
intervals as (uv, u(1-v), (1-u)w, (1-u)(1-w)). At each outer u the two
bandwidths are Λu and Λ(1-u). The inner v and w grids use nested index
sets in opposite order. Each measured pair is read once. With one-dimensional
rows T and S, apply the sum of (T_j - T_{j-1}) ⊗ S_j. Mirrored slices
exchange the inner axes. An even outer order has no shared center.

[compact.csv](compact.csv) records the band, exponent p in atol = 10^(-p),
outer length, number of rows, certified bias and noise gain, evaluation
roundoff, joint total and both SHA-256 hashes. `b1024e8.bin` is the
29,684-sample rule. The older 28,963-point rule uses different positions.
The 29,684-point certificate couples bias and gain on shared subintervals.
It gives a total below 8.498e-9 for noise 1e-11 and below 9.702e-9 for
noise 1.5e-11. Other compact rules use independent bounds.

The little-endian SLR4TAU2 format stores the outer length as a byte and
row count as a UInt32, then the Float64 outer nodes and the coefficient
array (21, outer length, 20) in Julia order. The first ceil(outer length/2)
slices store both axis lengths and depth as bytes, two node vectors, then
two interpolation rows per level. Each row stores a byte count, one-based
byte indices and a Float64 array of size (21, count, 20). To regenerate the
binary files from the verified archives in the research bundle, run
`python export.py /path/to/compact /path/to/compact10`. Both input and output hashes are verified.

## Shared projection matrices

The other 38 parameter pairs share six binary tables, one for each tolerance.
Each table covers local bands B = 2^i for i from -10 through 14. At each
outer fraction u the inner axes use the smallest stored bands covering
Λu and Λ(1-u). Exact powers of two are kept. The physical nodes x are
stored as exactly mirrored Float64 pairs and promoted before scaling by β.
On each axis, the virtual nodes are the images of the M Chebyshev roots
under the Jacobi map

    t(θ) = (1 - sn(K(m)(1 - 2θ/π) | m))/2,   m = B/(B+a).

At a query time, inverse mapping by Carlson RF gives z = cos(θ).
Multiply the cardinal vector at z by the stored fine and coarse matrices
to obtain physical weights H and L. The small subset underlying L is
nested in the fine samples. The outer axis uses H. Each inner pair
uses H⊗L + L⊗H - L⊗L, omitting all pairs outside both coarse subsets.
When one subset is already full, use H⊗H. At fixed query coordinates
the weights are reused across slices. No virtual values are sampled.

Each little-endian `axes<p>.bin` starts with SLR4AX01 and stores the 25
axes in order. Each record has three byte counts (physical n, subset k,
virtual M), the Float64 scale a, n Float64 fractions, k one-based byte
indices, and two matrices (n by M, k by M). Each matrix is the sum
of two Float64 arrays in Julia column order, added in Float128.
[contours.csv](contours.csv) supplies initial orders, scales and strip
heights for offline construction. Only the full rows are used in the
new construction. The final M and the matrices are in the binaries.

[projected.csv](projected.csv) gives sample counts, separate bounds for
bias divided by atol and worst-case noise gain, a combined error bound
divided by atol, and the number of sparse slices. The combined bound
maximizes the sum on each slice before applying the outer norm. The
maxima in the two separate columns can occur on different slices.

## Error model

For a normalized complex spectrum of total variation at most one and
shifted gaps in [0, Euv], allow absolute error up to g.atol/1000 in each
reading, including input conversion and placement errors. The errors
may be fully correlated. The target uses the query intervals normalized
by their exact sum after conversion. Use ordinary round-to-nearest,
unmodified reduction order, and finite normally scaled coordinates.
The finest two tiers require Float128 samples and query accuracy.
The projected rules assume an absolute error at most 1e-25 for the
binary128 sine on [-2,2]. For the verified axes on Julia 1.12.1 / Apple M3
the projected bounds including noise and roundoff are below 0.672
times the selected tolerance across all 38 cases.
The separate interval checks on the finite virtual axes must be
repeated when changing the math library or platform. Compact rules
have their own binary64 certificates in the manifest.

These estimates concern recovery from direct time samples. They do not
bound noise introduced when obtaining samples from a Fourier transform.
Run `test/slr_time.jl` for public API and pointwise regression tests.
