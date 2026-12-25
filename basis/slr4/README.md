# Four-point simplex grids

Each bandwidth uses three headerless CSV files. `gaps` holds four
dimensionless nonnegative energy gaps with minimum zero. `time` holds
barycentric coordinates x on one ordered tetrahedron. The descending
dimensionless times are (x₂+x₃+x₄, x₃+x₄, x₄). Cycle the three labels,
then reflect each time by t → 1−t to cover all six orders. `freq` holds
one representative per cyclic orbit of integer triples. Expand the
nonconstant rows by rotation and keep each trailing constant triple once.

The auxiliary labels are m = 2n + 1/2 on all three legs. For an ordered
column with gaps u and partial sums q = (0,m₁,m₁+m₂,m₁+m₂+m₃), the integral
is the third divided difference of exp at −u + iπq. The four exponential
phases are 1, i, −1 and −i. No two partial sums coincide. At physical
integer labels the implementation groups equal partial sums and uses
the confluent real integral for each group.

Let D be the auxiliary integral for one order. Its reflection gives
−i conj(D). The contribution with independent complex weights a and b is

    D a − i conj(D) b = Re(D)(a − i b) + Im(D)(i a − b).

Rotating both the frequency and the ordered labels leaves this expression
unchanged. The three rotations give a block circulant matrix. A length-three
discrete Fourier transform splits it into one real block and two conjugate
blocks. Only the real block and one complex block need factorization. The
input observations can be complex. For a constant frequency triple only
the zero cyclic mode survives, with Fourier coefficient three times the
single observation. This reduction exploits the sampling symmetry without
assuming any symmetry of the input correlator.

The generator uses pivoted QR on weighted exponentials for the gap and
time grids. Frequency selection uses the nontrivial cyclic block. At
Λ = 32 it also includes pivots of the zero block for additional stability.
The package factors the weighted systems with a relative singular value
cutoff of 1e-11 in the inverse solves. These settings were chosen empirically.

To regenerate in a separate directory, run the following from the project
root. Pivot tie breaking can vary across BLAS versions. The stored tables
define the input order. See the [checks](../../benchmark/README.md) for
numerical results.

```sh
julia --project=. basis/slr4/generate.jl /tmp/lehmann-slr4
```
