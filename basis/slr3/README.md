# Three-point sample tables

The experimental grids use two independent times with the third insertion
fixed at zero, β times the gap cutoff at most 1024, and unit spectral weight.
All tabulated coordinates are dimensionless.

- `gaps.csv` contains 1837 exponent triples, including the origin and every
  distinct permutation of each retained triple. Each row has a zero entry.
- `grid0.csv`, `grid1.csv` and `grid2.csv` contain 860, 780 and 740 pairs of
  sampling rows respectively. The first three columns are barycentric
  coordinates in the triangle t₁ > t₂. The other two are signed odd
  frequency labels. Reflecting both times and negating both frequencies
  completes the input grids.
- `unified.csv` contains 1600 integer pairs for `SLRGrid` with `npoint=3`.
  The frequencies on each leg are (2n + 1/2)π/β. Use the rows in order.
  See the [selection and checks](../../benchmark/unified3/README.md).
- `edge1.csv` and `edge2.csv` contain one half of each boundary sampling grid.
  Append the reflected times in original row order. For the precise
  derivative conventions see the [manual](../../docs/src/manual/slr.md).

The node sets come from the compact, jump and jump-plus-derivative SLR
experiments. The sample selection uses pivoted QR on weighted features of
the full or boundary-projected time kernel. The definitions of the finite
rules are the stored rows. Julia recomputes the weighted truncated solves
from those rows, without external SVD files. Truncation is relative to the
leading singular value (1e-9 for the boundary, 1e-10 for the time solve,
1e-10 for the unconstrained frequency solve and 3e-10 for the constrained
frequency solve). These cutoffs are numerical choices for this table.

## All-bosonic frequency grids

`bbb0.csv`, `bbb1.csv` and `bbb2.csv` have 831, 770 and 730 non-DC
representatives. Each (k,l) has k > 0 or k = 0 and l > 0. Append the
negatives in the same order, then (0,0) once. The time and energy tables
above are unchanged. For BBB use periodic differences on the endpoint
edges. The three zero-frequency lines keep nonzero weight away from DC.

The offline generator starts with 4680 candidate pairs and projects out
the known boundary directions. It rescales the leading right singular
vectors of the quadrature-weighted time matrix by σ^(-0.88). Pivoted QR
selects rows of the weighted real and imaginary Fourier features together.
To regenerate the three BBB files in a separate directory, run
`julia --project=. basis/slr3/generate_bbb.jl /tmp/lehmann-bbb`.
Numerically tied pivots may change across platforms. The package reads
the committed tables and does not run the generator at construction.
