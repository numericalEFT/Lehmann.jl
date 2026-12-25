# Three-point sample tables

This experimental rule is for two fermionic times with the third insertion
fixed at zero, β times the gap cutoff at most 1024, and unit spectral weight.
All tabulated coordinates are dimensionless.

- `gaps.csv` contains 1837 exponent triples, including the origin and every
  distinct permutation of each retained triple. Each row has a zero entry.
- `grid0.csv`, `grid1.csv` and `grid2.csv` contain 860, 780 and 740 pairs of
  sampling rows respectively. The first three columns are barycentric
  coordinates in the triangle t₁ > t₂. The other two are signed odd
  frequency labels. Reflecting both times and negating both frequencies
  completes the input grids.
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
