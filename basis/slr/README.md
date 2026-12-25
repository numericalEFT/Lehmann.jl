# One-simplex tables

Each `L_r.csv` specifies the grid for dimensionless cutoff L with r paired
nonzero poles. The table stores only one side of each reflected grid.

- Multiply `omega_over_pi`, read first as a binary64 number, by π to obtain
  the positive dimensionless poles. Reflect through zero and add zero.
- Use `odd` and its negative for the fermionic labels. For bosons add one
  to the positive labels before reflection and include zero.
- Divide `time_numerator` by 2^44. Add the midpoint and reflect about 1/2.

The three bound columns in `tables.csv` were obtained with 256-bit Arb interval
arithmetic on these nodes. Each bounds the maximum absolute time residual
of a unit exponential in exact arithmetic. The inputs are time, odd frequency
and even frequency samples, respectively. We keep the shorter of two
validated rules for Λ = 1024 at 1e-8. The choice between tables uses the
nominal tolerance column.

## Regenerate the native maps

Run `julia --project=. basis/slr/build.jl` from the project root. The node
files are sufficient. Julia builds the two forward and two inverse maps in
256-bit precision and stores compact ComplexF64 blocks for β = 1.
The high-precision setup avoids forming large, inaccurate pole coefficients
at call time. Only about 1.2 MB of precomputed maps are needed altogether.

For h = r/2, each binary file stores four column-major matrices, with a
little-endian Float64 real part followed by a little-endian Float64 imaginary
part per entry. The blocks are
`F_forward[h,h+1]`, `F_inverse[h+1,h]`, `B_forward[h+1,h+1]` and
`B_inverse[h+1,h]`. Each contains the first half of time, including the
midpoint. The stored frequency labels are positive, plus zero for the
bosonic forward map. Its inverse DC column is identically one.

Negative frequencies follow by complex conjugation of the operator entries.
Time reflection multiplies those conjugate entries by (-1)^m. These relations
apply to the matrices, so arbitrary complex data can still be transformed.
The constructor restores the physical units with β on the forward map and
1/β on the inverse.
