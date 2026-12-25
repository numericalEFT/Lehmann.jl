# Bandwidth-free spectral grid

Run `julia --project=. basis/slr_inf/check.jl` in the package root to
verify all nine real-frequency grids with integer error bounds. This
check uses the actual Julia grids. No time or frequency sampling matrices
are required.

The dimensionless poles on an axis are in `axis.csv`. In layer m, the
unrounded gaps are cosh(π(k + frac((m−1)α))) − 1 for k from 0 to m−1
and α = (√5−1)/2. Certification uses the stored binary64 gaps u, with
w = 1 + u interpreted exactly. The last column is the numerator of a
nonincreasing upper bound Hᵣ with denominator 2²²⁴ after including r
poles. Set H₀ = 1.

The squared residual for projection of exp(−vt) onto the first r shifted
exponentials on the positive half-line follows from the Cauchy Gram
determinant. For v ≥ 1 it obeys

    2 Eᵣ(v) = (1/v) ∏ⱼ≤ᵣ ((v−wⱼ)/(v+wⱼ))² ≤ Hᵣ.

The logarithmic derivative in log(v) is −1 + ∑ 4vwⱼ/(v²−wⱼ²).
It decreases between roots and is negative beyond (4r+3) max wⱼ.
The verifier brackets each peak using integer bounds on the derivative,
then bounds every factor over the bracket with upward rounding.
Adding a pole cannot increase the residual, so any previous upper
bound remains valid.

For dimension d = npoint−1, the axis prefix and product threshold in
`_slr_inf_rules` select a downward-closed set I of one-based tuples.
The selection uses products of Hᵢ₋₁. The verifier checks closure and the
actual omitted mass with exact integers independently of this threshold.
The grid inserts a zero gap at each possible minimum and deduplicates
ties. Two points store the equivalent signed poles in ascending order.

Write pᵢ = Hᵢ₋₁ − Hᵢ. The squared norm of an orthogonal increment along
one axis is Eᵢ₋₁ − Eᵢ. Twice these masses, completed to unit mass at
the first index and with the residual at infinity, have tail ≤ Hᵢ after
every prefix. Quantile coupling bounds the mass outside I by that of
the product distribution of p, including its tail at infinity.
Restricting to the simplex and undoing the shift costs at most a factor
e in norm, because the sum of the d active gaps in time is at most one.
Thus the squared absolute L² error per normalized spectral column is at most

    (7.39/2ᵈ) (1 − ∑ᵢ∈ᴵ ∏ⱼ pᵢⱼ).

The comparison uses e² < 7.39. This is a bound on the span in exact
arithmetic. It gives no conditioning guarantee for a fit or a finite
precision evaluation with prescribed coefficients.
