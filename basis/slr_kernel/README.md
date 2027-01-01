# Anchored product basis on a finite band

The bands B are powers of two from 16 through 16384. Both finite-band
bases use the same band and tolerance selection rules. The requested
Euv bounds the physical gap even if the design band is larger.

For d = 4, 6, 8, 10 the file axisB.csv stores one column per nonconstant univariate function.
The first row contains signs. Each following block of 45 rows is a
degree-44 Chebyshev polynomial, in increasing order with no endpoint
half weights. Its argument maps a panel of [0,B] affinely to [-1,1].
Panels are [0,1], [1,2], [2,4], ..., [B/2,B]. At zero the nonconstant
functions are exactly zero. Index 0 is the implicit constant 1.

For d = 12, 14, axisB_high.csv uses a separate high-precision dictionary.
All entries, including the sign row, are exact integers scaled by 2^96.
After dividing by 2^96, each is represented exactly in binary128.
The label sets are nested within each dictionary. Re-encode spectral
lines when moving to a different dictionary.

Each pB_d.csv contains a permutation-invariant lower set for absolute
tolerance 10^(-d). Its zero-based labels (i,j,k) satisfy 0 <= k < P[i,j].
With r = P[0,0], the file stores the r by r active square. The omitted
rows and columns are zero. Each shared axis table stores the first
max(r) − 1 nonconstant columns over its tolerance tiers. The offline
checks use the full source dictionaries and verify the exported prefixes.
Insert a zero in every possible position and deduplicate to form the
four-point basis. Set one or two product indices to zero first for the
three- and two-point bases. The kernel at physical gaps g and physical
time intervals t uses the signed functions at β g and the unsigned ones
at B t / β. A zero gap removes one axis identically.

The reference construction and continuous error checks are distributed
with the accompanying research archive in slr-four-uniform/system.
See the SLR manual for the scope of the bound and example/slr_kernel.jl
for a complete calculation. Keep the tables, signs and labels read-only.
