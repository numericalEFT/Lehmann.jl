# Simplex Lehmann representations

## Choosing the grid

| Starting data | Constructor | Available operations |
|---|---|---|
| Known spectral coefficients | `SLRGrid(β, atol; npoint=2)` | Read `g.ω`, evaluate at specified times or physical frequency labels |
| Time or Fourier samples | `SLRGrid(Euv, β, rtol; npoint=2)` | Use the finite-band time and Fourier grids in both directions |

### Real-frequency basis without a cutoff

Omitting the cutoff selects the same dimensionless gaps at every β.
The physical poles or gaps in `g.ω` scale as 1/β. The constructor selects
the coarsest tabulated tolerance at least as accurate as requested.
For example, a request for 2e-5 selects the 1e-6 table.

| Absolute target | Two-point poles | Three-point triples | Four-point quadruples |
|---:|---:|---:|---:|
| 1e-4 | 63 | 835 | 6211 |
| 1e-6 | 123 | 3055 | 38371 |
| 1e-8 | 195 | 7771 | 147365 |

Each count is the number of spectral coefficients **per time order**.
The tolerance bounds the best approximation of any unit spectral column
on one ordered simplex in dimensionless absolute L², in exact arithmetic.
Errors for a spectral mixture scale with total variation. The bound does
not cover floating-point cancellation, individual point values or recovery
of coefficients from samples. There is no native `g.τ` or `g.n` on this
grid. Use the finite-band constructor below when starting from samples.

```julia
using Lehmann

s = SLRGrid(2.0, 1e-8; npoint=4)
@assert s.Λ == Inf && size(s.ω) == (147365, 4)
c = zeros(length(s), 6)
c[1, :] .= 1.0                    # zero gaps in all six orders
t = dlr2tau(s, c, [0.5 1.0 1.5])
f = dlr2matfreq(s, c, [0 0 0; 2 0 0])
@assert t ≈ [1.0] && f ≈ [s.β^3, 0.0]
```

For two points use a coefficient vector in signed pole order. For three
or four points use one row per gap tuple and one column per time order.
In the following list a word gives the time labels in decreasing order.

- Three points use 12 and 21.
- Four points use 123, 231, 312, 321, 132 and 213.

The second half of the columns uses reflected coordinates. For column
321, for example, form the ordered times (1−t₁,1−t₂,1−t₃) from t = τ/β
before taking the successive gaps. Include exchange signs in the coefficients.
Specify physical time rows in [0,β] away from ties. Use integer frequency
labels in units of π/β. Three-point outputs take odd-odd or even-even pairs,
and four-point outputs take triples. The fourth label is fixed by conservation.

### Sampled transforms with a cutoff

`SLRGrid(Euv, β, rtol; npoint=2)` takes the physical cutoff and forms
Λ = β Euv. After fixing the last insertion at time zero, each sample has
`npoint - 1` time or frequency coordinates. A three-point row is a pair
of coordinates, so 1600 rows require 1600 sampled values.

```julia
using Lehmann

g2 = SLRGrid(512, 2.0, 1e-8)
g3 = SLRGrid(512, 2.0, 1e-8; npoint=3)
@assert g2.npoint == 2 && size(g3.τ) == (1720, 2)
@assert size(g3.ω) == (1837, 3) && size(g3.n) == (1600, 2)

y = exp.(-g3.τ[:,1] - 0.4 .* g3.τ[:,2])
aux = tau2matfreq(g3, y)
back = matfreq2tau(g3, aux)
ff = matfreq2matfreq(g3, aux, [1 -1; -3 1])
bb = tau2matfreq(g3, y, [0 0; -2 2])
@assert maximum(abs, back - y) < 5e-5
```

| Property | Two points (default) | Three points | Four points |
|---|---|---|---|
| `g.τ` | Physical times | Time pairs in both orders | Time triples in all six orders |
| `g.ω` | Physical poles | Energy-gap triples | Energy-gap quadruples |
| `g.n` | Integer indices | Integer pairs | Integer triples |
| `g.m` | Even labels `2g.n` | `2g.n .+ 0.5` | `2g.n .+ 0.5` |
| `g.ωn` | `g.m .* (π/β)` | `g.m .* (π/β)` | `g.m .* (π/β)` |

The two-argument transforms map between `g.τ` and `g.ωn`. Two points
use the even grid by default, including the constant mode. Pass `g2.mf`
explicitly in both directions for physical fermionic data.
Three and four points each use a shifted basis shared by both statistics. Its
coefficients cannot be relabeled as physical Matsubara samples. Request
three-point physical output using odd-odd (FFB) or even-even (BBB) integer pairs
in units of π/β, as shown above. For physical three-point input or known
jumps, use `SLR3Basis` below.

The accuracy argument `rtol` selects an absolute target per unit spectral
column, with Fourier integrals divided by `β^(npoint-1)` when assessing error.
`g.Λ` and `g.atol` describe the selected table. The three-point case has
one table for β Euv ≤ 1024 and rtol ≥ 1e-8. Four points have three tables
up to β Euv = 32 and rtol ≥ 1e-8. Both L² targets are empirical.
Errors at individual points can be larger. Reuse the grid to amortize
factorization. Unsupported orders and parameters raise `ArgumentError`.

## Two-point functions

Use one `SLRBasis` to sample two-point functions at a physical inverse
temperature `β`. The dimensionless cutoff is `Λ = β * Euv`. The time samples
are the coefficients in a cardinal basis, so no intermediate vector of
ill-conditioned exponential weights is needed.

```julia
using Lehmann

β = 2.0
b = SLRBasis(10_000, 1e-6; β=β)
gτ = exp.(-5.88 .* b.τ ./ β)       # one unit-amplitude SLR pole
gf = tau2matfreq(b, gτ, b.mf)
gb = tau2matfreq(b, gτ, b.mb)
t = [0.0, β/3, β]
from_f = matfreq2tau(b, gf, t, b.mf)
from_b = matfreq2tau(b, gb, t, b.mb)
@assert maximum(abs, from_b - exp.(-5.88 .* t ./ β)) < 1e-6

# On the native time grid the shorter form uses a stored matrix.
recovered = matfreq2tau(b, gb, b.mb)
interpolated = tau2tau(b, gτ, t)
```

This example projects one test function onto two Fourier grids. Each physical
correlator has its own spectral weights and boundary conditions.

### Conventions

- `b.τ` runs from 0 to β, including the one-sided limits. `b.ω` contains the
  physical poles, including zero. Treat the basis and its vectors as read-only.
- **SLR uses the integer m in mπ/β.** Convert DLR indices n to `2 .* n .+ 1`
  for fermions and `2 .* n` for bosons. The forward integral uses a positive
  Fourier phase and includes β. Supply both signs for complex data.
- Input must be on `b.τ`, `b.mf` (odd) or `b.mb` (even, including zero).
  A constant in time has only a DC component on the Bose grid. Omitting this
  sample loses information. The fermion fit uses the paired nonzero poles.
- Use `axis` to transform one dimension of an array. Use floating-point
  vectors for time outputs and integer vectors for frequency outputs.
  `matfreq2matfreq(b, gf, m_out, b.mf)` uses the shared time coordinates.

### Repeated transforms

The constructor loads both directions for both statistics. For a different
output grid, the first matrix construction can be much more expensive.
Save the matrix for a loop. Each custom transform call would otherwise build
it again. Native matrices returned by `slr_matrix` share the basis storage.

```julia
m = collect(-199:2:199)
A = slr_matrix(b, b.τ, m)
F = A * hcat(gτ, 2gτ)
B = slr_matrix(b, b.mb, t)
G = B * gb
```

### Accuracy and scope

For t = τ/β and x = βω, the kernel is
`K(t,x) = exp(-t max(x,0) - (1-t) max(-x,0))`.
Its dimensionless Fourier coefficient is
`(K(0,x) - (-1)^m K(1,x)) / (x - iπm)`, with value one at m = x = 0.
The first moment of the high-frequency expansion therefore depends on the
two endpoint values and the frequency parity.

The constructor selects the lowest tabulated rank covering both requested
parameters. Check `b.Λ` and `b.atol` for the actual parameters. For example,
a request for Λ = 10000 and 1e-8 currently uses the Λ = 100000 table.
The 16 tables cover 0 < Λ ≤ 100000 and absolute tolerances ≥ 1e-12.
The table bounds refer to exact-arithmetic interpolation of one unit
exponential over the full time interval, from each of the three input grids.
They also bound absolute errors of Fourier coefficients divided by β. For
a spectral sum, multiply by the sum of absolute weights. The estimates do
not cover relative cancellation, measurement noise or floating-point error.

Native matrices are generated with 256-bit BigFloat arithmetic and rounded
once to ComplexF64. Custom maps use at least 256 BigFloat bits. When the caller has set a lower
process-wide precision, build these maps before starting other BigFloat work
on concurrent threads. The input grid is fixed. For noisy fits, constrained fits and
particle-hole reductions use the existing DLR interface.

### Supplying one or two known two-point moments

For the time convention used here, write s = (-1)^m. The leading moments
are M₀ = G(0⁺) − s G(β⁻) and M₁ = −G′(0⁺) + s G′(β⁻), where the derivative
uses physical time. With the positive Fourier phase the tail is
`-M₀/(iν) - M₁/(iν)^2 + …`. A spectrum with a known total mass can supply
one constraint for fermions. Bosons use the endpoint difference. A
frequency-independent contact term must be handled separately.

```julia
using Lehmann

b = SLRBasis(10_000, 1e-6; β=2.0)
ω = 1.25
M0 = 1 + exp(-b.β*ω)
M1 = ω*M0
plan = slr_moments(b,b.mf,b.τ,2)
gm = M0 ./ (ω .- im*π .* plan.grid ./ b.β)
gt = plan.matrix * [gm; M0; M1]
@assert maximum(abs,gt - exp.(-ω .* b.τ)) < b.atol
```

Use a full input grid when creating the plan and sample only `plan.grid`.
Append the moments along the sample dimension. For a batch, each column
of the augmented input holds one function. Reverse the arguments to
`slr_moments(b,b.τ,b.mf,2)` for a forward map. Use a single frequency
parity, including for custom outputs. The map eliminates the missing
entries from the moment equations before transforming the data.
For time inputs, one moment removes β and two remove its neighbor too.
For frequency inputs, one removes the largest positive label and two
remove the outermost pair. The Bose DC sample is always kept.

Each independent moment saves one measured sample at fixed basis size.
Noisy or estimated moments can introduce bias. The bounds on the original
grids do not automatically hold for these constrained maps.

## Three-point functions on two time triangles

`SLR3Basis` is experimental. It handles unamputated three-point functions
with the third insertion fixed at zero. Choose two fermionic legs (FFB)
or two bosonic legs (BBB) as the independent times. For FFB place the
bosonic leg at zero and include any operator exchange sign in the samples.
The gap cutoff in units of temperature is 1024, and the target is an
empirical absolute L² error near 1e-8 per unit spectral column. Larger
pointwise errors can occur close to edges. It is not an amputated vertex
solver. Construct a basis once and reuse it.

```julia
using Lehmann
b3 = SLR3Basis(β=2.0)
t1,t2 = b3.τ[:,1],b3.τ[:,2]
g = exp.(-t1 - 0.4 .* t2)
f = tau2matfreq(b3,g,b3.mff)       # also the default
h = tau2matfreq(b3,g,b3.mbb)
t = [0.4 0.7; 1.5 0.3]
g2 = matfreq2tau(b3,f,t)
g3 = matfreq2tau(b3,h,t; m=b3.mbb)
custom = tau2matfreq(b3,g,[1 -1; -3 1])
@assert maximum(abs,g2 - exp.(-t[:,1] - 0.4 .* t[:,2])) < 1e-6
@assert maximum(abs,g3 - exp.(-t[:,1] - 0.4 .* t[:,2])) < 1e-6
```

Both transforms here use the same input function to illustrate the two
Fourier conventions. In an application each correlator supplies its own
values at the physical time pairs in `b3.τ`. Each row of `b3.mff` or
`b3.mbb` holds signed integers (k,l) giving kπ/β and lπ/β. The third
frequency is fixed by conservation. The original `b3.m` aliases `b3.mff`.

Forward outputs can be any matrix of odd-odd pairs or any matrix of
even-even pairs. For the inverse, provide the complete native grid in
order, including both signs. The keyword `m=b3.mbb` selects BBB.
The last BBB row is (0,0), included once. Outputs are physical Fourier integrals with the factor β².
The two triangles may have independent complex coefficients. The caller
includes all operator exchange signs in the input. To evaluate a time
on the diagonal, choose a one-sided limit.

For t₁ > t₂ in units of β, the simplex coordinates are
(1−t₁,t₁−t₂,t₂). Reflect both times by t → 1−t on the other triangle.
For gaps (a,b,c), the ordered Fourier integral is the second divided
difference of the exponential at −a, −b+iπk and −c+iπ(k+l). At k+l=0
and a=c, a derivative supplies the confluent value. For BBB the same
rule applies on k=0 and l=0. Near a triple coincidence at (0,0) a series
avoids cancellation. The constant on both triangles is invisible to all
nonzero even pairs. The inverse therefore restores its coefficient from
the DC sample after fitting the other modes. The common dictionary
has 1,837 gap triples. The factorization separates the even and odd
combinations of the two reflected triangles, uses a truncated SVD of any
known boundary observations, and solves weighted least squares in the
remaining subspace.

### Known boundary data

| Constructor setting | Shared time pairs | FFB frequency pairs | BBB frequency pairs | Extra 1D values |
|---|---:|---:|---:|---:|
| `order=0` | 1720 | 1720 | 1663 | 0 |
| `order=1` | 1560 | 1560 | 1541 | 132 |
| `order=2` | 1480 | 1480 | 1461 | 240 |

Use only the grid for the input domain. With no supplied jumps the
two channels share a time factorization. With jumps they use the same
nodes but project different boundary conditions.

For order 1 or 2 pass `jumps=J` in either direction. The required shape
is `(length(b3.edge),3,b3.order)`. For each physical time u on `b3.edge`,
the first slice contains these three functions in order. Set s = +1 for
FFB and s = −1 for BBB.

1. G(β⁻,u) + s G(0⁺,u)
2. G(u,0⁺) + s G(u,β⁻)
3. G(u⁺,u) − G(u⁻,u)

The second slice, if requested, uses the same three combinations applied to
−∂₁G, +∂₂G and +∂₁G, respectively. Each derivative is taken within a triangle
with respect to physical time. At the ends of each edge take the limit along
that edge. The code scales the derivatives internally. Known zero jumps must
be supplied explicitly. These data constrain the fit through a truncated
projection, so boundary identities need not hold exactly after compression.

```julia
b3 = SLR3Basis(β=2.0, order=2)
# A constant function has two endpoint sums of 2 and no diagonal jump.
J = zeros(length(b3.edge),3,2)
J[:,1:2,1] .= 2
g = ones(size(b3.τ,1))
f = tau2matfreq(b3,g; jumps=J)
back = matfreq2tau(b3,f; jumps=J)
@assert maximum(abs,back .- 1) < 2e-5

# A constant is periodic. All three BBB jumps and their derivatives vanish.
J .= 0
h = tau2matfreq(b3,g,b3.mbb; jumps=J)
@assert all(iszero,h[1:end-1]) && h[end] == b3.β^2
back = matfreq2tau(b3,h; m=b3.mbb,jumps=J)
@assert maximum(abs,back .- 1) < 1e-12
```

The 1D input cost matters. With both sets of boundary data the time
input cost is 1480 + 240 = 1720. For BBB the frequency input cost
is 1461 + 240 = 1701, compared with 1663 without boundary data.
Use these variants when the boundary functions are already known,
cheaper to evaluate, or important for controlling errors near edges.

## Four-point functions

`npoint=4` handles an unamputated correlator with the fourth insertion
fixed at zero. Supply one real or complex value per row of `g.τ`. Include
all exchange signs in the samples. The six open time orders can carry
independent weights. For a requested time on an equal-time plane choose
a one-sided limit. Contact terms or known high-frequency tails require
separate treatment.

```julia
using Lehmann

g4 = SLRGrid(5, 2.0, 1e-8; npoint=4)
y4 = exp.(-(g4.τ * [1.5, 1.0, 0.75]) / g4.β)
aux4 = tau2matfreq(g4, y4)
back4 = matfreq2tau(g4, aux4)
t4 = [0.2 0.7 1.5; 1.7 0.4 1.3]
custom4 = matfreq2tau(g4, aux4, t4)

ffff = matfreq2matfreq(g4, aux4, [1 -1 3; 3 1 -1])
bbbb = tau2matfreq(g4, y4, [0 0 0; 2 -2 0])
mixed = tau2matfreq(g4, y4, [1 -1 0])
@assert maximum(abs, back4 - y4) < 1e-5
@assert maximum(abs, custom4 - exp.(-(t4 * [1.5, 1.0, 0.75])/g4.β)) < 1e-6
```

For physical output, each row contains three signed integer labels in
units of π/β. The fourth label is minus their sum. For example, the row
`[1 -1 3]` gives the four fermionic labels (1,−1,3,−3). The forward integral
uses a positive phase and includes β³. The inverse requires all auxiliary
triples in the order of `g.ωn`. Its half-integer frequencies differ from
the physical Matsubara frequencies. Direct inversion of physical samples
is currently unavailable for four points.

| Selected Λ | Time triples | Auxiliary triples | Gap quadruples per order | Grid storage |
|---:|---:|---:|---:|---:|
| 10 | 4680 | 3774 | 690 | 90 MB |
| 16 | 6960 | 5578 | 1050 | 198 MB |
| 32 | 11400 | 12785 | 1740 | 700 MB |

The constructor uses the smallest table covering β Euv. The times and
frequencies are lists of triples, so a single correlator uses vectors of
the indicated lengths. The gap dictionary has one zero entry or more per
row. On a reflected order its coordinates refer to the reflected times.
Grid storage is the retained size from `Base.summarysize`. Construction
needs additional temporary memory for the factorizations. Reuse the grid.

The target is absolute L² error per unit spectral column. Finite scans
include gaps at the cutoff, repeated gaps and random gaps. Peak errors
can exceed 1e-8. No uniform bound over the continuous gap domain, noisy
data, relative errors or amputated vertices follows from these checks.
