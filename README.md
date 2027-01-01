# Lehmann

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://numericaleft.github.io/Lehmann.jl/dev)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://numericaleft.github.io/Lehmann.jl/dev)
[![Build Status](https://github.com/numericalEFT/Lehmann.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/numericalEFT/Lehmann.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/numericaleft/Lehmann.jl/branch/main/graph/badge.svg?token=Uia7j4DnR9)](https://codecov.io/gh/numericaleft/Lehmann.jl)
<!-- [![Coverage](https://codecov.io/gh/kunyuan/Lehmann.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/kunyuan/Lehmann.jl) -->

This package provides subroutines representing and manipulating Green's functions in the imaginary time or the Matsubara-frequency domain. 

Imaginary-time Green's functions encode the thermodynamic properties of quantum many-body systems. They are typically singular and hard to deal with at low temperatures in numerical calculations. 

## Features
We provide the following components to ease the numerical manipulation of the Green's functions:

- Algorithms to generate the discrete Lehamnn representation (DLR), a generic and  compact representation of Green's functions proposed in Ref. [1]. DLR generally only requires $\\sim \\log(1/T)\\log(1/\\epsilon)$ numbers to represent a Green's function at a temperature T up to a given accuracy ϵ. This package provides two algorithms: one algorithm is based on a conventional QR algorithm, and another is based on a functional QR algorithm. The latter extends DLR to extremely low temperatures.

- Dedicated DLR for Green's functions with the particle-hole symmetry (e.g., phonon propagator) or particle-hole antisymmetry (e.g., superconductor gap function).

- Fast and accurate Fourier transform between the imaginary-time domain and the Matsubara-frequency domain with a cost $O(\\log(1/T)\\log(1/\\epsilon))$ and an accuracy $\\sim 100\epsilon$.

- Fast and accurate Green's function interpolation with a cost $O(\\log(1/T)\\log(1/\\epsilon))$ and accuracy $\\sim 100\\epsilon$.

- Fit a Green's function with noise.


## Installation

This branch requires Julia 1.10 or later in the 1.x series.
To install the registered release, run `import Pkg; Pkg.add("Lehmann")` in the Julia REPL.

## Simplex Lehmann grids

For known gap tuples and spectral weights on one time order, start with
`SLRKernelBasis(Euv, β, atol; npoint=4)`, the default Elliptic EXP basis
(`SLREllipticBasis`). Choose `SLRAnchoredBasis` for a smaller product basis
with exact zeros on the corresponding faces. Both support 2, 3 or 4 insertions,
0 < β Euv ≤ 16384 and atol ≥ 1e-14. The 1e-12 and 1e-14 tiers use Float128.
On 32-bit Linux x86 with Julia 1.15 or newer, all uses of Float128
described below switch to BigFloat (at least 113 bits). On Windows,
only the two finest tiers of `SLRAnchoredBasis` use this fallback.
See the [shared evaluation example](example/slr_kernel.jl).
Use `slr_coefficients` to encode spectral lines and `dlr2tau` to evaluate them.
For Elliptic EXP, `dlr2matfreq(b, c, m)` integrates one ordered simplex
at physical Matsubara labels in units of π/β. See the
[Fourier convention](docs/src/manual/slr.md#fourier-integrals-of-elliptic-exp).

Use `SLRGrid(β, atol; npoint=2)` for the bandwidth-free real-frequency
basis. The physical poles or gap tuples are in `g.ω`. With known expansion
coefficients, use `dlr2tau(g, c, τ)` and `dlr2matfreq(g, c, m)`.

For a **single four-point time order**, the default
`g = SLRGrid(Euv, β, 1e-8; npoint=4)` uses one full EXP expansion for
`g.τ`, `g.ω` and `g.ωn`. At β Euv = 1024 these have 29,684 time rows,
28,411 real poles and 34,083 Matsubara triples. Fit with `tau2dlr` or
`matfreq2dlr`. Evaluate with `dlr2tau` or `dlr2matfreq`. The inverse
takes the Fourier integral on that time order alone. The empirical
targets are 1e-8 through β Euv = 2048, 1e-10 through 512, 1e-12 through
128 and 1e-14 through 32, with frequency-dependent input noise.
The last two use Float128 data and mixed-precision refinement. Reuse the
grid to amortize the two independent regularized QR factorizations.
The compressed grids change the Matsubara rows, the 1e-10 poles and the
Λ = 2048 time samples. Check coordinates before reusing saved arrays. See the
[example](example/slr_exp.jl) and [input conventions](docs/src/manual/slr.md#full-exp-on-one-four-point-order).
Existing six-order callers must specify `domain=:both` to keep their layout.

For **direct four-point time measurements**, use
`g = SLRGrid(Euv, β, atol; npoint=4, domain=:time)` for β Euv up to
16384 and atol down to 1e-14. Read four successive physical intervals
per row of `g.τ`. Pass one measurement per row to `tau2tau(g, values, Δτ)`.
At β Euv = 1024 one time order takes 29,684 samples for 1e-8,
66,742 for 1e-10, 116,579 for 1e-12 and 165,395 for 1e-14.
If the nodes differ from your saved grid, resample on the new nodes.
The two finest tiers use Float128. See the [example](example/slr_time.jl) and
[point counts and noise budgets](docs/src/manual/slr.md#direct-four-point-time-measurements).

For time and Fourier transforms of sampled data, use `SLRGrid(Euv, β, rtol; npoint=2)`
with a physical energy cutoff. The grid selects the sample count.
The number of independent times is `npoint - 1`.

```julia
using Lehmann
g2 = SLRGrid(512, 2.0, 1e-8)             # two-point function
g3 = SLRGrid(512, 2.0, 1e-8; npoint=3)   # three-point function
g4 = SLRGrid(5, 2.0, 1e-8; npoint=4)     # four-point function
y = exp.(-g3.τ[:,1] - 0.4 .* g3.τ[:,2])
aux = tau2matfreq(g3, y)
back = matfreq2tau(g3, aux)
ff = matfreq2matfreq(g3, aux, [1 -1; -3 1])
bb = matfreq2matfreq(g3, aux, [0 0; -2 2])
```

The two-point default uses the even grid including DC. For physical
fermions pass `g2.mf` to both transforms. The experimental three-point
grid uses 1600 auxiliary Fourier pairs shared by both statistics.
Its absolute L² target is empirical for normalized spectra with β Euv ≤ 1024
and rtol ≥ 1e-8. The earlier four-point grid (`domain=:both`) covers β Euv ≤ 32
at the same empirical target. It samples all six time orders. The inverse
takes auxiliary Fourier triples and physical output takes integer triples.
Use `SLR3Basis` for physical three-point frequency input or known boundary
jumps and `slr_moments` for known two-point moments.

See the [SLR manual](docs/src/manual/slr.md) for the input conventions and
[benchmarks](benchmark/README.md) for reproducible comparisons.

## Basic Usage

In the following [demo](example/demo.jl), we will show how to compress a Green's function of ~10000 data points into ~20 DLR coefficients and perform fast interpolation and Fourier transform up to the accuracy ~1e-10.

```julia
using Lehmann
β = 100.0 # inverse temperature
Euv = 1.0 # ultraviolt energy cutoff of the Green's function
rtol = 1e-8 # accuracy of the representation
isFermi = false
symmetry = :none # :ph if particle-hole symmetric, :pha is antisymmetric, :none if there is no symmetry

diff(a, b) = maximum(abs.(a - b)) # return the maximum deviation between a and b

dlr = DLRGrid(Euv, β, rtol, isFermi, symmetry) #initialize the DLR parameters and basis
# A set of most representative grid points are generated:
# dlr.ω gives the real-frequency grids
# dlr.τ gives the imaginary-time grids
# dlr.ωn and dlr.n gives the Matsubara-frequency grids. The latter is the integer version.

println("Prepare the Green's function sample ...")
Nτ, Nωn = 10000, 10000 # many τ and n points are needed because Gτ is quite singular near the boundary
τgrid = collect(LinRange(0.0, β, Nτ))  # create a τ grid
Gτ = Sample.SemiCircle(dlr, :τ, τgrid) # Use semicircle spectral density to generate the sample Green's function in τ
ngrid = collect(-Nωn:Nωn)  # create a set of Matsubara-frequency points
Gn = Sample.SemiCircle(dlr, :n, ngrid) # Use semicircle spectral density to generate the sample Green's function in ωn

println("Compress Green's function into ~20 coefficients ...")
spectral_from_Gτ = tau2dlr(dlr, Gτ, τgrid)
spectral_from_Gω = matfreq2dlr(dlr, Gn, ngrid)
# You can use the above functions to fit noisy data by providing the named parameter ``error``

println("Prepare the target Green's functions to benchmark with ...")
τ = collect(LinRange(0.0, β, Nτ * 2))  # create a dense τ grid to interpolate
Gτ_target = Sample.SemiCircle(dlr, :τ, τ)
n = collect(-2Nωn:2Nωn)  # create a set of Matsubara-frequency points
Gn_target = Sample.SemiCircle(dlr, :n, n)

println("Interpolation benchmark ...")
Gτ_interp = dlr2tau(dlr, spectral_from_Gτ, τ)
println("τ → τ accuracy: ", diff(Gτ_interp, Gτ_target))
Gn_interp = dlr2matfreq(dlr, spectral_from_Gω, n)
println("iω → iω accuracy: ", diff(Gn_interp, Gn_target))

println("Fourier transform benchmark...")
Gτ_to_n = dlr2matfreq(dlr, spectral_from_Gτ, n)
println("τ → iω accuracy: ", diff(Gτ_to_n, Gn_target))
Gn_to_τ = dlr2tau(dlr, spectral_from_Gω, τ)
println("iω → τ accuracy: ", diff(Gn_to_τ, Gτ_target))
```

## Build DLR basis file
 A set of basis files have been precalculated and stored in the folder [basis](basis/). They cover most of the use cases. For edge cases, you may generate your own basis file use this [script](build.jl).

 In the above script, user can choose the folder to store the generated basis file. To use the new basis file, pass the folder as an argument when creating ``DLRGrid`` struct. More information can be found in the [documentation](https://numericaleft.github.io/Lehmann.jl/dev/lib/dlr/)

## Citation

If this library helps you to create software or publications, please let us know and cite

[1] ["Discrete Lehmann representation of imaginary time Green's functions", Jason Kaye, Kun Chen, and Olivier Parcollet, arXiv:2107.13094](https://arxiv.org/abs/2107.13094)

[2] ["libdlr: Efficient imaginary time calculations using the discrete Lehmann representation", Jason Kaye, Kun Chen and Hugo U.R. Strand, arXiv:2110.06765](https://arxiv.org/abs/2110.06765)

## Related Package
[__libdlr__](https://github.com/jasonkaye/libdlr) by Jason Kaye and Hugo U.R. Strand.

## Questions and Contributions

Contributions are very welcome, as are feature requests and suggestions. Please open an issue if you encounter any problems.
