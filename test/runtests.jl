using Lehmann
using Test
using JLD2
using CodecZlib # Load the codec before the compressed JLD2 round trip.

include("spectral.jl")
include("dlr.jl")
include("slr.jl")
include("slr3.jl")
include("slrgrid.jl")
include("slr4.jl")
include("slr_inf.jl")
include("slr_channels.jl")
include("slr_kernel.jl")
include("slr_elliptic.jl")
include("slr_elliptic_fourier.jl")
include("slr_time.jl")
include("slr_exp.jl")
include("slr_exp_accuracy.jl")
