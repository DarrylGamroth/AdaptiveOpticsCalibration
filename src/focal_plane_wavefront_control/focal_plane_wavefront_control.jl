"""
Pairwise focal-plane electric-field estimation and electric-field conjugation
from explicit ordered measurements and responses. Plant acquisition and command
adoption belong to the caller.
"""
module FocalPlaneWavefrontControl

import ..Reconstructors
import ..InteractionMatrices: DetectorInteger
using LinearAlgebra: Diagonal, mul!, svd!, adjoint, norm

import ..AdaptiveOpticsCalibration: AbstractCalibrationMethod, AbstractCalibrationPlan,
    _mightalias_any, _any_cross_alias, _any_pair_alias, _checked_extent, _require_cpu_arrays,
    allocate_result, allocate_workspace, prepare, process!

export PairwiseProbing, ProbeStream, ProbeSpecification, PairwiseProbeInputs, PairwiseProbeProduct
export ElectricFieldConjugation, EFCSpecification, EFCInputs, EFCProduct

include("pairwise_probing.jl")
include("electric_field_conjugation.jl")
include("directional.jl")
export DirectionalEFC

end
