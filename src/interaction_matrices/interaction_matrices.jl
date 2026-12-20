"""
    InteractionMatrices

Complete-batch construction and estimation of adaptive-optics interaction
matrices from explicitly associated calibration observations.

This module does not acquire observations, sequence probes, or activate
calibration artifacts.
"""
module InteractionMatrices

import ..AdaptiveOpticsCalibration:
    AbstractCalibrationMethod,
    AbstractCalibrationPlan,
    _checked_extent,
    _any_cross_alias,
    _require_cpu_arrays,
    _float_type,
    _hadamard_order,
    allocate_result,
    allocate_workspace,
    interaction_matrix,
    prepare,
    process,
    process!

include("structured.jl")
include("pairwise_decode.jl")

export PairwiseDecode
include("central_difference.jl")
include("differential_measurement.jl")

export CentralDifference, DifferentialMeasurement

export ZonalPushPull, HadamardPushPull, ResponseSpecification
export ZonalPushPullPlan, HadamardPushPullPlan
export InteractionMatrixProduct, StructuredWorkspace, FastHadamardWorkspace, interaction_matrix
export StructuredInteractionMatrixStatus
export StructuredNotProcessed, StructuredValid
export StructuredNonFiniteResponse, StructuredNonFiniteCalculation

end
