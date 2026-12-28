"""
    Reconstructors

Compact SVD, modal reconstruction, measurement nulling and noise-weighted
linear reconstruction. The module distinguishes a command-prior covariance from a
corrector stroke metric because they are inverse parameterizations with
different scientific meanings.
"""
module Reconstructors

import LinearAlgebra: mul!
using LinearAlgebra: Adjoint, I, Diagonal, PosDefException, Symmetric, cholesky, dot, lmul!, norm, qr, svd, svdvals
using LinearAlgebra: UpperTriangular, eigen!, issuccess, issymmetric, normalize!, opnorm, qr!, rank
import ..InteractionMatrices
import ..ProbeBases

import ..AdaptiveOpticsCalibration:
    AbstractCalibrationMethod,
    AbstractCalibrationPlan,
    _checked_extent,
    _any_cross_alias,
    _any_pair_alias,
    _require_cpu_arrays,
    allocate_result,
    allocate_workspace,
    reconstructor,
    condition_number,
    effective_rank,
    prepare,
    process,
    process!

include("common.jl")
include("shared_stencil.jl")
include("neighbour_fit.jl")
include("weighted.jl")
include("svd_inverse.jl")
include("modal.jl")
include("projected.jl")
include("projected_action.jl")
include("empirical.jl")
include("iterative_fit.jl")
include("streamed.jl")
include("weighted_fit.jl")
include("representation.jl")
include("separable.jl")
include("stencil_metric.jl")

export SeparableReconstructor, SeparableGrid, SeparableMetric, SharedStencilMetric

export StreamedCorrection, WeightedFit, RepresentationChoice

export IterativeFit, ResidualAction

export EmpiricalCorrection, SeparableMap, SharedStencilFit
export NeighbourFit

export ModalReconstructor, ModalReconstructorInputs, ModalReconstructorProduct
export MeasurementNulling
export ProjectedTrial, ProjectedAction, ProjectedReconstructor, ProjectedReconstructorInputs, ProjectedReconstructorProduct

export ReconstructorSpecification
export MAPReconstructor, MAPReconstructorInputs
export StrokeWeightedTikhonov, StrokeWeightedReconstructorInputs
export ReconstructorPlan, ReconstructorProduct, ReconstructorDiagnostics
export reconstructor, singular_values, tikhonov_gains
export AbstractSVDInverse, ExactPseudoInverse, TSVDInverse, TikhonovInverse
export SVDReconstructorInputs, SVDReconstructorPlan
export SVDReconstructorProduct, SVDReconstructorDiagnostics
export measurement_singular_vectors, corrector_singular_vectors
export spectral_gains, condition_number, effective_rank, truncation_count

end
