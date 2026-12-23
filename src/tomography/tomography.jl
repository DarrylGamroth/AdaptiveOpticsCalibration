"""
    Tomography

Tomographic covariance assembly, actions and bounded numerical solves. This
module accepts already ordered, consistently scaled numerical arrays; it does
not derive physical geometry, convert wavelengths, reorder slopes, fit a DM,
or own the frame loop.
"""
module Tomography

import LinearAlgebra: mul!
using LinearAlgebra: Hermitian, cholesky, dot, issuccess, lu, norm
using LinearAlgebra: Diagonal, I, diag
using SparseArrays: SparseMatrixCSC, nonzeros, nzrange, rowvals, sparse
using SpecialFunctions: besselk, gamma

import ..AdaptiveOpticsCalibration:
    AbstractCalibrationMethod,
    AbstractCalibrationPlan,
    _checked_extent,
    _require_cpu_arrays,
    _any_pair_alias,
    _any_cross_alias,
    allocate_result,
    allocate_workspace,
    reconstructor,
    prepare,
    process,
    process!

include("covariance_reconstructor.jl")
include("differential_modes.jl")
include("von_karman_covariance.jl")
include("covariance_action.jl")
import FFTW
include("lattice.jl")
include("iterative.jl")

export VonKarmanAction, VonKarmanTomography, VonKarmanTomographySpecification
export TomographyEstimate

export CovarianceReconstructor
export DifferentialModeFit
export CovarianceReconstructorSpecification, CovarianceReconstructorInputs
export CovarianceReconstructorPlan, CovarianceReconstructorProduct
export CovarianceReconstructorDiagnostics, reconstructor
export VonKarmanAutoCovariance, VonKarmanAutoCovarianceSpecification
export VonKarmanAutoCovariancePlan, VonKarmanAutoCovarianceProduct
export VonKarmanCrossCovariance, VonKarmanCrossCovarianceSpecification
export VonKarmanCrossCovariancePlan, VonKarmanCrossCovarianceProduct
export auto_covariance, cross_covariance

end
