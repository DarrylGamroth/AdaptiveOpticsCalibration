using AdaptiveOpticsCalibration
import AdaptiveOpticsCalibration: allocate_result, allocate_workspace
using CUDA
using KernelAbstractions
using LinearAlgebra
using Test

CUDA.functional() || error("CUDA is not functional on this host")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "..", "gpu", "common.jl"))

selected_domain = isempty(ARGS) ? nothing : length(ARGS) == 1 ? ARGS[1] :
    error("Select at most one accelerator test domain: " *
        join((ACCELERATOR_TEST_DOMAINS..., "operators"), ", "))

if selected_domain in (nothing, "tomography")
    include(joinpath(@__DIR__, "..", "iterative_tomography.jl"))
    IterativeTomographyTests.exercise(CUDA.CuArray, CUDA.CUDABackend())
end

if selected_domain in (nothing, "gain")
    include(joinpath(@__DIR__, "..", "spectral_gains.jl"))
    SpectralGainTests.exercise(CUDA.CuArray)
end

if selected_domain in (nothing, "operators")
    include(joinpath(@__DIR__, "..", "gpu", "spatial_panels.jl"))
    include(joinpath(@__DIR__, "..", "review_regressions.jl"))
    CalibrationReviewTests.exercise(CUDA.CuArray)
    include(joinpath(@__DIR__, "..", "nonlinear_calibration.jl"))
    NonlinearCalibrationTests.exercise(CUDA.CuArray)
    include(joinpath(@__DIR__, "..", "operator_fits.jl"))
    OperatorFitTests.exercise(CUDA.CuArray)
    include(joinpath(@__DIR__, "..", "bounded_calibration.jl"))
    BoundedCalibrationTests.exercise(CUDA.CuArray, CUDA.CUSPARSE.CuSparseMatrixCSR)
    include(joinpath(@__DIR__, "..", "projected_action.jl"))
    ProjectedActionTests.exercise(CUDA.CuArray)
    include(joinpath(@__DIR__, "..", "operator_calibration.jl"))
    OperatorCalibrationTests.exercise(CUDA.CuArray, CUDA.CUDABackend(),
        CUDA.CUSPARSE.CuSparseMatrixCSR)
end

selected_domain == "operators" || run_accelerator_tests(
    CUDA.CUDABackend(),
    CUDA.CuArray,
    CUDA.CuArray,
    phase_retrieval=true,
    domain=selected_domain,
)
