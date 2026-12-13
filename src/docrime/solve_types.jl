# Lai et al. (2021), DO-CRIME. See docs/REFERENCES.md.
"""
    ConditioningCriteria(minimum_corrector_variance,
                         maximum_absolute_corrector_correlation,
                         minimum_factorization_pivot_ratio)

Define DO-CRIME covariance-conditioning criteria. Variance is in squared
corrector units; correlation and pivot ratio are dimensionless.
"""
struct ConditioningCriteria{T<:AbstractFloat}
    minimum_corrector_variance::T
    maximum_absolute_corrector_correlation::T
    minimum_factorization_pivot_ratio::T

    function ConditioningCriteria{T}(
            minimum_corrector_variance::Real,
            maximum_absolute_corrector_correlation::Real,
            minimum_factorization_pivot_ratio::Real
    ) where {T<:AbstractFloat}
        minimum_variance = T(minimum_corrector_variance)
        maximum_correlation = T(maximum_absolute_corrector_correlation)
        minimum_pivot = T(minimum_factorization_pivot_ratio)
        isfinite(minimum_variance) && minimum_variance > zero(T) ||
            throw(ArgumentError("minimum_corrector_variance must be finite and positive"))
        isfinite(maximum_correlation) && zero(T) <= maximum_correlation < one(T) ||
            throw(ArgumentError(
                "maximum_absolute_corrector_correlation must be finite and in [0,1)",
            ))
        isfinite(minimum_pivot) && zero(T) < minimum_pivot <= one(T) ||
            throw(ArgumentError(
                "minimum_factorization_pivot_ratio must be finite and in (0,1]",
            ))
        return new{T}(minimum_variance, maximum_correlation, minimum_pivot)
    end
end

function ConditioningCriteria(
        minimum_corrector_variance::Real,
        maximum_absolute_corrector_correlation::Real,
        minimum_factorization_pivot_ratio::Real
)
    T = float(promote_type(
        typeof(minimum_corrector_variance),
        typeof(maximum_absolute_corrector_correlation),
        typeof(minimum_factorization_pivot_ratio)
    ))
    return ConditioningCriteria{T}(
        minimum_corrector_variance,
        maximum_absolute_corrector_correlation,
        minimum_factorization_pivot_ratio
    )
end

"""
Dimensions of a DO-CRIME covariance reduction or solve. The element type `T`
selects the solve representation. [`CenteredCovariance`](@ref) always
accumulates in Float64.
"""
struct CovarianceSpecification{T<:AbstractFloat}
    measurement_count::Int
    corrector_coordinate_count::Int
    function CovarianceSpecification{T}(
            measurements::Integer, correctors::Integer) where {T}
        m = Int(measurements)
        c = Int(correctors)
        m > 0 || throw(ArgumentError("measurement_count must be positive"))
        c > 0 || throw(ArgumentError("corrector_coordinate_count must be positive"))
        _checked_extent("DO-CRIME covariance", m, c)
        _checked_extent("DO-CRIME corrector covariance", c, c)
        return new{T}(m, c)
    end
end

CovarianceSpecification(
    measurements::Integer,
    correctors::Integer,
    ::Type{T} = Float64
) where {T<:AbstractFloat} = CovarianceSpecification{T}(measurements, correctors)

"""Select the open-loop estimator `D = C_mc * C_cc⁻¹`."""
struct OpenLoop{T<:AbstractFloat} <: AbstractCalibrationMethod
    criteria::ConditioningCriteria{T}
end

"""
    ClosedLoop(loop_gain, criteria)

Select the closed-loop estimator `D = g * C_mΔc * C_ΔcΔc⁻¹`, where `Δc`
is the complete exposure-associated corrector command increment.
"""
struct ClosedLoop{T<:AbstractFloat} <: AbstractCalibrationMethod
    loop_gain::T
    criteria::ConditioningCriteria{T}

    function ClosedLoop{T}(
            loop_gain::T,
            criteria::ConditioningCriteria{T}
    ) where {T<:AbstractFloat}
        isfinite(loop_gain) && loop_gain > zero(T) ||
            throw(ArgumentError("loop_gain must be finite and positive"))
        return new{T}(loop_gain, criteria)
    end
end

function ClosedLoop(loop_gain::Real, criteria::ConditioningCriteria{T}) where {T}
    gain = T(loop_gain)
    isfinite(gain) && gain > zero(T) ||
        throw(ArgumentError("loop_gain must be finite and positive"))
    return ClosedLoop{T}(gain, criteria)
end

"""Prepared complete-batch DO-CRIME solve."""
struct InteractionMatrixPlan{T<:AbstractFloat,M<:AbstractCalibrationMethod} <:
       AbstractCalibrationPlan
    measurement_count::Int
    corrector_coordinate_count::Int
    response_scale::T
    criteria::ConditioningCriteria{T}
    method::M
end

function prepare(method::OpenLoop, specification::CovarianceSpecification{T}) where {T}
    criteria = ConditioningCriteria{T}(
        method.criteria.minimum_corrector_variance,
        method.criteria.maximum_absolute_corrector_correlation,
        method.criteria.minimum_factorization_pivot_ratio
    )
    prepared_method = OpenLoop(criteria)
    return InteractionMatrixPlan(
        specification.measurement_count,
        specification.corrector_coordinate_count,
        one(T),
        criteria,
        prepared_method
    )
end

function prepare(method::ClosedLoop, specification::CovarianceSpecification{T}) where {T}
    criteria = ConditioningCriteria{T}(
        method.criteria.minimum_corrector_variance,
        method.criteria.maximum_absolute_corrector_correlation,
        method.criteria.minimum_factorization_pivot_ratio
    )
    gain = T(method.loop_gain)
    isfinite(gain) && gain > zero(T) ||
        throw(ArgumentError("loop_gain must be finite and positive"))
    prepared_method = ClosedLoop(gain, criteria)
    return InteractionMatrixPlan(
        specification.measurement_count,
        specification.corrector_coordinate_count,
        gain,
        criteria,
        prepared_method
    )
end

"""Frozen centered covariance sums from one coherent accumulation window."""
struct CovarianceSums{
    N<:Integer,
    C<:AbstractMatrix{<:Real},
    V<:AbstractMatrix{<:Real}
}
    sample_count::N
    measurement_corrector_cross_covariance_sum::C
    corrector_covariance_sum::V

    function CovarianceSums(sample_count::Integer, cross::C,
            corrector::V) where {
            C<:AbstractMatrix{<:Real},
            V<:AbstractMatrix{<:Real}
    }
        sample_count >= 0 || throw(ArgumentError("sample_count must be nonnegative"))
        return new{typeof(sample_count),C,V}(sample_count, cross, corrector)
    end
end

"""Expected scientific outcome of a DO-CRIME covariance solve."""
@enum InteractionMatrixStatus::UInt8 begin
    Valid
    InsufficientSamples
    InsufficientCorrectorVariance
    ExcessiveCorrectorCorrelation
    NonPositiveDefinite
    InsufficientFactorizationPivot
end

@doc "The covariance window produced a valid interaction matrix." Valid
@doc "The covariance window contains fewer than two samples." InsufficientSamples
@doc "At least one corrector coordinate has insufficient variance." InsufficientCorrectorVariance
@doc "At least one corrector-coordinate pair has excessive absolute correlation." ExcessiveCorrectorCorrelation
@doc "The corrector covariance is not positive definite in the declared ordering." NonPositiveDefinite
@doc "A positive Cholesky pivot is too small relative to the maximum variance." InsufficientFactorizationPivot

"""Numerical or representational rejection from a direct DO-CRIME solve."""
@enum InteractionMatrixFailure::UInt8 begin
    NonFiniteCrossCovariance = 1
    NonFiniteCorrectorCovariance = 2
    NonSymmetricCorrectorCovariance = 3
    SampleCountNotRepresentable = 4
    SampleCountOutOfRange = 5
    NonFiniteNormalization = 6
    NonFiniteCorrelation = 7
    NonFiniteFactorization = 8
    NonFiniteSolve = 9
end

@doc "The measurement--corrector covariance sum contains a non-finite value." NonFiniteCrossCovariance
@doc "The corrector covariance sum contains a non-finite value." NonFiniteCorrectorCovariance
@doc "The corrector covariance sum is not symmetric in the plan representation." NonSymmetricCorrectorCovariance
@doc "The sample covariance divisor is not exactly representable." SampleCountNotRepresentable
@doc "The sample count is outside Julia's native `Int` range." SampleCountOutOfRange
@doc "Sample-covariance normalization produced a non-finite value." NonFiniteNormalization
@doc "Corrector-correlation calculation produced a non-finite value." NonFiniteCorrelation
@doc "Cholesky factorization produced a non-finite value." NonFiniteFactorization
@doc "Triangular interaction-matrix solution produced a non-finite value." NonFiniteSolve

"""Conditioning diagnostics, with one-based corrector coordinates."""
struct InteractionMatrixDiagnostics{T<:AbstractFloat}
    status::InteractionMatrixStatus
    sample_count::Int
    minimum_corrector_variance::T
    maximum_corrector_variance::T
    maximum_absolute_corrector_correlation::T
    minimum_factorization_pivot_ratio::T
    first_corrector_coordinate::Int
    second_corrector_coordinate::Int
end

_initial_diagnostics(::Type{T}) where {T} = InteractionMatrixDiagnostics{T}(
    InsufficientSamples,
    0,
    zero(T),
    zero(T),
    zero(T),
    zero(T),
    0,
    0
)

"""Caller-owned DO-CRIME interaction matrix and conditioning diagnostics."""
mutable struct InteractionMatrixProduct{T<:AbstractFloat}
    matrix::Matrix{T}
    diagnostics::InteractionMatrixDiagnostics{T}
end

"""Return the caller-owned measurement-by-corrector interaction matrix."""
interaction_matrix(result::InteractionMatrixProduct) = result.matrix

function SVDReconstructorInputs(product::InteractionMatrixProduct)
    status = product.diagnostics.status
    status === Valid || throw(ArgumentError("invalid DO-CRIME response: $status"))
    return SVDReconstructorInputs(interaction_matrix(product))
end

"""Replaceable scratch for one complete DO-CRIME solve."""
mutable struct InteractionMatrixWorkspace{T<:AbstractFloat}
    corrector_covariance::Matrix{T}
    factor::Matrix{T}
    staged_interaction_matrix::Matrix{T}
    solve_scratch::Vector{T}
    diagnostics::InteractionMatrixDiagnostics{T}
end

function allocate_result(plan::InteractionMatrixPlan{T}) where {T}
    return InteractionMatrixProduct(
        zeros(T, plan.measurement_count, plan.corrector_coordinate_count),
        _initial_diagnostics(T)
    )
end

function allocate_workspace(plan::InteractionMatrixPlan{T}) where {T}
    correctors = plan.corrector_coordinate_count
    return InteractionMatrixWorkspace(
        zeros(T, correctors, correctors),
        zeros(T, correctors, correctors),
        zeros(T, plan.measurement_count, correctors),
        zeros(T, correctors),
        _initial_diagnostics(T)
    )
end
