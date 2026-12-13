"""
Statistical electric-field predictions and modal contrast sensitivities for
explicit caller-aligned fields, modes and covariances.
"""
module ContrastBudgets

using LinearAlgebra: Symmetric, eigen!, mul!

import ..AdaptiveOpticsCalibration: AbstractCalibrationMethod, AbstractCalibrationPlan,
    _any_cross_alias, _any_pair_alias, _checked_extent, _require_cpu_arrays,
    allocate_result, allocate_workspace, prepare, process!

export ContrastSpecification, ModalFieldStatistics, FieldStatisticsInputs, FieldStatisticsProduct
export ContrastSensitivity, ContrastSensitivityInputs, ContrastSensitivityProduct
export ModeToleranceAllocation, ModeToleranceSpecification, ModeToleranceInputs, ModeToleranceProduct

"""
    ContrastSpecification(sample_count, mode_count; precision=Float64)

Declare field-response dimensions in sample × real modal-coefficient order.
Use one-based CPU arrays and `Float32` or `Float64`. Sample order may stack
wavelengths or spatial regions. The caller supplies matched optical field
units, coefficient units, mode order, and intensity weights.
"""
struct ContrastSpecification{T<:Union{Float32,Float64}}
    sample_count::Int
    mode_count::Int
    function ContrastSpecification(
        sample_count::Integer, mode_count::Integer; precision::Type{T}=Float64,
    ) where {T<:Union{Float32,Float64}}
        sample_count > 0 && mode_count > 0 ||
            throw(ArgumentError("contrast calculation needs field samples and modes"))
        _checked_extent("field response", sample_count, mode_count)
        return new{T}(sample_count, mode_count)
    end
end

function _contrast_arrays(specification::ContrastSpecification{T}, input) where {T}
    n, m = specification.sample_count, specification.mode_count
    _require_cpu_arrays(input.reference, input.response)
    length(input.reference) == n && size(input.response) == (n, m) ||
        throw(DimensionMismatch("reference field and response require sample × mode order"))
    _require_contrast_finite(Complex{T}, input.reference)
    _require_contrast_finite(Complex{T}, input.response)
    if !isnothing(input.hessian)
        _require_cpu_arrays(input.hessian)
        size(input.hessian) == (n, m, m) ||
            throw(DimensionMismatch("field Hessian requires sample × mode × mode order"))
        _require_contrast_finite(Complex{T}, input.hessian)
        for column in 1:m, row in 1:(column - 1), sample in 1:n
            input.hessian[sample, row, column] == input.hessian[sample, column, row] ||
                throw(ArgumentError("field Hessian must be symmetric in its mode indices"))
        end
    end
    if !isnothing(input.weights)
        _require_cpu_arrays(input.weights)
        length(input.weights) == n || throw(DimensionMismatch("intensity weights"))
        all(value -> isfinite(T(value)) && T(value) >= 0, input.weights) &&
            any(value -> T(value) > 0, input.weights) ||
            throw(ArgumentError("intensity weights must be finite, nonnegative and nonzero"))
    end
    return nothing
end

function _require_contrast_finite(::Type{T}, array) where {T}
    all(value -> isfinite(T(value)), array) ||
        throw(ArgumentError("contrast input is not finite in working precision"))
    return nothing
end

function _contrast_noalias(destinations, sources)
    _require_cpu_arrays(destinations...)
    (_any_pair_alias(destinations) || _any_cross_alias(destinations, sources)) &&
        throw(ArgumentError("contrast destination storage aliases other storage"))
    return nothing
end

include("field_statistics.jl")
include("sensitivity.jl")
include("tolerance_allocation.jl")

end
