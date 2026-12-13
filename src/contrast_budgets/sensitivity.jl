"""
    ContrastSensitivity(; include_optical_curvature=false)

Calculate the real symmetric PASTIS matrix `Re(Gᴴ W G)`, the linear
contrast sensitivity, and the weighted reference contrast. If requested,
also calculate the order-two physical intensity coefficient matrix from an
explicit complex field Hessian. The PASTIS matrix is positive semidefinite
for nonnegative weights. The physical optical curvature matrix may be
indefinite about a nonzero reference field.
"""
struct ContrastSensitivity <: AbstractCalibrationMethod
    include_optical_curvature::Bool
end

ContrastSensitivity(; include_optical_curvature::Bool=false) =
    ContrastSensitivity(include_optical_curvature)

"""
    ContrastSensitivityInputs(reference, response, weights; hessian=nothing)

Supply the complex reference and sample × mode response in matched field
units. Nonnegative sample weights include quadrature, spectral and reference
PSF factors for the desired contrast. The optional complex sample × mode ×
mode Hessian contains the field second derivative in each pair of modal
coefficients.
"""
struct ContrastSensitivityInputs{
    E<:AbstractVector{<:Complex}, G<:AbstractMatrix{<:Complex},
    W<:AbstractVector{<:Real}, H<:Union{Nothing,AbstractArray{<:Complex,3}},
}
    reference::E
    response::G
    weights::W
    hessian::H
end

function ContrastSensitivityInputs(reference, response, weights; hessian=nothing)
    return ContrastSensitivityInputs(reference, response, weights, hessian)
end

struct ContrastSensitivityPlan{T,C} <: AbstractCalibrationPlan
    specification::ContrastSpecification{T}
    rows::Int
end

function prepare(method::ContrastSensitivity, specification::ContrastSpecification{T}) where {T}
    n, m = specification.sample_count, specification.mode_count
    rows = _checked_extent("real field response rows", 2, n)
    _checked_extent("weighted field response", rows, m)
    _checked_extent("modal contrast matrix", m, m)
    return ContrastSensitivityPlan{T,method.include_optical_curvature}(specification, rows)
end

"""
Scalar `reference_contrast`, modal `linear_term`, and real
`pastis_matrix`. When requested, `quadratic_matrix` is the PASTIS matrix
plus the optical curvature. For matrix `M` in either approximation, the
mean prediction is reference contrast + `dot(linear_term, mean)
+ dot(mean, M * mean) + tr(M * covariance)`.
"""
mutable struct ContrastSensitivityProduct{T,C}
    reference_contrast::T
    linear_term::Vector{T}
    pastis_matrix::Matrix{T}
    quadratic_matrix::C
end

function allocate_result(plan::ContrastSensitivityPlan{T,C}) where {T,C}
    m = plan.specification.mode_count
    quadratic = C ? zeros(T, m, m) : nothing
    return ContrastSensitivityProduct(zero(T), zeros(T, m), zeros(T, m, m), quadratic)
end

function allocate_workspace(plan::ContrastSensitivityPlan{T}) where {T}
    return zeros(T, plan.rows, plan.specification.mode_count)
end

function _validate_sensitivity(plan::ContrastSensitivityPlan{T,C}, output, workspace, input) where {T,C}
    n, m = plan.specification.sample_count, plan.specification.mode_count
    C == !isnothing(input.hessian) == !isnothing(output.quadratic_matrix) ||
        throw(ArgumentError("optical curvature input and product must match the plan"))
    _contrast_arrays(plan.specification, input)
    length(output.linear_term) == m && size(output.pastis_matrix) == (m, m) &&
        size(workspace) == (plan.rows, m) || throw(DimensionMismatch("sensitivity storage"))
    if C
        size(output.quadratic_matrix) == (m, m) ||
            throw(DimensionMismatch("optical curvature storage"))
    end
    sources = filter(!isnothing, (input.reference, input.response, input.weights, input.hessian))
    destinations = filter(!isnothing, (output.linear_term, output.pastis_matrix,
        output.quadratic_matrix, workspace))
    _contrast_noalias(destinations, sources)
    return nothing
end

_intensity_quadratic!(::Nothing, pastis, input) = nothing

function _intensity_quadratic!(destination::Matrix{T}, pastis, input) where {T}
    for column in axes(pastis, 2), row in 1:column
        value = pastis[row, column]
        for sample in eachindex(input.weights)
            sqrt_weight = sqrt(T(input.weights[sample]))
            ref = sqrt_weight * Complex{T}(input.reference[sample])
            curvature = sqrt_weight * Complex{T}(input.hessian[sample, row, column])
            value += real(conj(ref) * curvature)
        end
        destination[row, column] = destination[column, row] = value
    end
    _require_contrast_finite(T, destination)
    return nothing
end

function process!(
    output::ContrastSensitivityProduct{T}, workspace::Matrix{T},
    plan::ContrastSensitivityPlan{T}, input::ContrastSensitivityInputs,
) where {T}
    _validate_sensitivity(plan, output, workspace, input)
    n, m = plan.specification.sample_count, plan.specification.mode_count
    fill!(output.linear_term, zero(T))
    output.reference_contrast = zero(T)
    for sample in 1:n
        # Apply quadrature to each amplitude before forming any square or
        # product. A finite weighted term can have an unrepresentable
        # unweighted intensity, even when the weight is exactly zero.
        sqrt_weight = sqrt(T(input.weights[sample]))
        reference = sqrt_weight * Complex{T}(input.reference[sample])
        output.reference_contrast += abs2(reference)
        for mode in 1:m
            derivative = sqrt_weight * Complex{T}(input.response[sample, mode])
            workspace[sample, mode] = real(derivative)
            workspace[sample + n, mode] = imag(derivative)
            output.linear_term[mode] += 2 * real(conj(reference) * derivative)
        end
    end
    mul!(output.pastis_matrix, transpose(workspace), workspace)
    _require_contrast_finite(T, output.pastis_matrix)
    _require_contrast_finite(T, output.linear_term)
    isfinite(output.reference_contrast) ||
        throw(ArgumentError("reference contrast exceeded working precision"))
    _intensity_quadratic!(output.quadratic_matrix, output.pastis_matrix, input)
    return output
end
