"""
    ModalFieldStatistics(; full_covariance=false)

Propagate real modal mean and covariance through the linearized complex field
`E₀ + Gc`. Return the variance per sample and the expected intensity
`abs2(E₀ + Gμ) + diag(G C Gᴴ)`. Opt into storing the full complex field
covariance with `full_covariance=true`. The covariance describes the
linearized field even when a field Hessian supplies the additional complete
second-order intensity term.
"""
struct ModalFieldStatistics <: AbstractCalibrationMethod
    full_covariance::Bool
end

ModalFieldStatistics(; full_covariance::Bool=false) = ModalFieldStatistics(full_covariance)

"""
    FieldStatisticsInputs(reference, response, covariance;
                          mean=nothing, hessian=nothing, weights=nothing)

Supply the reference electric field, field-per-coefficient response, and
real coefficient covariance. A covariance vector denotes independent modal
variances. A covariance matrix must be symmetric positive semidefinite and
follows response-column order. `mean` defaults to zero.

The optional complex `hessian[s,j,k]` is the field second derivative in
two modal coefficients, symmetric in `j,k`. Its contraction with
`covariance + mean * mean'` supplies a term in the order-two mean
intensity about the reference. The optional sample weights produce a
weighted expected contrast when the weights include contrast normalization.
Stack spatial/spectral rows with weights that account for both integration
and reference PSF.
"""
struct FieldStatisticsInputs{
    E<:AbstractVector{<:Complex}, G<:AbstractMatrix{<:Complex},
    C<:Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
    M<:Union{Nothing,AbstractVector{<:Real}},
    H<:Union{Nothing,AbstractArray{<:Complex,3}},
    W<:Union{Nothing,AbstractVector{<:Real}},
}
    reference::E
    response::G
    covariance::C
    mean::M
    hessian::H
    weights::W
end

function FieldStatisticsInputs(
    reference, response, covariance; mean=nothing, hessian=nothing, weights=nothing,
)
    return FieldStatisticsInputs(reference, response, covariance, mean, hessian, weights)
end

struct FieldStatisticsPlan{T,F} <: AbstractCalibrationPlan
    specification::ContrastSpecification{T}
end

function prepare(method::ModalFieldStatistics, specification::ContrastSpecification{T}) where {T}
    if method.full_covariance
        _checked_extent("complex field covariance", specification.sample_count,
            specification.sample_count)
    end
    return FieldStatisticsPlan{T,method.full_covariance}(specification)
end

"""
Linearized mean field, marginal field variance, and expected intensities in
sample order. The `curvature_correction` is relative to the linearized-field
intensity and is zero without a field Hessian. The corrected second-order
approximation can be signed outside its domain of applicability.
`field_covariance` is either `nothing` or the full centered complex field
covariance. `expected_contrast` is `nothing` without weights.
"""
mutable struct FieldStatisticsProduct{T,C}
    mean_field::Vector{Complex{T}}
    field_variance::Vector{T}
    expected_intensity::Vector{T}
    curvature_correction::Vector{T}
    field_covariance::C
    expected_contrast::Union{Nothing,T}
end

function allocate_result(plan::FieldStatisticsPlan{T,F}) where {T,F}
    n = plan.specification.sample_count
    covariance = F ? zeros(Complex{T}, n, n) : nothing
    return FieldStatisticsProduct(zeros(Complex{T}, n), zeros(T, n),
        zeros(T, n), zeros(T, n), covariance, nothing)
end

function allocate_workspace(plan::FieldStatisticsPlan{T,F}) where {T,F}
    n, m = plan.specification.sample_count, plan.specification.mode_count
    return F ? zeros(Complex{T}, n, m) : nothing
end

function _modal_deviation(variance, ::Type{T}) where {T}
    isfinite(variance) && variance >= 0 ||
        throw(ArgumentError("modal variances must be finite and nonnegative"))
    σ = T(sqrt(Float64(variance)))
    isfinite(σ) && (iszero(variance) || σ > 0) ||
        throw(ArgumentError("modal standard deviation exceeds working precision"))
    return σ
end

function _covariance_root(covariance::AbstractVector, ::Type{T}, modes) where {T}
    length(covariance) == modes || throw(DimensionMismatch("modal variance length"))
    return [_modal_deviation(covariance[i], T) for i in 1:modes]
end

function _covariance_root(covariance::AbstractMatrix, ::Type{T}, modes) where {T}
    size(covariance) == (modes, modes) || throw(DimensionMismatch("modal covariance extent"))
    # Factor C = D R D in correlation units. A single scale for C can bury
    # a weak mode below eigensolver roundoff even when G amplifies it.
    σ = [_modal_deviation(covariance[i, i], T) for i in 1:modes]
    correlation = Matrix{T}(undef, modes, modes)
    rounding = 16 * eps(T)
    for j in 1:modes
        correlation[j, j] = iszero(σ[j]) ? zero(T) : one(T)
        for i in 1:(j - 1)
            a, b = covariance[i, j], covariance[j, i]
            lo, hi = minmax(σ[i], σ[j])
            if iszero(lo)
                iszero(a) && iszero(b) ||
                    throw(ArgumentError("a zero-variance mode must have zero covariance"))
                correlation[i, j] = zero(T)
                continue
            end
            # Divide by the smaller deviation first to keep valid ratios in range.
            left, right = T(a / lo / hi), T(b / lo / hi)
            max(abs(left), abs(right)) <= 1 + rounding ||
                throw(ArgumentError("invalid modal correlation"))
            abs(left - right) <= rounding ||
                throw(ArgumentError("modal covariance must be symmetric"))
            correlation[i, j] = (left + right) / 2
        end
    end
    decomposition = eigen!(Symmetric(correlation, :U))
    # Allow negative eigenvalues no larger than the eigensolver's roundoff scale.
    spectral_rounding = rounding * maximum(abs, decomposition.values)
    first(decomposition.values) >= -spectral_rounding ||
        throw(ArgumentError("modal covariance must be positive semidefinite"))
    vectors = decomposition.vectors
    for mode in axes(vectors, 2)
        magnitude = sqrt(max(zero(T), decomposition.values[mode]))
        for row in axes(vectors, 1)
            vectors[row, mode] = σ[row] * (vectors[row, mode] * magnitude)
        end
    end
    return vectors
end

_modal_mean(::Nothing, mode, ::Type{T}) where {T} = zero(T)
_modal_mean(mean, mode, ::Type{T}) where {T} = T(mean[mode])

function _modal_second_moment(root::Vector{T}, mean) where {T}
    modes = length(root)
    moment = Matrix{T}(undef, modes, modes)
    for column in 1:modes, row in 1:modes
        moment[row, column] = _modal_mean(mean, row, T) * _modal_mean(mean, column, T)
    end
    for mode in 1:modes
        moment[mode, mode] += abs2(root[mode])
    end
    return moment
end

function _modal_second_moment(root::Matrix{T}, mean) where {T}
    moment = root * transpose(root)
    for column in axes(moment, 2), row in axes(moment, 1)
        moment[row, column] += _modal_mean(mean, row, T) * _modal_mean(mean, column, T)
    end
    return moment
end

function _validate_statistics_inputs(plan, output, workspace, input, ::Type{T}) where {T}
    specification = plan.specification
    n, m = specification.sample_count, specification.mode_count
    _contrast_arrays(specification, input)
    _require_cpu_arrays(input.covariance)
    if !isnothing(input.mean)
        _require_cpu_arrays(input.mean)
        length(input.mean) == m || throw(DimensionMismatch("modal mean length"))
        _require_contrast_finite(T, input.mean)
    end
    outputs = (output.mean_field, output.field_variance, output.expected_intensity,
        output.curvature_correction)
    all(array -> length(array) == n, outputs) ||
        throw(DimensionMismatch("field-statistics product length"))
    if !isnothing(output.field_covariance)
        size(output.field_covariance) == (n, n) && size(workspace) == (n, m) ||
            throw(DimensionMismatch("full field-covariance storage"))
    end
    destinations = filter(!isnothing, (outputs..., output.field_covariance, workspace))
    sources = filter(!isnothing, (input.reference, input.response, input.covariance,
        input.mean, input.hessian, input.weights))
    _contrast_noalias(destinations, sources)
    return nothing
end

function _variance_component(response, root::Vector{T}, sample, mode) where {T}
    return Complex{T}(response[sample, mode]) * root[mode]
end

function _variance_component(response, root::Matrix{T}, sample, mode) where {T}
    component = zero(Complex{T})
    for index in axes(root, 1)
        component += Complex{T}(response[sample, index]) * root[index, mode]
    end
    return component
end

_store_component!(::Nothing, value, sample, mode) = nothing
_store_component!(workspace, value, sample, mode) = (workspace[sample, mode] = value)

_curvature_correction(::Type{T}, ::Nothing, ::Nothing, reference, sample) where {T} = zero(T)

function _curvature_correction(::Type{T}, hessian, moment, reference, sample) where {T}
    contraction = zero(Complex{T})
    for column in axes(moment, 2), row in axes(moment, 1)
        contraction += Complex{T}(hessian[sample, row, column]) * moment[row, column]
    end
    return real(conj(reference) * contraction)
end

_field_covariance!(::Nothing, ::Nothing) = nothing
_field_covariance!(output, workspace) = mul!(output, workspace, adjoint(workspace))

_statistics_weighted_contrast(::AbstractVector, ::Nothing) = nothing

function _statistics_weighted_contrast(output::AbstractVector{T}, weights::AbstractVector) where {T}
    result = zero(T)
    for i in eachindex(output)
        result = muladd(output[i], T(weights[i]), result)
    end
    isfinite(result) || throw(ArgumentError("expected contrast exceeded working precision"))
    return result
end

function process!(
    output::FieldStatisticsProduct{T}, workspace, plan::FieldStatisticsPlan{T,F},
    input::FieldStatisticsInputs,
) where {T,F}
    F == !isnothing(output.field_covariance) == !isnothing(workspace) ||
        throw(ArgumentError("field covariance product and workspace must match the plan"))
    _validate_statistics_inputs(plan, output, workspace, input, T)
    modes = plan.specification.mode_count
    root = _covariance_root(input.covariance, T, modes)
    moment = isnothing(input.hessian) ? nothing : _modal_second_moment(root, input.mean)
    for sample in 1:plan.specification.sample_count
        reference = Complex{T}(input.reference[sample])
        mean = reference
        variance = zero(T)
        for mode in 1:modes
            mean += Complex{T}(input.response[sample, mode]) * _modal_mean(input.mean, mode, T)
            component = _variance_component(input.response, root, sample, mode)
            _store_component!(workspace, component, sample, mode)
            variance += abs2(component)
        end
        correction = _curvature_correction(T, input.hessian, moment, reference, sample)
        intensity = abs2(mean) + variance + correction
        isfinite(intensity) && isfinite(mean) ||
            throw(ArgumentError("expected intensity exceeded working precision"))
        output.mean_field[sample] = mean
        output.field_variance[sample] = variance
        output.curvature_correction[sample] = correction
        output.expected_intensity[sample] = intensity
    end
    _field_covariance!(output.field_covariance, workspace)
    output.expected_contrast = _statistics_weighted_contrast(output.expected_intensity,
        input.weights)
    return output
end
