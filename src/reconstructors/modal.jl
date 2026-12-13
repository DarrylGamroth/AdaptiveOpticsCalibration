# Package-defined projected least squares, nulling and two-poke diagnostics. See docs/REFERENCES.md.
"""
    ModalReconstructor(owned_modes, fitted_modes; recovery_modes=Colon(), rtol)

Fit a truncated SVD to the specified interaction-matrix columns and retain
only the owned rows in the full modal reconstructor. Compute recovery against
the owned-mode selector. Evaluate its error on the square submatrix selected
by `recovery_modes` (all coordinates by default). The caller chooses the
modal partition, cutoff and acceptance thresholds.

Use `process(plan, ModalReconstructorInputs(; full_poke, half_poke))`.
The tuple form `process(plan, (full_poke, half_poke))` takes the same order.
This calculation returns a new product and has no in-place form.
"""
struct ModalReconstructor{O,F,R,T<:AbstractFloat} <: AbstractCalibrationMethod
    owned_modes::O
    fitted_modes::F
    recovery_modes::R
    rtol::T
end

ModalReconstructor(owned_modes, fitted_modes; recovery_modes=Colon(), rtol::AbstractFloat) =
    ModalReconstructor(owned_modes, fitted_modes, recovery_modes, rtol)

"""
    ModalReconstructorInputs(; full_poke, half_poke)

Bind two interaction matrices with matching measurement rows and modal
columns. Each column is a signed central difference divided by its own
command span, in measurement units per command unit. The two probe pairs
use amplitudes `±a` and `±a/2`, respectively.

The full-poke matrix determines the fit and recovery. The derivative error
is `norm(full_poke - half_poke) / max(norm(half_poke), eps(T))` for the
prepared precision `T`. Both matrices are borrowed read-only and
must be finite, including columns outside the fitted set.
"""
struct ModalReconstructorInputs{T<:AbstractFloat,F<:AbstractMatrix{T},H<:AbstractMatrix{T}}
    full_poke::F
    half_poke::H

    function ModalReconstructorInputs(;
        full_poke::AbstractMatrix{<:AbstractFloat},
        half_poke::AbstractMatrix{<:AbstractFloat},
    )
        T = eltype(full_poke)
        T === eltype(half_poke) || throw(ArgumentError("poke element types must match"))
        size(full_poke) == size(half_poke) ||
            throw(DimensionMismatch("full- and half-poke matrix sizes must match"))
        return new{T,typeof(full_poke),typeof(half_poke)}(full_poke, half_poke)
    end
end

"""
    ModalReconstructorProduct{T}

Modal inverse and diagnostics in the plan's precision. The reconstructor maps
measurements to modes, with unowned rows zeroed. The retained rank describes
the fitted inverse before row selection. The named tuple preserves field
access and destructuring. Use `reconstructor`, `singular_values` and
`effective_rank` for generic inverse consumers.
"""
const ModalReconstructorProduct{T} = @NamedTuple{
    reconstructor::Matrix{T},
    selection::Matrix{T},
    recovery::Matrix{T},
    recovery_error::T,
    derivative_error::T,
    cross_talk::T,
    retained_rank::Int,
    singular_values::Vector{T},
}

reconstructor(product::ModalReconstructorProduct) = product.reconstructor
singular_values(product::ModalReconstructorProduct) = product.singular_values
effective_rank(product::ModalReconstructorProduct) = product.retained_rank

struct ModalReconstructorPlan{P,R} <: AbstractCalibrationPlan
    inverse::P
    measurements::Int
    modes::Int
    owned::Vector{Int}
    fitted::Vector{Int}
    unowned::Vector{Int}
    recovery_modes::R
end

function mode_indices(indices, modes)
    values = collect(Int, indices)
    !isempty(values) && all(index -> 1 <= index <= modes, values) &&
        allunique(values) || throw(ArgumentError("invalid mode indices"))
    return values
end

recovery_indices(::Colon, modes) = Colon()
recovery_indices(indices, modes) = mode_indices(indices, modes)

function prepare(method::ModalReconstructor, spec::ReconstructorSpecification{T}) where {T}
    measurements, modes = spec.measurement_count, spec.corrector_coordinate_count
    owned = mode_indices(method.owned_modes, modes)
    fitted = mode_indices(method.fitted_modes, modes)
    issubset(owned, fitted) || throw(ArgumentError("every owned mode must be fitted"))
    inverse = prepare(
        TSVDInverse(rtol=T(method.rtol)),
        ReconstructorSpecification(measurements, length(fitted), T),
    )
    return ModalReconstructorPlan(
        inverse, measurements, modes, owned, fitted, setdiff(1:modes, owned),
        recovery_indices(method.recovery_modes, modes),
    )
end

function _derivative_error(full::Matrix{T}, half::Matrix{T}) where {T}
    difference = norm(full - half)
    reference = norm(half)
    if isfinite(difference) && isfinite(reference)
        return difference / max(reference, eps(T))
    end
    # Preserve the relative error when a finite matrix norm exceeds floatmax.
    scale = max(maximum(abs, full), maximum(abs, half))
    scaled_half = half ./ scale
    return norm(full ./ scale .- scaled_half) / max(norm(scaled_half), eps(T) / scale)
end

function process(
    plan::ModalReconstructorPlan,
    (full_poke, half_poke)::Tuple{AbstractMatrix{T},AbstractMatrix{T}},
) where {T<:AbstractFloat}
    return process(plan, ModalReconstructorInputs(; full_poke, half_poke))
end

function process(
    plan::ModalReconstructorPlan{<:SVDReconstructorPlan{T}},
    inputs::ModalReconstructorInputs,
) where {T}
    shape = (plan.measurements, plan.modes)
    full_poke = _validated_matrix(T, inputs.full_poke, shape, "full_poke")
    half_poke = _validated_matrix(T, inputs.half_poke, shape, "half_poke")
    inverse = process(plan.inverse, SVDReconstructorInputs(full_poke[:, plan.fitted]))
    matrix = zeros(T, plan.modes, plan.measurements)
    matrix[plan.fitted, :] .= reconstructor(inverse)
    matrix[plan.unowned, :] .= 0
    selection = zeros(T, plan.modes, plan.modes)
    for mode in plan.owned
        selection[mode, mode] = 1
    end
    recovery = matrix * full_poke
    indices = plan.recovery_modes
    normalization = sqrt(T(length(plan.owned)))
    recovery_error = norm(recovery[indices, indices] - selection[indices, indices]) /
        normalization
    derivative_error = _derivative_error(full_poke, half_poke)
    cross_talk = isempty(plan.unowned) ? zero(T) :
        norm(recovery[plan.owned, plan.unowned]) / normalization
    all(isfinite, recovery) && all(isfinite, (recovery_error, derivative_error, cross_talk)) ||
        throw(ArgumentError("modal reconstruction produced nonfinite diagnostics"))
    return ModalReconstructorProduct{T}((
        matrix, selection, recovery, recovery_error, derivative_error, cross_talk,
        effective_rank(inverse), singular_values(inverse),
    ))
end

"""
    MeasurementNulling(owned_modes; rtol)

Subtract owned-mode command components from unowned probe columns to null
their measured response. Use a full-row-rank TSVD of the owned response and
normalize every resulting command column by its maximum absolute value.
Use `process(plan, (commands, interaction))`. Commands and responses must be
finite in the specification's precision, which also determines the result
precision. This calculation has no in-place form.
"""
struct MeasurementNulling{O,T<:AbstractFloat} <: AbstractCalibrationMethod
    owned_modes::O
    rtol::T
end

MeasurementNulling(owned_modes; rtol::AbstractFloat) = MeasurementNulling(owned_modes, rtol)

struct MeasurementNullingPlan{P} <: AbstractCalibrationPlan
    inverse::P
    measurements::Int
    modes::Int
    owned::Vector{Int}
    unowned::Vector{Int}
end

function prepare(method::MeasurementNulling, spec::ReconstructorSpecification{T}) where {T}
    measurements, modes = spec.measurement_count, spec.corrector_coordinate_count
    owned = mode_indices(method.owned_modes, modes)
    unowned = setdiff(1:modes, owned)
    isempty(unowned) &&
        throw(ArgumentError("measurement nulling requires unowned command modes"))
    inverse = prepare(
        TSVDInverse(rtol=T(method.rtol)),
        ReconstructorSpecification(measurements, length(owned), T),
    )
    return MeasurementNullingPlan(inverse, measurements, modes, owned, unowned)
end

function process(
    plan::MeasurementNullingPlan{<:SVDReconstructorPlan{T}},
    (commands, interaction)::Tuple{AbstractMatrix,AbstractMatrix{<:AbstractFloat}},
) where {T}
    size(commands, 2) == plan.modes &&
        size(interaction) == (plan.measurements, plan.modes) ||
        throw(DimensionMismatch("command columns and response must match the nulling plan"))
    projection = _validated_matrix(T, commands, size(commands), "commands")
    response = _validated_matrix(T, interaction, size(interaction), "interaction")
    owned_response = response[:, plan.owned]
    unowned_response = response[:, plan.unowned]
    inverse = process(plan.inverse, SVDReconstructorInputs(owned_response))
    rank = effective_rank(inverse)
    rank == plan.measurements ||
        throw(ArgumentError("owned response must retain full row rank for measurement nulling"))
    coefficients = Matrix(reconstructor(inverse)) * unowned_response
    projection[:, plan.unowned] .-= projection[:, plan.owned] * coefficients
    scales = [maximum(abs, column) for column in eachcol(projection)]
    all(scale -> isfinite(scale) && scale > 0, scales) && all(isfinite, projection) ||
        throw(ArgumentError("measurement nulling produced null or nonfinite command columns"))
    projection ./= permutedims(scales)
    residual = norm(unowned_response - owned_response * coefficients)
    response_norm = norm(unowned_response)
    isfinite(residual) && isfinite(response_norm) ||
        throw(ArgumentError("measurement nulling produced nonfinite response norms"))
    relative_null_residual =
        iszero(response_norm) ? (iszero(residual) ? zero(T) : T(Inf)) : residual / response_norm
    return (;
        projection, coefficients, scales, relative_null_residual,
        owned_response, unowned_response,
        retained_rank=rank, owned_modes=copy(plan.owned), unowned_modes=copy(plan.unowned),
    )
end
