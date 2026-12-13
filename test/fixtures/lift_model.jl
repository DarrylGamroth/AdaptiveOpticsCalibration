import AdaptiveOpticsCalibration.PhaseRetrieval
using AdaptiveOpticsCalibration.PhaseRetrieval: AbstractLiFTForwardModel

"""Frozen affine evaluation of a recorded physical LiFT model and Jacobian."""
struct FrozenLinearizedLiFTModel{
    T<:AbstractFloat,
    R<:AbstractArray{T},
    J<:AbstractMatrix{T},
} <: AbstractLiFTForwardModel{T}
    reference_rate::R
    jacobian::J
end

PhaseRetrieval.coefficient_count(model::FrozenLinearizedLiFTModel) =
    size(model.jacobian, 2)
PhaseRetrieval.observation_axes(model::FrozenLinearizedLiFTModel) =
    axes(model.reference_rate)
PhaseRetrieval.allocate_model_workspace(::FrozenLinearizedLiFTModel) = nothing
PhaseRetrieval.allocate_photon_rate(model::FrozenLinearizedLiFTModel) =
    similar(model.reference_rate)
function PhaseRetrieval.predict_photon_rate!(out, model::FrozenLinearizedLiFTModel,
    ::Nothing, coefficients)
    row = firstindex(model.jacobian, 1)
    @inbounds for index in eachindex(out, model.reference_rate)
        value = model.reference_rate[index]
        for column in axes(model.jacobian, 2)
            value += model.jacobian[row, column] * coefficients[column]
        end
        out[index] = value
        row += 1
    end
    return out
end
function PhaseRetrieval.analytic_photon_rate_jacobian!(jacobian,
    model::FrozenLinearizedLiFTModel, ::Nothing, ::AbstractVector, mode_indices)
    @inbounds for column in axes(jacobian, 2), row in axes(jacobian, 1)
        jacobian[row, column] = model.jacobian[row, mode_indices[column]]
    end
    return jacobian
end
