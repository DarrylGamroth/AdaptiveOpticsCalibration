# Meimon, Fusco and Mugnier (2010), LIFT. See docs/REFERENCES.md.
@inline function _copy_observation_rate!(
        destination::AbstractArray{T}, observation::AbstractArray{T},
        scale::T) where {T<:AbstractFloat}
    @inbounds @simd for index in eachindex(destination, observation)
        destination[index] = observation[index] * scale
    end
    return destination
end

@inline function _residual!(destination::AbstractVector{T}, observation::AbstractArray{T},
        model::AbstractArray{T}) where {T<:AbstractFloat}
    row = firstindex(destination)
    @inbounds for index in eachindex(observation, model)
        destination[row] = observation[index] - model[index]
        row += 1
    end
    return destination
end

function _model_scale!(::LiFTTotalRateMatching, model::AbstractArray{T},
        observation::AbstractArray{T}) where {T<:AbstractFloat}
    denominator = sum(model)
    scale = denominator > zero(T) ? sum(observation) / denominator : one(T)
    @. model *= scale
    return scale, max(abs(sum(model)), one(T))
end
function _model_scale!(::LiFTPeakRateMatching, model::AbstractArray{T},
        observation::AbstractArray{T}) where {T<:AbstractFloat}
    denominator = maximum(model)
    scale = denominator > zero(T) ? maximum(observation) / denominator : one(T)
    @. model *= scale
    return scale, max(abs(sum(model)), one(T))
end
function _model_scale!(::LiFTPhysicalRatePreservation, model::AbstractArray{T},
        ::AbstractArray{T}) where {T<:AbstractFloat}
    return one(T), max(abs(sum(model)), one(T))
end

function _sqrt_weights!(weights::AbstractVector)
    @inbounds @simd for index in eachindex(weights)
        weights[index] = sqrt(weights[index])
    end
    return weights
end

function _initialize_weights!(weights::AbstractVector{T}, ::LiFTReadNoiseWeighting,
        ::AbstractArray{T}, plan::LiFTPlan{T}) where {T<:AbstractFloat}
    fill!(weights, inv(max(plan.read_noise_rate^2, eps(T))))
    return _sqrt_weights!(weights)
end
function _initialize_weights!(
        weights::AbstractVector{T}, weighting::LiFTVarianceMapWeighting,
        ::AbstractArray{T}, plan::LiFTPlan{T}) where {T<:AbstractFloat}
    scale2 = plan.observation_to_rate_scale^2
    row = firstindex(weights)
    @inbounds for index in eachindex(weighting.variance)
        weights[row] = inv(max(weighting.variance[index] * scale2, eps(T)))
        row += 1
    end
    return _sqrt_weights!(weights)
end
function _initialize_weights!(weights::AbstractVector{T},
        ::Union{LiFTInitialModelWeighting,LiFTIterativeModelWeighting},
        model::AbstractArray{T}, plan::LiFTPlan{T}) where {T<:AbstractFloat}
    row = firstindex(weights)
    @inbounds for index in eachindex(model)
        weights[row] = inv(max(
            model[index] * plan.shot_variance_rate_scale + plan.read_noise_rate^2, eps(T)))
        row += 1
    end
    return _sqrt_weights!(weights)
end

function _update_weights!(weights::AbstractVector, weighting::LiFTInitialModelWeighting,
        model::AbstractArray, plan, iteration::Int)
    iteration == 1 && _initialize_weights!(weights, weighting, model, plan)
    return weights
end
function _update_weights!(weights::AbstractVector, weighting::LiFTIterativeModelWeighting,
        model::AbstractArray, plan, ::Int)
    return _initialize_weights!(weights, weighting, model, plan)
end
_update_weights!(
    weights::AbstractVector, ::Union{LiFTReadNoiseWeighting,LiFTVarianceMapWeighting},
    ::AbstractArray, plan, ::Int) = weights

function _numerical_jacobian!(jacobian::AbstractMatrix{T}, workspace::LiFTWorkspace{T},
        plan::LiFTPlan{T}, step::T) where {T<:AbstractFloat}
    coefficients = workspace.coefficients
    @inbounds for column in axes(jacobian, 2)
        coefficient_index = plan.mode_indices[column]
        coefficients[coefficient_index] += step
        predict_photon_rate!(
            workspace.plus_rate, plan.model, workspace.model_workspace, coefficients)
        coefficients[coefficient_index] -= T(2) * step
        predict_photon_rate!(
            workspace.minus_rate, plan.model, workspace.model_workspace, coefficients)
        coefficients[coefficient_index] += step
        row = firstindex(jacobian, 1)
        for index in eachindex(workspace.plus_rate, workspace.minus_rate)
            jacobian[row, column] = (workspace.plus_rate[index] -
                                     workspace.minus_rate[index]) / (T(2) * step)
            row += 1
        end
    end
    return jacobian
end

function _jacobian!(::LiFTNumericalJacobian, jacobian, workspace, plan)
    return _numerical_jacobian!(
        jacobian, workspace, plan, eltype(jacobian)(plan.jacobian_method.step_m))
end
function _jacobian!(::LiFTAnalyticJacobian, jacobian, workspace, plan)
    return analytic_photon_rate_jacobian!(jacobian, plan.model, workspace.model_workspace,
        workspace.coefficients, plan.mode_indices)
end

function _apply_weights!(jacobian::AbstractMatrix{T}, residual::AbstractVector{T},
        weights::AbstractVector{T}) where {T<:AbstractFloat}
    @inbounds for column in axes(jacobian, 2)
        @simd for row in axes(jacobian, 1)
            jacobian[row, column] *= weights[row]
        end
    end
    @inbounds @simd for index in eachindex(residual, weights)
        residual[index] *= weights[index]
    end
    return nothing
end

_initialize_static_weights!(::Union{LiFTInitialModelWeighting,LiFTIterativeModelWeighting},
    workspace, plan) = nothing
function _initialize_static_weights!(
        weighting::Union{LiFTReadNoiseWeighting,LiFTVarianceMapWeighting}, workspace, plan)
    _initialize_weights!(
        workspace.sqrt_weights, weighting, workspace.observation_rate, plan)
    return nothing
end
