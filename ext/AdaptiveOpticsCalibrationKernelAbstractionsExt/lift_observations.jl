function _lift_model_scale!(workspace, plan, ::PhaseRetrieval.LiFTTotalRateMatching)
    observation_sum = _lift_sum!(workspace, plan, workspace.inverse.observation_rate)
    model_sum = _lift_sum!(workspace, plan, workspace.inverse.model_rate)
    T = eltype(workspace.inverse.model_rate)
    scale = model_sum > zero(T) ? observation_sum / model_sum : one(T)
    plan.execution.kernels.scale_array(
        workspace.inverse.model_rate,
        scale,
        plan.plan.observation_count;
        ndrange=plan.plan.observation_count,
    )
    return scale, max(abs(model_sum * scale), one(T))
end


function _lift_model_scale!(workspace, plan, ::PhaseRetrieval.LiFTPeakRateMatching)
    observation_peak = _lift_maximum!(workspace, plan, workspace.inverse.observation_rate)
    model_peak = _lift_maximum!(workspace, plan, workspace.inverse.model_rate)
    T = eltype(workspace.inverse.model_rate)
    scale = model_peak > zero(T) ? observation_peak / model_peak : one(T)
    plan.execution.kernels.scale_array(
        workspace.inverse.model_rate,
        scale,
        plan.plan.observation_count;
        ndrange=plan.plan.observation_count,
    )
    model_sum = _lift_sum!(workspace, plan, workspace.inverse.model_rate)
    return scale, max(abs(model_sum), one(T))
end

function _lift_model_scale!(workspace, plan, ::PhaseRetrieval.LiFTPhysicalRatePreservation)
    T = eltype(workspace.inverse.model_rate)
    model_sum = _lift_sum!(workspace, plan, workspace.inverse.model_rate)
    return one(T), max(abs(model_sum), one(T))
end

function _lift_static_weights!(workspace, plan, ::Union{
    PhaseRetrieval.LiFTInitialModelWeighting,
    PhaseRetrieval.LiFTIterativeModelWeighting,
})
    return nothing
end

function _lift_static_weights!(workspace, plan, ::PhaseRetrieval.LiFTReadNoiseWeighting)
    T = eltype(workspace.inverse.sqrt_weights)
    fill!(
        workspace.inverse.sqrt_weights,
        sqrt(inv(max(plan.plan.read_noise_rate^2, eps(T)))),
    )
    return nothing
end

function _lift_static_weights!(workspace, plan, weighting::PhaseRetrieval.LiFTVarianceMapWeighting)
    count = plan.plan.observation_count
    T = eltype(workspace.inverse.sqrt_weights)
    plan.execution.kernels.inverse_sqrt_variance(
        workspace.inverse.sqrt_weights,
        weighting.variance,
        plan.plan.observation_to_rate_scale^2,
        zero(T),
        eps(T),
        count;
        ndrange=count,
    )
    return nothing
end

function _lift_update_weights!(workspace, plan, ::Union{
    PhaseRetrieval.LiFTReadNoiseWeighting,
    PhaseRetrieval.LiFTVarianceMapWeighting,
}, ::Int)
    return nothing
end

function _lift_update_weights!(workspace, plan, ::PhaseRetrieval.LiFTInitialModelWeighting, iteration::Int)
    isone(iteration) || return nothing
    return _lift_model_weights!(workspace, plan)
end

_lift_update_weights!(workspace, plan, ::PhaseRetrieval.LiFTIterativeModelWeighting, ::Int) =
    _lift_model_weights!(workspace, plan)

function _lift_model_weights!(workspace, plan)
    count = plan.plan.observation_count
    T = eltype(workspace.inverse.sqrt_weights)
    plan.execution.kernels.inverse_sqrt_variance(
        workspace.inverse.sqrt_weights,
        workspace.inverse.model_rate,
        plan.plan.shot_variance_rate_scale,
        plan.plan.read_noise_rate^2,
        eps(T),
        count;
        ndrange=count,
    )
    return nothing
end

function _lift_jacobian!(workspace, plan, ::PhaseRetrieval.LiFTAnalyticJacobian)
    return PhaseRetrieval.analytic_photon_rate_jacobian!(
        workspace.inverse.jacobian,
        plan.plan.model,
        workspace.inverse.model_workspace,
        workspace.inverse.coefficients,
        plan.plan.mode_indices,
    )
end

function _lift_jacobian!(workspace, plan, method::PhaseRetrieval.LiFTNumericalJacobian)
    T = eltype(workspace.inverse.jacobian)
    step = T(method.step_m)
    divisor = T(2) * step
    for column in eachindex(plan.plan.mode_indices)
        plan.execution.kernels.shift_coefficient(
            workspace.inverse.coefficients,
            plan.execution.mode_indices,
            column,
            step;
            ndrange=1,
        )
        PhaseRetrieval.predict_photon_rate!(
            workspace.inverse.plus_rate,
            plan.plan.model,
            workspace.inverse.model_workspace,
            workspace.inverse.coefficients,
        )
        plan.execution.kernels.shift_coefficient(
            workspace.inverse.coefficients,
            plan.execution.mode_indices,
            column,
            -divisor;
            ndrange=1,
        )
        PhaseRetrieval.predict_photon_rate!(
            workspace.inverse.minus_rate,
            plan.plan.model,
            workspace.inverse.model_workspace,
            workspace.inverse.coefficients,
        )
        plan.execution.kernels.shift_coefficient(
            workspace.inverse.coefficients,
            plan.execution.mode_indices,
            column,
            step;
            ndrange=1,
        )
        plan.execution.kernels.jacobian_column(
            workspace.inverse.jacobian,
            workspace.inverse.plus_rate,
            workspace.inverse.minus_rate,
            column,
            divisor,
            plan.plan.observation_count;
            ndrange=plan.plan.observation_count,
        )
    end
    return workspace.inverse.jacobian
end

function _lift_normal_metrics!(workspace, plan)
    maximum_diagonal = _lift_diagonal_reduce!(
        workspace, plan, workspace.inverse.normal, UInt8(2))
    minimum_diagonal = _lift_diagonal_reduce!(
        workspace, plan, workspace.inverse.normal, UInt8(3))
    T = eltype(workspace.inverse.normal)
    condition = iszero(maximum_diagonal) ? T(Inf) :
        maximum_diagonal / max(minimum_diagonal, eps(T))
    diagonal_sum = _lift_diagonal_reduce!(
        workspace, plan, workspace.inverse.normal, UInt8(1))
    mean_diagonal = diagonal_sum / T(size(workspace.inverse.normal, 1))
    regularization_load = max(sqrt(eps(T)) * max(mean_diagonal, one(T)), eps(T))
    return condition, regularization_load
end
