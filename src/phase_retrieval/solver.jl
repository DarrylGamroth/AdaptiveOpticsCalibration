# Meimon, Fusco and Mugnier (2010), LIFT. See docs/REFERENCES.md.
function process!(result::LiFTProduct{T}, workspace::LiFTWorkspace{T},
        plan::LiFTPlan{T}, inputs::LiFTInputs{T}) where {T<:AbstractFloat}
    _validate_result_workspace(plan, result, workspace, inputs)
    _copy_observation_rate!(
        workspace.observation_rate, inputs.observation, plan.observation_to_rate_scale)
    _all_finite_nonnegative(workspace.observation_rate) || throw(ArgumentError(
        "LiFT rate conversion must produce finite nonnegative observations",
    ))
    if isnothing(inputs.initial_coefficients)
        fill!(workspace.coefficients, zero(T))
    else
        copyto!(workspace.coefficients, inputs.initial_coefficients)
    end
    _initialize_static_weights!(plan.weighting, workspace, plan)
    damping_state = _damping_state(plan.damping, T)
    previous_weighted_norm = T(Inf)
    diagnostics = LiFTDiagnostics{T}(
        zero(T), zero(T), zero(T), zero(T), zero(T), 0, false, false, false)
    for iteration in 1:plan.iterations
        predict_photon_rate!(workspace.model_rate, plan.model,
            workspace.model_workspace, workspace.coefficients)
        _all_finite_nonnegative(workspace.model_rate) ||
            throw(ArgumentError("LiFT forward model must predict finite nonnegative photon rates"))
        scale, objective_scale = _model_scale!(
            plan.model_scaling, workspace.model_rate, workspace.observation_rate)
        isfinite(scale) && scale >= zero(T) || throw(ArgumentError(
            "LiFT model scaling must produce a finite nonnegative scale",
        ))
        isfinite(objective_scale) && objective_scale > zero(T) || throw(ArgumentError(
            "LiFT objective scale must be finite and positive",
        ))
        _all_finite_nonnegative(workspace.model_rate) || throw(ArgumentError(
            "LiFT model scaling must preserve finite nonnegative photon rates",
        ))
        _residual!(workspace.residual, workspace.observation_rate, workspace.model_rate)
        _all_finite(workspace.residual) || throw(ArgumentError(
            "LiFT residual formation must produce finite values",
        ))
        residual_norm = norm(workspace.residual)
        isfinite(residual_norm) || throw(ArgumentError("LiFT residual norm must be finite"))
        _update_weights!(
            workspace.sqrt_weights, plan.weighting, workspace.model_rate, plan, iteration)
        _all_finite_nonnegative(workspace.sqrt_weights) || throw(ArgumentError(
            "LiFT weighting must produce finite nonnegative square-root weights",
        ))
        _jacobian!(plan.jacobian_method, workspace.jacobian, workspace, plan)
        _all_finite(workspace.jacobian) ||
            throw(ArgumentError("LiFT forward-model Jacobian must contain only finite values"))
        @. workspace.jacobian *= scale / objective_scale
        _all_finite(workspace.jacobian) || throw(ArgumentError(
            "LiFT Jacobian scaling must produce finite values",
        ))
        _apply_weights!(workspace.jacobian, workspace.residual, workspace.sqrt_weights)
        _all_finite(workspace.jacobian) && _all_finite(workspace.residual) ||
            throw(ArgumentError("LiFT weighted system must contain only finite values"))
        weighted_norm = norm(workspace.residual)
        isfinite(weighted_norm) || throw(ArgumentError(
            "LiFT weighted residual norm must be finite",
        ))
        @. workspace.residual /= objective_scale
        _all_finite(workspace.residual) || throw(ArgumentError(
            "LiFT normalized residual must contain only finite values",
        ))
        mul!(workspace.normal, transpose(workspace.jacobian), workspace.jacobian)
        mul!(workspace.rhs, transpose(workspace.jacobian), workspace.residual)
        _all_finite(workspace.normal) && _all_finite(workspace.rhs) ||
            throw(ArgumentError("LiFT normal system must contain only finite values"))
        damping_state = _next_damping_state(
            plan.damping, damping_state, previous_weighted_norm, weighted_norm)
        isfinite(damping_state) && damping_state >= zero(T) || throw(ArgumentError(
            "LiFT damping state must be finite and nonnegative",
        ))
        condition, regularization, used_qr, used_fallback = _solve!(
            plan.solve_mode, workspace, plan.damping, damping_state)
        !isnan(condition) && condition >= zero(T) || throw(ArgumentError(
            "LiFT condition ratio must be nonnegative and not NaN",
        ))
        isfinite(regularization) && regularization >= zero(T) || throw(ArgumentError(
            "LiFT regularization must be finite and nonnegative",
        ))
        _all_finite(workspace.rhs) || throw(ArgumentError(
            "LiFT solve must produce a finite coefficient update",
        ))
        update_norm = norm(workspace.rhs)
        isfinite(update_norm) || throw(ArgumentError("LiFT update norm must be finite"))
        @inbounds for index in eachindex(workspace.rhs)
            workspace.coefficients[plan.mode_indices[index]] += workspace.rhs[index]
        end
        _all_finite(workspace.coefficients) || throw(ArgumentError(
            "LiFT coefficient update must produce finite values",
        ))
        coefficient_norm = norm(workspace.coefficients)
        isfinite(coefficient_norm) ||
            throw(ArgumentError("LiFT coefficient norm must be finite"))
        converged = plan.check_convergence &&
                    update_norm / max(coefficient_norm, eps(T)) <
                    plan.relative_update_tolerance
        diagnostics = LiFTDiagnostics{T}(
            residual_norm, weighted_norm, update_norm, condition,
            regularization, iteration, converged, used_qr, used_fallback)
        previous_weighted_norm = weighted_norm
        converged && break
    end
    @inbounds @simd for index in eachindex(result.coefficients)
        result.coefficients[index] = workspace.coefficients[plan.mode_indices[index]]
    end
    result.diagnostics = diagnostics
    return result
end
