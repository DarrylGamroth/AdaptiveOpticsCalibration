include("lift_kernels.jl")
include("lift_storage.jl")
include("lift_reductions.jl")
include("lift_observations.jl")

function AOC.process!(
    result::PhaseRetrieval.LiFTProduct{T},
    workspace::PhaseRetrieval.LiFTKernelWorkspace,
    plan::PhaseRetrieval.LiFTKernelPlan{P},
    inputs::PhaseRetrieval.LiFTInputs{T},
) where {T<:AbstractFloat,P<:PhaseRetrieval.LiFTPlan{T}}
    _lift_validate_kernel_storage(result, workspace, plan, inputs)
    inverse = workspace.inverse
    count = plan.plan.observation_count
    _lift_all_valid!(workspace, plan, inputs.observation; nonnegative=true) ||
        throw(ArgumentError("LiFT observation must contain only finite nonnegative values"))
    if !isnothing(inputs.initial_coefficients)
        _lift_all_valid!(workspace, plan, inputs.initial_coefficients) ||
            throw(ArgumentError("LiFT initial_coefficients must contain only finite values"))
    end
    plan.execution.kernels.copy_rate(
        inverse.observation_rate,
        inputs.observation,
        plan.plan.observation_to_rate_scale,
        count;
        ndrange=count,
    )
    _lift_all_valid!(workspace, plan, inverse.observation_rate; nonnegative=true) ||
        throw(ArgumentError(
            "LiFT rate conversion must produce finite nonnegative observations",
        ))
    if isnothing(inputs.initial_coefficients)
        fill!(inverse.coefficients, zero(T))
    else
        copyto!(inverse.coefficients, inputs.initial_coefficients)
    end
    _lift_static_weights!(workspace, plan, plan.plan.weighting)
    damping_state = PhaseRetrieval._damping_state(plan.plan.damping, T)
    previous_weighted_norm = T(Inf)
    diagnostics = PhaseRetrieval.LiFTDiagnostics{T}(
        zero(T), zero(T), zero(T), zero(T), zero(T), 0, false, false, false,
    )
    for iteration in 1:plan.plan.iterations
        PhaseRetrieval.predict_photon_rate!(
            inverse.model_rate,
            plan.plan.model,
            inverse.model_workspace,
            inverse.coefficients,
        )
        _lift_all_valid!(workspace, plan, inverse.model_rate; nonnegative=true) ||
            throw(ArgumentError("LiFT forward model must predict finite nonnegative photon rates"))
        scale, objective_scale =
            _lift_model_scale!(workspace, plan, plan.plan.model_scaling)
        isfinite(scale) && scale >= zero(T) || throw(ArgumentError(
            "LiFT model scaling must produce a finite nonnegative scale",
        ))
        isfinite(objective_scale) && objective_scale > zero(T) ||
            throw(ArgumentError("LiFT objective scale must be finite and positive"))
        _lift_all_valid!(workspace, plan, inverse.model_rate; nonnegative=true) ||
            throw(ArgumentError(
                "LiFT model scaling must preserve finite nonnegative photon rates",
            ))
        plan.execution.kernels.residual(
            inverse.residual,
            inverse.observation_rate,
            inverse.model_rate,
            count;
            ndrange=count,
        )
        residual_norm = _lift_norm!(workspace, plan, inverse.residual)
        isfinite(residual_norm) ||
            throw(ArgumentError("LiFT residual norm must be finite"))
        _lift_update_weights!(workspace, plan, plan.plan.weighting, iteration)
        _lift_all_valid!(workspace, plan, inverse.sqrt_weights; nonnegative=true) ||
            throw(ArgumentError("LiFT weighting must produce finite nonnegative square-root weights"))
        _lift_jacobian!(workspace, plan, plan.plan.jacobian_method)
        _lift_all_valid!(workspace, plan, inverse.jacobian) || throw(ArgumentError(
            "LiFT forward-model Jacobian must contain only finite values",
        ))
        plan.execution.kernels.scale_array(
            inverse.jacobian,
            scale / objective_scale,
            length(inverse.jacobian);
            ndrange=length(inverse.jacobian),
        )
        _lift_all_valid!(workspace, plan, inverse.jacobian) || throw(ArgumentError(
            "LiFT Jacobian scaling must produce finite values",
        ))
        plan.execution.kernels.apply_weights(
            inverse.jacobian,
            inverse.residual,
            inverse.sqrt_weights,
            count,
            length(plan.plan.mode_indices);
            ndrange=(count, length(plan.plan.mode_indices)),
        )
        weighted_norm = _lift_norm!(workspace, plan, inverse.residual)
        isfinite(weighted_norm) || throw(ArgumentError(
            "LiFT weighted residual norm must be finite",
        ))
        _lift_all_valid!(workspace, plan, inverse.jacobian) &&
            _lift_all_valid!(workspace, plan, inverse.residual) ||
            throw(ArgumentError("LiFT weighted system must contain only finite values"))
        plan.execution.kernels.scale_array(
            inverse.residual,
            inv(objective_scale),
            count;
            ndrange=count,
        )
        mul!(inverse.normal, transpose(inverse.jacobian), inverse.jacobian)
        mul!(inverse.rhs, transpose(inverse.jacobian), inverse.residual)
        _lift_all_valid!(workspace, plan, inverse.normal) &&
            _lift_all_valid!(workspace, plan, inverse.rhs) ||
            throw(ArgumentError("LiFT normal system must contain only finite values"))
        damping_state = PhaseRetrieval._next_damping_state(
            plan.plan.damping,
            damping_state,
            previous_weighted_norm,
            weighted_norm,
        )
        condition, regularization_load = _lift_normal_metrics!(workspace, plan)
        !isnan(condition) && condition >= zero(T) || throw(ArgumentError(
            "LiFT condition ratio must be nonnegative and not NaN",
        ))
        isfinite(regularization_load) && regularization_load >= zero(T) ||
            throw(ArgumentError(
                "LiFT regularization load must be finite and nonnegative",
            ))
        regularization, used_fallback = PhaseRetrieval.solve_lift_normal_device!(
            workspace,
            plan,
            plan.plan.damping,
            damping_state,
            regularization_load,
        )
        isfinite(regularization) && regularization >= zero(T) ||
            throw(ArgumentError(
                "LiFT regularization must be finite and nonnegative",
            ))
        _lift_all_valid!(workspace, plan, inverse.rhs) || throw(ArgumentError(
            "LiFT solve must produce a finite coefficient update",
        ))
        update_norm = _lift_norm!(workspace, plan, inverse.rhs)
        isfinite(update_norm) ||
            throw(ArgumentError("LiFT update norm must be finite"))
        plan.execution.kernels.scatter_update(
            inverse.coefficients,
            inverse.rhs,
            plan.execution.mode_indices,
            length(plan.plan.mode_indices);
            ndrange=length(plan.plan.mode_indices),
        )
        _lift_all_valid!(workspace, plan, inverse.coefficients) || throw(ArgumentError(
            "LiFT coefficient update must produce finite values",
        ))
        coefficient_norm = _lift_norm!(workspace, plan, inverse.coefficients)
        isfinite(coefficient_norm) ||
            throw(ArgumentError("LiFT coefficient norm must be finite"))
        converged = plan.plan.check_convergence &&
            update_norm / max(coefficient_norm, eps(T)) <
            plan.plan.relative_update_tolerance
        diagnostics = PhaseRetrieval.LiFTDiagnostics{T}(
            residual_norm,
            weighted_norm,
            update_norm,
            condition,
            regularization,
            iteration,
            converged,
            false,
            used_fallback,
        )
        previous_weighted_norm = weighted_norm
        converged && break
    end
    plan.execution.kernels.gather(
        result.coefficients,
        inverse.coefficients,
        plan.execution.mode_indices,
        length(plan.plan.mode_indices);
        ndrange=length(plan.plan.mode_indices),
    )
    KernelAbstractions.synchronize(plan.execution.backend)
    result.diagnostics = diagnostics
    return result
end
