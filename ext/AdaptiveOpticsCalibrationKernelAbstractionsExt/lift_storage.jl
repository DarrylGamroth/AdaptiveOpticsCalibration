function _lift_kernel_set(backend, workgroup_size)
    return (
        copy_rate=lift_copy_rate_kernel!(backend, workgroup_size),
        residual=lift_residual_kernel!(backend, workgroup_size),
        inverse_sqrt_variance=
            lift_inverse_sqrt_variance_kernel!(backend, workgroup_size),
        apply_weights=lift_apply_weights_kernel!(backend, workgroup_size),
        scale_array=lift_scale_array_kernel!(backend, workgroup_size),
        shift_coefficient=lift_shift_coefficient_kernel!(backend, 1),
        jacobian_column=lift_jacobian_column_kernel!(backend, workgroup_size),
        scatter_update=lift_scatter_update_kernel!(backend, workgroup_size),
        gather=lift_gather_kernel!(backend, workgroup_size),
        map_reduction=lift_map_reduction_kernel!(backend, workgroup_size),
        map_diagonal_abs=lift_map_diagonal_abs_kernel!(backend, workgroup_size),
        map_scaled_square=lift_map_scaled_square_kernel!(backend, workgroup_size),
        pair_reduction=lift_pair_reduction_kernel!(backend, workgroup_size),
        invalid=lift_invalid_kernel!(backend, workgroup_size),
        invalid_pair=lift_invalid_pair_kernel!(backend, workgroup_size),
    )
end

_validate_lift_kernel_solve_mode(::PhaseRetrieval.AbstractLiFTSolveMode) = nothing
_validate_lift_kernel_solve_mode(::PhaseRetrieval.LiFTSolveQR) = throw(
    ArgumentError("LiFT KernelExecution does not support an explicit QR solve"),
)

_require_lift_weighting_backend(backend, ::PhaseRetrieval.AbstractLiFTWeighting) =
    nothing
_require_lift_weighting_backend(
    backend,
    weighting::PhaseRetrieval.LiFTVarianceMapWeighting,
) = require_backend(backend, weighting.variance)

function AOC.prepare(
    method::PhaseRetrieval.LiFT,
    execution::AOC.KernelExecution{S,B},
) where {
    S<:PhaseRetrieval.LiFTSpecification,
    B<:KernelAbstractions.Backend,
}
    _validate_lift_kernel_solve_mode(method.solve_mode)
    plan = AOC.prepare(method, execution.specification)
    output = PhaseRetrieval.allocate_photon_rate(plan.model)
    require_backend(execution.backend, output)
    _require_lift_weighting_backend(execution.backend, plan.weighting)
    mode_indices = copy_to_backend(execution.backend, plan.mode_indices)
    KernelAbstractions.synchronize(execution.backend)
    prepared_execution = LiFTKernelExecution(
        execution.backend,
        mode_indices,
        _lift_kernel_set(execution.backend, execution.workgroup_size),
        execution.workgroup_size,
    )
    return PhaseRetrieval.LiFTKernelPlan(plan, prepared_execution)
end

AOC.allocate_result(plan::PhaseRetrieval.LiFTKernelPlan) =
    AOC.allocate_result(plan.plan)

function AOC.allocate_workspace(plan::PhaseRetrieval.LiFTKernelPlan{P}) where {T,P<:PhaseRetrieval.LiFTPlan{T}}
    inverse = AOC.allocate_workspace(plan.plan)
    reduction_capacity = max(
        plan.plan.observation_count,
        plan.plan.coefficient_count,
        length(plan.plan.mode_indices),
    )
    invalid_capacity = max(
        reduction_capacity,
        length(inverse.jacobian),
    )
    reduction_first = KernelAbstractions.allocate(
        plan.execution.backend,
        T,
        reduction_capacity,
    )
    reduction_second = similar(reduction_first)
    invalid_first = KernelAbstractions.allocate(
        plan.execution.backend,
        UInt32,
        invalid_capacity,
    )
    invalid_second = similar(invalid_first)
    return PhaseRetrieval.LiFTKernelWorkspace(
        inverse,
        reduction_first,
        reduction_second,
        invalid_first,
        invalid_second,
        Vector{T}(undef, 1),
        Vector{UInt32}(undef, 1),
    )
end

function _lift_validate_kernel_storage(result, workspace, plan, inputs)
    inverse_plan = plan.plan
    inverse_workspace = workspace.inverse
    PhaseRetrieval._validate_result_workspace_structure(
        inverse_plan,
        result,
        inverse_workspace,
        inputs,
    )
    inverse_arrays = PhaseRetrieval._workspace_arrays(inverse_workspace)
    device_scratch = (
        workspace.reduction_first,
        workspace.reduction_second,
        workspace.invalid_first,
        workspace.invalid_second,
    )
    host_scratch = (workspace.host_scalar, workspace.host_invalid)
    scratch = (inverse_arrays..., device_scratch..., host_scratch...)
    plan_arrays = (
        PhaseRetrieval._plan_arrays(inverse_plan.weighting)...,
        plan.execution.mode_indices,
    )
    Base.require_one_based_indexing(
        result.coefficients,
        inputs.observation,
        inverse_arrays...,
        plan.execution.mode_indices,
        device_scratch...,
        host_scratch...,
    )
    eltype(workspace.reduction_first) === eltype(inverse_workspace.normal) &&
        eltype(workspace.reduction_second) === eltype(inverse_workspace.normal) ||
        throw(ArgumentError("LiFT reduction scratch must use the prepared numeric type"))
    eltype(workspace.invalid_first) === UInt32 &&
        eltype(workspace.invalid_second) === UInt32 &&
        eltype(workspace.host_invalid) === UInt32 || throw(ArgumentError(
        "LiFT validity scratch must use UInt32 elements",
    ))
    eltype(workspace.host_scalar) === eltype(inverse_workspace.normal) || throw(
        ArgumentError("LiFT host scalar scratch must use the prepared numeric type"),
    )
    length(workspace.host_scalar) == 1 && length(workspace.host_invalid) == 1 ||
        throw(DimensionMismatch("LiFT host scalar scratch must have length one"))
    KernelAbstractions.get_backend(workspace.host_scalar) ==
        KernelAbstractions.CPU() || throw(ArgumentError(
        "LiFT host scalar scratch must use CPU storage",
    ))
    KernelAbstractions.get_backend(workspace.host_invalid) ==
        KernelAbstractions.CPU() || throw(ArgumentError(
        "LiFT host validity scratch must use CPU storage",
    ))
    require_backend(
        plan.execution.backend,
        result.coefficients,
        inputs.observation,
        inverse_arrays...,
    )
    if !isnothing(inputs.initial_coefficients)
        require_backend(plan.execution.backend, inputs.initial_coefficients)
    end
    require_backend(plan.execution.backend, plan.execution.mode_indices, device_scratch...)
    reduction_capacity = max(
        inverse_plan.observation_count,
        inverse_plan.coefficient_count,
        length(inverse_plan.mode_indices),
    )
    invalid_capacity = max(reduction_capacity, length(inverse_workspace.jacobian))
    length(workspace.reduction_first) >= reduction_capacity &&
        length(workspace.reduction_second) >= reduction_capacity || throw(
        DimensionMismatch("LiFT reduction scratch is smaller than the prepared execution extent"),
    )
    length(workspace.invalid_first) >= invalid_capacity &&
        length(workspace.invalid_second) >= invalid_capacity || throw(
        DimensionMismatch("LiFT validity scratch is smaller than the prepared execution extent"),
    )
    PhaseRetrieval._mightalias_any(result.coefficients, plan_arrays) && throw(
        ArgumentError("LiFT product storage must not alias kernel-plan storage"),
    )
    PhaseRetrieval._any_cross_alias(scratch, plan_arrays) && throw(
        ArgumentError("LiFT workspace storage must not alias kernel-plan storage"),
    )
    PhaseRetrieval._mightalias_any(result.coefficients, device_scratch) && throw(
        ArgumentError("LiFT product storage must not alias kernel scratch"),
    )
    PhaseRetrieval._mightalias_any(inputs.observation, device_scratch) && throw(
        ArgumentError("LiFT observation storage must not alias kernel scratch"),
    )
    if !isnothing(inputs.initial_coefficients)
        PhaseRetrieval._mightalias_any(inputs.initial_coefficients, device_scratch) &&
            throw(ArgumentError(
                "LiFT initial coefficients must not alias kernel scratch",
            ))
    end
    PhaseRetrieval._any_pair_alias(scratch) && throw(
        ArgumentError("LiFT inverse and kernel scratch arrays must not alias"),
    )
    return nothing
end
