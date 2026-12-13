function _lift_reduce!(workspace, plan, source, count, map_operation, pair_operation)
    plan.execution.kernels.map_reduction(
        workspace.reduction_first,
        source,
        map_operation,
        count;
        ndrange=count,
    )
    KernelAbstractions.synchronize(plan.execution.backend)
    first = workspace.reduction_first
    second = workspace.reduction_second
    while count > 1
        next_count = cld(count, 2)
        plan.execution.kernels.pair_reduction(
            second,
            first,
            pair_operation,
            count;
            ndrange=next_count,
        )
        KernelAbstractions.synchronize(plan.execution.backend)
        first, second = second, first
        count = next_count
    end
    copyto!(workspace.host_scalar, 1, first, 1, 1)
    KernelAbstractions.synchronize(plan.execution.backend)
    return workspace.host_scalar[1]
end

_lift_sum!(workspace, plan, source, count=length(source)) =
    _lift_reduce!(workspace, plan, source, count, UInt8(1), UInt8(1))
function _lift_norm!(workspace, plan, source, count=length(source))
    maximum_absolute = _lift_reduce!(
        workspace,
        plan,
        source,
        count,
        UInt8(3),
        UInt8(2),
    )
    iszero(maximum_absolute) && return zero(maximum_absolute)
    plan.execution.kernels.map_scaled_square(
        workspace.reduction_first,
        source,
        maximum_absolute,
        count;
        ndrange=count,
    )
    scaled_sum = _lift_reduce!(
        workspace,
        plan,
        workspace.reduction_first,
        count,
        UInt8(1),
        UInt8(1),
    )
    return maximum_absolute * sqrt(scaled_sum)
end
_lift_maximum!(workspace, plan, source, count=length(source)) =
    _lift_reduce!(workspace, plan, source, count, UInt8(1), UInt8(2))

function _lift_diagonal_reduce!(workspace, plan, matrix, pair_operation)
    count = min(size(matrix)...)
    plan.execution.kernels.map_diagonal_abs(
        workspace.reduction_first,
        matrix,
        count;
        ndrange=count,
    )
    KernelAbstractions.synchronize(plan.execution.backend)
    return _lift_reduce!(
        workspace,
        plan,
        workspace.reduction_first,
        count,
        UInt8(1),
        pair_operation,
    )
end

function _lift_all_valid!(workspace, plan, source; nonnegative::Bool=false)
    count = length(source)
    plan.execution.kernels.invalid(
        workspace.invalid_first,
        source,
        nonnegative,
        count;
        ndrange=count,
    )
    KernelAbstractions.synchronize(plan.execution.backend)
    first = workspace.invalid_first
    second = workspace.invalid_second
    while count > 1
        next_count = cld(count, 2)
        plan.execution.kernels.invalid_pair(
            second,
            first,
            count;
            ndrange=next_count,
        )
        KernelAbstractions.synchronize(plan.execution.backend)
        first, second = second, first
        count = next_count
    end
    copyto!(workspace.host_invalid, 1, first, 1, 1)
    KernelAbstractions.synchronize(plan.execution.backend)
    return iszero(workspace.host_invalid[1])
end
