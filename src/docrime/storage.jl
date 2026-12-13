function _validate_storage(output, workspace, plan)
    expected = (plan.measurement_count, plan.corrector_coordinate_count)
    Base.require_one_based_indexing(output)
    size(output) == expected ||
        throw(DimensionMismatch("DO-CRIME result matrix must have shape $expected"))
    correctors = plan.corrector_coordinate_count
    size(workspace.corrector_covariance) == (correctors, correctors) &&
        size(workspace.factor) == (correctors, correctors) &&
        size(workspace.staged_interaction_matrix) == expected &&
        length(workspace.solve_scratch) == correctors ||
        throw(DimensionMismatch("DO-CRIME workspace has incompatible extents"))
    Base.mightalias(output, workspace.corrector_covariance) &&
        throw(ArgumentError("DO-CRIME result must not alias workspace storage"))
    Base.mightalias(output, workspace.factor) &&
        throw(ArgumentError("DO-CRIME result must not alias workspace storage"))
    Base.mightalias(output, workspace.staged_interaction_matrix) &&
        throw(ArgumentError("DO-CRIME result must not alias workspace storage"))
    Base.mightalias(output, workspace.solve_scratch) &&
        throw(ArgumentError("DO-CRIME result must not alias workspace storage"))
    return nothing
end

function _reject_workspace_alias(input, workspace)
    Base.mightalias(input, workspace.corrector_covariance) && throw(ArgumentError(
        "DO-CRIME covariance inputs must not alias workspace storage",
    ))
    Base.mightalias(input, workspace.factor) && throw(ArgumentError(
        "DO-CRIME covariance inputs must not alias workspace storage",
    ))
    Base.mightalias(input, workspace.staged_interaction_matrix) && throw(ArgumentError(
        "DO-CRIME covariance inputs must not alias workspace storage",
    ))
    Base.mightalias(input, workspace.solve_scratch) && throw(ArgumentError(
        "DO-CRIME covariance inputs must not alias workspace storage",
    ))
    return nothing
end

function _stage_inputs!(workspace, input, plan, ::Type{T}) where {T}
    cross = input.measurement_corrector_cross_covariance_sum
    corrector = input.corrector_covariance_sum
    Base.require_one_based_indexing(cross, corrector)
    size(cross) == (plan.measurement_count, plan.corrector_coordinate_count) ||
        throw(DimensionMismatch("measurement-corrector covariance sum has invalid shape"))
    size(corrector) ==
        (plan.corrector_coordinate_count, plan.corrector_coordinate_count) ||
        throw(DimensionMismatch("corrector covariance sum has invalid shape"))
    _reject_workspace_alias(cross, workspace)
    _reject_workspace_alias(corrector, workspace)

    staged_cross = workspace.staged_interaction_matrix
    for column in 1:plan.corrector_coordinate_count
        for measurement in 1:plan.measurement_count
            value = T(cross[measurement, column])
            isfinite(value) || return NonFiniteCrossCovariance
            staged_cross[measurement, column] = value
        end
    end

    staged_corrector = workspace.corrector_covariance
    for column in 1:plan.corrector_coordinate_count
        for row in 1:plan.corrector_coordinate_count
            value = T(corrector[row, column])
            isfinite(value) || return NonFiniteCorrectorCovariance
            staged_corrector[row, column] = value
        end
    end
    for column in 1:plan.corrector_coordinate_count
        for row in 1:(column - 1)
            staged_corrector[row, column] == staged_corrector[column, row] ||
                return NonSymmetricCorrectorCovariance
        end
    end
    return nothing
end
