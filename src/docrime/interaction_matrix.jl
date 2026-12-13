# Lai et al. (2021), DO-CRIME. See docs/REFERENCES.md.
function _diagnostics(
        ::Type{T}, status, input, minimum_variance = zero(T), maximum_variance = zero(T),
        maximum_correlation = zero(T), minimum_pivot = zero(T), first_coordinate = 0,
        second_coordinate = 0
) where {T}
    return InteractionMatrixDiagnostics{T}(
        status,
        input.sample_count,
        minimum_variance,
        maximum_variance,
        maximum_correlation,
        minimum_pivot,
        first_coordinate,
        second_coordinate
    )
end

function _publish_status!(output, workspace, diagnostics)
    fill!(workspace.staged_interaction_matrix,
        zero(eltype(workspace.staged_interaction_matrix)))
    copyto!(output, workspace.staged_interaction_matrix)
    workspace.diagnostics = diagnostics
    return nothing
end

"""
    process!(output::AbstractMatrix, plan::InteractionMatrixPlan, covariances)

Return the published `InteractionMatrixStatus`, including `Valid` for a
valid zero estimate. Conditioning rejection publishes a zero matrix with
the rejection status. A staging or solve failure returns an
`InteractionMatrixFailure` without changing `output`. Use the product
form for complete diagnostics.
"""
function process!(
        output::AbstractMatrix{T},
        plan::InteractionMatrixPlan{T},
        input::CovarianceSums
) where {T}
    workspace = allocate_workspace(plan)
    failure = process!(output, workspace, plan, input)
    return isnothing(failure) ? workspace.diagnostics.status : failure
end

"""
    process!(output, workspace, plan::InteractionMatrixPlan, covariances)

Estimate an interaction matrix from a complete coherent covariance window.
Expected conditioning rejections publish a zero matrix and typed diagnostics.
Numerical or representational rejections return [`InteractionMatrixFailure`](@ref)
without changing `output`. Malformed shapes and storage aliases throw without
changing `output`.

Covariance inputs must have one-based axes and must not alias workspace
storage. They may alias `output`: all converted inputs are staged and validated
before `output` is mutated. On successful publication the method returns
`nothing`; diagnostics are available in `workspace.diagnostics`.
"""
function process!(
        output::AbstractMatrix{T},
        workspace::InteractionMatrixWorkspace{T},
        plan::InteractionMatrixPlan{T},
        input::CovarianceSums
) where {T}
    _validate_storage(output, workspace, plan)
    input.sample_count <= typemax(Int) || return SampleCountOutOfRange
    staging_failure = _stage_inputs!(workspace, input, plan, T)
    staging_failure === nothing || return staging_failure
    corrector_sum = workspace.corrector_covariance
    if input.sample_count < 2
        return _publish_status!(
            output,
            workspace,
            _diagnostics(T, InsufficientSamples, input)
        )
    end

    divisor_count = input.sample_count - one(input.sample_count)
    divisor = T(divisor_count)
    isfinite(divisor) && divisor == divisor_count || return SampleCountNotRepresentable
    normalization = inv(divisor)
    @. workspace.corrector_covariance = corrector_sum * normalization
    diagnostics = _condition_covariance!(workspace, plan, input)
    diagnostics isa InteractionMatrixFailure && return diagnostics
    diagnostics.status === Valid || return _publish_status!(output, workspace, diagnostics)

    failure = _solve_response!(workspace, plan, normalization)
    failure === nothing || return failure
    copyto!(output, workspace.staged_interaction_matrix)
    workspace.diagnostics = diagnostics
    return nothing
end

function _solve_response!(workspace, plan, normalization)
    staged = workspace.staged_interaction_matrix
    for measurement in axes(staged, 1)
        for corrector in axes(staged, 2)
            value = staged[measurement, corrector] *
                    normalization * plan.response_scale
            isfinite(value) || return NonFiniteSolve
            workspace.solve_scratch[corrector] = value
        end
        for row in eachindex(workspace.solve_scratch)
            value = workspace.solve_scratch[row]
            for column in firstindex(workspace.solve_scratch):(row - 1)
                value -= workspace.factor[row, column] * workspace.solve_scratch[column]
            end
            value /= workspace.factor[row, row]
            isfinite(value) || return NonFiniteSolve
            workspace.solve_scratch[row] = value
        end
        for row in reverse(eachindex(workspace.solve_scratch))
            value = workspace.solve_scratch[row]
            for column in (row + 1):lastindex(workspace.solve_scratch)
                value -= workspace.factor[column, row] * staged[measurement, column]
            end
            value /= workspace.factor[row, row]
            isfinite(value) || return NonFiniteSolve
            staged[measurement, row] = value
        end
    end
    all(isfinite, staged) || return NonFiniteSolve
    return nothing
end

function _failure_message(failure::InteractionMatrixFailure)
    failure === NonFiniteCrossCovariance &&
        return "measurement-corrector covariance sum must contain only finite values"
    failure === NonFiniteCorrectorCovariance &&
        return "corrector covariance sum must contain only finite values"
    failure === NonSymmetricCorrectorCovariance &&
        return "corrector covariance sum must be symmetric"
    failure === SampleCountNotRepresentable &&
        return "sample count is not represented exactly by the plan element type"
    failure === SampleCountOutOfRange && return "sample count must fit Int"
    failure === NonFiniteNormalization &&
        return "DO-CRIME covariance normalization produced a non-finite value"
    failure === NonFiniteCorrelation &&
        return "DO-CRIME correlation calculation produced a non-finite value"
    failure === NonFiniteFactorization &&
        return "DO-CRIME factorization produced a non-finite value"
    return "DO-CRIME solve produced non-finite values"
end

function process!(
        result::InteractionMatrixProduct{T},
        workspace::InteractionMatrixWorkspace{T},
        plan::InteractionMatrixPlan{T},
        input::CovarianceSums
) where {T}
    failure = process!(result.matrix, workspace, plan, input)
    failure === nothing || throw(ArgumentError(_failure_message(failure)))
    result.diagnostics = workspace.diagnostics
    return result
end
