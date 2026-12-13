# Lai et al. (2021), DO-CRIME. See docs/REFERENCES.md.
# Condition and factor the normalized corrector covariance before publication.
function _condition_covariance!(workspace, plan::InteractionMatrixPlan{T}, input) where {T}
    covariance = workspace.corrector_covariance
    all(isfinite, covariance) || return NonFiniteNormalization
    minimum_variance = covariance[1, 1]
    maximum_variance = minimum_variance
    insufficient_coordinate = 0
    for coordinate in axes(covariance, 1)
        variance = covariance[coordinate, coordinate]
        minimum_variance = min(minimum_variance, variance)
        maximum_variance = max(maximum_variance, variance)
        if iszero(insufficient_coordinate) &&
           variance < plan.criteria.minimum_corrector_variance
            insufficient_coordinate = coordinate
        end
    end
    if !iszero(insufficient_coordinate)
        return _diagnostics(
            T,
            InsufficientCorrectorVariance,
            input,
            minimum_variance,
            maximum_variance,
            zero(T),
            zero(T),
            insufficient_coordinate,
            0
        )
    end

    maximum_correlation = zero(T)
    maximum_row = 0
    maximum_column = 0
    for row in axes(covariance, 1)
        row_deviation = sqrt(covariance[row, row])
        for column in (row + 1):lastindex(covariance, 2)
            column_deviation = sqrt(covariance[column, column])
            correlation = (abs(covariance[row, column]) / row_deviation) /
                          column_deviation
            isfinite(correlation) || return NonFiniteCorrelation
            if correlation > maximum_correlation
                maximum_correlation = correlation
                maximum_row = row
                maximum_column = column
            end
        end
    end
    if maximum_correlation > plan.criteria.maximum_absolute_corrector_correlation
        return _diagnostics(
            T,
            ExcessiveCorrectorCorrelation,
            input,
            minimum_variance,
            maximum_variance,
            maximum_correlation,
            zero(T),
            maximum_row,
            maximum_column
        )
    end

    fill!(workspace.factor, zero(T))
    minimum_pivot = one(T)
    for row in axes(workspace.factor, 1)
        for column in firstindex(workspace.factor, 2):row
            factor_sum = zero(T)
            for index in firstindex(workspace.factor, 2):(column - 1)
                factor_sum += workspace.factor[row, index] * workspace.factor[column, index]
            end
            coefficient = covariance[row, column] - factor_sum
            isfinite(coefficient) || return NonFiniteFactorization
            if row == column
                if coefficient <= zero(T)
                    return _diagnostics(
                        T,
                        NonPositiveDefinite,
                        input,
                        minimum_variance,
                        maximum_variance,
                        maximum_correlation,
                        zero(T),
                        row,
                        0
                    )
                end
                pivot_ratio = coefficient / maximum_variance
                isfinite(pivot_ratio) || return NonFiniteFactorization
                minimum_pivot = min(minimum_pivot, pivot_ratio)
                if pivot_ratio < plan.criteria.minimum_factorization_pivot_ratio
                    return _diagnostics(
                        T,
                        InsufficientFactorizationPivot,
                        input,
                        minimum_variance,
                        maximum_variance,
                        maximum_correlation,
                        minimum_pivot,
                        row,
                        0
                    )
                end
                workspace.factor[row, column] = sqrt(coefficient)
            else
                workspace.factor[row, column] = coefficient /
                                                workspace.factor[column, column]
            end
            isfinite(workspace.factor[row, column]) || return NonFiniteFactorization
        end
    end
    return _diagnostics(
        T,
        Valid,
        input,
        minimum_variance,
        maximum_variance,
        maximum_correlation,
        minimum_pivot
    )
end
