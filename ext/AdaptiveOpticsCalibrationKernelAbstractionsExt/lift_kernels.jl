using KernelAbstractions: @index, @kernel

struct LiFTKernelExecution{B,I,K}
    backend::B
    mode_indices::I
    kernels::K
    workgroup_size::Int
end

@kernel function lift_copy_rate_kernel!(destination, source, scale, count)
    index = @index(Global, Linear)
    if index <= count
        @inbounds destination[index] = source[index] * scale
    end
end

@kernel function lift_residual_kernel!(destination, observation, model, count)
    index = @index(Global, Linear)
    if index <= count
        @inbounds destination[index] = observation[index] - model[index]
    end
end

@kernel function lift_inverse_sqrt_variance_kernel!(
    destination,
    values,
    scale,
    offset,
    floor_value,
    count,
)
    index = @index(Global, Linear)
    if index <= count
        variance = @inbounds values[index] * scale + offset
        @inbounds destination[index] = sqrt(inv(max(variance, floor_value)))
    end
end

@kernel function lift_apply_weights_kernel!(jacobian, residual, weights, rows, columns)
    row, column = @index(Global, NTuple)
    if row <= rows && column <= columns
        weight = @inbounds weights[row]
        @inbounds jacobian[row, column] *= weight
        if column == 1
            @inbounds residual[row] *= weight
        end
    end
end

@kernel function lift_scale_array_kernel!(values, scale, count)
    index = @index(Global, Linear)
    if index <= count
        @inbounds values[index] *= scale
    end
end

@kernel function lift_shift_coefficient_kernel!(coefficients, mode_indices, column, delta)
    if @index(Global, Linear) == 1
        coefficient_index = @inbounds mode_indices[column]
        @inbounds coefficients[coefficient_index] += delta
    end
end

@kernel function lift_jacobian_column_kernel!(jacobian, plus_rate, minus_rate, column, divisor, rows)
    row = @index(Global, Linear)
    if row <= rows
        @inbounds jacobian[row, column] = (plus_rate[row] - minus_rate[row]) / divisor
    end
end

@kernel function lift_scatter_update_kernel!(coefficients, update, mode_indices, count)
    index = @index(Global, Linear)
    if index <= count
        coefficient_index = @inbounds mode_indices[index]
        @inbounds coefficients[coefficient_index] += update[index]
    end
end

@kernel function lift_gather_kernel!(destination, coefficients, mode_indices, count)
    index = @index(Global, Linear)
    if index <= count
        @inbounds destination[index] = coefficients[mode_indices[index]]
    end
end

@kernel function lift_map_reduction_kernel!(destination, source, operation, count)
    index = @index(Global, Linear)
    if index <= count
        value = @inbounds source[index]
        mapped = operation == UInt8(1) ? value :
            operation == UInt8(2) ? value * value : abs(value)
        @inbounds destination[index] = mapped
    end
end

@kernel function lift_map_diagonal_abs_kernel!(destination, matrix, count)
    index = @index(Global, Linear)
    if index <= count
        @inbounds destination[index] = abs(matrix[index, index])
    end
end

@kernel function lift_map_scaled_square_kernel!(destination, source, scale, count)
    index = @index(Global, Linear)
    if index <= count
        value = @inbounds source[index] / scale
        @inbounds destination[index] = value * value
    end
end

@kernel function lift_pair_reduction_kernel!(destination, source, operation, count)
    index = @index(Global, Linear)
    source_index = 2 * index - 1
    first_value = @inbounds source[source_index]
    value = first_value
    if source_index < count
        second_value = @inbounds source[source_index + 1]
        value = operation == UInt8(1) ? first_value + second_value :
            operation == UInt8(2) ? max(first_value, second_value) :
            min(first_value, second_value)
    end
    @inbounds destination[index] = value
end

@kernel function lift_invalid_kernel!(destination, source, require_nonnegative, count)
    index = @index(Global, Linear)
    if index <= count
        value = @inbounds source[index]
        valid = isfinite(value) && (!require_nonnegative || value >= zero(value))
        @inbounds destination[index] = valid ? UInt32(0) : UInt32(1)
    end
end

@kernel function lift_invalid_pair_kernel!(destination, source, count)
    index = @index(Global, Linear)
    source_index = 2 * index - 1
    value = @inbounds source[source_index]
    if source_index < count
        value |= @inbounds source[source_index + 1]
    end
    @inbounds destination[index] = value
end
