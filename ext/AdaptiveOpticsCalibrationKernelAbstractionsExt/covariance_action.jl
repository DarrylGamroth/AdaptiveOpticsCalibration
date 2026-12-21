using KernelAbstractions: @groupsize, @localmem, @synchronize, @uniform

# One whole workgroup reduces one row. Empty lanes contribute zero and
# participate in all barriers, including when the group exceeds the row.
@kernel function _covariance_action_kernel!(y, @Const(x), @Const(guide), @Const(fit),
        @Const(weights), constant, zero_covariance, inverse_scale, coefficients, kind, table)
    width = @uniform prod(@groupsize())
    i = @index(Group, Linear)
    lane = @index(Local, Linear)
    partial = @localmem eltype(y) (width,)
    total = zero(eltype(y))
    @inbounds for j in lane:width:length(x)
        value = zero(eltype(y))
        if kind isa AbstractVector
            for s in 1:length(kind), l in 1:length(weights)
                row = (i-1)*length(kind) + s
                a, b = Tomography._coordinate_pair(guide, fit, row, j, l, Val(:cross))
                value += kind[s] * _von_karman_device_layer(a, b, weights[l], constant,
                    zero_covariance, inverse_scale, coefficients)
            end
        else
            for l in 1:length(weights)
                a, b = Tomography._coordinate_pair(guide, fit, i, j, l, kind)
                value += isnothing(table) ?
                    _von_karman_device_layer(a, b, weights[l], constant,
                        zero_covariance, inverse_scale, coefficients) :
                    Tomography._interpolate_layer(table, a, b, weights[l])
            end
        end
        total += value * x[j]
    end
    @inbounds partial[lane] = total
    @synchronize
    # Descend from the largest power of two strictly below width.
    for shift in (8 * sizeof(Int) - leading_zeros(width - 1) - 1):-1:0
        offset = 1 << shift
        if lane <= offset && lane + offset <= width
            @inbounds partial[lane] += partial[lane + offset]
        end
        @synchronize
    end
    if lane == 1
        @inbounds y[i] = partial[1]
    end
end

function AOC.prepare(::Tomography.VonKarmanAction,
        execution::AOC.KernelExecution{S,B}) where
        {S<:Union{Tomography.VonKarmanAutoCovarianceSpecification,
            Tomography.VonKarmanCrossCovarianceSpecification},B<:KernelAbstractions.Backend}
    method = Tomography._covariance_method(execution.specification)
    g = _prepare_von_karman_kernel(method, execution, _covariance_action_kernel!)
    return Tomography.CovarianceActionPlan(g, Tomography._kind(method))
end

Tomography._geometry_arrays(g::AutoVonKarmanKernelPlan) =
    (g.guide_coordinates, g.fractional_cn2)
Tomography._finish_covariance(g::VonKarmanKernelPlan) = KernelAbstractions.synchronize(g.backend)

Tomography._tabulated_mul!(y, g::VonKarmanKernelPlan, x, table) =
    Tomography._covariance_mul!(y, g, x, Val(:auto), table)

function Tomography._covariance_mul!(y, g::VonKarmanKernelPlan, x, kind, table=nothing)
    fit = isnothing(g.fit_coordinates) ? g.guide_coordinates : g.fit_coordinates
    g.covariance_kernel(y, x, g.guide_coordinates, fit, g.fractional_cn2,
        g.covariance_constant, g.zero_separation_covariance, g.inverse_outer_scale_m,
        g.series_coefficients, kind, table; ndrange=Base.checked_mul(g.workgroup_size, length(y)))
    return y
end

function AOC.prepare(method::Tomography.VonKarmanTomography,
        execution::AOC.KernelExecution{S,B}) where
        {S<:Tomography.VonKarmanTomographySpecification,B<:KernelAbstractions.Backend}
    spec = execution.specification
    host = AOC.prepare(method, spec)
    backend = execution.backend
    action = AOC.prepare(Tomography.VonKarmanAction(),
        AOC.KernelExecution(spec.covariance, backend; workgroup_size=execution.workgroup_size))
    projection = Tomography._place_projection(backend, host.projection)
    spectrum = isnothing(host.spectrum) ? nothing :
        map(a -> copy_to_backend(backend, a), host.spectrum)
    plan = Tomography.IterativeTomographyPlan(action.geometry, projection,
        copy_to_backend(backend, host.variance), copy_to_backend(backend, host.inverse_diagonal),
        copy_to_backend(backend, host.fit_weights), copy_to_backend(backend, host.table),
        spectrum, host.fit_action isa NamedTuple ?
            map(a -> copy_to_backend(backend, a), host.fit_action) : host.fit_action,
        isnothing(host.block_inverse) ? nothing :
            Tomography._place_projection(backend, host.block_inverse),
        host.output_scale,
        host.rtol, host.max_iterations)
    KernelAbstractions.synchronize(backend)
    return plan
end

Tomography._place_projection(backend::KernelAbstractions.Backend, P::Matrix) =
    copy_to_backend(backend, P)
Tomography._place_projection(::KernelAbstractions.CPU, P::Tomography.SparseMatrixCSC) = P

Tomography._weighted_cross!(y, g::VonKarmanKernelPlan, x, weights) =
    Tomography._covariance_mul!(y, g, x, weights)
