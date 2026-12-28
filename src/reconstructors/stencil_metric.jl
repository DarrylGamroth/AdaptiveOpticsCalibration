"""
    SharedStencilMetric(metric, width, origins, groups)

Extend a [`SeparableMetric`](@ref) with square shared filters fitted to the
residual of the separable approximation. For each output, provide the
one-based Cartesian origin of a `width × width` input footprint and its
integer group. Positive groups run consecutively from one. Group zero
bypasses the filter. Footprints must lie inside the input grid. Missing
input sites are excluded from both the mean and the correction.

Call `prepare(SeparableReconstructor(...), spec)` and pass the same inputs
as for `SeparableMetric`. The CPU fit uses [`SharedStencilFit`](@ref) with
equal weight per observed coefficient, separately for each channel. It
subtracts the published, rounded filters before fitting noise-weighted
exceptions and protected, flat and residual modes. All error diagnostics
include the filters.

The result owns `compact`, `filters`, `origins` and `groups`. Index filters
by first site axis, second site axis, channel and one-based group. The
last group holds a zero filter for bypass rows. Reuse caller-owned output
via `process!` with workspace `nothing`. Cold processing still allocates.
"""
struct SharedStencilMetric{M<:SeparableMetric,O<:AbstractVector{CartesianIndex{2}},
                           G<:AbstractVector{<:Integer}}
    metric::M
    width::Int
    origins::O
    groups::G
end

struct StencilMetricPlan{T} <: AbstractCalibrationPlan
    metric::MetricPlan{T}
    stencil::SharedStencilPlan
    width::Int
    origins::Vector{CartesianIndex{2}}
    filters::Int
end

function prepare(method::SeparableReconstructor, spec::SharedStencilMetric)
    (; width, origins, groups) = spec
    _require_cpu_arrays(origins, groups)
    grid = spec.metric.grid
    m = length(grid.outputs)
    length(origins) == length(groups) == m ||
        throw(DimensionMismatch("one origin and group per output required"))
    0 < width <= minimum(grid.input_size) && all(g -> 0 <= g <= m, groups) ||
        throw(ArgumentError("invalid stencil width or group"))
    all(p -> all(i -> 1 <= p[i] <= grid.input_size[i] - width + 1, 1:2), origins) ||
        throw(ArgumentError("stencil crosses input boundary"))
    metric = prepare(method, spec.metric)
    n = length(grid.sites)
    taps = _checked_extent("stencil footprint", width, width, grid.channels)
    _checked_extent("registered taps", taps, m)
    count = Int(maximum(groups)) + 1
    _checked_extent("shared filters", taps, count)
    labels = [iszero(g) ? count : Int(g) for g in groups]
    columns = zeros(Int, taps, m)
    lookup = Dict(p => i for (i, p) in enumerate(grid.sites))
    offsets = CartesianIndices((0:(width - 1), 0:(width - 1)))
    for (row, origin) in enumerate(origins)
        iszero(groups[row]) && continue
        for (tap, offset) in enumerate(offsets)
            site = get(lookup, origin + offset, 0)
            iszero(site) && continue
            for channel in 0:(grid.channels - 1)
                columns[tap + channel * length(offsets), row] = site + channel * n
            end
        end
    end
    # The metric stage ranks exceptions after subtraction in the requested precision.
    stencil = prepare(SharedStencilFit(0), (length(metric.sigma), columns, labels))
    return StencilMetricPlan(metric, stencil, width, collect(origins), count)
end

_filter_shape(plan) = (plan.width, plan.width, plan.metric.base.grid.channels, plan.filters)

function allocate_result(plan::StencilMetricPlan{T}) where {T}
    return (; compact=allocate_result(plan.metric), filters=zeros(T, _filter_shape(plan)),
        origins=copy(plan.origins), groups=copy(plan.stencil.groups))
end

allocate_workspace(::StencilMetricPlan) = nothing

function _subtract_stencil!(residual, filters, stencil)
    (; sites, groups) = stencil
    bank = process(stencil, residual).bank
    published = reshape(filters, size(sites, 1), :)
    fill!(published, 0)
    published[:, axes(bank, 2)] .= bank
    all(isfinite, published) || throw(ArgumentError("nonfinite shared filter"))
    for row in eachindex(groups), tap in axes(sites, 1)
        col = sites[tap, row]
        iszero(col) || (residual[row, col] -= published[tap, groups[row]])
    end
    return nothing
end

const StencilMetricResult{T} = NamedTuple{(:compact, :filters, :origins, :groups),
    Tuple{MetricProduct{T},Array{T,4},Vector{CartesianIndex{2}},Vector{Int}}}

function process!(
    result::StencilMetricResult{T}, ::Nothing, plan::StencilMetricPlan{T},
    inputs::Union{Tuple{AbstractMatrix,AbstractMatrix,AbstractVector},
        Tuple{AbstractMatrix,AbstractMatrix,AbstractVector,AbstractArray,AbstractArray}},
) where {T}
    (; compact, filters, origins, groups) = result
    size(filters) == _filter_shape(plan) || throw(DimensionMismatch("invalid filter shape"))
    origins == plan.origins && groups == plan.stencil.groups ||
        throw(ArgumentError("result has different stencil registration"))
    out = (metric_arrays(compact)..., filters, origins, groups)
    metric, stencil = plan.metric, plan.stencil
    fixed = (plan.origins, stencil.sites, stencil.groups, metric.sigma, metric.gram,
        parent(metric.root), metric.base.grid.sites, metric.base.grid.outputs,
        compact.grid.sites, compact.grid.outputs, inputs...)
    (_any_pair_alias(out) || _any_cross_alias(out, fixed)) &&
        throw(ArgumentError("overlapping stencil fit arrays"))
    _metric_fit!(compact, metric, inputs, (filters, stencil))
    return result
end
