"""
    ProbeBlocks(method)

Generate signed zonal, balanced Hadamard or spatial sinusoidal commands by
one-based exposure index. Prepare with the wrapped method's specification
(or no specification for zonal and Hadamard). `process(plan, j)` returns a
command vector. A contiguous range selects exposure rows of a matrix.
Use `process!(out, plan, rows)` for caller-owned storage. The default result
is a single vector. No sequence or sampled Fourier table is retained.
"""
struct ProbeBlocks{M<:Union{ZonalPushPull,HadamardPushPull,SpatialSinusoidalPushPull}} <:
       AbstractCalibrationMethod
    method::M
end

struct ProbeBlockPlan{T,K,D,B} <: AbstractCalibrationPlan
    kind::K
    data::D
    exposure_count::Int
    corrector_count::Int
    backend::B
    workgroup_size::Int
end

function _block_plan(kind, data, rows, columns, backend=nothing, group=1)
    return ProbeBlockPlan{eltype(first(data)),typeof(kind),typeof(data),typeof(backend)}(
        kind, data, rows, columns, backend, group)
end

_kind(::ZonalPushPull) = Val(:zonal)
_kind(::HadamardPushPull) = Val(:hadamard)

function prepare(method::ProbeBlocks{<:Union{ZonalPushPull,HadamardPushPull}}, ::Nothing=nothing)
    plan = prepare(method.method)
    return _block_plan(_kind(method.method), (plan.amplitudes,),
        2 * plan.pattern_count, plan.corrector_coordinate_count)
end

prepare(method::ProbeBlocks{<:SpatialSinusoidalPushPull}, spec::SpatialSinusoidalSpecification) =
    _spatial_plan(method.method, spec, Val(false))

@inline _positive(::Val{:zonal}, i, k, a) = i == k ? a[k] : zero(eltype(a))
@inline _positive(::Val{:hadamard}, i, k, a) =
    iseven(count_ones((i - 1) & k)) ? a[k] : -a[k]

@inline function _positive(::Val{:spatial}, i, k, a, x, f, divisors)
    j = (i + 1) ÷ 2
    phase = eltype(a)(2) * (f[j, 1] * x[k, 1] + f[j, 2] * x[k, 2])
    sample = isodd(i) ? sinpi(phase) : cospi(phase)
    return a[i] * (sample / divisors[i])
end

@inline function _signed(kind, row, k, data)
    value = _positive(kind, (row + 1) ÷ 2, k, data...)
    return isodd(row) ? value : -value
end

allocate_result(plan::ProbeBlockPlan) = similar(first(plan.data), plan.corrector_count)
allocate_workspace(::ProbeBlockPlan) = nothing

function _check_rows(plan, rows)
    1 <= first(rows) <= last(rows) <= plan.exposure_count ||
        throw(ArgumentError("expected a nonempty range of signed exposures"))
end

function process(plan::ProbeBlockPlan, rows::UnitRange{Int})
    _check_rows(plan, rows)
    return process!(similar(first(plan.data), length(rows), plan.corrector_count), plan, rows)
end

function process!(out::AbstractVector{T}, ::Nothing, plan::ProbeBlockPlan{T}, j::Int) where {T}
    Base.require_one_based_indexing(out)
    process!(reshape(out, 1, :), nothing, plan, j:j)
    return out
end

function process!(out::AbstractMatrix{T}, ::Nothing, plan::ProbeBlockPlan{T},
                  rows::UnitRange{Int}) where {T}
    _check_rows(plan, rows)
    Base.require_one_based_indexing(out)
    size(out) == (length(rows), plan.corrector_count) ||
        throw(DimensionMismatch("probe block must match exposure and corrector counts"))
    _mightalias_any(out, plan.data) && throw(ArgumentError("probe output aliases its plan"))
    _write_block!(plan.backend, out, plan, first(rows))
    return out
end

function _write_block!(::Nothing, out, plan, start)
    _require_cpu_arrays(out)
    for k in axes(out, 2), i in axes(out, 1)
        out[i, k] = _signed(plan.kind, start + i - 1, k, plan.data)
    end
end
