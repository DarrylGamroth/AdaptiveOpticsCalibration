"""
    InfluenceGram([support])

Apply MᵀM, or the unnormalized pupil-restricted MᵀΠM, to a command vector.
Prepare with an immutable real influence map M. A Boolean support vector must
use the map's sample order and device. The plan borrows M read-only and
copies the mask. Keep M unchanged for the lifetime of the plan.
"""
struct InfluenceGram{P<:Union{Nothing,AbstractVector{Bool}}} <: AbstractCalibrationMethod
    support::P
end
InfluenceGram() = InfluenceGram(nothing)

"""
    ModalSynthesis()

Prepare with `(M, V)` for a sample-by-command influence map and a
command-by-mode transform. Apply M(Vc) without storing the sampled modal
basis. Both maps are borrowed read-only for the lifetime of the plan.
The result follows the flattened sample order and physical units of M.
Provide any pupil or piston convention in the maps themselves.
"""
struct ModalSynthesis <: AbstractCalibrationMethod end

struct CompositionPlan{T,A,B,P} <: AbstractCalibrationPlan
    outer::A
    inner::B
    support::P
end

function _composition(outer::AbstractMatrix{T}, inner::AbstractMatrix{T}, mask) where
        {T<:AbstractFloat}
    Base.require_one_based_indexing(outer, inner)
    size(outer, 2) == size(inner, 1) || throw(DimensionMismatch("incompatible operator sizes"))
    min(size(inner)..., size(outer, 1)) > 0 || throw(ArgumentError("empty operator"))
    if !isnothing(mask)
        Base.require_one_based_indexing(mask)
        length(mask) == size(inner, 1) || throw(DimensionMismatch("incompatible pupil"))
        any(mask) || throw(ArgumentError("empty pupil"))
    end
    return CompositionPlan{T,typeof(outer),typeof(inner),typeof(mask)}(outer, inner, mask)
end

function prepare(method::InfluenceGram, M::AbstractMatrix)
    mask = isnothing(method.support) ? nothing : copy(method.support)
    return _composition(adjoint(M), M, mask)
end

prepare(::ModalSynthesis, maps::Tuple{AbstractMatrix,AbstractMatrix}) =
    _composition(maps..., nothing)

allocate_result(plan::CompositionPlan{T}) where {T} =
    similar(plan.inner, T, (size(plan.outer, 1),))
allocate_workspace(plan::CompositionPlan{T}) where {T} =
    (intermediate=similar(plan.inner, T, (size(plan.inner, 1),)), staged=allocate_result(plan))

function process!(out::AbstractVector{T}, workspace::NamedTuple, plan::CompositionPlan{T},
                  x::AbstractVector{T}) where {T}
    (; intermediate, staged) = workspace
    writes = (out, intermediate, staged)
    Base.require_one_based_indexing(x, writes...)
    length(x) == size(plan.inner, 2) && length(intermediate) == size(plan.inner, 1) &&
        length(staged) == length(out) == size(plan.outer, 1) ||
        throw(DimensionMismatch("operator vector dimensions disagree"))
    intermediate isa AbstractVector{T} && staged isa AbstractVector{T} ||
        throw(ArgumentError("incompatible operator scratch"))
    sources = (x, plan.outer, plan.inner)
    (_any_pair_alias(writes) || _any_cross_alias(writes, sources) ||
        (!isnothing(plan.support) && _mightalias_any(plan.support, writes))) &&
        throw(ArgumentError("operator writes require disjoint storage"))
    all(isfinite, x) || throw(ArgumentError("nonfinite input"))
    mul!(intermediate, plan.inner, x)
    all(isfinite, intermediate) || throw(ArgumentError("nonfinite intermediate"))
    isnothing(plan.support) || (intermediate .*= plan.support)
    mul!(staged, plan.outer, intermediate)
    all(isfinite, staged) || throw(ArgumentError("nonfinite operator output"))
    return copyto!(out, staged)
end

Base.size(p::CompositionPlan) = (size(p.outer, 1), size(p.inner, 2))
Base.size(p::CompositionPlan, i::Int) = size(p)[i]
Base.eltype(::CompositionPlan{T}) where {T} = T
Base.dataids(p::CompositionPlan) = (Base.dataids(p.outer)..., Base.dataids(p.inner)...,
    (isnothing(p.support) ? () : Base.dataids(p.support))...)
Base.adjoint(p::CompositionPlan) = _composition(adjoint(p.inner), adjoint(p.outer), p.support)
