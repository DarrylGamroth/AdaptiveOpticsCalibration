"""
    VonKarmanAction()

Apply a von Kármán covariance to a vector without assembling the matrix.
Prepare with a `VonKarmanAutoCovarianceSpecification` or
`VonKarmanCrossCovarianceSpecification`, optionally in `KernelExecution`.
Guide samples vary fastest within each guide source. Cross outputs flatten
the dense (fit source, fit sample) axes in Julia order. Covariance entries
are phase rad² at the wavelength defining r₀. Use `plan'` for the adjoint.
Both `process!` and `mul!` overwrite a vector. Supply an independent
workspace to four-argument `process!` for repeated use.
"""
struct VonKarmanAction <: AbstractCalibrationMethod end

struct CovarianceActionPlan{G,K} <: AbstractCalibrationPlan
    geometry::G
    kind::K
end

_covariance_method(::VonKarmanAutoCovarianceSpecification) = VonKarmanAutoCovariance()
_covariance_method(::VonKarmanCrossCovarianceSpecification) = VonKarmanCrossCovariance()
_kind(::VonKarmanAutoCovariance) = Val(:auto)
_kind(::VonKarmanCrossCovariance) = Val(:cross)
_reverse(::Val{:auto}) = Val(:auto)
_reverse(::Val{:cross}) = Val(:adjoint)
_reverse(::Val{:adjoint}) = Val(:cross)

function prepare(::VonKarmanAction, spec::Union{VonKarmanAutoCovarianceSpecification,
        VonKarmanCrossCovarianceSpecification})
    _require_cpu_arrays(spec.guide_coordinates, spec.fractional_cn2)
    spec isa VonKarmanCrossCovarianceSpecification && _require_cpu_arrays(spec.fit_coordinates)
    method = _covariance_method(spec)
    return CovarianceActionPlan(prepare(method, spec), _kind(method))
end

_guide_count(g) = size(g.guide_coordinates, 1) * size(g.guide_coordinates, 2)
_fit_count(g) = size(g.fit_coordinates, 1) * size(g.fit_coordinates, 2)
_action_size(g, ::Val{:auto}) = (_guide_count(g), _guide_count(g))
_action_size(g, ::Val{:cross}) = (_fit_count(g), _guide_count(g))
_action_size(g, ::Val{:adjoint}) = (_guide_count(g), _fit_count(g))
Base.size(p::CovarianceActionPlan) = _action_size(p.geometry, p.kind)
Base.size(p::CovarianceActionPlan, d::Integer) = size(p)[d]
Base.eltype(p::CovarianceActionPlan) = eltype(p.geometry.fractional_cn2)
Base.adjoint(p::CovarianceActionPlan) = CovarianceActionPlan(p.geometry, _reverse(p.kind))
allocate_result(p::CovarianceActionPlan) = similar(p.geometry.fractional_cn2, size(p, 1))
allocate_workspace(p::CovarianceActionPlan) = allocate_result(p)

# Linear indices into (sample, source, layer). Cross rows instead flatten
# (source, sample), matching reshape(Cox, :, guide_count).
@inline function _coordinate_pair(guide, fit, i, j, l, ::Val{:auto})
    offset = (l - 1) * size(guide, 1) * size(guide, 2)
    @inbounds return guide[offset + i], guide[offset + j]
end

@inline function _coordinate_pair(guide, fit, i, j, l, ::Val{:cross})
    source = mod1(i, size(fit, 2))
    sample = div(i - 1, size(fit, 2)) + 1
    offset = (l - 1) * size(guide, 1) * size(guide, 2)
    @inbounds return fit[sample, source, l], guide[offset + j]
end

@inline _coordinate_pair(guide, fit, i, j, l, ::Val{:adjoint}) =
    _coordinate_pair(guide, fit, j, i, l, Val(:cross))

_fit_coordinates(g::VonKarmanAutoCovariancePlan) = nothing
_fit_coordinates(g) = g.fit_coordinates
_geometry_arrays(g::VonKarmanAutoCovariancePlan) = (g.guide_coordinates, g.fractional_cn2)
_geometry_arrays(g) = (g.guide_coordinates, g.fit_coordinates, g.fractional_cn2)

@inline function _covariance_entry(g, i, j, kind)
    value = zero(eltype(g.fractional_cn2))
    @inbounds for l in eachindex(g.fractional_cn2)
        a, b = _coordinate_pair(g.guide_coordinates, _fit_coordinates(g), i, j, l, kind)
        value += _von_karman_layer_covariance(a, b, g.covariance_constant,
            g.zero_separation_covariance, g.inverse_outer_scale_m, g.fractional_cn2[l])
    end
    return value
end

function _covariance_mul!(y, g, x, kind)
    @inbounds for i in eachindex(y)
        total = zero(eltype(y))
        for j in eachindex(x)
            total += _covariance_entry(g, i, j, kind) * x[j]
        end
        y[i] = total
    end
    return y
end

_storage_device(::Array) = :cpu
_storage_device(::AbstractArray) = throw(ArgumentError("expected dense CPU or CUDA vectors"))
_finish_covariance(g) = nothing

function _check_vectors(g, vectors, lengths, retained)
    T = eltype(g.fractional_cn2)
    device = _storage_device(g.fractional_cn2)
    for (v, n) in zip(vectors, lengths)
        v isa AbstractVector{T} || throw(ArgumentError("incompatible vector precision"))
        length(v) == n || throw(DimensionMismatch("incompatible vector length"))
        _storage_device(v) == device || throw(ArgumentError("incompatible vector device"))
    end
    (_any_pair_alias(vectors) || _any_cross_alias(vectors, retained)) &&
        throw(ArgumentError("tomography requires disjoint vector and coefficient storage"))
    return nothing
end

function process!(y::AbstractVector, scratch::AbstractVector, plan::CovarianceActionPlan,
        x::AbstractVector)
    g = plan.geometry
    m, n = size(plan)
    _check_vectors(g, (y, scratch, x), (m, m, n), _geometry_arrays(g))
    _covariance_mul!(scratch, g, x, plan.kind)
    all(isfinite, scratch) || throw(ArgumentError("nonfinite covariance action"))
    copyto!(y, scratch)
    _finish_covariance(g)
    return y
end

mul!(y::AbstractVector, p::CovarianceActionPlan, x::AbstractVector) = process!(y, p, x)
