"""
    WeightedFit(; rtol, max_iterations, damping=1)

Prepare with (D, W, B, prototype) to solve for a = Bz minimizing
‖W(D Bz − s)‖² + damping²‖z‖². W whitens measurements. B is a prior
square root for MAP with unit damping, or an inverse stroke factor.
Positive vectors give diagonal factors. Matrices and their adjoints must
support mul! and are borrowed read-only. The prototype selects vector
storage. The relative normal residual is measured in z coordinates.
"""
struct WeightedFit{M} <: AbstractCalibrationMethod
    fit::M
end
WeightedFit(; rtol, max_iterations, damping=1) =
    WeightedFit(IterativeFit(; rtol, max_iterations, damping))

struct WeightedFitPlan{A,W,B,V,M} <: AbstractCalibrationPlan
    response::A
    whitening::W
    transform::B
    storage::V
    method::M
end

function _factor(v::AbstractVector)
    all(x -> isfinite(x) && x > 0, v) || throw(ArgumentError("invalid diagonal factor"))
    return Diagonal(copy(v))
end
_factor(A::AbstractMatrix) = A

function prepare(method::WeightedFit, (D, W, B, prototype)::Tuple{
        AbstractMatrix{T},AbstractVecOrMat{T},AbstractVecOrMat{T},AbstractArray{T}}) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(D, W, B, prototype)
    m, n = size(D)
    L, H = _factor(W), _factor(B)
    m > 0 && n > 0 && size(L) == (m, m) && size(H) == (n, n) ||
        throw(DimensionMismatch("response and weight sizes"))
    fit = method.fit
    config = IterativeFit(rtol=T(fit.rtol), max_iterations=fit.max_iterations,
        damping=T(fit.damping))
    return WeightedFitPlan(D, L, H, similar(prototype, T, 0), config)
end

function allocate_result(p::WeightedFitPlan)
    return FitEstimate(similar(p.storage, size(p.response, 2)), 0, one(eltype(p.storage)))
end

function allocate_workspace(p::WeightedFitPlan)
    m, n = size(p.response)
    v = p.storage
    return (; solve=_fit_scratch(v, m, n), rhs=similar(v, m),
        measurements=similar(v, m), commands=similar(v, n),
        forward=_product_workspace(p.response, v),
        reverse=_product_workspace(p.response', v))
end

struct WeightedProduct{P,W}
    plan::P
    work::W
end
struct WeightedAdjoint{A}
    map::A
end
Base.adjoint(M::WeightedProduct) = WeightedAdjoint(M)

function mul!(out::AbstractVector, M::WeightedProduct, x::AbstractVector)
    p, w = M.plan, M.work
    mul!(w.commands, p.transform, x)
    _product!(w.measurements, w.forward, p.response, w.commands)
    return mul!(out, p.whitening, w.measurements)
end

function mul!(out::AbstractVector, A::WeightedAdjoint, y::AbstractVector)
    p, w = A.map.plan, A.map.work
    mul!(w.measurements, adjoint(p.whitening), y)
    _product!(w.commands, w.reverse, adjoint(p.response), w.measurements)
    return mul!(out, adjoint(p.transform), w.commands)
end

function process!(out::FitEstimate, w::NamedTuple, p::WeightedFitPlan, b::AbstractVector)
    m, n = size(p.response)
    retained = (p.response, p.whitening, p.transform)
    _check_product(w.forward, p.response)
    _check_product(w.reverse, p.response')
    extra = (w.commands, w.measurements, b)
    Base.require_one_based_indexing(extra...)
    for (a, k) in zip(extra, (n, m, m))
        a isa typeof(p.storage) && length(a) == k || throw(DimensionMismatch("weighted fit storage"))
    end
    extra = (extra..., w.forward..., w.reverse...)
    all(v -> v isa typeof(p.storage), (w.forward..., w.reverse...)) ||
        throw(ArgumentError("weighted product storage"))
    (_any_pair_alias(extra) || _any_cross_alias(extra, retained)) &&
        throw(ArgumentError("weighted fit overlap"))
    _fit_check(out.commands, w.solve, w.rhs, m, n, p.storage, (retained..., extra...))
    mul!(w.rhs, p.whitening, b)
    it, err = _cgls!(w.solve, WeightedProduct(p, w), w.rhs, p.method)
    mul!(w.commands, p.transform, w.solve.candidate)
    all(isfinite, w.commands) || throw(ArgumentError("nonfinite physical command"))
    copyto!(out.commands, w.commands)
    out.iterations, out.relative_residual = it, err
    return out
end

# Each workspace constructs its own scratch-bearing physical map. Neither
# the measurement nor the working Fourier buffers belong to the plan.
struct OpticalFitPlan{F,M,A,W,B} <: AbstractCalibrationPlan
    response::F
    method::M
    reference::A
    whitening::W
    transform::B
end

function allocate_result(p::OpticalFitPlan)
    return FitEstimate(similar(p.transform), 0, one(eltype(p.transform)))
end

function allocate_workspace(p::OpticalFitPlan)
    operator = p.response()
    fit = prepare(p.method, (operator, p.whitening, p.transform, p.transform))
    return (; owner=p, fit, solve=allocate_workspace(fit), rhs=similar(p.transform, size(operator, 1)))
end

function _optical_rhs!(rhs, reference::AbstractArray{T}, data) where {T<:Real}
    rhs .= vec(data) .- vec(reference)
end

function _optical_rhs!(rhs, target::AbstractArray{<:Complex}, data)
    n = length(target)
    a, b = vec(target), vec(data)
    view(rhs, 1:n) .= real.(a) .- real.(b)
    view(rhs, n+1:2n) .= imag.(a) .- imag.(b)
end

function process!(out::FitEstimate, w::NamedTuple, p::OpticalFitPlan, data::AbstractArray)
    w.owner === p || throw(ArgumentError("optical workspace belongs to another linearization"))
    typeof(data) === typeof(p.reference) && axes(data) == axes(p.reference) ||
        throw(DimensionMismatch("optical sample storage"))
    scratch = (out.commands, w.rhs, w.solve.rhs, w.solve.commands,
        w.solve.measurements, w.solve.forward..., w.solve.reverse...,
        values(w.solve.solve)...)
    (_any_pair_alias(scratch) ||
        _any_cross_alias(scratch, (data, p.reference, p.transform, p.whitening))) &&
        throw(ArgumentError("optical fit overlap"))
    _optical_rhs!(w.rhs, p.reference, data)
    return process!(out, w.solve, w.fit, w.rhs)
end
