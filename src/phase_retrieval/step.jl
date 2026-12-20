"""
    LiFTStep(; rtol, max_iterations, damping=0)

One matrix-free weighted Gauss–Newton step with physical photon-rate
preservation. Prepare with (model, full coefficients in metres, selected
host mode indices, positive rate variance image). Process an observed
photon-rate image. The commands field is a metre increment in selected
order. Reprepare to change the linearization point or weights. Analytic
columns are recomputed for both products, with no dense Jacobian or QR
fallback. Damping multiplies the coefficient norm in the augmented system.
"""
struct LiFTStep{F} <: AbstractCalibrationMethod
    fit::F
    function LiFTStep(; kwargs...)
        fit = Reconstructors.IterativeFit(; kwargs...)
        return new{typeof(fit)}(fit)
    end
end

struct StepPlan{M,C,I,V,F} <: AbstractCalibrationPlan
    model::M
    coefficients::C
    indices::I
    weights::V
    prediction::V
    fit::F
end

function prepare(method::LiFTStep, (model, x, indices, variance)::Tuple{
        AbstractLiFTForwardModel{T},AbstractVector{T},AbstractVector{Int},AbstractArray{T}}) where {T}
    Base.require_one_based_indexing(x, indices, variance)
    length(x) == coefficient_count(model) && axes(variance) == observation_axes(model) ||
        throw(DimensionMismatch("LiFT linearization dimensions"))
    indices isa Vector{Int} || throw(ArgumentError("expected host mode indices"))
    !isempty(indices) && allunique(indices) && all(i -> i in eachindex(x), indices) ||
        throw(ArgumentError("invalid selected modes"))
    pred = allocate_photon_rate(model)
    typeof(pred) == typeof(variance) && typeof(x) == typeof(similar(pred, 0)) ||
        throw(ArgumentError("LiFT storage must match model"))
    all(isfinite, x) && all(v -> isfinite(v) && v > 0, variance) ||
        throw(ArgumentError("invalid coefficients or variance"))
    predict_photon_rate!(pred, model, allocate_model_workspace(model), x)
    all(v -> isfinite(v) && v >= 0, pred) || throw(ArgumentError("invalid model prediction"))
    config = method.fit
    fit = Reconstructors.IterativeFit(rtol=T(config.rtol), max_iterations=config.max_iterations,
        damping=T(config.damping))
    return StepPlan(model, copy(x), copy(indices), inv.(sqrt.(variance)), pred, fit)
end

function allocate_result(p::StepPlan)
    return Reconstructors.FitEstimate(similar(p.coefficients, length(p.indices)), 0,
        one(eltype(p.coefficients)))
end

function allocate_workspace(p::StepPlan)
    m = length(p.prediction)
    return (; physical=allocate_model_workspace(p.model), column=similar(p.prediction, m, 1),
        rhs=similar(p.prediction, m), solve=Reconstructors._fit_scratch(p.coefficients, m, length(p.indices)))
end

struct ColumnAction{P,W}
    plan::P
    work::W
end
struct ColumnAdjoint{A}
    action::A
end
Base.adjoint(action::ColumnAction) = ColumnAdjoint(action)

function _weighted_column!(A, j)
    p, w = A.plan, A.work
    analytic_photon_rate_jacobian!(w.column, p.model, w.physical, p.coefficients,
        view(p.indices, j:j))
    w.column .*= vec(p.weights)
    return w.column
end

function LinearAlgebra.mul!(y::AbstractVector{T}, A::ColumnAction, x::AbstractVector{T}) where {T}
    fill!(y, zero(T))
    for j in eachindex(A.plan.indices)
        mul!(y, _weighted_column!(A, j), view(x, j:j), one(T), one(T))
    end
    return y
end

function LinearAlgebra.mul!(y::AbstractVector, At::ColumnAdjoint, x::AbstractVector)
    A = At.action
    for j in eachindex(A.plan.indices)
        mul!(view(y, j:j), adjoint(_weighted_column!(A, j)), x)
    end
    return y
end

function process!(result::Reconstructors.FitEstimate, w::NamedTuple, p::StepPlan, data::AbstractArray)
    m, n = length(p.prediction), length(p.indices)
    typeof(data) == typeof(p.prediction) && axes(data) == axes(p.prediction) &&
        size(w.column) == (m, 1) || throw(DimensionMismatch("LiFT step dimensions"))
    retained = (p.coefficients, p.weights, p.prediction, data)
    _any_cross_alias((w.column,), retained) && throw(ArgumentError("aliased LiFT column"))
    Reconstructors._fit_check(result.commands, w.solve, w.rhs, m, n,
        p.coefficients, (retained..., w.column))
    w.rhs .= (vec(data) .- vec(p.prediction)) .* vec(p.weights)
    it, relative = Reconstructors._cgls!(w.solve, ColumnAction(p, w), w.rhs, p.fit)
    copyto!(result.commands, w.solve.candidate)
    result.iterations = it
    result.relative_residual = relative
    return result
end

"""
    DirectionalLiFTStep(; rtol, max_iterations, damping=0)

Prepare with (response, prediction, variance, modes). A zero-argument
response builder supplies an independent real rate Jacobian operator per
workspace with one column per selected mode. Process a physical photon-rate
image. Return a single weighted Gauss–Newton increment in metres in
commands, preserving the selected order. Reprepare after changing the point.
"""
struct DirectionalLiFTStep{M} <: AbstractCalibrationMethod
    method::M
end
DirectionalLiFTStep(; rtol, max_iterations, damping=0) =
    DirectionalLiFTStep(Reconstructors.WeightedFit(; rtol, max_iterations, damping))

function prepare(method::DirectionalLiFTStep, (response, prediction, variance, modes)::Tuple{
        Any,A,A,Integer}) where {T<:Union{Float32,Float64},A<:AbstractArray{T}}
    Base.require_one_based_indexing(prediction, variance)
    axes(prediction) == axes(variance) && !isempty(prediction) && modes > 0 ||
        throw(DimensionMismatch("directional LiFT dimensions"))
    all(x -> isfinite(x) && x >= 0, prediction) && all(x -> isfinite(x) && x > 0, variance) ||
        throw(ArgumentError("invalid rates or variances"))
    transform = fill!(similar(prediction, T, Int(modes)), one(T))
    return Reconstructors.OpticalFitPlan(response, method.method, copy(prediction),
        inv.(sqrt.(vec(variance))), transform)
end
