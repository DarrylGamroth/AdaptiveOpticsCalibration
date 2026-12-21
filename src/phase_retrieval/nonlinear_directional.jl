"""
    DirectionalLiFT(; rtol, max_iterations, step_atol, outer_iterations, damping=0)

Fit physical photon rates with fixed variance by damped Gauss–Newton.
Prepare with (builder, initial, modes, variance). For each workspace,
builder() returns (J, refresh!), where refresh!(rate, coefficients) overwrites
the predicted rate and freezes the selected real derivative J for one solve.
Borrowed optical arrays must stay fixed. Supply host mode indices in derivative
order. The inner tolerance controls relative normal residual. The outer
criterion is the unshortened step norm in metres. A failed line search or
iteration limit leaves the previous product intact.
"""
struct DirectionalLiFT{M,T} <: AbstractCalibrationMethod
    inner::M
    step_atol::T
    outer_iterations::Int
    function DirectionalLiFT(; rtol, max_iterations, step_atol::Real,
            outer_iterations::Integer, damping=0)
        step_atol > 0 && isfinite(step_atol) && outer_iterations > 0 ||
            throw(ArgumentError("invalid nonlinear stopping criterion"))
        inner = Reconstructors.WeightedFit(; rtol, max_iterations, damping)
        return new{typeof(inner),typeof(step_atol)}(inner, step_atol, outer_iterations)
    end
end

struct DirectionalPlan{M,F,V,I,A} <: AbstractCalibrationPlan
    method::M
    builder::F
    initial::V
    modes::I
    weights::A
end

mutable struct DirectionalEstimate{T,V<:AbstractVector{T}}
    coefficients::V
    iterations::Int
    inner_iterations::Int
    relative_normal_residual::T
    weighted_residual::T
end

function prepare(method::DirectionalLiFT, (builder, initial, modes, variance)::Tuple{
        Any,AbstractVector{T},Vector{Int},AbstractArray{T}}) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(initial, variance)
    !isempty(modes) && allunique(modes) && all(i -> i in eachindex(initial), modes) ||
        throw(ArgumentError("invalid selected modes"))
    typeof(initial) === typeof(similar(variance, 0)) && all(isfinite, initial) &&
        !isempty(variance) && all(v -> isfinite(v) && v > 0, variance) ||
        throw(ArgumentError("invalid initial coefficients or rate variance"))
    tol = T(method.step_atol)
    isfinite(tol) && tol > 0 || throw(ArgumentError("unrepresentable step tolerance"))
    indices = copyto!(similar(initial, Int, length(modes)), modes)
    return DirectionalPlan(method, builder, copy(initial), indices, inv.(sqrt.(variance)))
end

function allocate_result(p::DirectionalPlan)
    T = eltype(p.initial)
    return DirectionalEstimate(similar(p.initial), 0, 0, T(NaN), T(NaN))
end

function allocate_workspace(p::DirectionalPlan)
    J, refresh! = p.builder()
    size(J) == (length(p.weights), length(p.modes)) ||
        throw(DimensionMismatch("directional LiFT response"))
    units = fill!(similar(p.initial, length(p.modes)), one(eltype(p.initial)))
    fit = prepare(p.method.inner, (J, vec(p.weights), units, p.initial))
    return (; owner=p, fit, refresh!, work=allocate_workspace(fit),
        step=allocate_result(fit), x=similar(p.initial), trial=similar(p.initial),
        rate=similar(p.weights), rhs=similar(p.initial, length(p.weights)))
end

function _directional_residual!(w, p, data, x)
    w.refresh!(w.rate, x)
    all(v -> isfinite(v) && v >= 0, w.rate) || throw(ArgumentError("invalid predicted rate"))
    w.rhs .= vec(data) .- vec(w.rate)
    w.work.measurements .= w.rhs .* vec(p.weights)
    r = norm(w.work.measurements)
    isfinite(r) || throw(ArgumentError("nonfinite weighted residual"))
    return r
end

function process!(out::DirectionalEstimate, w::NamedTuple, p::DirectionalPlan, data::AbstractArray)
    w.owner === p || throw(ArgumentError("wrong directional workspace"))
    typeof(data) === typeof(p.weights) && axes(data) == axes(p.weights) &&
        typeof(out.coefficients) === typeof(p.initial) && axes(out.coefficients) == axes(p.initial) ||
        throw(DimensionMismatch("directional LiFT storage"))
    all(v -> isfinite(v) && v >= 0, data) || throw(ArgumentError("invalid photon rate"))
    _mightalias_any(w.fit.response, (data, p.initial, p.weights, p.modes)) &&
        throw(ArgumentError("directional response overlaps input"))
    scratch = (out.coefficients, w.x, w.trial, w.rate, w.rhs, w.step.commands,
        w.work.rhs, w.work.measurements, w.work.commands, values(w.work.solve)...)
    retained = (p.initial, p.weights, p.modes, data, w.fit.response,
        w.fit.whitening, w.fit.transform)
    (_any_pair_alias(scratch) || _any_cross_alias(scratch, retained)) &&
        throw(ArgumentError("directional LiFT overlap"))
    copyto!(w.x, p.initial)
    r = _directional_residual!(w, p, data, w.x)
    inner = 0
    T = eltype(w.x)
    for iteration in 1:p.method.outer_iterations
        process!(w.step, w.work, w.fit, w.rhs)
        inner += w.step.iterations
        δ = w.step.commands
        if norm(δ) <= T(p.method.step_atol)
            copyto!(out.coefficients, w.x)
            out.iterations, out.inner_iterations = iteration, inner
            out.relative_normal_residual = w.step.relative_residual
            out.weighted_residual = r
            return out
        end
        # Only the nonlinear model is evaluated during backtracking. The
        # final refresh supplies the next frozen derivative and right side.
        scale = one(T)
        while true
            copyto!(w.trial, w.x)
            view(w.trial, p.modes) .= view(w.x, p.modes) .+ scale .* δ
            candidate = _directional_residual!(w, p, data, w.trial)
            if candidate < r
                copyto!(w.x, w.trial)
                r = candidate
                break
            end
            scale /= T(2)
            scale >= eps(T) || throw(ArgumentError("LiFT line search stalled"))
        end
    end
    throw(ArgumentError("directional LiFT outer iteration limit reached"))
end
