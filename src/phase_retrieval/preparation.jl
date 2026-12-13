# Meimon, Fusco and Mugnier (2010), LIFT. See docs/REFERENCES.md.
@inline _domain_rate_scale(::LiFTPhotonRate, ::Type{T}) where {T<:AbstractFloat} = one(T)
@inline _domain_rate_scale(domain::LiFTExpectedCounts,
    ::Type{T}) where {T<:AbstractFloat} = inv(T(domain.exposure_duration_s) *
                                              T(domain.quantum_efficiency))
@inline _domain_rate_scale(domain::LiFTNormalizedIntensity,
    ::Type{T}) where {T<:AbstractFloat} = T(domain.photon_rate_per_unit)

@inline _shot_variance_scale(domain::LiFTPhotonRate,
    ::Type{T}) where {T<:AbstractFloat} = inv(T(domain.noise_equivalent_exposure_s) *
                                              T(domain.quantum_efficiency))
@inline _shot_variance_scale(domain::LiFTExpectedCounts,
    ::Type{T}) where {T<:AbstractFloat} = inv(T(domain.exposure_duration_s) *
                                              T(domain.quantum_efficiency))
@inline _shot_variance_scale(domain::LiFTNormalizedIntensity,
    ::Type{T}) where {T<:AbstractFloat} = inv(T(domain.noise_equivalent_exposure_s) *
                                              T(domain.quantum_efficiency))

function _validate_domain(domain::LiFTPhotonRate, ::Type{T}) where {T<:AbstractFloat}
    exposure = T(domain.noise_equivalent_exposure_s)
    qe = T(domain.quantum_efficiency)
    isfinite(exposure) && exposure > zero(T) ||
        throw(ArgumentError("LiFT photon-rate noise_equivalent_exposure_s must be finite and positive"))
    isfinite(qe) && zero(T) < qe <= one(T) ||
        throw(ArgumentError("LiFT photon-rate quantum_efficiency must be finite and in (0, 1]"))
end
function _validate_domain(domain::LiFTExpectedCounts, ::Type{T}) where {T<:AbstractFloat}
    exposure = T(domain.exposure_duration_s)
    qe = T(domain.quantum_efficiency)
    isfinite(exposure) && exposure > zero(T) ||
        throw(ArgumentError("LiFT expected-count exposure_duration_s must be finite and positive"))
    isfinite(qe) && zero(T) < qe <= one(T) ||
        throw(ArgumentError("LiFT expected-count quantum_efficiency must be finite and in (0, 1]"))
end
function _validate_domain(
        domain::LiFTNormalizedIntensity, ::Type{T}) where {T<:AbstractFloat}
    scale = T(domain.photon_rate_per_unit)
    isfinite(scale) && scale > zero(T) ||
        throw(ArgumentError("LiFT normalized-intensity photon_rate_per_unit must be finite and positive"))
    exposure = T(domain.noise_equivalent_exposure_s)
    qe = T(domain.quantum_efficiency)
    isfinite(exposure) && exposure > zero(T) ||
        throw(ArgumentError("LiFT normalized-intensity noise_equivalent_exposure_s must be finite and positive"))
    isfinite(qe) && zero(T) < qe <= one(T) ||
        throw(ArgumentError("LiFT normalized-intensity quantum_efficiency must be finite and in (0, 1]"))
end

function _validate_damping(::LiFTDampingNone, ::Type{T}) where {T<:AbstractFloat}
    nothing
end
function _validate_damping(
        damping::LiFTLevenbergMarquardt, ::Type{T}) where {T<:AbstractFloat}
    lambda0, growth, rtol = T(damping.lambda0), T(damping.growth), T(damping.condition_rtol)
    isfinite(lambda0) && lambda0 >= zero(T) ||
        throw(ArgumentError("LiFT lambda0 must be finite and nonnegative"))
    isfinite(growth) && growth > one(T) ||
        throw(ArgumentError("LiFT damping growth must be finite and greater than one"))
    isfinite(rtol) && rtol > zero(T) ||
        throw(ArgumentError("LiFT condition_rtol must be finite and positive"))
end
function _validate_damping(
        damping::LiFTAdaptiveLevenbergMarquardt, ::Type{T}) where {T<:AbstractFloat}
    _validate_damping(
        LiFTLevenbergMarquardt(
            lambda0 = T(damping.lambda0), growth = T(damping.growth),
            condition_rtol = T(damping.condition_rtol)
        ),
        T)
    shrink, minimum = T(damping.shrink), T(damping.min_lambda)
    isfinite(shrink) && shrink > one(T) ||
        throw(ArgumentError("LiFT damping shrink must be finite and greater than one"))
    isfinite(minimum) && minimum >= zero(T) ||
        throw(ArgumentError("LiFT minimum damping must be finite and nonnegative"))
end

function _validate_weighting(weighting::LiFTVarianceMapWeighting,
        axes_::Tuple, ::Type{T}) where {T<:AbstractFloat}
    axes(weighting.variance) == axes_ ||
        throw(DimensionMismatch("LiFT variance-map axes must match the model observation axes"))
    eltype(weighting.variance) === T ||
        throw(ArgumentError("LiFT variance map must use the LiFT numeric type"))
    all(value -> isfinite(value) && value >= zero(T), weighting.variance) ||
        throw(ArgumentError("LiFT variance map must contain finite nonnegative values"))
end
_validate_weighting(::AbstractLiFTWeighting, ::Tuple, ::Type{<:AbstractFloat}) = nothing

_prepared_weighting(weighting::Union{LiFTInitialModelWeighting,LiFTIterativeModelWeighting,
    LiFTReadNoiseWeighting}) = weighting
_prepared_weighting(weighting::LiFTVarianceMapWeighting) = LiFTVarianceMapWeighting(copy(weighting.variance))

_validated_observation_axes(axes_::Tuple) = axes_
_validated_observation_axes(axes_) = throw(ArgumentError(
    "LiFT forward model observation_axes must return a tuple",
))

@inline function _all_finite_nonnegative(values::AbstractArray{T}) where {T<:AbstractFloat}
    @inbounds for value in values
        isfinite(value) && value >= zero(T) || return false
    end
    return true
end

@inline function _all_finite(values::AbstractArray{T}) where {T<:AbstractFloat}
    @inbounds for value in values
        isfinite(value) || return false
    end
    return true
end

function _validated_mode_indices(indices, count::Int)
    values = isnothing(indices) ? collect(1:count) : collect(indices)
    isempty(values) && throw(ArgumentError("LiFT mode_indices must not be empty"))
    all(index -> index > 0 && index <= count, values) ||
        throw(ArgumentError("LiFT mode_indices must select valid one-based coefficient indices"))
    allunique(values) || throw(ArgumentError("LiFT mode_indices must be unique"))
    return values
end

function prepare(method::LiFT, specification::LiFTSpecification{T}) where {T<:AbstractFloat}
    count = coefficient_count(specification.model)
    count > 0 ||
        throw(ArgumentError("LiFT forward model coefficient_count must be positive"))
    axes_ = _validated_observation_axes(observation_axes(specification.model))
    output = allocate_photon_rate(specification.model)
    eltype(output) === T ||
        throw(ArgumentError("LiFT forward model photon-rate output must use its declared numeric type"))
    axes(output) == axes_ ||
        throw(DimensionMismatch("LiFT forward-model output axes must equal observation_axes(model)"))
    length(output) > 0 ||
        throw(ArgumentError("LiFT forward model observation extent must be positive"))
    _validate_domain(specification.observation_domain, T)
    read_noise = specification.read_noise_std
    isfinite(read_noise) && read_noise >= zero(T) ||
        throw(ArgumentError("LiFT read_noise_std must be finite and nonnegative"))
    _validate_damping(method.damping, T)
    weighting = _prepared_weighting(method.weighting)
    _validate_weighting(weighting, axes_, T)
    indices = _validated_mode_indices(method.mode_indices, count)
    length(indices) <= length(output) || throw(DimensionMismatch(
        "LiFT selected mode count must not exceed the observation count",
    ))
    observation_to_rate_scale = _domain_rate_scale(specification.observation_domain, T)
    shot_variance_rate_scale = _shot_variance_scale(specification.observation_domain, T)
    read_noise_rate = read_noise * observation_to_rate_scale
    isfinite(observation_to_rate_scale) && observation_to_rate_scale > zero(T) ||
        throw(ArgumentError("LiFT observation-to-rate scale must be finite and positive"))
    isfinite(shot_variance_rate_scale) && shot_variance_rate_scale > zero(T) ||
        throw(ArgumentError("LiFT shot-variance rate scale must be finite and positive"))
    isfinite(read_noise_rate) && read_noise_rate >= zero(T) ||
        throw(ArgumentError("LiFT read-noise rate must be finite and nonnegative"))
    return LiFTPlan{
        T,typeof(specification.model),typeof(axes_),typeof(method.jacobian_method),
        typeof(method.solve_mode),typeof(method.damping),typeof(indices),
        typeof(weighting),typeof(method.model_scaling)}(
        specification.model, count, axes_, length(output), indices, method.iterations,
        method.jacobian_method, method.solve_mode, method.damping, weighting,
        method.model_scaling, observation_to_rate_scale,
        shot_variance_rate_scale, read_noise_rate,
        method.check_convergence, T(method.relative_update_tolerance)
    )
end

function allocate_result(plan::LiFTPlan{T}) where {T<:AbstractFloat}
    n_modes = length(plan.mode_indices)
    diagnostics = LiFTDiagnostics{T}(
        zero(T), zero(T), zero(T), zero(T), zero(T), 0, false, false, false)
    coefficients = similar(allocate_photon_rate(plan.model), T, (n_modes,))
    fill!(coefficients, zero(T))
    return LiFTProduct{T,typeof(coefficients)}(coefficients, diagnostics)
end

function allocate_workspace(plan::LiFTPlan{T}) where {T<:AbstractFloat}
    allocate_rate() = allocate_photon_rate(plan.model)
    observation_rate, model_rate, plus_rate, minus_rate = allocate_rate(),
    allocate_rate(), allocate_rate(), allocate_rate()
    n_modes = length(plan.mode_indices)
    model_workspace = allocate_model_workspace(plan.model)
    residual = similar(observation_rate, T, (plan.observation_count,))
    sqrt_weights = similar(residual)
    jacobian = similar(observation_rate, T, (plan.observation_count, n_modes))
    jacobian_backup = similar(jacobian)
    normal = similar(observation_rate, T, (n_modes, n_modes))
    factor = similar(normal)
    rhs = similar(residual, T, (n_modes,))
    coefficients = similar(residual, T, (plan.coefficient_count,))
    fallback_work = similar(rhs)
    return LiFTWorkspace{
        T,typeof(model_workspace),typeof(observation_rate),typeof(residual),
        typeof(jacobian),typeof(normal),typeof(factor),typeof(rhs),typeof(coefficients),
        typeof(fallback_work)}(
        model_workspace, observation_rate, model_rate, plus_rate, minus_rate, residual,
        sqrt_weights, jacobian, jacobian_backup, normal, factor, rhs, coefficients, fallback_work
    )
end

@inline function _workspace_arrays(workspace::LiFTWorkspace)
    return (
        workspace.observation_rate,
        workspace.model_rate,
        workspace.plus_rate,
        workspace.minus_rate,
        workspace.residual,
        workspace.sqrt_weights,
        workspace.jacobian,
        workspace.jacobian_backup,
        workspace.normal,
        workspace.factor,
        workspace.rhs,
        workspace.coefficients,
        workspace.fallback_work
    )
end

@inline _plan_arrays(::AbstractLiFTWeighting) = ()
@inline _plan_arrays(weighting::LiFTVarianceMapWeighting) = (weighting.variance,)

function _validate_result_workspace_structure(
        plan::LiFTPlan{T}, result::LiFTProduct{T}, workspace::LiFTWorkspace{T},
        inputs::LiFTInputs{T}) where {T<:AbstractFloat}
    axes(inputs.observation) == plan.observation_axes ||
        throw(DimensionMismatch("LiFT observation axes must match the prepared forward model"))
    initial = inputs.initial_coefficients
    if !isnothing(initial)
        Base.require_one_based_indexing(initial)
        length(initial) == plan.coefficient_count ||
            throw(DimensionMismatch("LiFT initial_coefficients must cover the complete forward-model basis"))
    end
    Base.require_one_based_indexing(
        result.coefficients,
        workspace.residual,
        workspace.sqrt_weights,
        workspace.jacobian,
        workspace.jacobian_backup,
        workspace.normal,
        workspace.factor,
        workspace.rhs,
        workspace.coefficients,
        workspace.fallback_work
    )
    length(result.coefficients) == length(plan.mode_indices) ||
        throw(DimensionMismatch("LiFT product coefficient storage has incompatible length"))
    length(workspace.coefficients) == plan.coefficient_count ||
        throw(DimensionMismatch("LiFT workspace coefficient storage has incompatible length"))
    length(workspace.residual) == plan.observation_count ||
        throw(DimensionMismatch("LiFT workspace residual storage has incompatible length"))
    length(workspace.sqrt_weights) == plan.observation_count ||
        throw(DimensionMismatch("LiFT workspace weight storage has incompatible length"))
    axes(workspace.observation_rate) == plan.observation_axes ||
        throw(DimensionMismatch("LiFT workspace observation-rate axes must match the model"))
    axes(workspace.model_rate) == plan.observation_axes ||
        throw(DimensionMismatch("LiFT workspace model-rate axes must match the model"))
    axes(workspace.plus_rate) == plan.observation_axes ||
        throw(DimensionMismatch("LiFT workspace positive-rate axes must match the model"))
    axes(workspace.minus_rate) == plan.observation_axes ||
        throw(DimensionMismatch("LiFT workspace negative-rate axes must match the model"))
    size(workspace.jacobian) == (plan.observation_count, length(plan.mode_indices)) ||
        throw(DimensionMismatch("LiFT workspace Jacobian has incompatible dimensions"))
    size(workspace.jacobian_backup) == size(workspace.jacobian) ||
        throw(DimensionMismatch("LiFT workspace Jacobian backup has incompatible dimensions"))
    size(workspace.normal) == (length(plan.mode_indices), length(plan.mode_indices)) ||
        throw(DimensionMismatch("LiFT workspace normal matrix has incompatible dimensions"))
    size(workspace.factor) == size(workspace.normal) ||
        throw(DimensionMismatch("LiFT workspace factor matrix has incompatible dimensions"))
    length(workspace.rhs) == length(plan.mode_indices) ||
        throw(DimensionMismatch("LiFT workspace right-hand side has incompatible length"))
    length(workspace.fallback_work) == length(plan.mode_indices) ||
        throw(DimensionMismatch("LiFT workspace fallback storage has incompatible length"))
    Base.mightalias(result.coefficients, inputs.observation) &&
        throw(ArgumentError("LiFT product coefficient and observation storage must not alias"))
    storages = _workspace_arrays(workspace)
    plan_arrays = _plan_arrays(plan.weighting)
    _mightalias_any(result.coefficients, plan_arrays) &&
        throw(ArgumentError("LiFT product storage must not alias plan-owned storage"))
    _any_cross_alias(storages, plan_arrays) &&
        throw(ArgumentError("LiFT workspace storage must not alias plan-owned storage"))
    _mightalias_any(result.coefficients, storages) &&
        throw(ArgumentError("LiFT product storage must not alias workspace storage"))
    _mightalias_any(inputs.observation, storages) &&
        throw(ArgumentError("LiFT observation storage must not alias workspace storage"))
    if !isnothing(initial)
        Base.mightalias(result.coefficients, initial) && throw(ArgumentError(
            "LiFT product and initial-coefficient storage must not alias",
        ))
        _mightalias_any(initial, storages) && throw(ArgumentError(
            "LiFT initial coefficients must not alias workspace storage",
        ))
    end
    _any_pair_alias(storages) &&
        throw(ArgumentError("LiFT workspace arrays must not alias"))
    return nothing
end

function _validate_result_workspace(
        plan::LiFTPlan{T}, result::LiFTProduct{T}, workspace::LiFTWorkspace{T},
        inputs::LiFTInputs{T}) where {T<:AbstractFloat}
    _validate_result_workspace_structure(plan, result, workspace, inputs)
    _all_finite_nonnegative(inputs.observation) ||
        throw(ArgumentError("LiFT observation must contain only finite nonnegative values"))
    initial = inputs.initial_coefficients
    if !isnothing(initial)
        all(isfinite, initial) || throw(ArgumentError(
            "LiFT initial_coefficients must contain only finite values",
        ))
    end
    return nothing
end
