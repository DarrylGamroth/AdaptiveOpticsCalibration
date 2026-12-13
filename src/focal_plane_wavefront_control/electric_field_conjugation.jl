"""
    ElectricFieldConjugation(; regularization=0, rank_rtol=nothing,
                              kkt_rtol=nothing, kkt_atol=0, max_sweeps=2000)

Minimize the weighted squared magnitude of `E - target + G * increment`
over **real** command increments, with `regularization` multiplying the
weighted squared command stroke. The unbounded solve uses an SVD of the
weighted real system with a default relative singular-value cutoff of
`max(size(system)...) * eps(T)`. The bounded solve uses cyclic exact
coordinate minimization. It first applies `kkt_atol` to each raw feasible
gradient and then scales the remaining violation by the square root of that
coordinate's objective curvature. The infinity norm of the scaled violation
must be within `kkt_rtol` times the scaled initial feasible gradient norm.
The default relative tolerance is `sqrt(eps(T))`. A sweep limit produces a
feasible candidate with `converged=false`. The caller owns loop gain,
model refresh, acceptance, and command adoption.
"""
struct ElectricFieldConjugation <: AbstractCalibrationMethod
    regularization::Float64
    rank_rtol::Union{Nothing,Float64}
    kkt_rtol::Union{Nothing,Float64}
    kkt_atol::Float64
    max_sweeps::Int
    function ElectricFieldConjugation(;
        regularization::Real=0, rank_rtol::Union{Nothing,Real}=nothing,
        kkt_rtol::Union{Nothing,Real}=nothing, kkt_atol::Real=0,
        max_sweeps::Integer=2000,
    )
        beta, absolute = Float64(regularization), Float64(kkt_atol)
        relative_rank = isnothing(rank_rtol) ? nothing : Float64(rank_rtol)
        relative_kkt = isnothing(kkt_rtol) ? nothing : Float64(kkt_rtol)
        isfinite(beta) && beta >= 0 ||
            throw(ArgumentError("regularization must be finite and nonnegative"))
        isfinite(absolute) && absolute >= 0 ||
            throw(ArgumentError("kkt_atol must be finite and nonnegative"))
        for relative in (relative_rank, relative_kkt)
            isnothing(relative) || (isfinite(relative) && 0 <= relative < 1) ||
                throw(ArgumentError("relative solver tolerances must lie in [0, 1)"))
        end
        max_sweeps > 0 || throw(ArgumentError("max_sweeps must be positive"))
        return new(beta, relative_rank, relative_kkt, absolute, Int(max_sweeps))
    end
end

"""
    EFCSpecification(response, weights; command_weights=nothing,
                     lower=nothing, upper=nothing)

Response rows follow the field sample order. Columns are ordered real
commands with homogeneous physical units. Concatenate both mirrors' command
columns and stack spectral sample rows for one common broadband command.
Response entries are complex field per command unit. `weights` supplies
nonnegative spatial/spectral intensity weights including any contrast
normalization. At least one must be positive. Nonnegative `command_weights`
define the diagonal squared-stroke metric and default to ones.

Optional matching lower/upper vectors impose box constraints in the same
**absolute physical actuator command** coordinates as the response columns.
Infinite endpoints leave selected directions unbounded. Limits round inward
to the response precision. Both the applied command and the candidate must
lie inside that representable interval. When using a modal
response matrix, first transform to actuator coordinates to impose actuator
limits. Preparation makes its own copy of the numerical design.
"""
struct EFCSpecification{
    G<:AbstractMatrix{<:Union{ComplexF32,ComplexF64}},
    W<:AbstractVector{<:Real}, R<:Union{Nothing,AbstractVector{<:Real}},
    L<:Union{Nothing,AbstractVector{<:Real}}, U<:Union{Nothing,AbstractVector{<:Real}},
}
    response::G
    weights::W
    command_weights::R
    lower::L
    upper::U
end

function EFCSpecification(
    response, weights; command_weights=nothing, lower=nothing, upper=nothing,
)
    return EFCSpecification(response, weights, command_weights, lower, upper)
end

"""
    EFCInputs(field; target=nothing, applied_command=nothing)

Supply the current coherent field in response-row order. The optional target
field uses the same units and phase convention and defaults to zero. With
bounds, supply the current realized absolute command. Without bounds, it
defaults to zero. Zero-weight field samples are excluded, including any
unresolved probe estimate at that position. The caller applies loop gain.
"""
struct EFCInputs{
    F<:AbstractVector{<:Complex}, T<:Union{Nothing,AbstractVector{<:Complex}},
    A<:Union{Nothing,AbstractVector{<:Real}},
}
    field::F
    target::T
    applied_command::A
end

function EFCInputs(field; target=nothing, applied_command=nothing)
    return EFCInputs(field, target, applied_command)
end

struct _EFCUnbounded{T}
    component_transpose::Matrix{T}
    command_vectors::Matrix{T}
    singular_values::Vector{T}
end

struct _EFCBounds{T}
    lower::Vector{T}
    upper::Vector{T}
    curvature::Vector{T}
end

struct EFCPlan{T,S} <: AbstractCalibrationPlan
    design::Matrix{T}
    square_root_weights::Vector{T}
    stroke_penalty::Vector{T}
    kkt_rtol::T
    kkt_atol::T
    max_sweeps::Int
    solver::S
end

function _efc_weights(::Type{T}, weights, count, name) where {T}
    _require_cpu_arrays(weights)
    length(weights) == count || throw(DimensionMismatch(name))
    result = Vector{T}(weights)
    all(value -> isfinite(value) && value >= 0, result) || throw(ArgumentError(name))
    return result
end

function prepare(method::ElectricFieldConjugation, specification::EFCSpecification)
    response = specification.response
    samples, commands = size(response)
    samples > 0 && commands > 0 ||
        throw(ArgumentError("EFC needs at least one field sample and command"))
    T = real(eltype(response))
    _require_cpu_arrays(response)
    all(isfinite, response) || throw(ArgumentError("EFC response must be finite"))
    rows = _checked_extent("EFC real rows", 2, samples)
    _checked_extent("EFC real response", rows, commands)
    weights = _efc_weights(T, specification.weights, samples, "invalid field weights")
    any(>(0), weights) || throw(ArgumentError("at least one field weight must be positive"))
    weights .= sqrt.(weights)
    penalties = isnothing(specification.command_weights) ? ones(T, commands) :
        _efc_weights(T, specification.command_weights, commands, "invalid stroke weights")
    penalties .*= T(method.regularization)
    all(isfinite, penalties) || throw(ArgumentError("stroke penalty exceeds working precision"))
    design = Matrix{T}(undef, rows, commands)
    for command in 1:commands, sample in 1:samples
        derivative = weights[sample] * response[sample, command]
        design[sample, command] = real(derivative)
        design[samples + sample, command] = imag(derivative)
    end
    all(isfinite, design) || throw(ArgumentError("weighted response overflowed"))
    relative = isnothing(method.kkt_rtol) ? sqrt(eps(T)) : T(method.kkt_rtol)
    absolute = T(method.kkt_atol)
    relative < 1 && isfinite(absolute) ||
        throw(ArgumentError("KKT tolerance exceeds working precision"))
    solver = _prepare_efc_solver(
        design, penalties, specification.lower, specification.upper, method.rank_rtol,
    )
    return EFCPlan(design, weights, penalties, relative, absolute, method.max_sweeps, solver)
end

function _prepare_efc_solver(design::Matrix{T}, penalty, ::Nothing, ::Nothing, rank_rtol) where {T}
    rows, columns = size(design)
    if any(>(0), penalty)
        augmented_rows = Base.Checked.checked_add(rows, columns)
        _checked_extent("EFC augmented response", augmented_rows, columns)
        augmented = zeros(T, augmented_rows, columns)
        view(augmented, 1:rows, :) .= design
        for column in 1:columns
            augmented[rows + column, column] = sqrt(penalty[column])
        end
    else
        augmented = copy(design)
    end
    factorization = svd!(augmented; full=false)
    relative = isnothing(rank_rtol) ? T(max(size(augmented)...)) * eps(T) : T(rank_rtol)
    relative < 1 || throw(ArgumentError("EFC SVD rank cutoff exceeds working precision"))
    cutoff = relative * first(factorization.S)
    keep = count(>(cutoff), factorization.S)
    components = Matrix{T}(undef, keep, rows)
    for row in 1:rows, component in 1:keep
        components[component, row] = factorization.U[row, component] /
            factorization.S[component]
    end
    all(isfinite, components) || throw(ArgumentError("EFC inverse overflowed"))
    return _EFCUnbounded(components, Matrix(adjoint(view(factorization.Vt, 1:keep, :))),
        factorization.S[1:keep])
end

function _prepare_efc_solver(
    design::Matrix{T}, penalty, lower::AbstractVector, upper::AbstractVector, _,
) where {T}
    _require_cpu_arrays(lower, upper)
    n = size(design, 2)
    length(lower) == n && length(upper) == n ||
        throw(DimensionMismatch("EFC absolute command bounds"))
    low, high = Vector{T}(undef, n), Vector{T}(undef, n)
    for column in 1:n
        lo, hi = lower[column], upper[column]
        lo <= hi ||
            throw(ArgumentError("invalid EFC absolute command bounds"))
        # Rational conversion can round the denominator before the division.
        # Check the directed results against the original endpoints.
        a, b = T(lo, RoundUp), T(hi, RoundDown)
        low[column] = a < lo ? nextfloat(a) : a
        high[column] = b > hi ? prevfloat(b) : b
        lo <= low[column] <= high[column] <= hi &&
            low[column] < T(Inf) && high[column] > T(-Inf) ||
            throw(ArgumentError("no representable command within EFC bounds"))
    end
    curvature = copy(penalty)
    for column in 1:n
        curvature[column] += sum(abs2, view(design, :, column))
    end
    all(isfinite, curvature) || throw(ArgumentError("EFC stroke curvature overflowed"))
    return _EFCBounds(low, high, curvature)
end

function _prepare_efc_solver(_, __, lower, upper, ___)
    throw(ArgumentError("supply both EFC absolute command bounds or neither"))
end

"""
Real correction `increment`, candidate absolute `command`, and boolean
`saturated` actuator flags in response-column order. Weighted squared
residuals `initial_intensity` and `predicted_intensity` each describe the field
relative to the supplied target. Stroke RMS and maximum describe the increment
in supplied command units. A box-constrained solve reports its half-objective
KKT residual and `converged` flag. An unbounded solve reports the gradient
infinity norm and completes in one SVD application. Numerical overflow
or a material loss of the correction when forming the absolute command
leaves `converged=false`. The SVD solver checks rounding in both command
units and the retained modes of the weighted, regularized system.
"""
mutable struct EFCProduct{T}
    increment::Vector{T}
    command::Vector{T}
    saturated::BitVector
    initial_intensity::T
    predicted_intensity::T
    stroke_rms::T
    maximum_stroke::T
    kkt_residual::T
    sweeps::Int
    converged::Bool
end

struct EFCWorkspace{T}
    field::Vector{T}
    residual::Vector{T}
    spectral::Vector{T}
    command_error::Vector{T}
end

function allocate_result(plan::EFCPlan{T}) where {T}
    n = size(plan.design, 2)
    return EFCProduct(zeros(T, n), zeros(T, n), falses(n),
        zero(T), zero(T), zero(T), zero(T), zero(T), 0, false)
end

_spectral_count(solver::_EFCUnbounded) = size(solver.component_transpose, 1)
_spectral_count(::_EFCBounds) = 0

function allocate_workspace(plan::EFCPlan{T}) where {T}
    rows = size(plan.design, 1)
    return EFCWorkspace(zeros(T, rows), zeros(T, rows),
        zeros(T, _spectral_count(plan.solver)), zeros(T, size(plan.design, 2)))
end

_efc_target(::Nothing, k, ::Type{T}) where {T} = zero(Complex{T})
_efc_target(target, k, ::Type{T}) where {T} = Complex{T}(target[k])
_efc_command(::Nothing, k, ::Type{T}) where {T} = zero(T)
_efc_command(command, k, ::Type) = float(command[k])

_efc_storage(solver::_EFCUnbounded) =
    (solver.component_transpose, solver.command_vectors, solver.singular_values)
_efc_storage(solver::_EFCBounds) = (solver.lower, solver.upper, solver.curvature)

function _validate_efc_inputs(plan::EFCPlan{T}, output, workspace, inputs) where {T}
    samples = length(plan.square_root_weights)
    rows, commands = size(plan.design)
    results = (output.increment, output.command, output.saturated)
    storage = (workspace.field, workspace.residual, workspace.spectral, workspace.command_error)
    all(result -> length(result) == commands, results) ||
        throw(DimensionMismatch("EFC result command length"))
    length(workspace.field) == rows && length(workspace.residual) == rows &&
        length(workspace.command_error) == commands &&
        length(workspace.spectral) == _spectral_count(plan.solver) ||
        throw(DimensionMismatch("EFC workspace dimensions"))
    length(inputs.field) == samples || throw(DimensionMismatch("EFC field sample count"))
    isnothing(inputs.target) || length(inputs.target) == samples ||
        throw(DimensionMismatch("EFC target sample count"))
    command = inputs.applied_command
    isnothing(command) || length(command) == commands ||
        throw(DimensionMismatch("EFC applied command count"))
    arrays = filter(!isnothing, (inputs.field, inputs.target, command))
    prepared = (plan.design, plan.square_root_weights, plan.stroke_penalty,
        _efc_storage(plan.solver)...)
    destinations = (results..., storage...)
    _require_cpu_arrays(arrays..., destinations...)
    (_any_pair_alias(destinations) || _any_cross_alias(destinations, arrays) ||
        _any_cross_alias(destinations, prepared)) &&
        throw(ArgumentError("EFC destination storage aliases other storage"))
    isnothing(command) || all(value -> isfinite(T(value)), command) ||
        throw(ArgumentError("EFC applied command must be finite"))
    _validate_efc_baseline(plan.solver, command)
    return nothing
end

_validate_efc_baseline(::_EFCUnbounded, _) = nothing

function _validate_efc_baseline(solver::_EFCBounds, command)
    isnothing(command) && throw(ArgumentError("EFC bounds require the applied command"))
    for column in eachindex(solver.lower)
        solver.lower[column] <= command[column] <= solver.upper[column] ||
            throw(ArgumentError("applied command must lie within the EFC bounds"))
    end
    return nothing
end

function _efc_field!(dest, weights::Vector{T}, inputs) where {T}
    n = length(weights)
    for index in eachindex(weights)
        weight = weights[index]
        value = iszero(weight) ? zero(Complex{T}) :
            weight * (Complex{T}(inputs.field[index]) - _efc_target(inputs.target, index, T))
        isfinite(value) || throw(ArgumentError("weighted EFC field must be finite"))
        dest[index] = real(value)
        dest[n + index] = imag(value)
    end
    return dest
end

function _efc_residual!(workspace, plan::EFCPlan{T}, increment) where {T}
    copyto!(workspace.residual, workspace.field)
    mul!(workspace.residual, plan.design, increment, one(T), one(T))
    return workspace.residual
end

function _efc_gradient(plan::EFCPlan{T}, residual, increment, column) where {T}
    value = plan.stroke_penalty[column] * increment
    for row in eachindex(residual)
        value = muladd(plan.design[row, column], residual[row], value)
    end
    return value
end

_efc_kkt_scale(solver::_EFCBounds, column, ::Type{T}) where {T} =
    sqrt(solver.curvature[column])
_efc_kkt_scale(::_EFCUnbounded, column, ::Type{T}) where {T} = one(T)

function _efc_kkt(output, plan::EFCPlan{T}, residual, inputs, solver, atol) where {T}
    violation = scaled_violation = zero(T)
    for column in eachindex(output.increment)
        value = output.increment[column]
        gradient = _efc_gradient(plan, residual, value, column)
        lower, upper = _relative_bounds(solver, inputs, column, T)
        decrease = value > lower ? max(zero(T), gradient) : zero(T)
        increase = value < upper ? max(zero(T), -gradient) : zero(T)
        projected = max(decrease, increase)
        violation = max(violation, projected)
        excess = max(zero(T), projected - atol)
        if !iszero(excess)
            scaled_violation = max(scaled_violation, excess / _efc_kkt_scale(solver, column, T))
        end
    end
    return violation, scaled_violation
end

_efc_kkt_satisfied(::_EFCUnbounded, value, cutoff) = true
_efc_kkt_satisfied(::_EFCBounds, value, cutoff) = isfinite(cutoff) && value <= cutoff

function _relative_bounds(solver::_EFCBounds, inputs, column, ::Type{T}) where {T}
    base = _efc_command(inputs.applied_command, column, T)
    return T(solver.lower[column] - base), T(solver.upper[column] - base)
end

_relative_bounds(::_EFCUnbounded, _, column, ::Type{T}) where {T} = (T(-Inf), T(Inf))

function _efc_solve!(output, workspace, plan, inputs, solver::_EFCUnbounded{T}) where {T}
    mul!(workspace.spectral, solver.component_transpose, workspace.field)
    fill!(output.increment, zero(T))
    isempty(workspace.spectral) || mul!(
        output.increment, solver.command_vectors, workspace.spectral, -one(T), zero(T),
    )
    return 1, T(Inf)
end

function _efc_solve!(output, workspace, plan, inputs, solver::_EFCBounds{T}) where {T}
    fill!(output.increment, zero(T))
    residual = copyto!(workspace.residual, workspace.field)
    # A fixed actuator has no feasible gradient. Curvature scaling also
    # prevents a high-sensitivity actuator from masking a free-axis violation.
    _, initial = _efc_kkt(output, plan, residual, inputs, solver, zero(T))
    cutoff = plan.kkt_rtol * initial
    for sweep in 1:plan.max_sweeps
        for column in eachindex(output.increment)
            curvature = solver.curvature[column]
            iszero(curvature) && continue
            old = output.increment[column]
            gradient = _efc_gradient(plan, residual, old, column)
            lower, upper = _relative_bounds(solver, inputs, column, T)
            new = clamp(old - gradient / curvature, lower, upper)
            output.increment[column] = new
            step = new - old
            iszero(step) && continue
            for row in eachindex(residual)
                residual[row] = muladd(step, plan.design[row, column], residual[row])
            end
        end
        # Rebuild the residual before testing convergence to avoid accumulated
        # update roundoff deciding the final KKT check.
        _efc_residual!(workspace, plan, output.increment)
        _, scaled = _efc_kkt(output, plan, residual, inputs, solver, plan.kkt_atol)
        _efc_kkt_satisfied(solver, scaled, cutoff) && return sweep, cutoff
    end
    return plan.max_sweeps, cutoff
end

# The bounded solver checks the realized command with the projected KKT residual.
_efc_rounding_ok(::_EFCBounds, workspace) = true

function _efc_rounding_ok(solver::_EFCUnbounded{T}, workspace) where {T}
    # Compare Σ Vᵀ δu with the intended correction in the same retained modes.
    # A small command error can otherwise erase an entire optical correction.
    σ = solver.singular_values
    modes = workspace.spectral
    correction = zero(T)
    for i in eachindex(σ)
        correction = max(correction, abs(σ[i] * modes[i]))
    end
    mul!(modes, transpose(solver.command_vectors), workspace.command_error)
    tolerance = sqrt(eps(T)) * correction
    return isfinite(tolerance) && all(i -> abs(σ[i] * modes[i]) <= tolerance, eachindex(σ))
end

function _efc_publish!(output::EFCProduct{T}, workspace, inputs, solver) where {T}
    magnitude = zero(T)
    representation_error = zero(T)
    for column in eachindex(output.increment)
        base = _efc_command(inputs.applied_command, column, T)
        lower, upper, bounded = _absolute_bounds(solver, column, T)
        proposed = output.increment[column]
        command = clamp(T(base + proposed), lower, upper)
        output.command[column] = command
        # Subtract the actual baseline before narrowing a mixed-precision stroke.
        realized = T(command - base)
        output.increment[column] = realized
        output.saturated[column] = bounded && (command == lower || command == upper)
        magnitude = max(magnitude, abs(proposed))
        workspace.command_error[column] = realized - proposed
        representation_error = max(representation_error, abs(workspace.command_error[column]))
    end
    iszero(representation_error) && return true
    return representation_error <= sqrt(eps(T)) * magnitude && _efc_rounding_ok(solver, workspace)
end

_absolute_bounds(::_EFCUnbounded, column, ::Type{T}) where {T} = (T(-Inf), T(Inf), false)
_absolute_bounds(solver::_EFCBounds, column, ::Type{T}) where {T} =
    (solver.lower[column], solver.upper[column], true)

function process!(
    output::EFCProduct{T}, workspace::EFCWorkspace{T}, plan::EFCPlan{T},
    inputs::EFCInputs,
) where {T}
    _validate_efc_inputs(plan, output, workspace, inputs)
    _efc_field!(workspace.field, plan.square_root_weights, inputs)
    sweeps, cutoff = _efc_solve!(output, workspace, plan, inputs, plan.solver)
    representable = _efc_publish!(output, workspace, inputs, plan.solver)
    residual = _efc_residual!(workspace, plan, output.increment)
    output.initial_intensity = sum(abs2, workspace.field)
    output.predicted_intensity = sum(abs2, residual)
    output.stroke_rms = norm(output.increment) / sqrt(T(length(output.increment)))
    output.maximum_stroke = maximum(abs, output.increment)
    output.kkt_residual, scaled = _efc_kkt(
        output, plan, residual, inputs, plan.solver, plan.kkt_atol,
    )
    output.sweeps = sweeps
    output.converged = representable && all(isfinite, (output.initial_intensity,
        output.predicted_intensity, output.stroke_rms, output.maximum_stroke, output.kkt_residual)) &&
        _efc_kkt_satisfied(plan.solver, scaled, cutoff)
    return output
end
