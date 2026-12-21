"""
    IterativeFit(; rtol, max_iterations, damping=0)

Solve min ‖M x − b‖² + damping²‖x‖² by conjugate gradients for least
squares from zero. Prepare with a real map or a pair (map, storage prototype).
Borrow the map read-only. Both it and its adjoint must support vector mul!.
Return a fit with fields commands, iterations and relative_residual (the
normal residual divided by ‖Mᵀb‖). Failure leaves the previous result intact.
"""
struct IterativeFit{T<:AbstractFloat} <: AbstractCalibrationMethod
    rtol::T
    max_iterations::Int
    damping::T
    function IterativeFit(; rtol::T, max_iterations::Integer, damping::Real=0) where {T<:AbstractFloat}
        zero(T) < rtol < one(T) || throw(ArgumentError("invalid tolerance"))
        max_iterations > 0 || throw(ArgumentError("positive iteration limit required"))
        d = T(damping)
        isfinite(d*d) && d >= 0 || throw(ArgumentError("invalid damping"))
        return new{T}(rtol, max_iterations, d)
    end
end

struct FitPlan{A,V,M} <: AbstractCalibrationPlan
    map::A
    storage::V
    method::M
end

mutable struct FitEstimate{T,V<:AbstractVector{T}}
    commands::V
    iterations::Int
    relative_residual::T
end

prepare(method::IterativeFit, A::AbstractMatrix) = prepare(method, (A, A))
function prepare(method::IterativeFit, (A, prototype)::Tuple{AbstractMatrix{T},AbstractArray{T}}) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(A, prototype)
    isempty(A) && throw(ArgumentError("empty fit map"))
    config = IterativeFit(rtol=T(method.rtol), max_iterations=method.max_iterations,
        damping=T(method.damping))
    return FitPlan(A, similar(prototype, T, 0), config)
end

function allocate_result(p::FitPlan)
    return FitEstimate(similar(p.storage, size(p.map, 2)), 0, one(eltype(p.storage)))
end

function _fit_scratch(storage, m, n)
    return (; candidate=similar(storage, n), gradient=similar(storage, n),
        direction=similar(storage, n), residual=similar(storage, m), image=similar(storage, m))
end

allocate_workspace(p::FitPlan) = _fit_scratch(p.storage, size(p.map)...)

function _fit_check(out, w, b, m, n, storage, retained)
    arrays = (out, w.candidate, w.gradient, w.direction, w.residual, w.image, b)
    Base.require_one_based_indexing(arrays...)
    for (a, k) in zip(arrays, (n, n, n, n, m, m, m))
        a isa typeof(storage) && length(a) == k || throw(DimensionMismatch("fit vector storage"))
    end
    (_any_pair_alias(arrays) || _any_cross_alias(arrays, retained)) &&
        throw(ArgumentError("fit storage overlaps"))
end

function _cgls!(w, A, b, method::IterativeFit{T}) where {T}
    (; candidate, direction, residual, gradient, image) = w
    all(isfinite, b) || throw(ArgumentError("nonfinite measurements"))
    fill!(candidate, zero(T))
    copyto!(residual, b)
    mul!(gradient, adjoint(A), residual)
    baseline = norm(gradient)
    isfinite(baseline) || throw(ArgumentError("invalid initial gradient"))
    # If A'b may have underflowed, solve the equivalent problem with
    # A, b and damping all divided by the same measurement scale.
    scale = one(T)
    if baseline < floatmin(T)
        magnitude = maximum(abs, b)
        iszero(magnitude) && return 0, zero(T)
        scale = min(magnitude, one(T))
        if !isone(scale)
            residual .= b ./ scale
            mul!(gradient, adjoint(A), residual)
            gradient ./= scale
            baseline = norm(gradient)
            isfinite(baseline) || throw(ArgumentError("unresolvable fit scale"))
        end
        iszero(baseline) && return 0, zero(T)
    end
    # Store pₖ / ‖gₖ‖ instead of pₖ. Squaring the unscaled normal
    # residual can overflow even for a well-conditioned photon-rate map.
    direction .= gradient ./ baseline
    damping = method.damping / scale
    penalty = damping^2
    isfinite(penalty) && (iszero(damping) || !iszero(penalty)) ||
        throw(ArgumentError("unrepresentable scaled damping"))
    rho = baseline
    for iteration in 1:method.max_iterations
        mul!(image, A, direction)
        isone(scale) || (image ./= scale)
        length_image = norm(image)
        if !iszero(penalty)
            length_image = hypot(length_image, damping * norm(direction))
        end
        isfinite(length_image) && length_image > 0 || throw(ArgumentError("least-squares breakdown"))
        alpha = (rho / length_image) / length_image
        @. candidate += alpha * direction
        @. residual -= alpha * image
        mul!(gradient, adjoint(A), residual)
        isone(scale) || (gradient ./= scale)
        @. gradient -= penalty * candidate
        next = norm(gradient)
        if next <= method.rtol * baseline || iteration == method.max_iterations
            # Confirm stationarity with the actual residual, then restart if needed.
            mul!(image, A, candidate)
            @. residual = b - image
            isone(scale) || (residual ./= scale)
            mul!(gradient, adjoint(A), residual)
            isone(scale) || (gradient ./= scale)
            @. gradient -= penalty * candidate
            next = norm(gradient)
            relative = next / baseline
            if relative <= method.rtol && all(isfinite, candidate)
                return iteration, relative
            end
            direction .= gradient ./ next
        else
            beta = next / rho
            @. direction = gradient / next + beta * direction
        end
        rho = next
    end
    throw(ArgumentError("least-squares iteration limit reached"))
end

function process!(result::FitEstimate, w::NamedTuple, p::FitPlan, b::AbstractVector)
    _fit_check(result.commands, w, b, size(p.map)..., p.storage, (p.map,))
    iterations, residual = _cgls!(w, p.map, b, p.method)
    copyto!(result.commands, w.candidate)
    result.iterations = iterations
    result.relative_residual = residual
    return result
end
