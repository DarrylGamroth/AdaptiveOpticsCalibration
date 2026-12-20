"""
    VonKarmanTomography(; rtol, max_iterations)

Select a zero-start Jacobi-preconditioned conjugate gradient solve for one
measurement vector. Require a positive iteration limit and 0 < rtol < 1.
Convergence requires the recomputed relative residual to meet the tolerance.
Nonfinite values, loss of positive definiteness or exhaustion throw before
publication. No dense inverse or fallback is constructed.
"""
struct VonKarmanTomography{T<:AbstractFloat} <: AbstractCalibrationMethod
    rtol::T
    max_iterations::Int
    function VonKarmanTomography(; rtol::T, max_iterations::Integer) where {T<:AbstractFloat}
        zero(T) < rtol < one(T) || throw(ArgumentError("rtol must lie in (0,1)"))
        max_iterations > 0 || throw(ArgumentError("positive iteration limit required"))
        return new{T}(rtol, Int(max_iterations))
    end
end

"""
    VonKarmanTomographySpecification(covariance, projection, noise;
                                    fit_weights, output_scale=1)

Use a host `VonKarmanCrossCovarianceSpecification` and a dense matrix or
sparse CSC projection P with measurement rows and guide phase columns.
Supply positive noise variances in squared measurement units, or a function
that maps diag(P Cxx Pᵀ) to these variances once during host preparation.
Fit weights are nonnegative and sum to one. The prediction is output_scale
times the weighted mean of the fit-source phase vectors in mask order.

Wrap the specification in `KernelExecution` for device execution. Geometry,
projection and coefficients are copied during preparation. Only scalar
reductions cross to the host during the solve. Use disjoint dense vectors
on the selected device and a separate workspace per simultaneous call.
"""
struct VonKarmanTomographySpecification{C,P,N,W,T}
    covariance::C
    projection::P
    noise::N
    fit_weights::W
    output_scale::T
end

function VonKarmanTomographySpecification(covariance::VonKarmanCrossCovarianceSpecification,
        projection::AbstractMatrix, noise; fit_weights::AbstractVector, output_scale::Real=1)
    return VonKarmanTomographySpecification(covariance, projection, noise,
        fit_weights, output_scale)
end

struct IterativeTomographyPlan{T,G,P,V<:AbstractVector{T}} <: AbstractCalibrationPlan
    geometry::G
    projection::P
    variance::V
    inverse_diagonal::V
    fit_weights::V
    output_scale::T
    rtol::T
    max_iterations::Int
end

"""
    TomographyEstimate

Caller-owned fit samples in `estimate`, accepted iteration count in
`iterations` and true relative measurement residual in `relative_residual`.
A zero measurement gives zero samples and zero diagnostics.
"""
mutable struct TomographyEstimate{T,V<:AbstractVector{T}}
    estimate::V
    iterations::Int
    relative_residual::T
end

function _place_projection end
_projection_values(P::AbstractMatrix) = P
_projection_values(P::SparseMatrixCSC) = nonzeros(P)

# Only pairs within one measurement row contribute to its signal variance.
function _signal_diagonal(g, P)
    rows = sparse(transpose(P))
    indices, values = rowvals(rows), nonzeros(rows)
    signal = Vector{eltype(P)}(undef, size(P, 1))
    for i in eachindex(signal)
        total = zero(eltype(P))
        for j in nzrange(rows, i), k in nzrange(rows, i)
            total += values[j] * values[k] *
                _covariance_entry(g, indices[j], indices[k], Val(:auto))
        end
        signal[i] = total
    end
    all(isfinite, signal) || throw(ArgumentError("nonfinite projected signal variance"))
    return signal
end

_noise_values(v::AbstractVector, signal) = v
_noise_values(f, signal) = f(copy(signal))

function prepare(method::VonKarmanTomography, spec::VonKarmanTomographySpecification)
    g = prepare(VonKarmanAction(), spec.covariance).geometry
    T = eltype(g.fractional_cn2)
    rtol, scale = T(method.rtol), T(spec.output_scale)
    zero(T) < rtol < one(T) || throw(ArgumentError("unrepresentable tolerance"))
    isfinite(scale) || throw(ArgumentError("nonfinite output scale"))
    P = spec.projection
    P isa Union{Matrix{T},SparseMatrixCSC{T}} ||
        throw(ArgumentError("expected host projection in covariance precision"))
    size(P, 1) > 0 && size(P, 2) == _guide_count(g) ||
        throw(DimensionMismatch("projection must map guide phase to measurements"))
    all(isfinite, _projection_values(P)) || throw(ArgumentError("nonfinite projection"))
    _require_cpu_arrays(spec.fit_weights)
    weights = Vector{T}(spec.fit_weights)
    length(weights) == size(g.fit_coordinates, 2) ||
        throw(DimensionMismatch("fit source count"))
    all(>=(zero(T)), weights) && isapprox(sum(weights), one(T); rtol=sqrt(eps(T))) ||
        throw(ArgumentError("invalid fit weights"))
    signal = _signal_diagonal(g, P)
    noise = _noise_values(spec.noise, signal)
    _require_cpu_arrays(noise)
    length(noise) == length(signal) || throw(DimensionMismatch("noise variance count"))
    variance = Vector{T}(noise)
    all(v -> isfinite(v) && v > zero(T), variance) ||
        throw(ArgumentError("noise variances must be finite and positive"))
    inverse_diagonal = inv.(signal .+ variance)
    all(v -> isfinite(v) && v > zero(T), inverse_diagonal) ||
        throw(ArgumentError("invalid Jacobi preconditioner"))
    return IterativeTomographyPlan(g, copy(P), variance, inverse_diagonal,
        weights, scale, rtol, method.max_iterations)
end

function allocate_result(p::IterativeTomographyPlan{T}) where {T}
    return TomographyEstimate(similar(p.variance, size(p.geometry.fit_coordinates, 1)),
        0, zero(T))
end

function allocate_workspace(p::IterativeTomographyPlan)
    g = p.geometry
    v = p.variance
    return (solution=similar(v), residual=similar(v), direction=similar(v),
        image=similar(v), preconditioned=similar(v), phase=similar(v, _guide_count(g)),
        correlated=similar(v, _guide_count(g)), cross=similar(v, _fit_count(g)),
        candidate=similar(v, size(g.fit_coordinates, 1)))
end

function _system_mul!(w, p, x)
    mul!(w.phase, p.projection', x)
    _covariance_mul!(w.correlated, p.geometry, w.phase, Val(:auto))
    mul!(w.image, p.projection, w.correlated)
    @. w.image += p.variance * x
    return w.image
end

function _positive_inner_product(a, b)
    value = dot(a, b)
    isfinite(value) && value > zero(value) ||
        throw(ArgumentError("tomography PCG lost positive definiteness or precision"))
    return value
end

function _solve_tomography!(w, p, b)
    T = eltype(b)
    rhs = norm(b)
    isfinite(rhs) || throw(ArgumentError("nonfinite measurement norm"))
    fill!(w.solution, zero(T))
    iszero(rhs) && return 0, zero(T)
    copyto!(w.residual, b)
    previous = zero(T)
    for iteration in 1:p.max_iterations
        @. w.preconditioned = p.inverse_diagonal * w.residual
        rho = _positive_inner_product(w.residual, w.preconditioned)
        if iszero(previous)
            copyto!(w.direction, w.preconditioned)
        else
            beta = rho / previous
            @. w.direction = w.preconditioned + beta * w.direction
        end
        _system_mul!(w, p, w.direction)
        alpha = rho / _positive_inner_product(w.direction, w.image)
        @. w.solution += alpha * w.direction
        @. w.residual -= alpha * w.image
        previous = rho
        if norm(w.residual) / rhs <= p.rtol || iteration == p.max_iterations
            _system_mul!(w, p, w.solution)
            @. w.residual = b - w.image
            relative = norm(w.residual) / rhs
            isfinite(relative) || throw(ArgumentError("nonfinite tomography residual"))
            relative <= p.rtol && return iteration, relative
            iteration == p.max_iterations && throw(ArgumentError(
                "tomography failed to converge in $iteration iterations (residual $relative)"))
            # Restart after replacing the recursive residual.
            previous = zero(T)
        end
    end
    error("unreachable tomography iteration limit")
end

function process!(result::TomographyEstimate, w::NamedTuple, p::IterativeTomographyPlan, b::AbstractVector)
    g = p.geometry
    m, n = size(p.projection)
    f = size(g.fit_coordinates, 1)
    retained = (_geometry_arrays(g)..., _projection_values(p.projection), p.variance,
        p.inverse_diagonal, p.fit_weights)
    buffers = (result.estimate, b, w.solution, w.residual, w.direction, w.image,
        w.preconditioned, w.phase, w.correlated, w.cross, w.candidate)
    _check_vectors(g, buffers, (f, m, m, m, m, m, m, n, n, _fit_count(g), f), retained)
    iterations, residual = _solve_tomography!(w, p, b)
    mul!(w.phase, p.projection', w.solution)
    _covariance_mul!(w.cross, g, w.phase, Val(:cross))
    mul!(w.candidate, transpose(reshape(w.cross, length(p.fit_weights), f)), p.fit_weights)
    w.candidate .*= p.output_scale
    all(isfinite, w.candidate) || throw(ArgumentError("nonfinite tomography estimate"))
    copyto!(result.estimate, w.candidate)
    _finish_covariance(g)
    result.iterations = iterations
    result.relative_residual = residual
    return result
end
