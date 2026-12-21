"""
    VonKarmanTomography(; rtol, max_iterations, radial_samples=0, grid_mask=nothing,
                        preconditioner_block=1)

Select a zero-start Jacobi-preconditioned conjugate gradient solve for one
measurement vector. Require a positive iteration limit and 0 < rtol < 1.
Convergence requires the recomputed relative residual to meet the tolerance.
Nonfinite values, loss of positive definiteness or exhaustion throw before
publication. No dense inverse or fallback is constructed. Set radial_samples ≥ 2 for
linear interpolation of a scalar radial table in the initial Krylov solve.
Acceptance always uses direct covariance and a failed check restarts with
the direct evaluator. Zero disables the table. Alternatively provide a
host Boolean grid_mask in guide sample order for padded FFT convolution
on a common affine layer lattice. Incompatible geometry is rejected.
Set preconditioner_block > 1 for exact block Jacobi on consecutive
measurement rows. Setup evaluates only the selected diagonal blocks.

Set fit_action to :direct for the full source stack, :fused to accumulate
the weighted prediction without it or :fft for compatible translated fit
lattices on the same mask. All three use the original PCG residual test.
"""
struct VonKarmanTomography{T<:AbstractFloat} <: AbstractCalibrationMethod
    rtol::T
    max_iterations::Int
    radial_samples::Int
    grid_mask::Union{Nothing,BitMatrix}
    preconditioner_block::Int
    fit_action::Symbol
    function VonKarmanTomography(; rtol::T, max_iterations::Integer, radial_samples::Integer=0,
            grid_mask::Union{Nothing,AbstractMatrix{Bool}}=nothing,
            preconditioner_block::Integer=1, fit_action::Symbol=:direct) where {T<:AbstractFloat}
        zero(T) < rtol < one(T) || throw(ArgumentError("rtol must lie in (0,1)"))
        max_iterations > 0 || throw(ArgumentError("positive iteration limit required"))
        (radial_samples == 0 || 2 <= radial_samples < typemax(Int)) ||
            throw(ArgumentError("expected zero or at least two radial samples"))
        if !isnothing(grid_mask)
            _require_cpu_arrays(grid_mask)
            iszero(radial_samples) || throw(ArgumentError("choose either FFT or radial table"))
        end
        fit_action in (:direct, :fused, :fft) || throw(ArgumentError("unknown fit action"))
        fit_action === :fft && isnothing(grid_mask) && throw(ArgumentError("FFT fit requires grid_mask"))
        mask = isnothing(grid_mask) ? nothing : BitMatrix(grid_mask)
        preconditioner_block > 0 || throw(ArgumentError("positive block size required"))
        return new{T}(rtol, Int(max_iterations), Int(radial_samples), mask, Int(preconditioner_block), fit_action)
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

struct IterativeTomographyPlan{T,G,P,V<:AbstractVector{T},F,B,H} <: AbstractCalibrationPlan
    geometry::G
    projection::P
    variance::V
    inverse_diagonal::V
    fit_weights::V
    table::V
    spectrum::F
    fit_action::H
    block_inverse::B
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
    signal = [_measurement_covariance(g, rows, i, i) for i in axes(P, 1)]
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
        weights, _radial_table(g, method.radial_samples), _grid_spectrum(g, method.grid_mask),
        method.fit_action === :fft ? _fit_spectrum(g, method.grid_mask, weights) : Val(method.fit_action),
        _block_inverse(g, P, variance, method.preconditioner_block),
        scale, rtol, method.max_iterations)
end

function allocate_result(p::IterativeTomographyPlan{T}) where {T}
    return TomographyEstimate(similar(p.variance, size(p.geometry.fit_coordinates, 1)),
        0, zero(T))
end

function allocate_workspace(p::IterativeTomographyPlan)
    g = p.geometry
    v = p.variance
    work = (solution=similar(v), residual=similar(v), direction=similar(v),
        image=similar(v), preconditioned=similar(v), phase=similar(v, _guide_count(g)),
        correlated=similar(v, _guide_count(g)), cross=similar(v, _cross_length(p)),
        candidate=similar(v, size(g.fit_coordinates, 1)))
    return isnothing(p.spectrum) ? work : (; work..., fft=_fft_workspace(p.spectrum))
end

function _radial_table(g, count)
    T = eltype(g.fractional_cn2)
    count == 0 && return T[]
    # Bound every separation using the triangle inequality. Store
    # samples on a uniform metre grid, including the analytic zero limit.
    radius = 2 * maximum(abs, g.guide_coordinates)
    iszero(radius) && (radius = one(T))
    step = radius / (count - 1)
    scale = inv(step)
    isfinite(scale) && scale > 0 || throw(ArgumentError("invalid radial extent"))
    values = Vector{T}(undef, count + 1)
    values[1] = scale
    for j in 0:(count - 1)
        values[j + 2] = _von_karman_layer_covariance(complex(T(j)*step), zero(Complex{T}),
            g.covariance_constant, g.zero_separation_covariance, g.inverse_outer_scale_m, one(T))
    end
    all(isfinite, values) || throw(ArgumentError("nonfinite radial table"))
    return values
end

@inline function _interpolate_layer(table, a, b, weight)
    @inbounds begin
        t = min(abs(a - b) * table[1], eltype(table)(length(table) - 2))
        j = min(floor(Int, t), length(table) - 3)
        lo = table[j + 2]
        return weight * muladd(t - j, table[j + 3] - lo, lo)
    end
end

function _tabulated_mul!(y, g, x, table)
    @inbounds for i in eachindex(y)
        total = zero(eltype(y))
        for j in eachindex(x)
            value = zero(eltype(y))
            for l in eachindex(g.fractional_cn2)
                a, b = _coordinate_pair(g.guide_coordinates, nothing, i, j, l, Val(:auto))
                value += _interpolate_layer(table, a, b, g.fractional_cn2[l])
            end
            total += value * x[j]
        end
        y[i] = total
    end
    return y
end

function _system_mul!(w, p, x, accelerate=false)
    mul!(w.phase, p.projection', x)
    if accelerate && !isnothing(p.spectrum)
        _fft_covariance!(w.correlated, p.spectrum, w.fft, w.phase)
    elseif accelerate
        _tabulated_mul!(w.correlated, p.geometry, w.phase, p.table)
    else
        _covariance_mul!(w.correlated, p.geometry, w.phase, Val(:auto))
    end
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
    accelerate = !isempty(p.table) || !isnothing(p.spectrum)
    for iteration in 1:p.max_iterations
        if isnothing(p.block_inverse)
            @. w.preconditioned = p.inverse_diagonal * w.residual
        else
            mul!(w.preconditioned, p.block_inverse, w.residual)
        end
        rho = _positive_inner_product(w.residual, w.preconditioned)
        if iszero(previous)
            copyto!(w.direction, w.preconditioned)
        else
            beta = rho / previous
            @. w.direction = w.preconditioned + beta * w.direction
        end
        _system_mul!(w, p, w.direction, accelerate)
        curvature = dot(w.direction, w.image)
        # Approximation or roundoff may spoil positive definiteness. Skip an unsafe
        # step and use the same exact residual check and restart as below.
        breakdown = accelerate && !(isfinite(curvature) && curvature > zero(T))
        if !breakdown
            isfinite(curvature) && curvature > zero(T) ||
                throw(ArgumentError("tomography PCG lost positive definiteness or precision"))
            alpha = rho / curvature
            @. w.solution += alpha * w.direction
            @. w.residual -= alpha * w.image
            previous = rho
        end
        if breakdown || norm(w.residual) / rhs <= p.rtol || iteration == p.max_iterations
            _system_mul!(w, p, w.solution)
            @. w.residual = b - w.image
            relative = norm(w.residual) / rhs
            isfinite(relative) || throw(ArgumentError("nonfinite tomography residual"))
            relative <= p.rtol && return iteration, relative
            iteration == p.max_iterations && throw(ArgumentError(
                "tomography failed to converge in $iteration iterations (residual $relative)"))
            accelerate = false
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
        p.inverse_diagonal, p.fit_weights, p.table)
    if !isnothing(p.block_inverse)
        retained = (retained..., _projection_values(p.block_inverse))
    end
    buffers = (result.estimate, b, w.solution, w.residual, w.direction, w.image,
        w.preconditioned, w.phase, w.correlated, w.cross, w.candidate)
    if !isnothing(p.spectrum)
        retained = (retained..., p.spectrum.kernel, p.spectrum.indices)
    end
    if p.fit_action isa NamedTuple
        retained = (retained..., p.fit_action.kernel, p.fit_action.indices)
    end
    _check_vectors(g, buffers, (f, m, m, m, m, m, m, n, n, _cross_length(p), f), retained)
    if !isnothing(p.spectrum)
        scratch = (w.fft.input, w.fft.output)
        (_any_pair_alias(scratch) || _any_cross_alias(scratch, (buffers..., retained...))) && throw(ArgumentError("FFT scratch overlap"))
    end
    iterations, residual = _solve_tomography!(w, p, b)
    mul!(w.phase, p.projection', w.solution)
    _predict_fit!(w, p, p.fit_action)
    w.candidate .*= p.output_scale
    all(isfinite, w.candidate) || throw(ArgumentError("nonfinite tomography estimate"))
    copyto!(result.estimate, w.candidate)
    _finish_covariance(g)
    result.iterations = iterations
    result.relative_residual = residual
    return result
end

_cross_length(p) = p.fit_action isa Val{:direct} ? _fit_count(p.geometry) : 0

function _predict_fit!(w, p, ::Val{:direct})
    _covariance_mul!(w.cross, p.geometry, w.phase, Val(:cross))
    mul!(w.candidate, transpose(reshape(w.cross, length(p.fit_weights), :)), p.fit_weights)
end

_predict_fit!(w, p, spectrum::NamedTuple) =
    _fft_covariance!(w.candidate, spectrum, w.fft, w.phase)
_predict_fit!(w, p, ::Val{:fused}) =
    _weighted_cross!(w.candidate, p.geometry, w.phase, p.fit_weights)

function _weighted_cross!(y, g, x, weights)
    for i in eachindex(y)
        acc = zero(eltype(y))
        for s in eachindex(weights)
            row = (i-1)*length(weights) + s
            total = zero(eltype(y))
            for j in eachindex(x)
                total += _covariance_entry(g, row, j, Val(:cross)) * x[j]
            end
            acc += weights[s] * total
        end
        y[i] = acc
    end
    return y
end
