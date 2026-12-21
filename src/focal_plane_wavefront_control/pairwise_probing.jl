"""
    PairwiseProbing(; rank_rtol=nothing, rank_atol=0)

Select a fit of the two real quadratures of one coherent field per sample.
Singular values of the whitened probe design at or below
`max(rank_atol, rank_rtol * largest_singular_value)` are unresolved. The
default relative threshold is `sqrt(eps(precision))`; set the absolute
threshold in the whitened design's units to reject physically weak probes.
"""
struct PairwiseProbing <: AbstractCalibrationMethod
    rank_rtol::Union{Nothing,Float64}
    rank_atol::Float64
    function PairwiseProbing(; rank_rtol::Union{Nothing,Real}=nothing, rank_atol::Real=0)
        relative = isnothing(rank_rtol) ? nothing : Float64(rank_rtol)
        absolute = Float64(rank_atol)
        isnothing(relative) || (isfinite(relative) && 0 <= relative < 1) ||
            throw(ArgumentError("rank_rtol must be finite and in [0, 1)"))
        isfinite(absolute) && absolute >= 0 ||
            throw(ArgumentError("rank_atol must be finite and nonnegative"))
        return new(relative, absolute)
    end
end

"""
    ProbeSpecification(sample_count, pair_count; precision=Float64)

Declare aligned sample × probe-pair inputs on ordinary one-based CPU arrays.
Each sample represents one independent coherent mode, typically one detector
pixel in one resolved spectral channel. All intensity inputs use the same
calibrated units, and probe fields use their square-root units. Scalar
processing and products use `Float32` or `Float64`.
"""
struct ProbeSpecification{T<:Union{Float32,Float64}}
    sample_count::Int
    pair_count::Int
    function ProbeSpecification(
        sample_count::Integer, pair_count::Integer;
        precision::Type{T}=Float64,
    ) where {T<:Union{Float32,Float64}}
        sample_count > 0 && pair_count >= 2 ||
            throw(ArgumentError("need at least one sample and two probe pairs"))
        _checked_extent("probe observations", sample_count, pair_count)
        return new{T}(sample_count, pair_count)
    end
end

"""
    PairwiseProbeInputs(positive_intensity, negative_intensity, positive_field,
                        negative_field; variance=nothing, valid=nothing,
                        unprobed_intensity=nothing)

Supply sample × pair images in calibrated intensity units and complex **field
offsets** relative to the same unprobed command. Compute these offsets from the
realized signed commands and an aligned optical model, or measure them by
independent calibration. Asymmetric probes are supported. The optional positive
`variance` is per intensity difference in squared intensity units. For
independent exposures it is the sum of their variances after rate conversion.
The fit treats differences from distinct pairs as independent.
The boolean `valid` mask excludes incomplete or saturated pairs, including
arbitrary values at excluded positions. `unprobed_intensity` is an optional
sample vector for estimating the signed incoherent intensity by subtraction.

The same underlying field and incoherent background must apply to both signs
and the supplied unprobed exposure. Unresolved spectral intensities cannot
independently identify a complex field at each wavelength.
"""
struct PairwiseProbeInputs{
    P<:AbstractMatrix{<:Real}, N<:AbstractMatrix{<:Real},
    U<:AbstractMatrix{<:Complex}, V<:AbstractMatrix{<:Complex},
    W<:Union{Nothing,AbstractMatrix{<:Real}},
    M<:Union{Nothing,AbstractMatrix{Bool}}, B<:Union{Nothing,AbstractVector{<:Real}},
}
    positive_intensity::P
    negative_intensity::N
    positive_field::U
    negative_field::V
    variance::W
    valid::M
    unprobed_intensity::B
end

function PairwiseProbeInputs(
    positive_intensity, negative_intensity, positive_field, negative_field;
    variance=nothing, valid=nothing, unprobed_intensity=nothing,
)
    return PairwiseProbeInputs(
        positive_intensity, negative_intensity, positive_field, negative_field,
        variance, valid, unprobed_intensity,
    )
end

"""Run-immutable dimensions and singular-value cutoffs for pairwise probing."""
struct PairwiseProbePlan{T} <: AbstractCalibrationPlan
    specification::ProbeSpecification{T}
    rank_rtol::T
    rank_atol::T
end

function prepare(method::PairwiseProbing, specification::ProbeSpecification{T}) where {T}
    rank_rtol = isnothing(method.rank_rtol) ? sqrt(eps(T)) : T(method.rank_rtol)
    rank_atol = T(method.rank_atol)
    rank_rtol < 1 && isfinite(rank_atol) ||
        throw(ArgumentError("rank thresholds exceed working precision"))
    return PairwiseProbePlan(specification, rank_rtol, rank_atol)
end

"""
The field estimate and diagnostics in input sample order. Rank below two
leaves the complex field and diagnostics derived from it as NaN. The condition
number is infinite for unresolved samples. Both singular values are reported
in descending order, in a 2 × sample array. `residual` is the norm of the
weighted intensity residual. With supplied difference variance, the 3 × sample
`covariance` rows are Var(Re(E)), Cov(Re(E), Im(E)), and Var(Im(E)).
Without variance, all three are NaN. The optional incoherent intensity
estimate is the signed plug-in difference `I₀ - abs2(estimated_field)`.
For an unbiased field fit and unprobed intensity, its expected bias is minus
the trace of the two-quadrature field covariance, conditional on the supplied
probe model. If the difference variance is known, add the first and third
covariance entries at that sample to remove this bias under the noise model.
Missing unprobed measurements yield NaN.
"""
struct PairwiseProbeProduct{T}
    field::Vector{Complex{T}}
    rank::Vector{Int}
    used_pair_count::Vector{Int}
    singular_values::Matrix{T}
    condition_number::Vector{T}
    residual::Vector{T}
    covariance::Matrix{T}
    incoherent_intensity::Vector{T}
end

function allocate_result(plan::PairwiseProbePlan{T}) where {T}
    n = plan.specification.sample_count
    nan = T(NaN)
    return PairwiseProbeProduct(
        fill(Complex{T}(nan, nan), n), zeros(Int, n), zeros(Int, n),
        zeros(T, 2, n), fill(T(Inf), n), fill(nan, n),
        fill(nan, 3, n), fill(nan, n),
    )
end

allocate_workspace(::PairwiseProbePlan) = nothing

_probe_usable(::Nothing, sample, pair) = true
_probe_usable(valid, sample, pair) = valid[sample, pair]

function _probe_arrays(inputs)
    arrays = (inputs.positive_intensity, inputs.negative_intensity,
        inputs.positive_field, inputs.negative_field, inputs.variance, inputs.valid)
    return filter(!isnothing, arrays)
end

function _validate_probe_inputs(plan::PairwiseProbePlan{T}, output, inputs) where {T}
    n, m = plan.specification.sample_count, plan.specification.pair_count
    vectors = (output.field, output.rank, output.used_pair_count, output.condition_number,
        output.residual, output.incoherent_intensity)
    for vector in vectors
        length(vector) == n || throw(DimensionMismatch("probe output length"))
    end
    size(output.singular_values) == (2, n) && size(output.covariance) == (3, n) ||
        throw(DimensionMismatch("probe output extent"))
    products = (vectors..., output.singular_values, output.covariance)
    matrices = _probe_arrays(inputs)
    all(matrix -> size(matrix) == (n, m), matrices) ||
        throw(DimensionMismatch("probe inputs require sample × pair order"))
    unprobed = inputs.unprobed_intensity
    if !isnothing(unprobed)
        length(unprobed) == n || throw(DimensionMismatch("unprobed intensity length"))
        _require_cpu_arrays(unprobed)
        all(value -> isfinite(T(value)), unprobed) ||
            throw(ArgumentError("unprobed intensity must be finite"))
    end
    arrays = isnothing(unprobed) ? matrices : (matrices..., unprobed)
    _require_cpu_arrays(products..., arrays...)
    (_any_pair_alias(products) || _any_cross_alias(products, arrays)) &&
        throw(ArgumentError("probe product storage aliases other storage"))
    for pair in 1:m, sample in 1:n
        _probe_usable(inputs.valid, sample, pair) || continue
        _probe_row(T, inputs, sample, pair)
    end
    return nothing
end

@inline _probe_difference(::Type{T}, a, b) where {T} = T(a) - T(b)
@inline _probe_difference(::Type{T}, a::Integer, b::Integer) where {T} =
    T(big(a) - big(b))
@inline _probe_difference(::Type{T}, a::DetectorInteger, b::DetectorInteger) where {T} =
    T(Int128(a) - Int128(b))

function _probe_row(::Type{T}, inputs, sample, pair) where {T}
    plus = Complex{T}(inputs.positive_field[sample, pair])
    minus = Complex{T}(inputs.negative_field[sample, pair])
    difference = plus - minus
    scale = isnothing(inputs.variance) ? one(T) : inv(sqrt(_probe_variance(
        T, inputs.variance[sample, pair],
    )))
    # |plus|² - |minus|² = Re(conj(plus + minus) * (plus - minus)).
    # This also avoids subtracting two nearly equal probe energies.
    probe_energy_difference = real(conj(plus + minus) * difference)
    observed_difference = _probe_difference(T, inputs.positive_intensity[sample, pair],
        inputs.negative_intensity[sample, pair])
    a = scale * (2 * real(difference))
    b = scale * (2 * imag(difference))
    value = scale * (observed_difference - probe_energy_difference)
    isfinite(a) && isfinite(b) && isfinite(value) ||
        throw(ArgumentError("usable probe observations must be finite in working precision"))
    return a, b, value
end

function _probe_variance(::Type{T}, variance) where {T}
    converted = T(variance)
    isfinite(converted) && converted > 0 ||
        throw(ArgumentError("usable probe difference variance must be finite and positive"))
    return converted
end

function _plane_rotation(a, b)
    radius = hypot(a, b)
    iszero(radius) && return one(a), zero(a), radius
    return a / radius, b / radius, radius
end

function _probe_update(state, a, b, value)
    r11, r12, r22, t1, t2, residual, used = state
    cosine, sine, r11 = _plane_rotation(r11, a)
    r12, b = cosine * r12 + sine * b, cosine * b - sine * r12
    t1, value = cosine * t1 + sine * value, cosine * value - sine * t1
    cosine, sine, r22 = _plane_rotation(r22, b)
    t2, value = cosine * t2 + sine * value, cosine * value - sine * t2
    residual = hypot(residual, value)
    used += 1
    return r11, r12, r22, t1, t2, residual, used
end

function _probe_fit(::Type{T}, inputs, sample, pair_count) where {T}
    r11 = r12 = r22 = t1 = t2 = residual = zero(T)
    used = 0
    # Stream Givens rotations to form the two-column QR without normal equations.
    for pair in 1:pair_count
        _probe_usable(inputs.valid, sample, pair) || continue
        a, b, value = _probe_row(T, inputs, sample, pair)
        r11, r12, r22, t1, t2, residual, used = _probe_update(
            (r11, r12, r22, t1, t2, residual, used), a, b, value)
    end
    return r11, r12, r22, t1, t2, residual, used
end

function _triangular_singular_values(a, b, d)
    scale = max(abs(a), abs(b), abs(d))
    iszero(scale) && return scale, scale
    x, y, z = a / scale, b / scale, d / scale
    largest = scale * ((hypot(x + z, y) + hypot(x - z, y)) / 2)
    smallest = abs(a / largest) * abs(d)
    return largest, smallest
end

function process!(
    output::PairwiseProbeProduct{T}, ::Nothing, plan::PairwiseProbePlan{T},
    inputs::PairwiseProbeInputs,
) where {T}
    _validate_probe_inputs(plan, output, inputs)
    for sample in 1:plan.specification.sample_count
        state = _probe_fit(T, inputs, sample, plan.specification.pair_count)
        _estimate_probe_sample!(output, plan, inputs, sample, state)
    end
    return output
end

function _estimate_probe_sample!(output::PairwiseProbeProduct{T}, plan, inputs, sample, state) where {T}
    r11, r12, r22, t1, t2, residual, used = state
    largest, smallest = _triangular_singular_values(r11, r12, r22)
    isfinite(largest) && isfinite(smallest) && isfinite(residual) ||
        throw(ArgumentError("probe fit overflowed working precision"))
    cutoff = max(plan.rank_atol, plan.rank_rtol * largest)
    rank = Int(largest > cutoff) + Int(smallest > cutoff)
    nan = T(NaN)
    output.rank[sample] = rank
    output.used_pair_count[sample] = used
    output.singular_values[1, sample] = largest
    output.singular_values[2, sample] = smallest
    output.condition_number[sample] = rank == 2 ? largest / smallest : T(Inf)
    output.field[sample] = Complex{T}(nan, nan)
    output.incoherent_intensity[sample] = nan
    output.residual[sample] = nan
    output.covariance[1, sample] = nan
    output.covariance[2, sample] = nan
    output.covariance[3, sample] = nan
    rank == 2 || return nothing

    imaginary = t2 / r22
    field = Complex{T}((t1 - r12 * imaginary) / r11, imaginary)
    isfinite(field) || throw(ArgumentError("probe estimate overflowed working precision"))
    output.field[sample] = field
    output.residual[sample] = residual
    if !isnothing(inputs.variance)
        a = inv(r11)
        d = inv(r22)
        b = -(r12 / r11) * d
        output.covariance[1, sample] = abs2(a) + abs2(b)
        output.covariance[2, sample] = b * d
        output.covariance[3, sample] = abs2(d)
    end
    if !isnothing(inputs.unprobed_intensity)
        output.incoherent_intensity[sample] =
            T(inputs.unprobed_intensity[sample]) - abs2(field)
    end
    return nothing
end

"""
    ProbeStream(acquire!, prototype; weighted=false, unprobed_intensity=nothing)

Input to a PairwiseProbing plan. acquire!(consume!) delivers exactly the
declared number of pairs synchronously. Call consume!(pair) with one-column
PairwiseProbeInputs on the prototype vector's device. Reuse buffers after
return. Supply variance on every pair when weighted. Optional unprobed
intensity and final diagnostics are on the host. Device QR transfers one
summary per pixel at completion. A failed acquisition publishes nothing.
"""
struct ProbeStream{F,V<:AbstractVector,B}
    acquire!::F
    prototype::V
    weighted::Bool
    unprobed_intensity::B
end
ProbeStream(f, v; weighted=false, unprobed_intensity=nothing) =
    ProbeStream(f, v, weighted, unprobed_intensity)

function _stream_rotation(state, positive, negative, plus, minus, variance, valid)
    valid || return state
    T = typeof(first(state))
    u, v = Complex{T}(plus), Complex{T}(minus)
    d = u - v
    scale = inv(sqrt(T(variance)))
    value = _probe_difference(T, positive, negative) - real(conj(u + v) * d)
    return _probe_update(state, scale * (2 * real(d)), scale * (2 * imag(d)), scale * value)
end

function process!(out::PairwiseProbeProduct{T}, ::Nothing, p::PairwiseProbePlan{T},
        source::ProbeStream) where {T}
    n, m = p.specification.sample_count, p.specification.pair_count
    v = source.prototype
    eltype(v) === T && axes(v) == (Base.OneTo(n),) ||
        throw(DimensionMismatch("probe stream prototype"))
    unprobed = source.unprobed_intensity
    if !isnothing(unprobed)
        _require_cpu_arrays(unprobed)
        axes(unprobed) == (Base.OneTo(n),) && all(x -> isfinite(T(x)), unprobed) ||
            throw(ArgumentError("invalid unprobed exposure"))
    end
    staged = allocate_result(p)
    products = map(name -> getfield(out, name), fieldnames(typeof(out)))
    all(name -> axes(getfield(out, name)) == axes(getfield(staged, name)),
        fieldnames(typeof(out))) || throw(DimensionMismatch("probe stream output"))
    (_any_pair_alias(products) || _any_cross_alias(products, (v,)) ||
        (!isnothing(unprobed) && _mightalias_any(unprobed, products))) &&
        throw(ArgumentError("probe stream overlap"))
    initial = (ntuple(_ -> zero(T), 6)..., 0)
    factors = fill!(similar(v, typeof(initial), n), initial)
    count = Ref(0)
    function consume!(pair::PairwiseProbeInputs)
        count[] < m || throw(ArgumentError("too many probe pairs"))
        columns = _probe_arrays(pair)
        Base.require_one_based_indexing(columns...)
        all(a -> size(a) == (n, 1), columns) || throw(DimensionMismatch("one probe pair required"))
        _any_cross_alias(products, columns) && throw(ArgumentError("probe stream overlap"))
        isnothing(pair.unprobed_intensity) && source.weighted == !isnothing(pair.variance) ||
            throw(ArgumentError("inconsistent stream options"))
        mask = isnothing(pair.valid) ? true : vec(pair.valid)
        variance = source.weighted ? vec(pair.variance) : one(T)
        if source.weighted
            all((.!mask) .| (isfinite.(T.(variance)) .& (T.(variance) .> zero(T)))) ||
                throw(ArgumentError("invalid probe variance"))
        end
        factors .= _stream_rotation.(factors, vec(pair.positive_intensity),
            vec(pair.negative_intensity), vec(pair.positive_field),
            vec(pair.negative_field), variance, mask)
        count[] += 1
        return nothing
    end
    source.acquire!(consume!)
    count[] == m || throw(ArgumentError("incomplete probe stream"))
    summary = Array(factors)
    options = (; variance=source.weighted ? true : nothing, unprobed_intensity=unprobed)
    for i in 1:n
        all(isfinite, summary[i]) || throw(ArgumentError("nonfinite probe fit"))
        _estimate_probe_sample!(staged, p, options, i, summary[i])
    end
    for name in fieldnames(typeof(out))
        copyto!(getfield(out, name), getfield(staged, name))
    end
    return out
end
