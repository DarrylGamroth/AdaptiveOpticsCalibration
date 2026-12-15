"""
    SlopeNoise()

Model independent x/y centroid errors from shot and read noise. Prepare with
the number of subapertures. Return fresh Float64 flux, inverse optical gain,
SNR, variance, inverse variance and validity in deployment order. The last
three arrays use interleaved x,y rows. Zero flux or a disabled subaperture
gives two excluded rows with zero weight and zero variance placeholders.
Use the mask when constructing a covariance.
"""
struct SlopeNoise <: AbstractCalibrationMethod end

struct SlopeNoisePlan <: AbstractCalibrationPlan
    count::Int
end

function prepare(::SlopeNoise, count::Integer)
    count > 0 && !(count isa Bool) || throw(ArgumentError("invalid subaperture count"))
    _checked_extent("slope noise", 2, count)
    return SlopeNoisePlan(Int(count))
end

"""
    SlopeNoiseInputs(flux, inverse_gain, pixels, read_noise, enabled)

Supply one value per subaperture in five CPU vectors. Flux is mean detected
electrons per exposure, inverse gain is slope units per unit centroid error
(e.g. half the measured FWHM in slope units for that model), pixels is the
positive number used in the centroid and read noise is RMS electrons per
pixel. All entries must be finite, including disabled channels.
"""
struct SlopeNoiseInputs{F<:AbstractVector{<:Real},G<:AbstractVector{<:Real},
    P<:AbstractVector{<:Integer},R<:AbstractVector{<:Real},
    E<:AbstractVector{Bool}}
    flux::F
    inverse_gain::G
    pixels::P
    read_noise::R
    enabled::E
end

function process(plan::SlopeNoisePlan, inputs::SlopeNoiseInputs)
    (; flux, inverse_gain, pixels, read_noise, enabled) = inputs
    vectors = (flux, inverse_gain, pixels, read_noise, enabled)
    _require_cpu_arrays(vectors...)
    n = plan.count
    all(v -> length(v) == n, vectors) || throw(DimensionMismatch("subaperture count"))
    snr = zeros(n)
    variance = zeros(2n)
    weight = zeros(2n)
    valid = falses(2n)
    for j in 1:n
        f, g, r = Float64(flux[j]), Float64(inverse_gain[j]), Float64(read_noise[j])
        isfinite(f) && f >= 0 && isfinite(g) && g > 0 && isfinite(r) && r >= 0 &&
        !(pixels[j] isa Bool) && pixels[j] > 0 ||
            throw(ArgumentError("invalid noise calibration at subaperture $j"))
        enabled[j] && f > 0 || continue
        snr[j] = f / hypot(sqrt(f), sqrt(Float64(pixels[j])) * r)
        v = (g / snr[j])^2
        isfinite(v) && v > 0 && isfinite(inv(v)) ||
            throw(ArgumentError("unrepresentable slope variance at subaperture $j"))
        for i in (2j - 1):(2j)
            variance[i] = v
            weight[i] = inv(v)
            valid[i] = true
        end
    end
    return (; flux = collect(Float64, flux), inverse_gain = collect(Float64, inverse_gain),
        snr, variance, weight, valid)
end
