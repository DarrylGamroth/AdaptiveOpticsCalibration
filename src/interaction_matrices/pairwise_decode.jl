"""
    PairwiseDecode(method)

Decode a zonal or balanced Hadamard cycle as it arrives. Prepare with
(ResponseSpecification, storage prototype) in the amplitude precision.
Supply a reader (destination, exposure_index) that overwrites a vector
for each signed exposure in order. A failed cycle throws. Only the
complete derivative is returned, with measurement rows and command columns.
"""
struct PairwiseDecode{M<:AbstractStructuredPushPull} <: AbstractCalibrationMethod
    method::M
end

struct PairwisePlan{P,V} <: AbstractCalibrationPlan
    batch::P
    scales::V
end

function prepare(method::PairwiseDecode, (spec, storage)::Tuple{ResponseSpecification,AbstractArray})
    batch = prepare(method.method, spec)
    eltype(storage) === eltype(batch.amplitudes) || throw(ArgumentError("probe precision"))
    scales = similar(storage, batch.corrector_coordinate_count)
    copyto!(scales, batch.reciprocal_scales)
    return PairwisePlan(batch, scales)
end

function _decode_pair!(out, ::ZonalPushPullPlan, difference, k)
    copyto!(view(out, :, k), difference)
end

function _decode_pair!(out, ::HadamardPushPullPlan, difference, k)
    # Exclude the DC column (index 0). One broadcast per signed pair.
    columns = reshape(1:size(out, 2), 1, :)
    @. out += ifelse(isodd(count_ones((k - 1) & columns)), -difference, difference)
end

function process(plan::PairwisePlan, read!)
    p = plan.batch
    T = eltype(plan.scales)
    out = similar(plan.scales, p.measurement_count, p.corrector_coordinate_count)
    fill!(out, zero(T))
    pos = similar(plan.scales, p.measurement_count)
    neg = similar(pos)
    for k in 1:div(p.response_row_count, 2)
        fill!(pos, T(NaN))
        fill!(neg, T(NaN))
        read!(pos, 2k - 1)
        read!(neg, 2k)
        @. pos -= neg
        _decode_pair!(out, p, pos, k)
    end
    out .*= reshape(plan.scales, 1, :)
    all(isfinite, out) || throw(ArgumentError("incomplete or nonfinite signed cycle"))
    return InteractionMatrixProduct(StructuredValid, out)
end
