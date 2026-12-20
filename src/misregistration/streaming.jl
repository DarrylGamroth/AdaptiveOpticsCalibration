"""
    StreamingRegistration()

Prepare with (prototype, block_rows, count, field_order, field_units).
Each invocation of reader(block, j) must fill [Jⱼ vec(Dⱼ − D₀ⱼ)] in
column-major order. Fold blocks into a triangular QR factor on the input
backend, then apply MetaSensitivityEstimate on the small host factor.
The result holds host offsets and diagnostics in the supplied order.
"""
struct StreamingRegistration <: AbstractCalibrationMethod end

struct RegistrationPlan{V,O,U} <: AbstractCalibrationPlan
    storage::V
    rows::Int
    count::Int
    field_order::O
    field_units::U
end

function prepare(::StreamingRegistration, (prototype, rows, count, fields, units)::Tuple{
        AbstractArray{T},Integer,Integer,Tuple,Tuple}) where {T<:Union{Float32,Float64}}
    rows > 0 && count > 0 || throw(ArgumentError("empty response stream"))
    !isempty(fields) && allunique(fields) && all(x -> x isa Symbol, fields) &&
        length(fields) == length(units) && all(x -> x isa String, units) ||
        throw(ArgumentError("invalid registration fields"))
    return RegistrationPlan(similar(prototype, T, 0), Int(rows), Int(count), fields, units)
end

function process(p::RegistrationPlan, read!)
    T = eltype(p.storage)
    n = length(p.field_order) + 1
    rows = Base.checked_add(n, p.rows)
    stack = similar(p.storage, rows, n)
    fill!(stack, zero(T))
    block = view(stack, (n+1):rows, :)
    for j in 1:p.count
        fill!(block, T(NaN))
        read!(block, j)
        all(isfinite, block) || throw(ArgumentError("incomplete registration block"))
        # Only R is carried to the next block. Never form JᵀJ.
        R = qr!(stack).R
        copyto!(view(stack, 1:n, :), R)
    end
    compact = Array(view(stack, 1:n, :))
    spec = MetaSensitivityEstimateSpecification(zeros(T, n, 1), compact[:, 1:n-1],
        p.field_order, p.field_units)
    fit = prepare(MetaSensitivityEstimate(), spec)
    return process(fit, MetaSensitivityEstimateInputs(compact[:, n:n]))
end
