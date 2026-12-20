"""
    RepresentationChoice(; uses, max_bytes, max_error, requested=:auto)

Choose once from an ordered named tuple of measurements. Each entry supplies
setup, apply (same time unit), bytes (peak live storage), error and backend.
Prepare with (measurements, backend). Exclude over-budget candidates.
Minimize setup + uses * apply, breaking ties in input order. An explicit
requested name must also qualify. Process a named tuple of zero-argument
builders to construct only the winner. Returns name, cost and product.
"""
struct RepresentationChoice <: AbstractCalibrationMethod
    uses::Int
    max_bytes::Int
    max_error::Float64
    requested::Symbol
    function RepresentationChoice(; uses::Integer, max_bytes::Integer, max_error::Real,
            requested::Symbol=:auto)
        uses > 0 && max_bytes >= 0 && isfinite(Float64(max_error)) && max_error >= 0 ||
            throw(ArgumentError("invalid representation budget"))
        return new(Int(uses), Int(max_bytes), Float64(max_error), requested)
    end
end

struct ChoicePlan <: AbstractCalibrationPlan
    name::Symbol
    cost::Float64
end

function prepare(m::RepresentationChoice, (measurements, backend)::Tuple{NamedTuple,Any})
    best = nothing
    for (name, data) in pairs(measurements)
        name === :auto && throw(ArgumentError("reserved representation name"))
        (m.requested === :auto || m.requested === name) && data.backend == backend || continue
        data.bytes isa Integer && data.bytes >= 0 &&
            all(x -> isfinite(x) && x >= 0, (data.setup, data.apply, data.error)) ||
            throw(ArgumentError("invalid cost for $name"))
        data.bytes <= m.max_bytes && data.error <= m.max_error || continue
        cost = Float64(data.setup) + m.uses * Float64(data.apply)
        isfinite(cost) || throw(ArgumentError("cost overflow"))
        if isnothing(best) || cost < best.cost
            best = ChoicePlan(name, cost)
        end
    end
    isnothing(best) && throw(ArgumentError("no eligible representation"))
    return best
end

function process(p::ChoicePlan, builders::NamedTuple)
    haskey(builders, p.name) || throw(ArgumentError("missing representation builder"))
    return (; p.name, p.cost, product=builders[p.name]())
end
