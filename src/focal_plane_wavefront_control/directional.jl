"""
    DirectionalEFC(; regularization, rtol, max_iterations)

Unconstrained electric field conjugation with real increments. Prepare with
(response, target, weights, command_weights). The zero-argument builder
supplies a fresh real operator for [real(G); imag(G)] per workspace.
Use nonnegative intensity weights and strictly positive diagonal squared
stroke weights. Process the complex field to return commands minimizing
‖√W(E − target + Gδ)‖² + regularization ‖√H δ‖². Use ElectricFieldConjugation
for box constraints and explicit singular-value truncation.
"""
struct DirectionalEFC{M} <: AbstractCalibrationMethod
    method::M
end
function DirectionalEFC(; regularization::Real, rtol, max_iterations)
    isfinite(regularization) && regularization >= 0 ||
        throw(ArgumentError("invalid EFC regularization"))
    return DirectionalEFC(Reconstructors.WeightedFit(; rtol, max_iterations,
        damping=sqrt(regularization)))
end

function prepare(method::DirectionalEFC, (response, target, weights, command_weights)::Tuple{
        Any,AbstractArray{Complex{T}},AbstractArray{T},AbstractVector{T}}) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(target, weights, command_weights)
    axes(target) == axes(weights) && !isempty(command_weights) ||
        throw(DimensionMismatch("directional EFC dimensions"))
    typeof(weights) === typeof(similar(target, T)) &&
        typeof(command_weights) === typeof(similar(target, T, 0)) ||
        throw(ArgumentError("EFC storage mismatch"))
    all(isfinite, target) && all(x -> isfinite(x) && x >= 0, weights) &&
        any(>(zero(T)), weights) && all(x -> isfinite(x) && x > 0, command_weights) ||
        throw(ArgumentError("invalid EFC target or weights"))
    w = sqrt.(vec(weights))
    return Reconstructors.OpticalFitPlan(response, method.method, copy(target),
        Diagonal(vcat(w, w)), inv.(sqrt.(command_weights)))
end
