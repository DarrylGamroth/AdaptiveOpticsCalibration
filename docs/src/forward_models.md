# Extending LiFT

A physical model owns the map from a vector of optical path differences in
metres to a photon-rate image. AOC estimates the coefficients. This small
local linear model uses one coefficient and two pixels with opposite
responses. Its valid range is ±100 nm, beyond which a pixel would have a
negative photon rate.

```@example lift
import AdaptiveOpticsCalibration as AOC
import AdaptiveOpticsCalibration.PhaseRetrieval as PR

struct TwoPixelModel{T<:AbstractFloat} <: PR.AbstractLiFTForwardModel{T}
    baseline::T
    sensitivity::T
end

PR.coefficient_count(::TwoPixelModel) = 1
PR.observation_axes(::TwoPixelModel) = (Base.OneTo(2),)
PR.allocate_model_workspace(::TwoPixelModel) = nothing
PR.allocate_photon_rate(::TwoPixelModel{T}) where {T} = zeros(T, 2)

function PR.predict_photon_rate!(out, model::TwoPixelModel, ::Nothing, coefficients)
    offset = model.sensitivity * only(coefficients)
    abs(offset) <= model.baseline || throw(DomainError(offset))
    out[1] = model.baseline + offset
    out[2] = model.baseline - offset
    return out
end

function PR.analytic_photon_rate_jacobian!(J, model::TwoPixelModel, ::Nothing,
    coefficients, indices)
    @assert only(indices) == 1
    J[1, 1] = model.sensitivity
    J[2, 1] = -model.sensitivity
    return J
end
nothing # hide
```

Rows of the Jacobian follow the flattened observation. Columns follow the
selected mode indices. Its units are photons per second per metre. An
implementation using `LiFTNumericalJacobian` can omit the analytic method.
Both evaluation methods must overwrite their destinations completely.
Use independent scratch for every simultaneous evaluation and keep the
model disjoint from all writable storage.

```@example lift
model = TwoPixelModel(100.0, 1e9)
spec = PR.LiFTSpecification(model, PR.LiFTPhotonRate(); read_noise_std=1.0)
method = PR.LiFT(; model_scaling=PR.LiFTPhysicalRatePreservation())
plan = AOC.prepare(method, spec)
result = AOC.process(plan, PR.LiFTInputs([110.0, 90.0]))
@assert only(PR.lift_coefficients(result)) ≈ 10e-9
PR.lift_coefficients(result)
```

A physical simulator can implement this interface without introducing a
dependency on the simulator in AOC. Check the observation axes, coefficient
order, exposure convention and units before preparing the plan.
