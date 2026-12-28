# Calibration interface

```@meta
CurrentModule = AdaptiveOpticsCalibration
```

## AdaptiveOpticsCalibration

```@autodocs
Modules = [AdaptiveOpticsCalibration]
Private = false
```

## ProbeBases

```@autodocs
Modules = [ProbeBases]
Private = false
```

## InteractionMatrices

```@autodocs
Modules = [InteractionMatrices]
Private = false
```

## Diagnostics

```@autodocs
Modules = [Diagnostics]
Private = false
```

## InfluenceFunctions

Start from registered, signed OPD response maps. Each column represents
one physical command, divided by its poke amplitude. Keep the same pixel
order, command order and OPD convention throughout.

```@example influence
using AdaptiveOpticsCalibration, SparseArrays
using AdaptiveOpticsCalibration.InfluenceFunctions

# Illustrative responses in metres OPD per command unit.
shape = [0.0 0.2 0; 0.4 1 0.3; 0 0.1 0]
gains = [1e-6, -2e-6]
offsets = [2e-9, 1e-9]
pokes = vec(shape) * gains' .+ offsets'
stack = prepare(EmpiricalTemplate(1), (fill(2.0, 2, 2), trues(3, 3)))
template = process(stack, (pokes, gains, offsets))

# Place the template at two sites on a 5 × 5 array.
B = zeros(25, 2)
reshape(view(B, :, 1), 5, 5)[1:3, 2:4] .= template.kernel
reshape(view(B, :, 2), 5, 5)[3:5, 2:4] .= template.kernel
H = B * [1e-6 -1e-7; 0 -2e-6] .+ offsets'
pattern = sparse(Bool[1 1; 0 1])
plan = prepare(LocalCoupling(; rtol=1e-8, fit_piston=true), (B, pattern, trues(25)))
fit = process(plan, H)
@assert B * fit.coupling .+ fit.piston' ≈ H
fit.rank
```

For a real mirror, reserve validation samples before estimating gains,
offsets, the template or the mixing coefficients. Inspect template coverage
and the retained rank per command. The off-diagonal terms describe the
correction to this particular template and registration. Mechanical overlap
already present in the template contributes to the response at neighboring
sites. Quoting a coupling percentage requires evaluating the **combined**
response at the sites relative to the driven site after removing the
reference offset. Noise, clipping and pupil boundaries can bias that ratio.

The estimator draws on [Berdeu et al., §2.1](https://zenodo.org/records/21104330).
The sparse neighborhoods, SVD cutoff and piston convention are user choices.

```@autodocs
Modules = [InfluenceFunctions]
Private = false
```
