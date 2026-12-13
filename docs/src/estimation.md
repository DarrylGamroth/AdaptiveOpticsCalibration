# Estimators and control

```@meta
CurrentModule = AdaptiveOpticsCalibration
```

## DOCRIME

```@autodocs
Modules = [DOCRIME]
Private = false
```

## AtmosphericParameters

```@autodocs
Modules = [AtmosphericParameters]
Private = false
```

## ModalGainOptimization

```@autodocs
Modules = [ModalGainOptimization]
Private = false
```

## ModalVibration

```@autodocs
Modules = [ModalVibration]
Private = false
```

## OpticalGains

```@autodocs
Modules = [OpticalGains]
Private = false
```

## Focal-plane wavefront control

Pairwise probing estimates the complex coherent field at one unprobed
command from signed focal-plane intensity measurements. For probe field
offsets p₊ and p₋ relative to that command, the fitted equation is

```text
I₊ − I₋ − (|p₊|² − |p₋|²) = 2 Re(conj(E) (p₊ − p₋))
```

The incoherent intensity cancels when it is constant over each pair. Use
calibrated rates or integrated measurements with identical physical scaling.
For independently noisy signs, the variance of the difference is the sum of
their variances in those same units. Weighted fits assume independent probe
differences. Exclude saturated and incomplete pairs with the validity mask.
The optional signed background product is the plug-in difference
I₀ − |Ê|². With unbiased field and unprobed intensity estimates, its expected
bias is −tr(Cov(Ê)) conditional on the probe model. If the input difference
variances are known, add the estimated covariance trace to remove this bias
under the stated noise model. The supplied field offsets must use actual applied
commands and a consistent field phase convention. A rank-deficient or weak
fit leaves both quadratures unresolved. The estimate requires a stationary
underlying field and a probe-field model valid over the applied strokes.
[Pairwise estimation](https://doi.org/10.1117/12.895117) ·
[Sensing and control limits](https://doi.org/10.1117/1.JATIS.2.1.011009)

Electric-field conjugation (EFC) minimizes the following objective over
real command increments δ.

```text
Σₛ wₛ |Eₛ − targetₛ + Σⱼ Gₛⱼ δⱼ|² + β Σⱼ vⱼ δⱼ²
```

The same command increment affects every spectral row. Estimate resolved
fields in each channel, then stack their samples and set intensity weights
with the desired spectral and spatial integration. An unresolved band image
alone generally cannot recover an arbitrary complex field in every channel.
The response columns may describe both mirrors. Verify that the probe design
spans both quadratures and that the response supports the chosen dark-hole
geometry. Absolute actuator bounds apply to the current realized command
plus δ. Preparation rounds limits inward to the response precision and
rejects empty intervals. A bounded result exposes a KKT residual, which
measures first-order optimality under the bounds. Check `converged` before
adopting either solver's command. The unbounded solver checks the effect of
rounding the absolute command in the retained singular modes. In the unbounded
identity-metric case, the HCIPy Tikhonov parameter `rcond` corresponds to
β = (rcond × σₘₐₓ)² for the weighted real-stacked response.
[EFC](https://doi.org/10.1364/OE.15.012338) ·
[Two-mirror dark-hole control](https://doi.org/10.1364/AO.48.006296)

```julia
using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.FocalPlaneWavefrontControl

positive_field = ComplexF64[.1 .1im]
negative_field = -.8 .* positive_field
truth = ComplexF64[.04 + .02im]
plus = abs2.(truth .+ positive_field)
minus = abs2.(truth .+ negative_field)
probe_plan = prepare(PairwiseProbing(), ProbeSpecification(1, 2))
estimate = process(probe_plan, PairwiseProbeInputs(
    plus, minus, positive_field, negative_field))
@assert estimate.rank == [2]

response = ComplexF64[1 im]
weights = [1.]
lower, upper = fill(-.05, 2), fill(.05, 2)
efc_plan = prepare(ElectricFieldConjugation(; regularization=.001),
    EFCSpecification(response, weights; lower, upper))
candidate = process(efc_plan, EFCInputs(estimate.field; applied_command=zeros(2)))
@assert candidate.converged
```

The acquisition owner supplies the response, unit conversion, and measurement
association. The application decides whether to adopt a candidate, whether to
apply loop gain and how to refresh the model. The local reference generator
uses a periodic square pupil with two sinusoidal modes on each mirror and a
physically separated Fresnel relay. Pinned HCIPy nonlinear images qualified
against its truth-field EFC iteration give mean dark-region contrast
5.925 × 10⁻⁵ initially and 1.548 × 10⁻¹¹ after four iterations. The final
companion peak throughput is 0.99977 on the same unocculted peak scale. These
values describe that idealized experiment. A one-mirror correction in the same
plant leaves the symmetric amplitude leakage at 2.000 × 10⁻⁵. With a modeled
mirror separation 15% too high, four two-mirror corrections reach 4.061 × 10⁻¹⁰.
The TOML data also record asymmetric probe images and the independent field fit. See
`test/reference_high_contrast/generate.py` for the exact source revision and
physical parameters.

```@autodocs
Modules = [FocalPlaneWavefrontControl]
Private = false
```
