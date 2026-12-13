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
plus δ. A bounded result exposes a KKT residual, which measures first-order
optimality under the bounds, and a convergence flag. In the unbounded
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

## Statistical contrast budgets

Let c be a vector of real modal coefficients with mean μ and covariance C.
For a linearized complex field, the mean field is E₀ + Gμ and the centered
field covariance is GCGᴴ. The expected sample intensity is

```text
E[Iₛ] = |E₀ₛ + (Gμ)ₛ|² + (G C Gᴴ)ₛₛ
```

With real diagonal weights W the PASTIS matrix M = Re(GᴴWG) is positive
semidefinite. The scalar weighted mean is

```text
reference_contrast + bᵀμ + μᵀMμ + tr(M C)
b = 2 Re(Gᴴ W E₀)
```

Use sample weights that include spatial and spectral integration and
any reference PSF normalization. The units of each response column are
field units divided by its coefficient unit. Mᵢⱼ is weighted intensity
divided by the product of the two corresponding coefficient units.
Changing modal coordinates c = Bq requires transforming G to GB and
transforming means and covariances to the q coordinates.
[PASTIS sensitivity](https://doi.org/10.1117/1.JATIS.4.3.035002) ·
[Spatially correlated segment tolerances](https://doi.org/10.1117/1.JATIS.7.1.015004)

A field Hessian Hₛ gives the complete expected intensity through second order
in coefficient amplitude. It adds Re(conj(E₀ₛ) (Hₛ : (C + μμᵀ))) to the
linearized-field prediction. The colon in this equation denotes contraction
over both modal indices. The corresponding correction to M is the weighted
sum of Re(conj(E₀ₛ) Hₛ), which can be indefinite. At an exact reference null
this correction vanishes. Squaring a second-order truncated field also
produces cubic and quartic terms, which depend on third and fourth modal
moments and omit contributions from higher optical derivatives. The
second-order optical approximation is intended for small perturbations.

```julia
using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.ContrastBudgets

response = ComplexF64[1 2im; .6im .1]
reference = zeros(ComplexF64, 2)
weights = [.3, .7]
specification = ContrastSpecification(size(response)...)
covariance = [4e-6 -1e-6; -1e-6 9e-6]
statistics = process(prepare(ModalFieldStatistics(), specification),
    FieldStatisticsInputs(reference, response, covariance; weights))
sensitivity = process(prepare(ContrastSensitivity(), specification),
    ContrastSensitivityInputs(reference, response, weights))
diagonal = [sensitivity.pastis_matrix[i, i] for i in eachindex(reference)]
allocation = process(prepare(ModeToleranceAllocation(), ModeToleranceSpecification(2)),
    ModeToleranceInputs(diagonal, [.35, .65], 1e-6))
```

Use the covariance contraction for correlated disturbances, including
residual AO. The allocation shown assumes independent coordinate errors
with zero-mean leakage proportional to each diagonal sensitivity. A
segment basis or actuator basis must come from the optical model. Its
normalization sets the physical meaning of each tolerance.

The segmented-pupil reference uses piston, local tip, and local tilt per
segment in a two-wavelength band. The HCIPy linearized intensities and PASTIS
matrix are compared with the AOC products. A separate 32,768-sample
nonlinear direct Fourier ensemble checks contrast with a predeclared
tolerance of five standard errors plus 1% of the mean at pupil RMS phase up
to 0.03 rad. At 0.03 rad the predicted mean is 3.242 × 10⁻⁵ and the Monte
Carlo mean is 3.235 × 10⁻⁵. At the tested 0.10 rad the prediction is 0.68%
high and meets the same criterion. At 0.30 rad it is 4.64% high and
exceeds the criterion. The results concern that pupil, modal covariance
and weight model. Full output field covariance is optional because its storage grows
quadratically with sample count. A dense PASTIS matrix grows quadratically
with mode count. The CPU methods support Float32 and Float64.

```@autodocs
Modules = [ContrastBudgets]
Private = false
```
