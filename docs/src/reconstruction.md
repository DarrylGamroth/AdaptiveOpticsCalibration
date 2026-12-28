# Reconstruction and alignment

```@meta
CurrentModule = AdaptiveOpticsCalibration
```

## ModalBases

```@autodocs
Modules = [ModalBases]
Private = false
```

## Reconstructors

```@autodocs
Modules = [Reconstructors]
Filter = t -> t !== Reconstructors.NeighbourFit && t !== Reconstructors.SharedStencilMetric
Private = false
```

## Matrix-free calibration

Generate just the next pair of signed exposures. Each output row uses the
same actuator order and amplitude as the corresponding complete sequence.

```@example operators
import AdaptiveOpticsCalibration as AOC
using LinearAlgebra
P = AOC.ProbeBases
M = AOC.ModalBases
R = AOC.Reconstructors
probe = AOC.prepare(P.ProbeBlocks(P.HadamardPushPull([1.0, 2.0, 3.0])))
pair = AOC.process(probe, 3:4)
@assert pair == [-1.0 2.0 -3.0; 1.0 -2.0 3.0]
pair
```

An influence map can implement vector multiplication and adjoint
multiplication without storing a pixel-by-command table. Here a small
matrix makes the expected values easy to check. Support is Boolean
and the Gram product is unnormalized. Synthesis takes command-space
columns, with any required piston convention applied by the caller.

```@example operators
D = [1.0 2.0; 3.0 4.0; -2.0 1.0]
V = [0.0 1.0; -1.0 2.0]
gram = AOC.prepare(M.InfluenceGram([true, false, true]), D)
synthesis = AOC.prepare(M.ModalSynthesis(), (D, V))
@assert AOC.process(gram, [1.0, -2.0]) == [5.0, -10.0]
@assert AOC.process(synthesis, [1.0, -2.0]) == [-12.0, -26.0, -1.0]
```

For a hybrid inverse, let X contain measured calibration columns and Y
the corresponding desired commands. Supply an optional sparse map S with
`prepare(method, (model, S))`. Use a separate disturbance to assess the
fit. The paired columns here identify just one direction of gain error.

```@example operators
factor = Matrix{Float64}(I, 2, 2)
model = R.SeparableMap(factor, factor)
X = reshape([1.0, 0.0, 0.0, 0.0], :, 1)
Y = 1.25 .* X
fit = AOC.prepare(R.EmpiricalCorrection(rtol=1e-8), model)
inverse = AOC.process(fit, (X, Y))
held = [2.0, -1.0, 1.0, 0.5]
out = similar(held)
mul!(out, inverse, held)
@assert out ≈ [2.5, -1.0, 1.0, 0.5]
out
```

Keep model factors and sparse calibration storage immutable during use.
Place input vectors and factors on the same device. The fit uses a thin SVD
of the supplied examples. Grid and rank intermediates can allocate during
application. A fixed rank does not imply an optical accuracy guarantee.

See [Projected reconstruction](index.md#Projected-reconstruction) for a
factored inverse with noise whitening, nuisance rejection and command folding.

## Misregistration

```@autodocs
Modules = [Misregistration]
Private = false
```

## Tomography

See [matrix-free tomography and covariance products](tomography.md) for the
iterative and dense APIs, coordinate conventions and a worked example.

## Statistical contrast budgets

Let c be a vector of real modal coefficients with mean μ and covariance C.
For a linearized complex field, the mean field is E₀ + Gμ and the centered
field covariance is GCGᴴ. The expected sample intensity is

```text
E[Iₛ] = |E₀ₛ + (Gμ)ₛ|² + (G C Gᴴ)ₛₛ
```

For dense C the solver factors the correlation matrix and restores each
modal standard deviation before applying G. This keeps the eigenvalue
tolerance independent of coefficient units. A zero-variance mode must have
zero covariance with every other mode.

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

## Shared residual stencils

After fitting a base inverse, let E be the remaining error, measured as
target minus base. For each actuator, register a footprint of nearby
measurements. Give footprints a common group label only when corresponding
taps should share a coefficient. For instance, an instrument can separate
interior, outer-edge and obscuration footprints by projected subpixel position
and clipping offset. Labels and registration come from calibration geometry.

For each tap and group the least-squares estimate is the mean of its observed
coefficients in E. A missing tap has index zero and contributes no observation.
Subtract the stored stencil, then keep the largest remaining coefficients in
each row. This second step can correct a coefficient inside the footprint.

```@example stencils
import AdaptiveOpticsCalibration as AOC
E = Float32[4 -7 1 2; 3 6 5 -4; 1 5 2 -8]
sites = [1 2 1; 2 0 4; 0 0 2]  # one column per output
groups = [1, 1, 2]
method = AOC.Reconstructors.SharedStencilFit(1)
plan = AOC.prepare(method, (size(E, 2), sites, groups))
p = AOC.process(plan, E)
@assert p.bank[:, 1] == [5, -7, 0]
@assert p.indices == [4 3 3]
@assert p.weights == [2 5 2]
p.bank
```

To reconstruct output i, sum `p.bank[t, p.groups[i]] * x[sites[t, i]]`
over observed taps t. Add `p.weights[j, i] * x[p.indices[j, i]]` over
exceptions j. Here x uses the same packed sensor order and whitening as E.
Keep the footprint map with the resulting coefficients. Fit any protected
directions to the remaining error after both corrections. A smaller
coefficient error need not improve closed-loop performance. Compare the
result with the original inverse at the intended delay and measurement noise.

For a joint fit with weighted residuals, see
[Shared filters in a separable fit](stencil_metric.md).
