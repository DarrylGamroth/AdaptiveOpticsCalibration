# Matrix-free tomography

```@meta
CurrentModule = AdaptiveOpticsCalibration
```

Apply the guide covariance to four phase coefficients, then estimate
three fit samples from three noisy measurements. In each atmospheric
layer the two samples of the first guide precede the two of the second.
Coordinates are complex x + iy in metres. The same convention holds
for the three samples of each fit source.

```@example tomography
import AdaptiveOpticsCalibration as AOC
TM = AOC.Tomography
guide = reshape(ComplexF64[0, 1, im, 2, 0.3im, 1, 0.5im, 2+im], 2, 2, 2)
fit = reshape(ComplexF64[0, 1, 2, im, 3im, 2im, 1, 0.2, 0.4, 0.3im, 0.5, 3], 3, 2, 2)
layers = [0.25, 0.75]
auto = TM.VonKarmanAutoCovarianceSpecification(guide, 0.3, 15.0, layers)
cross = TM.VonKarmanCrossCovarianceSpecification(guide, fit, 0.3, 15.0, layers)
action = AOC.prepare(TM.VonKarmanAction(), auto)
AOC.process(action, [1.0, -2, 3, 0.5])
```

P maps guide phase to measured coordinates. Noise variances follow
measurement order. No pupil geometry or wavelength conversion is inferred.

```@example tomography
projection = [1.0 -1 0 0; 0 1 -1 0; 0 0 0.5 1]
spec = TM.VonKarmanTomographySpecification(cross, projection, [3.0, 4, 2];
    fit_weights=[0.6, 0.4], output_scale=0.25)
solver = TM.VonKarmanTomography(rtol=1e-10, max_iterations=16)
plan = AOC.prepare(solver, spec)
result = AOC.process(plan, [1.0, -2, 0.3])
@assert result.relative_residual <= 1e-10
@assert result.estimate ≈ [0.03891713721712279, 0.04231033327102076, 0.0011102049366570122]
result.estimate
```

For CUDA, load CUDA and KernelAbstractions, wrap the same host specification
in `AOC.KernelExecution(spec, CUDA.CUDABackend())` and pass a CuVector of
matching precision. Use a sparse CSC projection for local gradient stencils.
Repeated solves can reuse `AOC.allocate_workspace(plan)` with the four-argument
`process!`. Solver failure throws and preserves the previous result.
The iterative method recomputes covariance entries at each step. Compare
its memory savings and latency with the dense builder for your sampling.

## Tomography API

```@autodocs
Modules = [Tomography]
Private = false
```
