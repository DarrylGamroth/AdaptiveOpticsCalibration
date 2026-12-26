# Local mirror limits and differential modes

Calibrate local deviations on absolute in-bounds training surfaces.
Choose trusted actuators from the registered illumination. The following
three-site example gives the centre a four-to-one preference for the more
strongly illuminated endpoint.

```@example piston
import AdaptiveOpticsCalibration as AOC
sites = [CartesianIndex(i, 1) for i in 1:3]
spec = (sites, [1, 3], [0.5, 0.0, 1.0])
prior = AOC.prepare(AOC.Reconstructors.NeighbourFit(1, 2, 2), spec)
bank = AOC.process(prior, Float32[1 -1; 2 -2; 4 -4])
@assert bank.indices == [3, 1, 3, 1]
@assert bank.weights == Float32[1, 0.2, 0.8, 1]
bank.limits
```

Fit a signed differential response on paired, referenced sensor samples
and known amplitudes. Keep the feature map fixed across calibration folds.
The fold into sensor coordinates leaves only one small matrix for estimation.

```@example piston
F = [0.0 2.0; -3.0 0.0]
signals = [1.0 -1 0 0; 0 0 1 -1]
amplitudes = [2.0 -2 -3 3]
plan = AOC.prepare(AOC.Tomography.DifferentialModeFit(0.25), F)
estimate = AOC.process(plan, (signals, amplitudes))
@assert estimate.matrix ≈ [1.6 -2.4]
estimate.matrix
```

The two fits return fresh CPU products. Before deployment, check the
sign of the response on held-out probes and verify L U ≈ I for the
registered readout L and physical command lift U. In a controller apply the
limits to the proposed absolute target before replacing the differential
components of the increment. Keep units and actuator order identical.

## Neighbour fit API

```@docs
AdaptiveOpticsCalibration.Reconstructors.NeighbourFit
```
