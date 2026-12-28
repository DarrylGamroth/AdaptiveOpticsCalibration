# Shared filters in a separable fit

Use `SharedStencilMetric` when the dense inverse must be fitted in
one operation. The separable approximation comes first. Each output
has a square footprint in input coordinates. For each channel, group
and tap, the filter is the mean of the observed residual coefficients
in the original inverse units. Assign group zero to skip the filter.
Missing input sites contribute neither a coefficient nor a count.

The fit subtracts the filter in the selected output precision, then
ranks sparse exceptions using the measurement standard deviations.
It fits the protected directions, flat correction and weighted residual
modes last. This order matters because changing a filter can change
the largest exceptions. Diagnostics include every term.

```@example stencil_metric
import AdaptiveOpticsCalibration as AOC
using LinearAlgebra
R = AOC.Reconstructors
sites = vec(collect(CartesianIndices((2, 2))))
grid = R.SeparableGrid((2, 2), (2, 2), sites, sites, 1)
metric = R.SeparableMetric(grid, ones(4), Matrix{Float64}(I, 4, 4), 1, Float32)
spec = R.SharedStencilMetric(metric, 1, sites, [1, 1, 1, 0])
method = R.SeparableReconstructor(rank=1, sparse=1, residual_rank=1)
plan = AOC.prepare(method, spec)
inverse = [sin(i + j^2) for i in 1:4, j in 1:4]
p = AOC.process(plan, (inverse, ones(4, 1), ones(4)))
@assert p.groups == [1, 1, 1, 2]
@assert iszero(p.filters[:, :, :, 2])
p.compact.relative_error
```

For output i and zero-based Cartesian offset d, add the filter at
`(d[1]+1, d[2]+1, channel, p.groups[i])` times the observed input at
`p.origins[i] + d` in that channel. Use the packed order in
`p.compact.grid.sites`. Group numbers in the result are one-based.
The final filter is always zero. The returned compact factors alone
omit the shared term. The fit uses CPU arrays and allocates temporary
dense matrices even when reusing an output with `process!`.

```@docs
AdaptiveOpticsCalibration.Reconstructors.SharedStencilMetric
```
