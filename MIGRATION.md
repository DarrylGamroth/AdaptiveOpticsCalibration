# Calibration package migration

AdaptiveOpticsCalibration owns reusable calibration mathematics. AdaptiveOpticsSim
owns the physical plant, detector simulation and simulated acquisition.
FilterGraphAlgorithms owns the graph adapters and real-time execution contracts.

Use `prepare(method, specification)` followed by `process(plan, inputs)`.
For repeated execution, use the in-place interface and its reusable workspace.
See [Design](DESIGN.md) for the ownership and numerical contracts, and
[Calibration catalogue](docs/CALIBRATION_CATALOGUE.md) for method provenance,
scientific references and fixture coverage.

The optical reconstruction methods originate from PipeWireAORTC at `13de882`,
in `ext/optical_calibration.jl` and `ext/optical_measurements.jl`. The initial
package split used AdaptiveOpticsSim at `d30db3f`, FilterGraphAlgorithms at
`6257cac`, HEART at `d5ba594` and SPECULA at `e52b12c` for source review
and comparison. The [sharpening design](docs/DESIGN_SHARPENING.md) records
the source signature and equations for the focal-plane methods.

Version 0.17.6 adds caller-owned centered DO-CRIME covariance, modal dither
demodulation, bounded optical-gain updates, PSD-based modal gain selection,
Shack–Hartmann thresholds and centroid weights, atmospheric parameter fits,
and quadratic fits to focal-plane modal scans. Existing reconstruction and
calibration calls keep their interfaces. The caller associates exposures with
commands and supplies the optical reference for each measured path.
[Soft-real-time calibration guide](docs/SOFT_REALTIME_CALIBRATION.md)

## Upgrading to 0.18.0

Upgrade to Julia 1.13 before adopting this release. Projects that still
require Julia 1.12 can continue to use AdaptiveOpticsCalibration 0.17.8.

For a bare DO-CRIME output matrix, replace the check
`process!(matrix, plan, sums) === nothing` with
`process!(matrix, plan, sums) === DOCRIME.Valid`. Call the method once per
window. A valid zero response and an insufficient sample count can both
produce a zero matrix. The returned status distinguishes them. A numerical
failure leaves the previous matrix in place.

With a caller-owned workspace, continue to check for `nothing` and then
require `workspace.diagnostics.status === DOCRIME.Valid`. With a typed
product, read `product.diagnostics.status`. The
[calibration results guide](README.md#reading-calibration-results)
covers all three forms.

Modal reconstruction and measurement nulling now use the precision in the
specification. Choose that precision explicitly if callers previously relied
on wider input arrays to promote a result.
