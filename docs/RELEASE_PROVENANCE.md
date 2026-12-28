# Release provenance

`AdaptiveOpticsCalibration` uses UUID
`3c8b5851-926e-4ebb-af30-f8544b98d45f`. This repository publishes the Julia
package under the [MIT license](../LICENSE) and is the source for the active
Julia registry entries. The separate private development repository retains
the earlier integration history and historical release trees.

## v0.18.11

This release includes the changes through `64c8c14`. It adds CPU fits for
[local mirror limits and differential modes](src/differential_modes.md).
The [empirical mirror calibration example](src/api.md#influencefunctions)
shows how to estimate a shared influence template and sparse, signed
actuator coupling from registered poke maps.

[`SharedStencilMetric`](src/stencil_metric.md) fits shared residual filters
before selecting sparse corrections in a weighted separable reconstruction.
Apply the returned filters alongside the compact factors to reproduce the
reported errors.

## v0.18.10

This release includes the changes through `8ab9395`. It adds offline
[separable reconstructor fitting](SEPARABLE.md) and
[shared residual stencils](src/reconstruction.md#shared-residual-stencils).
Check the approximation against the original inverse at the intended noise
and delay before choosing it for a system.

[Spatial sinusoidal calibration](src/bounded.md) can use actuator panels
on the CPU or with kernel probes. Set `block_rows` to opt in. Device
panels use host QR and transfer the sampled panels for both passes.
Batch SVD remains the default and the fallback for unsupported shapes or
uncertain spectral cutoffs.

## v0.18.9

This release at `3a48b62` reuses workspace for structured grid and hybrid
products in weighted fits. Concurrent solves require private workspace
and results.

## v0.18.8

This release includes the [WP31 representation benchmarks](../DESIGN.md#wp31-representation-assessment)
at `4c482c6` and the [five calibration fixes](../REVIEW.md#follow-up-to-4c482c6)
at `fc4fdc2`. It preserves signed probe differences at high detector offsets,
protects borrowed diagonal weights, rescales tiny least-squares systems
and avoids overflow in finite central differences. CPU LiFT now honors
requested damping on successful QR steps, which can change fitted results.

See [MIGRATION.md](../MIGRATION.md#wp31-review-regressions) for the
independent numerical checks. Julia 1.13 or newer in the 1.x series is required.

## v0.18.7

This release packages the calibration work from WP25–WP30 at `f8512f1ca9e6`.
The [bounded calibration methods](src/bounded.md) add nonlinear directional
LiFT for physical rates with fixed variance, streamed pairwise probe fitting
and configurable block widths for partial KL and projected reconstruction.
The dense methods and width-one vector callbacks remain available.

See [MIGRATION.md](../MIGRATION.md#wp2530-numerical-checks) for the CPU and
CUDA checks, SPECULA comparisons and limitations. Julia 1.13 or newer in
the 1.x series is required.

## v0.18.6

This release packages WP19–WP24 at `c9ba99391ef5`. The
[bounded calibration methods](src/bounded.md) add adjoint modal synthesis,
indexed probe fitting, fused and FFT fit prediction, real spectral gain
caches and projected reconstruction in a supplied command trial space.
The dense references and default solver settings remain available.

See [MIGRATION.md](../MIGRATION.md#wp1924-operator-cross-checks) for the
CPU and CUDA results, SPECULA comparisons and numerical limits.
Julia 1.13 or newer in the 1.x series is required.

## v0.18.5

This release packages the WP13–WP18 implementation at `ea73c891c960`.
The [new calibration methods](src/bounded.md) stream empirical corrections
and registration updates, apply von Kármán covariance by FFT on compatible
grids, and solve weighted fits and directional LiFT and EFC steps. Callers
can select a representation using measured costs, memory and error limits.
The dense methods and default solver settings remain available.

See [MIGRATION.md](../MIGRATION.md#wp1318-operator-validation) for CPU
and CUDA tests and SPECULA comparisons. Julia 1.13 or newer is required.

## v0.18.4

This release packages the implementation at `c356649`. The new
[bounded calibration methods](src/bounded.md) cover iterative fitting,
pairwise push-pull decoding, partial KL synthesis, tabulated von Kármán
covariance, a weighted LiFT step and empirical corrections with a rank
limit. The tabulated solver checks the direct covariance residual before
acceptance. Dense methods remain available.

See [MIGRATION.md](../MIGRATION.md) for CPU and CUDA results, independent
SPECULA comparisons and limitations. Julia 1.13 or newer is required.

## v0.18.3

This release packages the implementation at `6bff1ea`. It adds indexed
probe generation, fast CPU Hadamard decoding, caller-owned optical results,
matrix-free modal actions and factored projected reconstruction. It also
protects structured interaction matrix coefficients from aliased writes.

[Matrix-free von Kármán tomography](src/tomography.md) applies covariance
operators on CPU and CUDA. The iterative solver accepts positive diagonal
noise and checks the true residual before returning a fit. SparseArrays
is now a runtime standard library dependency. See [MIGRATION.md](../MIGRATION.md)
for CPU, CUDA and SPECULA validation. Julia 1.13 or newer is required.

## v0.18.1

This release packages the implementation at `16ea727`. It adds
[probe-pair estimation and electric-field conjugation](src/estimation.md)
and [modal field statistics and contrast budgets](src/reconstruction.md).
These CPU methods use the existing calibration interface. Callers retain
control of probe acquisition, loop gain and command adoption.

The release includes tests for modal unit changes, actuator precision,
retained singular modes and prepared storage ownership. The independent
optical comparisons use the [HCIPy fixture](../test/reference_high_contrast/hcipy.toml).
The Julia minimum and runtime dependencies are unchanged.

## v0.18.0

This release packages the implementation merged at `6382a79`. It fixes
[signed probe differences and reconstruction arithmetic](https://github.com/DarrylGamroth/AdaptiveOpticsCalibration/pull/3),
[checks calibration products and honors the prepared precision](https://github.com/DarrylGamroth/AdaptiveOpticsCalibration/pull/4),
and adds [an executable manual](https://github.com/DarrylGamroth/AdaptiveOpticsCalibration/pull/5)
with examples of reconstruction and LiFT.

The three-argument DO-CRIME method for a bare matrix changes its return
value. See the [migration guide](../MIGRATION.md#upgrading-to-0180) before
updating a caller that checks for `nothing`. The four-argument interface
and typed product retain their return conventions.

This release requires Julia and LinearAlgebra 1.13 or later in the 1.x
series. The package UUID and MIT license are unchanged.

## v0.17.8

This release packages the source and tests from
[the merged API changes](https://github.com/DarrylGamroth/AdaptiveOpticsCalibration/pull/1)
at `22c2536`. It adds [modal vibration identification and LQG synthesis](MODAL_VIBRATION.md)
and lets callers name the full-poke and half-poke matrices. The original
tuple input remains supported. Callers can check in-place support, use the
same matrix and diagnostic accessors across domains, and extract completed
reference measurements into existing result storage.

The package UUID, dependencies, compatibility bounds and MIT license are unchanged.

## v0.17.7

This release uses the implementation, accelerator extensions, and test fixtures
from the public MIT v0.17.6 tree `0e7977c0e00cb44788f7fe52eb4506652d0ebd22`.
The release adds attribution comments to the existing algorithm files and an
[algorithm reference index](REFERENCES.md). The MIT notice remains unchanged.
The package runs Aqua and tests the portable optical-gain and covariance
reconstruction kernels on the CPU through internal plan constructors. The
public backend checks and numerical operations remain as in v0.17.6.

[MIGRATION.md](../MIGRATION.md) records the implementation sources and numerical
validation history. References to papers credit scientific methods. Any future
source or fixture import needs its own redistribution and notice review.

### Imported code and parity fixtures

The package's MIT notice covers the distributed release. The historical
source snapshots below predate a top-level license notice in their respective
trees. The recorded source authorship and the maintainer's MIT release
confirmation provide the provenance for the adaptations identified here.

| Release material | Source evidence |
| --- | --- |
| Accelerator von Kármán Bessel approximation | The extension adapts [`kv56.jl` in AdaptiveOpticsSim at `b4d2da2`](https://github.com/DarrylGamroth/AdaptiveOpticsSim.jl/blob/b4d2da2/src/core/kv56.jl). Darryl Gamroth is the recorded author of the file at source commit `e5449f68`. |
| Optical reconstruction and calibration | [The migration record](../MIGRATION.md) identifies the PipeWireAORTC extraction at `13de882`. The recorded source changes to the optical calibration and measurement files include Darryl Gamroth's commit `b0b51d3`. |
| Numerical parity fixtures | The [TOML fixtures](../test/fixtures/) record their source revisions, upstream paths, and numerical layouts. AOS fixtures record model or calibration cases. JuliaFilterGraph fixtures retain the recorded upstream test inputs and expected numerical products. |

The public v0.17.7 tree contains the package source, documentation, and
numerical tests. Instrument optical prescriptions, vendor catalogs, and
measured calibration bundles belong to the separate instrument repository.

The MIT notice covers the package distribution. Julia installs dependencies
and binary artifacts separately under their own terms. For example, the
native FFTW library is distributed under the
[GNU GPL](https://www.fftw.org/faq/section1.html). An application bundle that
redistributes dependencies must account for their licenses.

## Registered history

The active registry starts at v0.17.5. The public Git tags v0.17.5 and v0.17.6
match their original registered trees exactly. Earlier versions were retired
from the active registry when it moved to this repository.
