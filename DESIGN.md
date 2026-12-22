# Design

## Purpose

`AdaptiveOpticsCalibration.jl` owns reusable scientific algorithms that turn
explicit calibration inputs into calibration products and numerical
diagnostics. Its intended users are calibration developers, commissioning
workflows, soft-real-time calibration workers, simulation validation, and RTC
preparation tooling. A calibration worker can submit one associated sample at
a time or reduce a complete window while the fast control loop runs.

## Package boundary decisions

The package split is governed by four decisions:

| ID | Decision |
|---|---|
| CAL-D001 | `AdaptiveOpticsSim` is the physical plant simulator. It owns model time, optical propagation, detector-frame formation, physical actuator response, truth products, and simulated physical response acquisition. It does not own an RTC. |
| CAL-D002 | `AdaptiveOpticsCalibration` owns reusable calibration mathematics over explicit specifications and numerical inputs. It does not acquire frames, sequence a plant or instrument, or apply products in a per-frame RTC callback. |
| CAL-D003 | JuliaFilterGraph and FilterGraphAlgorithms own RTC graph execution, detector-frame processing, WFS estimation, reconstruction application, controller state, VDM/PDM routing and conditioning, feedback, and transactional runtime behavior. |
| CAL-D004 | A composing application, SRT, or test harness owns cross-package sequencing, calibration campaigns, pacing, artifacts, and activation. The composing layer owns no scientific algorithm merely because it connects the packages. |

The intended data and authority flow is:

```mermaid
flowchart LR
    AOS["AdaptiveOpticsSim<br/>plant physics and model time"]
    INT["Composing application or test harness<br/>sequencing only"]
    FGA["JuliaFilterGraph and FilterGraphAlgorithms<br/>RTC processing"]
    AOC["AdaptiveOpticsCalibration<br/>calibration mathematics"]

    AOS -->|"complete detector frame"| INT
    INT -->|"admitted frame and metadata"| FGA
    FGA -->|"complete demanded PDM command"| INT
    INT -->|"command adopted for the next frame"| AOS
    AOS -->|"complete simulated response data"| AOC
    AOC -->|"accepted calibration products"| FGA
```

Neither AOS nor FGA is required to depend on the other. A dedicated integration
environment may depend on both. This package remains a dependency leaf with
respect to AOS and FGA: they may depend on it, but it must not depend on them.

The lockstep reference composition forms frame `n` under the command adopted
after frame `n - 1`. FGA processes frame `n` and publishes a complete demanded
PDM command for sequence `n`; successful adoption makes that command active for
frame `n + 1`. Rejection or deferral does not imply a hidden command-hold
policy. AOS owns model time, while an application or SRT owns wall-clock pacing
and transport.

A demanded PDM command becomes a physical response only when the AOS
deformable-mirror model consumes it. Requested-to-demanded constraint feedback
inside the RTC is distinct from AOS realized-command or realized-surface truth
telemetry.

## Ownership model

`FocalPlaneSharpening` applies this interface to scalar CPU
calculations: a median-filtered weighted image objective, a supplied SPSA probe
pair, a two-metric SPSA gradient, and an explicit-state Adam step. Radius,
coefficient dimensions, SPSA direction/perturbation, and Adam parameters are
explicit. Optimizer moments and iteration are supplied state and returned as
independent next-state storage; plans and replaceable workspaces carry no
history. A modal amplitude scan also fits a quadratic to supplied amplitude/merit
pairs and reports a bracketed maximum and fit residual. Basis/order,
homogeneous units, measurement association, command
conversion, acceptance, and equipment remain caller-owned. The reviewed
[sharpening design](docs/DESIGN_SHARPENING.md) specifies the equations and
source boundary. No accelerator or instrumental improvement is claimed.

The public interface separates five roles:

| Role | Contract |
|---|---|
| Method | Cold selection of equations and scientific options |
| Specification | Algorithm-owned description of dimensions, coordinates, units, and compatible input representation |
| Plan | Run-immutable prepared numerical contract |
| Workspace | Replaceable scratch whose recreation cannot affect the scientific result |
| Product | Caller-visible scientific product and diagnostics |

The routine interface is:

```julia
prepare(method, specification)
process(plan, inputs)
process!(result, plan, inputs)
process!(result, workspace, plan, inputs)
```

The output-first `process!` order matches Julia's mutating-function convention,
FGA's complete-operation form, and makes caller ownership explicit.
Preparation may allocate and fail. Processing may mutate only the result and
workspace. Plans do not retain exact transient input or output bindings.

`process` returns a fresh product. The default allocates a result and
dispatches to the three-argument `process!`, which normally acquires scratch
for the four-argument form. A completed reference state already holds the
statistics needed for extraction. Its three-argument method needs no scratch.

`supports_inplace(plan)` reports whether the plan supplies both
`allocate_result` and `allocate_workspace`. These public, non-exported
constructors advertise support for caller-owned results. A plan without
scratch can return `nothing` from `allocate_workspace`. Allocating-only plans
specialize `process` directly. These are `ProjectedReconstructor`, `EmpiricalCorrection`, `PairwiseDecode`,
`PartialKL`, `StreamedCorrection`, `StreamingRegistration`, `RepresentationChoice`, `SharedStencilFit` and `SlopeNoise`.

### Optical calibration contracts

For positive probe amplitude a, each response derivative is
(y₊ − y₋)/(2a) in measurement units per command unit. Integer counts are
subtracted exactly before floating division so a one-count difference survives
a large bias. A floating destination preserves the sign. Zonal and balanced
Hadamard estimators check all writes before processing. Output, staging and
kernel validity buffers must be mutually disjoint and independent of prepared
amplitudes and reciprocal scales, including host and backend copies. A rejected
alias leaves the product status, coefficients and next valid estimate intact.

Modal fitting and measurement nulling convert inputs to the specification's
floating type T before solving. For full and half amplitude derivatives D and H,
the full response determines the fit R. Unowned rows of R are zero. Recovery is
R D and derivative error is ‖D − H‖ / max(‖H‖, eps(T)). Nulling solves for the
owned contributions to unowned measurements, subtracts those contributions in
command space and scales each column to unit maximum absolute command.

Use `allocate_result(plan)` for a writable destination. The following four plans
accept `nothing` as workspace. Solves can allocate intermediates. They validate
the candidate before publishing it to reusable storage.

| Method | Fresh result from `process` | Destination for `process!` |
|---|---|---|
| ModalReconstructor | Named tuple in T | Same fields and inverse accessors, fixed array sizes |
| MeasurementNulling | Named tuple in T with integer mode indices | Same fields, projection storage follows the command row count |
| HeldOutReconstruction | Named tuple with estimate in promoted branch precision and relative command error | Float64 by default, or `allocate_result(plan, T)`. Reject narrowing of either field. |
| PupilResidualRatio | Scalar ratio of piston-removed norms over common pupil support, denominator floored at eps(Float64) | Writable `Ref`, read with `result[]`. Reject narrowing. |

Test signed limits and large detector biases, promotion before inversion,
repeated calls with replacement scratch, and preservation of storage after
invalid inputs. Exercise both structured estimators on the scalar and
KernelAbstractions CPU paths. Device validation requires separate hardware
runs. See [the numerical comparisons](MIGRATION.md#optical-calibration-checks).

## Namespaces

Scientific types belong in domain modules. The initial expected modules are:

- `Reconstructors`
- `InteractionMatrices`
- `DOCRIME`
- `Diagnostics`
- `ProbeBases`
- `ModalBases`
- `PhaseRetrieval`
- `Misregistration` (complete-data meta-sensitivity estimation)
- `Tomography` (covariance preparation and bounded numerical solves)
- `OpticalGains` (complete-image modal sensitivity and temporal dither response)
- `ModalGainOptimization` (modal power spectra and delay-aware integrator gain selection)
- `ModalVibration` (sampled vibration identification and steady-state LQG synthesis)
- `ReferenceFrames` (dark moments, lamp centroids, and pyramid references)
- `ShackHartmann` (absolute pixel thresholds and weighted-centroid maps)
- `AtmosphericParameters` (Fried parameter and outer scale from calibrated modal variances)

Types select behavior through dispatch. Each family uses the common interface.
The domain modules import and extend the same `interaction_matrix`,
`reconstructor`, `condition_number` and `effective_rank` functions. Matrix
accessors return existing product storage. Each domain keeps its own product
types and validity rules.

`InteractionMatrices.DifferentialMeasurement` receives a tuple of registered
signed intensity changes from an external optical model. Each change uses
its own fixed reference. At each pixel it computes Σₖ wₖ ΔIₖ with explicit
dimensionless weights and emits a row-major vector in the same intensity
units. For example, weights `(1f0, -1f0)` subtract the unfringed change from
the fringed change. The caller supplies the same reference configuration
for both command signs. Apply `CentralDifference(a)` to the resulting
vectors to obtain (r₊ − r₋) / (2a) in intensity per command unit. The plan
stages the whole response in scratch before publishing a finite result.
The optical model owns propagation, reference invalidation and pixel
integration. This reduction requires no simulator dependency.

`ProbeBases.SpatialSinusoidalPushPull` constructs spatial sine/cosine modes
from explicitly ordered physical actuator positions `rⱼ = (xⱼ, yⱼ)` and
frequency vectors `kᵢ = (kₓᵢ, kᵧᵢ)` in cycles per matching coordinate unit.
The dimensionless mode equations are `sin(2π kᵢ⋅rⱼ)` and `cos(2π kᵢ⋅rⱼ)`.
Modes are interleaved sine/cosine by frequency; command rows are positive and
negative sine, then positive and negative cosine, with one explicit amplitude
per mode in caller-defined command units. Callers explicitly select no
normalization or sampled-peak normalization and a raw sampled-peak guard.
DC and sampled near-null rows are rejected. Geometry, pupil selection,
centering, piston removal, orthogonalization, frequency choice, sequencing,
and exposure association remain outside this method. A partial spatial Fourier
basis yields modal directional response measurements; it does not establish
the full physical zonal interaction matrix. The sampled-peak guard does not
establish independence or rank across supplied frequencies.
RMS diagnostics accumulate represented basis samples using a floating type
promoted with Float64, preserving wider input precision. Sampled peaks retain
the basis representation for the declared normalization.

`ModalBases` uses *sampled influence-function eigenbasis* for the eigenbasis
of the unnormalized Gram matrix of sampled corrector influence functions. It
does not call that product a Karhunen–Loève basis unless the input contract
contains the physical covariance that gives the term its statistical meaning.
It also owns explicit-array modal OPD expansion. That operation evaluates a
caller-supplied sampled basis and coefficient vector into an OPD product; it
does not select a physical basis, synthesize random coefficients, or place the
product at an optical location. NCPA remains a physical optic owned by AOS.

`PhaseRetrieval` owns complete-observation nonlinear inverse mathematics such
as LiFT. A concrete-parametric forward-model contract supplies physical model
rates and analytic derivatives while retaining optical propagation in the
plant package. The plan may retain the run-immutable concrete model, but model
workspace and exact observation or result bindings remain outside the plan.

`Misregistration` denotes a numerical domain module, not the physical AOS
`Optics.Misregistration` type. It may estimate ordered offsets from an explicit
reference response, meta-sensitivity matrix, and observed response. AOS owns
derivatives of its physical DM/WFS response and interpretation of the offsets
as shifts, rotations, or scalings. No rounded estimate, mutable SPRINT campaign,
or zero-point reacquisition belongs in this numerical module.

`Tomography` may prepare explicit-array covariance, fitting, and reconstructor
products and solve for a supplied measurement vector. Its specifications identify
source and layer coordinates, sample and slope ordering, units and noise
conventions. AOS extracts physical geometry,
detector and atmosphere parameters, and truth; FGA applies an accepted matrix
per frame. This namespace does not admit plant objects, optical propagation,
frame scheduling, campaign sequencing, or artifact ownership.

`OpticalGains` owns the complete-image numerical mask/FFT modal-sensitivity
calculation. Its CPU reference contract begins with an explicit complete
detector-frame image, finite complex focal-plane mask, and aligned modal basis;
it publishes signed modal ratios, complex sensitivities, weak-mode flags, and
flux diagnostics. AOS retains physical pyramid modulation, detector-frame
formation, and plant truth. A soft-real-time caller can also supply a complete
regular window of realized modal commands and reconstructed responses. AOC
fits an offset and both carrier quadratures for each signal and estimates their
complex ratio. The caller supplies sampling times, mode order and exposure
association. FGA owns its per-frame demodulation and gain-update cadence.

The bounded optical-gain update uses an uncorrected complex dither response,
a separately calibrated reference for the same probe path, and the previous
correction multiplier. The output is a candidate multiplier. A rejected
response holds the supplied correction. The worker owns the history between
windows and decides whether to publish a candidate.

`ModalVibration` fits a centered AR(2) oscillator per mode from complete
exposure-associated residual and applied command records with known
measurement noise variance. It uses a signed static corrector response to
recover pseudo-open-loop telemetry, checks held-out prediction, and
synthesizes steady-state estimator and command coefficients for an integer
horizon. Mode order, centering, exposure association and coefficient
activation remain with the caller. The [modal vibration model](docs/MODAL_VIBRATION.md)
defines the equations, diagnostics and runtime recurrence.

`ShackHartmann` computes a threshold from the median peak intensity across
active subapertures on one exposure. It derives a weight map for each active
subaperture from its window-mean calibrated image. The consumer supplies
the active ordering and keeps the mapping to the full RTC lenslet table.
Thresholds retain calibrated pixel units and weight maps have unit peaks.
A finite spot without positive signal gets uniform weights and a diagnostic.

`AtmosphericParameters` fits the Fried parameter at a specified reference
wavelength and profiles the outer scale over supplied variance templates.
Reference templates and measured modal OPD variances must describe the same
pupil, coordinates, normalization, and sensor response. The product includes
the score and fitted Fried parameter at every trial outer scale, so a caller
can see when several outer scales fit the data equally well.

`DOCRIME` accepts single exposure-associated measurement and corrector vectors.
Caller-owned state accumulates centered sums in Float64. A frozen snapshot can
feed either existing solver while the caller acquires the next window. The
open-loop input is the applied command in the declared coordinates. The
closed-loop solve uses the associated command increment and declared positive
gain. The SRT or FGA pairs samples, handles discontinuities and schedules the
solve. Covariance updates cost O(mc + c²) for m measurements and c corrector
coordinates. The [soft-real-time calibration plan](docs/SOFT_REALTIME_CALIBRATION.md)
describes how to evaluate the worker cadence and scientific accuracy.

`ReferenceFrames` owns bounded numerical processing of complete batches and
explicit scientific state.
`DarkFrameMoments` reports Float64 Welford means and unbiased variances from
unsigned row × column × exposure ADC samples. `LampReference` averages the
individual deployed centroids in detector pixels, retaining every interleaved
x/y row. Its per-ROI eligibility requires all intrinsic training validity and
the declared minimum flux; a global ADC rail violation invalidates the entire
batch. No instrument-specific active count is imposed. Inputs must explicitly
declare absolute centroids: acquire with zero subtraction reference, or add
back the explicitly known deployed reference to residuals before calling.
Products preserve diagnostics for every ROI, including inactive positions.
The caller owns acquisition, exposure association, artifact storage,
acceptance, and activation. Workspace is reset every call and retains no
calibration history.
`DarkFrameState` and `LampReferenceState` are explicit scientific histories for
ordered, bounded incremental reduction with the same equations. They own their
arrays and a prepared contract with copied lamp thresholds; they retain no
input frames.
`process!(state, plan, inputs)` completes one state update, accepting a frame
or partial batch up to the declared exposure count. State is the caller-owned
result of that operation, never workspace. `process!(product, plan, state)`
extracts the product only at the exact declared count, without
advancing state. Constructing a fresh state resets the history. State updates
preserve every exposure, numerical-failure flags and diagnostics; invalid
samples do not disappear through selection or retry. Sequential partitions
use the global exposure index and the same recurrence as complete batches.
Merging independently reduced states is not supported. There is no graph
adapter, exposure association, transaction or progressive publication here.

The public state names combine the existing `DarkFrame` and `LampReference`
scientific families with the explicit-state role defined below. `count` is the
number of supplied exposures; `sum_squared_deviations` is Welford M₂ in squared
ADC counts. Other state quantities retain their existing product/workspace
names and units. No transport or campaign vocabulary is introduced.

`PyramidReference` averages already-normalized ordered successful pyramid
frames. For selected pixel `k`, pupil `p` and retained exposure `n`, its input
is `x[p,k,n] = calibrated_selected[p,k,n] / μ[n−1]`, where `μ[n−1]` is
FGA's previous successful full-pupil mean. FGA's current `μ[n]` averages all
calibrated pixels in all four pupils, including masked pixels. Its first
successful output is zero because its initial gain is zero. The composing
application must discard priming exposures and preserve successful-frame order;
AOC cannot establish those historical preconditions from the supplied arrays.
AOC never normalizes again or changes FGA normalization history.

For exactly `N` retained exposures, `reference_pixels[p,k] = Σₙ x[p,k,n]/N`
is dimensionless Float64. The bounded recurrence is `mₙ = mₙ₋₁ +
(xₙ − mₙ₋₁)/n` with `m₀ = 0`. The modal reference is
`modal_reference[i] = −ΣₚΣₖ R[i,(p−1)K+k] reference_pixels[p,k]`.
Thus the reconstructor columns are pupil-major (`vec(permutedims(pixels))`),
not Julia's linear order of the four-row pixel matrix. Each explicitly
configured `row_units[i]` labels the coordinate of row `i`; R has those units
per dimensionless input and the modal product retains those units without
conversion. All R entries must remain finite after Float64 conversion.

Finite reconstruction pixels, finite strictly positive current full-pupil
means, and raw unsigned ADC samples strictly below the declared rail are
required for `Valid`. All exposures contribute; any numerical or rail failure
is sticky and yields zero reference arrays with `Invalid`. Diagnostics retain
the raw ADC maximum and minimum current full-pupil mean (NaN propagates).
No signal threshold, centroid, ROI flux, eligibility, optical gain, or flat-field
criterion is inferred. `PyramidReferenceState` owns bounded Float64 means,
count and diagnostics, and binds the exact logically immutable prepared plan.
Preparation owns one Float64 reconstructor copy; state shares that copy rather
than duplicating a potentially large matrix. Specification is cold authoring
input and may refer to the caller matrix until preparation. State retains no raw
frame history or transient caller input binding. Reset, chunk, extraction and
no-merge semantics match the other reference states above.

The pyramid identifier preflight uses the settled equation and the FGA/RTC
sources recorded in `MIGRATION.md` as scientific authority:

| Identifier | Kind and scope | Meaning and non-meanings | Layer / source | Rejected alternatives |
|---|---|---|---|---|
| `PyramidReference`, `PyramidReferenceSpecification`, `PyramidReferencePlan`, `PyramidReferenceInputs`, `PyramidReferenceProduct`, `PyramidReferenceWorkspace`, `PyramidReferenceState` | Public ReferenceFrames types | Pyramid reference method and existing interface/ownership roles | Domain / pyramid equations; package ownership model | New generic entry points, lamp/centroid names |
| `rows`, `columns`, `selected_pixel_count`, `exposure_count` | Dimensions | Detector dimensions, per-pupil selected count K, exact retained N | Mathematical / input shapes; existing rows/columns convention | Inferring physical geometry from length |
| `reconstruction_pixels`, `mean_pupil_intensity`, `raw_frames` | Input fields | Dimensionless FGA output x, current calibrated full-pupil μ, unchanged unsigned ADC | External / FGA output; settled scientific contract | Slopes, ROI flux, renormalized pixels |
| `reconstructor`, `row_units`, `modal_reference` | Specification/plan and product | R, explicit row coordinate unit labels, negative reconstructed reference | Mathematical / RTC sign and pupil-major equation; existing field_units metadata idiom | Inferred radians, command units or positive Rm |
| `reference_pixels`, `count`, `minimum_mean_pupil_intensity`, `adc_maximum`, `finite`, `positive_mean`, `below_rail`, `adc_upper_rail` | Product, workspace and state | m, retained count, min μ, max raw ADC, sticky numerical/rail diagnostics and explicit rail | Mathematical / equations above; ReferenceFrames diagnostic conventions | Raw history, acceptance threshold, eligibility mask |

`Diagnostics.RepeatedResponseMoments` summarizes explicit measurement × repeat
vectors with Float64 means, unbiased coordinate variances, conditional
independent-repeat mean standard errors, and a compact centered covariance
factor. Counts describe supplied vectors, not underlying detector frames.
The mathematical covariance rank is at most repeat count minus one; the
method does not infer independence, correct temporal correlation, invert the
covariance, or choose acceptance thresholds. Existing zonal push-pull estimates
can be supplied as repeated vectors. Equations, units, numerical outcomes and
uncertainty assumptions are documented in
[repeated response moments](docs/DESIGN_RESPONSE_MOMENTS.md).

## Cross-package vocabulary

The packages use the same ownership concepts even where their public surface
has different breadth:

| Concept | This package | AdaptiveOpticsSim | FilterGraphAlgorithms |
|---|---|---|---|
| Cold intent | Method and specification | Definition or domain configuration | Declaration and configuration |
| Prepared numerical contract | Plan | Plan | Plan |
| Persistent mutable history | Algorithm-specific state, when justified | State | Committed and candidate state |
| Replaceable scratch | Workspace | Workspace | Workspace |
| Caller-visible result | Product | Product | Output Port storage |
| Complete operation | `process!` | Domain verb such as `reconstruct!` | Four-argument `process!` |
| Exact repeated-run binding | Outside the minimal interface | Prepared execution owner | Prepared Algorithm/Graph owner |

The shared `process!` spelling denotes the same basic input-to-product role.
FGA adds bounded-work, transaction, progressive-processing, and graph
requirements. AOS retains domain verbs because it covers physical operations
whose meanings should remain explicit. These are separate Julia generic
functions unless a package deliberately imports and extends another package's
binding.

## Non-goals

The package does not own:

- plant propagation or detector simulation;
- a frame, stream, or workflow graph engine;
- transport, PipeWire, or device protocol integration;
- exposure association or equipment sequencing;
- transactional graph state, progressive publication, or runtime properties;
- calibration artifact serialization, persistence, acceptance, or activation;
- instrument-specific authority, geometry, or commissioning policy.

A HEART-like SRT may depend on this package for mathematics while owning
workflow and artifact lifecycle. FilterGraphAlgorithms may adapt selected
operations to its bounded graph contract. AdaptiveOpticsSim remains the plant
and supplies simulated observations and truth products.

## Dependency direction

This package must not depend on AdaptiveOpticsSim, JuliaFilterGraph,
FilterGraphAlgorithms, PipeWire, or an instrument package. Those packages may
depend on this small numerical package or may be composed with it by an SRT or
test harness.

Optional accelerator support belongs in package extensions. Accelerator
residency and completion behavior must be part of each concrete algorithm's
documented contract; the core interface does not invent a backend registry.
`KernelExecution` is the explicit target for the current KernelAbstractions
extension. Supported operations keep array-valued scientific storage and
prepared coefficients on the selected backend, may use compact host mirrors
for validity and diagnostics, and synchronize before `process!` returns. The
package does not capture CUDA or HIP graphs.

## State and transactions

The minimal interface intentionally has no `commit!`, `discard!`, `start!`,
`finish!`, or `abort!`. Complete-window batch estimators fit directly.
Incremental estimation is admitted only when the evolving values are
scientifically reusable outside an RTC. Such an algorithm must define an
explicit state owner and reset semantics instead of disguising persistent
history as workspace.

RTC candidate/committed state remains with FilterGraphAlgorithms. SRT campaign
progress, retry, approval, and activation remain with the SRT.

## Products and diagnostics

Products are typed scientific values, not generic status dictionaries. A
reconstructor product may contain a control matrix, retained-rank information,
residual measures, and propagated-noise diagnostics. Every product must state
its coordinate ordering, basis, units, normalization, and validity conditions.

File formats and artifact identifiers remain outside the numerical product.
The SRT wraps an accepted product with provenance, versioning, persistence, and
activation metadata.

Raw matrix destinations have no place to store a status. For push–pull and
DO-CRIME, the three-argument form returns the outcome. The DO-CRIME
four-argument form reports staging and numerical failures directly and
retains the publication status in its caller-owned workspace. The SVD
input constructor accepts only valid products when binding a structured
or DO-CRIME estimate. It borrows the validated matrix through processing.

Modal inverse products preserve named-tuple destructuring and expose the
same inverse, singular-value and effective-rank accessors as SVD products.
All fitted and diagnostic arrays use the precision in the specification.
An excluded coordinate can still contribute to recovery or cross-talk,
so finite-value validation covers the complete measurement.

## Resource claims

The interface does not promise hard real-time behavior or universal zero
allocation. Each algorithm must separately document and test supported numeric
types, array backends, repeated-call allocations, determinism, and accelerator
completion behavior. CPU implementations are the scientific reference unless
an algorithm documents another authority. The current KernelAbstractions
surface covers structured interaction-matrix estimation, probe-basis
construction, interaction-matrix stability, complete-image gain sensing, and
explicit-coordinate von Kármán covariance assembly.
Dense reconstructor fits and DO-CRIME remain on the CPU reference path because their
principal work is dense factorization or solve,
which should use an established accelerator linear-algebra implementation if
a measured calibration workflow requires device execution.

This package's batch-oriented resource policy does not weaken the execution
contracts of its consumers. Every migrated AOS or FGA hot path must remain
type-stable for its admitted concrete call and perform zero Julia heap
allocations after warmup when it writes to caller-owned products and scratch.
Captured CUDA Graph and HIP Graph replay must also perform zero Julia heap
allocations and no runtime device-memory allocation after graph preparation and
capture. Preparation, compilation, product construction, graph capture, and
exceptional paths are outside that steady-state replay contract unless a
specific API states otherwise.

CPU and GPU profiles are required migration evidence for affected execution
surfaces. Profiles locate and explain work; focused benchmarks and allocation
measurements enforce regression budgets. CUDA and AMDGPU evidence is separate:
one backend's result does not qualify the other.

A `SeparableReconstructor` prepared with a bare `SeparableGrid` allocates
its result. With a `SeparableMetric` the coefficient precision and protected
dimension are known during preparation, so the caller can reuse the result.
Both forms can allocate dense intermediate matrices during fitting.
The [separable fit](docs/SEPARABLE.md) compresses a supplied calibrated
inverse on the CPU. The product retains channel factors, a row-sparse
correction and a residual protecting specified output moments and a flat.
The workspace guarantees for applying a prepared grid map do not bound the
memory needed to fit these coefficients. Use the dense inverse to assess
approximation error independently of factor application roundoff.

## Operator-based calibration

A real map M has sample rows and command columns. It provides dimensions,
element type and three-argument `mul!` for M and its Euclidean adjoint.
Array placement follows the caller's storage. AOC consumes these maps without
depending on a simulator. An operator may own immutable geometry, never a
mutable binding to caller scratch. Use separate scratch on concurrent calls.

Probe generation can write a single exposure or a contiguous set of rows.
Rows 2j−1 and 2j apply + and − of pattern j. For balanced Sylvester probes,
column zero is reserved for DC and the sign in actuator column k is
(−1)^popcount((j−1) & k). Spatial probes use sine then cosine at each supplied
frequency and retain sampled normalization, positions and frequencies.
Only explicit batch requests need a complete command table.

The influence Gram action is MᵀM c, or MᵀΠM c on a declared pupil Π.
For finite-mirror KL modes divide the supported Gram by the support count
and impose piston removal as a constraint. The ordinary influence eigenbasis
instead subtracts the supported mean after synthesis. A sampled mode is Mv.
Keep dense corrector eigensolves and explicitly requested sampled outputs
as references. An operator action need not construct either matrix.

For a model A and paired calibration columns X, Y, fit the remaining error
after any supplied sparse correction S. A thin SVD X = UΣVᵀ gives the
correction L Uᵀ with L = (Y − (A + S)X)VΣ⁻¹ on retained directions.
The product applies A + S + L Uᵀ and its adjoint without expanding that sum.
For reconstruction, X contains measurements and Y contains desired commands.
The same equation can calibrate a forward map with reversed domain and range.
The caller owns the model, coordinate choices, empirical data and rank cutoff.
No fixed empirical fraction, loop gain or acceptance threshold is implied.

Check the adjoint identity, signed row parity and dense reference actions on
host and device. Test rejection of invalid storage, rank loss and invalid
inputs. Fit and assess on distinct examples. Compare physical pupil error,
noise and stability in the composing simulation before adopting an approximate
inverse. Timing and memory depend on retained rank and operator implementation.

The cold host Gram calculation uses blocks of at most 256 sample rows for
indexable analytic maps. One tile covers small fixtures to preserve their
BLAS reduction order. Full dense matrices can use a single multiply.
`FastHadamardWorkspace` opts into a CPU Sylvester butterfly over the signed
differences of each measurement, skipping DC. It needs one order-length
vector plus the usual staged output. Different reduction orders can change
rounding and intermediate overflow. The direct decoder remains the reference.

### WP5 projected reconstruction

The dense `ProjectedReconstructor` owns diagnostics. The opt-in
`Reconstructors.ProjectedAction` prepares a reusable measurement-to-command
map from the same CPU `ProjectedReconstructorInputs`. D has measurement rows
per command, C is noise covariance in squared measurement units and N spans
nuisance measurements. Remove invalid rows first. For active C = LLᵀ,
reject the span of L⁻¹N using implicit QR reflectors. If E denotes the
remaining orthonormal columns, W = EᵀL⁻¹ annihilates N and W C Wᵀ = I.
This differs from whitening the Euclidean complement only by a rotation.

For W D = U Σ Vᵀ, retain σ strictly above rtol times the largest singular
value of L⁻¹D. The action uses V Σ⁻¹ and WᵀU, with invalid sensor rows
excluded. A calibration slope basis is first mapped with the unsuppressed
weighted fit. For command basis B, folding removes its span from the command
factor using an orthonormal basis of B. This implements (I − B B⁺)R.
The adjoint reverses the two factors. Rank refers to the fit before folding.

CPU preparation may use dense active covariance and thin SVD factors. No
full measurement projector, complementary basis, projected covariance,
reconstruction matrix or folded inverse is required. Repeated applications
use two matrix-vector products and replaceable vector scratch. Retained
factor storage scales with rank times the sum of the two dimensions. At
full rank a single dense inverse can be smaller and faster. Compare against
the dense product and an independent joint nuisance fit before deployment.
Place factors explicitly on CPU or CUDA once and keep frame data local.

### WP6 matrix-free von Kármán covariance tomography

`Tomography.VonKarmanAction` uses the same host coordinate specifications,
layer fractions and finite outer-scale law as the dense auto and cross
methods. Coordinates are complex x + iy in metres. Covariances are rad²
at the reference wavelength of r₀. Evaluate each weighted layer sum on
demand, with the analytic zero-distance limit. Preserve guide sample then
source order. Flatten the dense cross result with fit source varying
fastest, then fit sample. Support both Euclidean adjoints.

For a single vector b, `VonKarmanTomography` solves

    A z = b,    A = P Cxx Pᵀ + diag(v)
    estimate = scale × Σ_f w_f Cox[f, :, :] Pᵀ z

P maps guide phase into the caller's measurement coordinates. Positive
variances v have squared measurement units. The caller supplies normalized
fit weights and any output conversion. Prepare diag(P Cxx Pᵀ) from the
support of each host projection row, then invert diag(A) for Jacobi
preconditioning. Preserve sparse gradients and allow an explicitly supplied
dense measured P. No covariance, system or inverse matrix is stored.

Use bounded preconditioned conjugate gradients from zero. A zero right-hand
side returns zero at iteration zero. Recompute ‖b − A z‖₂ / ‖b‖₂ before
accepting a candidate. Restart from that residual if recursive convergence
was premature. Reject nonfinite arithmetic, nonpositive curvature and
exhaustion without changing the previous product. Store the iteration
count and true residual with the prediction. Scratch is replaceable.

For g guide samples, h total fit samples and L layers the covariance actions
cost O(Lg²) and O(Lhg) per application. Geometry is O(L(g+h)) and scratch
is linear in sample and measurement counts. CUDA keeps arrays resident,
with host decisions on scalar reductions. This opt-in solve trades repeated
kernel evaluation for storage. The caller owns scheduling, controller
state and acceptance. Keep dense Cholesky/LU for explicit matrix requests.

## WP7–12 operator calibration

The following options supplement the existing dense products. AOC owns
equations and checks. AOS owns physical geometry, propagation and acquisition.
Use separate workspaces per concurrent solve and immutable borrowed operators.

* **WP7.** Solve min ‖M a − b‖² + λ²‖a‖² from zero with a bounded
  matrix-free least-squares iteration. Check the true normal residual
  against ‖Mᵀb‖. Zero right-hand sides produce zero commands. This is an
  independent regularization policy from a relative singular-value cutoff.
* **WP8.** Request positive then negative exposures, form signed differences
  and decode directly into measurement-by-command columns. Hadamard weights
  use balanced Sylvester order without DC and divide by the padded order.
  The result is complete or the caller receives an error. Intermediate
  observations never become part of the plan.
* **WP9.** For M, pupil Π, supported count N and atmospheric OPD covariance
  C, solve K v = μ G v in the piston-free subspace, with G = MᵀΠM/N and
  K = MᵀΠ C ΠM/N². Restrict both maps to trial vectors and use small host
  Ritz problems. Report residuals and synthesize only requested wavefronts.
* **WP10.** An optional radial table interpolates the stationary von Kármán
  law inside repeated PCG products. Recompute acceptance with the original
  kernel, correct inaccurate directions and use exact final cross covariance.
  The table changes evaluation cost, leaving the target system unchanged.
* **WP11.** Apply the analytic photon-rate Jacobian one mode at a time.
  For a fixed physical rate and positive variance V solve the linearized
  problem with J and residual both weighted by V⁻¹ᐟ². Carry only a column
  and solver vectors. The caller selects the linearization point.
* **WP12.** Fit residuals after an analytic model and optional sparse local
  correction. Bound the rank explicitly. Apply the low-rank update and
  transpose using reusable intermediate storage. Choose rank from held-out
  wavefront and noise errors, independently of calibration samples.

## WP13–18 operator preparation and acquisition

These explicit alternatives use the same prepare/process interface. Readers
are synchronous call arguments. A failed cycle cannot publish a partial fit.
CPU and accelerator execution must agree on order, precision and normalization.

* **WP13.** For known probe columns X = UΣVᵀ and nominal map B including
  any local correction, accumulate L = Σⱼ (yⱼ − Bxⱼ) V[j,1:r]ᵀ Σᵣ⁻¹,
  with yⱼ the positive-minus-negative half difference. Return B + LUᵣᵀ.
  Factor X once. Storage scales with retained response directions and
  command factors. Truncation selects input directions, not residual energy.
* **WP14.** Embed stationary guide covariance blocks on a common affine
  lattice by signed displacements, zero extend missing pupil points, apply
  linear convolution by FFT and restrict to the original support. Require
  consistent layer geometry. Support diagonal Jacobi and opt-in block
  Jacobi over consecutive measurement rows. Keep the direct residual
  check, direct restart and final cross covariance. No periodic wraparound.
* **WP15.** For measurement whitening W and command transform B solve
  min ‖W(DBz − s)‖² + λ²‖z‖², returning a = Bz. MAP uses a prior square
  root and λ = 1. Stroke regularization uses an inverse metric factor.
  Require paired adjoints and verify stationarity before publication.
* **WP16.** Physical maps supply real directional and adjoint products.
  A LiFT increment uses the weighted rate residual at fixed coefficients.
  Unconstrained EFC stacks real and imaginary rows, solves against the
  negative complex field and uses the square root of intensity penalties.
  The bounded EFC and explicit spectral diagnostics retain dense solvers.
* **WP17.** Fold each block [Jᵢ ΔDᵢ] into an upper triangle by orthogonal
  transformations. Compute the small TSVD and offsets on the host,
  preserving the supplied parameter labels and units. Discard responses
  after each block. Never square the sensitivity condition number.
* **WP18.** Resolve a named representation explicitly or minimize setup +
  uses × application time among eligible candidates under a byte budget
  and error limit. Costs are supplied for one workload and device. Retain
  deterministic tie order. Selection and construction occur before use.

## WP19–24 bounded calibration operators

These alternatives are opt-in. Borrowed maps must be fixed while prepared.
Workspaces are independent and replaceable. Keep existing dense references.

* **WP19.** Compose mirror influence M with command modes V. The two actions
  are M(Vc) and Vᵀ(Mᵀx), including any mask in M. Preserve flattened pupil
  order and keep intermediate vectors in the workspace.
* **WP20.** Reuse indexed signed exposures. For orthogonal command rows
  with squared norms dᵢ, the inverse weight of column j is Xᵢⱼ/dᵢ.
  Select leading row norms, breaking ties in actuator order. Preserve the
  thin SVD route for general designs. Stream positive-minus-negative half
  differences and apply the same nominal and local correction conventions.
* **WP21.** Consume real analytic mode maps through their forward and
  transpose products. AOS owns Noll indexing and physical pupil sampling.
* **WP22.** Predict Σₛ wₛ Cₛ Pᵀu directly into the common output pupil.
  For compatible affine grids, use zero-padded guide-to-fit displacement
  kernels. Keep direct evaluation for unequal layer scales or rotations.
  The PCG acceptance test always uses the original covariance.
* **WP23.** A real mode has conjugate forward and inverse spectra under the
  centered unitary convention. Store |F(b)|² as real weights. Retain complex
  impulse-response products and sensitivity ratios. Bound transient mode
  storage by an explicit block size and allow selected modes to be cached.
* **WP24.** Apply the masked, whitened response and its adjoint in a trial
  subspace. Reject whitened nuisance directions before inversion. Use the
  unsuppressed scale for truncation. Report rank and subspace diagnostics.
  A restricted inverse is approximate outside that space. Preserve the
  exact dense preparation for full spectral diagnostics.

## WP25–30 nonlinear calibration and bounded products

Keep dense references and existing defaults. The optical model, physical
sampling and random process remain in AOS. Calibration never imports AOS.

* **WP25.** At coefficients a in metres, freeze rate f and its derivative J.
  Solve min ‖√W(Jδ − (y − f))‖² + λ²‖δ‖² by directional products.
  Refresh the model after the update. Report inner stationarity separately
  from outer convergence. Do not infer dense rank from Krylov iterations.
* **WP26.** A real command perturbation v produces Gv in the complex focal
  field. Stack real and imaginary parts for directional EFC. Its transpose
  is Re(Gᴴw). The intensity tangent is 2 Re(conj(E) Gv).
* **WP27.** Consume one signed exposure pair at a time in acquisition
  order. Keep per-pixel triangular factors, transformed observations and
  residual information through finalization. Preserve probe sign, variance,
  mask and rank conventions. Only publish complete estimates.
* **WP28.** Accept resampled measured influence actions through the existing
  map interface. AOS owns interpolation and command permutations. Measure
  any residual approximation on held-out data before selecting it.
* **WP29.** Bound simultaneous right-hand sides by a chosen block width.
  Compare with the scalar reference including an incomplete final block.
  Account for resident storage and scratch separately.
* **WP30.** Screen predictor preparation and simulation stay in AOS.

## WP31 representation assessment

For a sample-by-command map M and command-by-mode map V, compare a
materialized basis B = MV with M(Vx). With m samples, n modes and k
intermediate commands the coefficient counts are mn and k(m+n).
The latter saves coefficients exactly when k < mn/(m+n). Latency also
depends on preparation, validation, memory traffic and synchronization.

Test the structured action vec(A X Bᵀ) against its explicit Kronecker
matrix. For empirical correction, compare the corrected action against
the corrected dense reference. Report the uncorrected model discrepancy
separately on held-out vectors. Rank is a property of each fixture.
Use setup + N × median application time for N uses from common inputs.
Report the interval of observed crossovers and the memory required for
each option. No automatic policy, scientific tolerance or default changes.

### WP31 results and selection guidance

The 2026-12-21 UTC run on rtc used public AOC 6bdb5cc and AOS 64c4a515
(both clean on codex/wp19-24 before WP31), with the benchmark changes
in this tree. Julia 1.13.5, OpenBLAS ILP64, KernelAbstractions 0.10.9,
CUDA.jl 6.6.0, runtime 13.5, driver 620.70.10, Linux 6.12.122+deb13-amd64,
Ryzen 9 9950X3D, CPU 14, powersave governor and RTX 3080 10 GiB.
One Julia and BLAS thread, one operation outstanding, scalar CUDA indexing
disabled. The host was shared. We excluded a run with a second GPU job.
One-second process samples can miss short overlaps and memory peaks.

Use sibling public checkouts AOC and AOS, and a temporary Julia environment.

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
julia --startup-file=no --project=env -e '
    using Pkg
    Pkg.develop([PackageSpec(path="AOC"), PackageSpec(path="AOS")])
    Pkg.add(["CUDA", "DelimitedFiles", "KernelAbstractions"])'
for backend in cpu cuda
do
    taskset -c 14 julia --startup-file=no --project=env AOC/benchmark/representation_costs.jl "$backend"
done
WP31_BLOCKING=1 taskset -c 14 julia --startup-file=no --project=env AOC/benchmark/representation_costs.jl cuda
```

Times in µs include the final stream wait. The CUDA column below uses
a blocking final wait. The TSV also includes the default cooperative wait.
After compilation and warmup we reversed order in round two of three.
Setup has one timed call per round. Application has 11. We report pooled
medians, with raw samples in execution order for dispersion and maxima.
Host bytes measure a separate warmed call excluding the final wait.
Setup rows use zero placeholders for error and array sizes. Payloads
exclude shared inputs, products, library pools and allocator overhead.
These closed-loop timings cannot establish fixed-rate deadlines.

See [raw measurements](benchmark/wp31.tsv). CPU and CUDA runs reached
sampled host VmHWM of 1,120,304 and 2,345,268 KiB respectively, including
runtime and compilation. CUDA process memory reached 1,712 MiB.
Float32 forward and transpose relative errors stayed below 8 × 10⁻⁷
against CPU Float64 equations for the same rounded inputs. The 2 × 10⁻⁵
guard allows different reduction orders. Synthetic dimensions stress
memory traffic and do not prescribe the rank of a particular instrument.

| Modal m × n | k | Dense / factors MiB | CPU dense / factored | CUDA dense / factored |
|---|---:|---:|---:|---:|
| 512 × 256 | 32 | 0.5 / 0.094 | 3.16 / 0.85 | 13.29 / 73.56 |
| 512 × 256 | 192 | 0.5 / 0.56 | 3.10 / 3.80 | 10.53 / 54.40 |
| 4096 × 2048 | 64 | 32 / 1.5 | 392.85 / 13.71 | 57.70 / 57.90 |
| 4096 × 2048 | 512 | 32 / 12 | 427.82 / 111.46 | 59.52 / 84.86 |
| 4096 × 2048 | 1536 | 32 / 36 | 526.86 / 518.18 | 57.01 / 105.92 |
| 8192 × 4096 | 128 | 128 / 6 | 2856.47 / 49.37 | 201.48 / 68.90 |
| 8192 × 4096 | 1024 | 128 / 48 | 3034.17 / 693.75 | 200.51 / 127.42 |

Dense uses raw mul! on the precomputed basis. ModalSynthesis includes
finite checks and staging, with 4(m+k) bytes of scratch. Both start
from resident M and V. Dense storage assumes those can be released after
multiplication. The sizes add during construction. On CPU the 1536 case
has overlapping round medians (384–597 vs 428–561 µs). Prefer dense there
only when saving resident memory warrants construction. CUDA at k = 512
cost 505.61 µs to materialize versus 2.33 to prepare factors. With that
wait policy, dense recovers the difference after about 20 calls. At
8192 × 4096 both tested factorizations won even after setup. For the
128-command dense case the default CUDA wait measured 7999.64 µs
versus 201.48 blocking. This is host-observed service time. Do not use
it to infer device bandwidth or a universal crossover.

| Grid side | CPU dense / structured | CUDA dense / structured | CPU folded / hybrid | CUDA folded / hybrid |
|---|---:|---:|---:|---:|
| 16 | 1.58 / 0.15 | 10.37 / 21.18 | 1.58 / 0.36 | 10.15 / 46.67 |
| 32 | 27.52 / 0.71 | 14.24 / 19.09 | 27.39 / 1.47 | 14.24 / 44.85 |
| 48 | 180.97 / 2.10 | 39.77 / 20.25 | 187.34 / 3.50 | 40.04 / 46.11 |
| 64 | 934.08 / 3.62 | 103.81 / 21.12 | 1051.78 / 6.78 | 103.91 / 51.80 |

The left pair uses the base model. The right pair includes a rank-eight
residual on eight known command coordinates, learned from unit probes.
On held-out inputs the uncorrected discrepancy was 3.19–14.91%, the
corrected error below 2.1 × 10⁻⁷. Single random probe gain ‖Ry‖/‖y‖
was 0.975–1.070. This does not bound worst-case noise or establish a rank
for measured data. Check held-out error before choosing storage.

At side 64 hybrid coefficients require 288 KiB versus 64 MiB folded.
ResidualAction uses 32,800 bytes of scratch including the transient
grid product. The base multiply still allocates (16,568 host bytes on
CPU). CUDA fitting cost 424 µs. Folding shares the fit and adds 20.18 ms
for host Kronecker construction, upload and device correction. Even at
side 48 the 2.30 ms folding cost needs roughly 380 calls to recover.
The grid crossover on CUDA lies between sides 32 and 48, the corrected
one between 48 and 64. CPU favored structured and hybrid throughout.
Prioritize a reusable grid intermediate if repeated allocations matter.
Retain explicit selection and benchmark the actual deployment wait policy.

## Numerical contracts after the WP31 review

Pairwise probing computes the signed detector count difference before
rounding to field precision. For machine integers through 64 bits the
difference fits in Int128 even for mixed signedness. Both streamed and
batch fits subtract the probe energy difference after this conversion.
Central differences promote the responses and span together. If finite
opposite signs overflow on subtraction, halve both responses and the span
before dividing. The exact integer difference path remains separate.

A weighted fit borrows supplied matrices. A diagonal matrix retains its
diagonal vector, including when used as an adjoint. That vector must be
disjoint from output and scratch. When the initial normal residual falls
below the smallest normal value, CGLS retries with D, b and the damping
coefficient divided by s = min(1, maxᵢ |bᵢ|) for nonzero data. This leaves
the minimizer unchanged and scales both normal residuals by 1/s².
The zero-data case and a vanishing rescaled gradient require no iterations.
Unrepresentable penalties or nonfinite gradients fail before publication.
Input or operator products already rounded to zero cannot be reconstructed.

For the weighted, rate-normalized LiFT Jacobian J and residual r, fixed
and adaptive damping both request a load λ on each iteration. CPU Auto
and QR retain the existing condition check. After J = QR, rotate the
rows of √λ I into R and the corresponding zeros into Qᵀr, then solve the
triangular system. This implements min ‖Jδ − r‖² + λ‖δ‖² with existing
scratch. The undamped path is unchanged. The normal-equation path and
fallback use the same effective load policy. Diagnostics record the load
actually applied. A previously ignored damping request can therefore
change a fitted trajectory.

### WP32–33 reusable structured actions

A separable response can carry real output weights. The adjoint applies
these weights before the two contractions. The caller owns a rectangular
intermediate for each prepared direction and a weighted input buffer only
for the weighted adjoint. ResidualAction and WeightedFit reuse these buffers
through allocate_workspace. Calibration owns no physical mirror state.
Direct mul! remains available for occasional calls. See issue #8.

On rtc, run the following separately for each backend with this checkout
and CUDA.jl in the environment.

```sh
for b in cpu cuda; do
    OPENBLAS_NUM_THREADS=1 taskset -c 14 julia --startup-file=no -t1 --project=env benchmark/grid_workspace.jl "$b" "benchmark/wp33-$b.csv"
done
```

Starting at clean main 247ab52 in the rtc-main checkout, we tested Julia
1.13.5, OpenBLAS ILP64, Ryzen 9 9950X3D and RTX 3080 with CUDA.jl 6.6.0,
runtime 13.5 and scalar indexing disabled. The housekeeping CPU was shared
with ordinary host activity. The CPU test suite ran on a separate core.
The [CPU](benchmark/wp33-cpu.csv) and [CUDA](benchmark/wp33-cuda.csv)
tables cover sides 16, 32, 48 and 64, both directions and both precisions.
They give one warmed setup (plan, result and scratch given factors),
retained scratch and 101 synchronized calls per case. Hybrid rows add a
known rank-eight correction. Relative errors against a Float64 calculation
were below 2.1 × 10⁻⁷. See the rectangular Kronecker and weighted solve
regressions in test/operator_calibration.jl for independent references.

The grid-sized temporary moved to reusable storage. Both CPU paths allocated
144 host bytes per call at every size, down from 16,568 bytes for the
WP31 side-64 Float32 grid. CUDA grid and hybrid calls respectively allocated
2,384 and 5,088 host bytes and requested 16–32 and 36–68 device bytes
according to CUDA.@allocated. Neither scales with grid size. These counts
exclude pool reservation and vendor-internal storage. There is no blanket
zero-allocation claim. WP32 measures complete physical fits separately.

### CPU grid replay

A weighted grid plan borrows read-only geometry. The caller bounds parallel
cases and gives each case exclusive use of a workspace and result until
completion. The solver owns no thread pool. Check a masked product and
adjoint separately from a complete weighted solve. Compare portable and
native code on identical inputs before considering SIMD specialization.
The simulation package retains acquisition order, physical state and output
publication.

#### WP43 grid evidence

[CPU replay](benchmark/cpu_grid.jl) starting from clean main 3a48b621
in `rtc-main/AdaptiveOpticsCalibration` on `codex/cpu-grid-evidence`.
The paired AOS baseline was 75b96bc8. This experiment measures a 5×5
input grid, two rectangular factors and an output mask with every
seventh sample zero. The 63² grid exercises a vector tail. Check the
action and adjoint using an explicit Float64 matrix built by scalar
indexing of each factor. Exercise strided output, overlap rejection
and subsequent reuse. Compare signed weighted estimates with the dense
unit-damped normal equations. Each task owns input, result and scratch.

Julia 1.13.5 on rtc, Linux 6.12.122, Ryzen 9 9950X3D (znver5).
Use CPUs 8 through 8+n−1 on one 32 MiB L3, excluding SMT siblings.
Boost enabled, amd-pstate-epp powersave governor with performance EPP.
Clocks were dynamic on a shared host. With an instantiated AOC 0.18.9
environment, run one process at a time from this repository.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_KA_CPU_THREADS=1
for n in 1 4; do
    for cpu in native znver3; do
        taskset -c 8-$((7+n)) julia --startup-file=no --project=. -t"$n",0 \
            --gcthreads=1 -C"$cpu" benchmark/cpu_grid.jl "benchmark/grid-$cpu$n.csv"
    done
done
```

The four grid CSVs report 31 warmed trials per row. Each setup constructs
the whole fixture. Retained bytes cover the owners of the named stage.
RSS is a process high-water mark. Fit wall time covers one solve per
worker including task overhead. The small isolated timings use serial
execution. The isolated scaling pass repeats the same in-place multiply
without repacking. It reads two T values and writes one per element,
an algorithmic traffic count only. Hardware counters, executed vector
counts, effective DRAM traffic and fixed-frequency measurements are
unavailable. No special alignment is assumed.

For dense Julia vectors, `code_native` on the forward `_product!`
showed `vmulps zmm1, zmm0, zmmword ptr [rax + 4*rdi]` and
`vmulpd zmm1, zmm0, zmmword ptr [rax + 8*rdi]`, with narrower cleanup.
The znver3 target showed YMM and scalar operations. OpenBLAS 0.3.30
ILP64 selected Cooperlake on this host independently of the Julia
target. Query `openblas_get_corename64_` on the bundled libopenblas64_
and use `objdump -M intel --disassemble=sgemm_kernel_COOPERLAKE`
(and the dgemm equivalent). The kernels contain ZMM vfmadd231ps
and vfmadd231pd. This confirms availability, without attributing every
small or skinny product to that microkernel.

| 128² median µs | Native Float32 | znver3 Float32 | Native Float64 | znver3 Float64 |
|---|---:|---:|---:|---:|
| Row scaling | 0.53 | 0.63 | 1.11 | 1.32 |
| Two contractions | 1.00 | 1.00 | 1.98 | 2.03 |
| Prepared forward | 1.60 | 1.68 | 3.16 | 3.35 |
| Weighted solve | 85.93 | 87.09 | 256.62 | 263.64 |
| Four concurrent solves | 90.39 | 90.27 | 258.36 | 264.18 |

The native Float32 fit sustained 11,637 solves/s on one core and
44,253 on four. The forward action allocated 144 bytes at 128²,
the isolated scaling pass zero. Multiple factors change with the Julia
target and the small fit differences do not justify a specialized kernel.
Keep the existing generic contractions, masked broadcast and solver.

As an additional correctness check run `benchmark/cpu_grid.jl output.csv check`
for both precisions on a 13² masked grid. On rtc CPU 12 the registered
0.18.9 library passed under Debian QEMU user 10.0.13 with
`qemu-x86_64 -cpu Haswell-v4` and the Julia executable directly, bypassing the version
launcher, using `--startup-file=no --compiled-modules=existing --pkgimages=existing -Cgeneric -t1,0 --gcthreads=1 --compile=min -O0`.
Julia reported haswell. This is functional validation of the portable
path under emulation. No separate non-AVX-512 hardware timing was
available. The PR integrates on d8723e7 after the independent stencil
change. The benchmark uses the grid API shared by both revisions.

### WP35 spatial command storage

For tall spatial campaigns, generate rows of the positive command matrix X
from the frozen probe geometry. Factor each successive stack of the previous
triangular factor and new rows by QR. An SVD of the final small triangle gives
the singular values and right vectors. Regenerate each row panel to recover
retained left vectors as X V Σ⁻¹. Use the original precision for command
sampling, and Float64 for QR and recovery. Apply the same strict cutoff as
the batch reference. Do not assume Fourier orthogonality on a mask. Retain
the probe specification, left directions and projection weights. Recreate
one signed command at a time during acquisition. Fall back to the original
batch SVD at unresolved thresholds, rank ties and poorly resolved directions.

Use this option explicitly when memory dominates. The default remains batch
SVD. With n actuators, m positive probes, b rows and rank r, the two extra
Float64 buffers have (m+b)m and br elements plus QR and small SVD workspace.
The directions and projection contain (n+m)r elements at command precision.
At full rank even the retained directions may be as large as X. A fallback
can allocate the entire batch, so this option is unsuitable for hard caps.

[CPU measurements](benchmark/spatial-cpu.csv) use Julia 1.13.5 on rtc
(Ryzen 9 9950X3D), one housekeeping core, seed 35, 32 output samples and
rank cap 16. From this directory run the following in a fresh process per
row (replace the four arguments with the first four CSV columns).

```sh
OPENBLAS_NUM_THREADS=1 taskset -c 8 julia --startup-file=no -t1,0 --gcthreads=1 \
    --project=. benchmark/spatial.jl Float64 4096 256 256
```

Both paths are warmed on smaller data. RSS is the process high-water mark,
including compilation, before preparation and after preparation and processing.
It can hide smaller allocations. Allocated bytes are cumulative per call.
Plan size includes the borrowed base and command geometry. Response scratch
counts two measurements and one nominal prediction. Acquisition also needs
a command vector for regeneration and an output copy of the directions.
The synthetic reader holds a separate truth map and command buffer. Times
span three further preparations and signed acquisitions including the reader.

At 4096 × 256, a 256-row panel reduced the Float64 plan from 9,994,480
to 1,677,728 bytes. Setup allocations fell from 36.82 to 7.25 MB. Setup
and acquisition medians changed from 59.7 and 39.5 ms to 57.7 and 56.1 ms.
Float32 plan size fell from 5.00 to 0.84 MB, with total median stage times
rising from 67.5 to 98.3 ms. The memory saving costs extra command generation.
No transfers or device allocations are involved in these CPU measurements.

For a kernel probe plan the device owns the command samples. Generate one
actuator panel there using the signed reader's positive sample equation.
Stage it on the host for the same Float64 QR, truncation and recovery as
CPU panels. Upload the retained directions and weights once. Acquisition
uses the original device plan. This trades two passes over the samples
across the host boundary for avoiding the full device command matrix and
device SVD workspace. The batch fallback still applies.
