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

## Optical calibration checks

The allocating optical calls retain their named tuples and scalar pupil
ratio. Call `AdaptiveOpticsCalibration.allocate_result(plan)` to obtain a
writable destination. The manual includes a [reuse example](docs/src/index.md).

The CPU regression fixtures use these reference results from SPECULA
`d36e8d20eb541b5d32341baba696fb295116b399` in double precision.

| Reference calculation | Mapping and expected result |
|---|---|
| ImCalibrator | One mode at ±0.5 with slope vectors [1, 3] and [3, 1] gives [−2, 2]. Repeating 3 and 1 over two slopes gives 2 per row. |
| Intmat.pseudo_invert | Keep all singular values. Promote the represented Float32 value 1e−40 before inversion. The inverse is approximately 1.00000539 × 10⁴⁰ with unit recovery. For diag(1, 2), the inverse sends [0.5, −0.25] to [0.5, −0.125]. |
| Modalrec | Concatenate the held-out branches as diag(0.5, 1). Residuals [−2, 3] give [−1, 3]. |

The Julia tests independently check integer widening, Hadamard signs,
row selection, projection normalization, storage reuse and alias rejection.
For the pupil ratio, subtracting the means from [2, 4] and [8, 9] gives
a corrected-to-initial norm ratio of 0.5. Constant inputs cover the floor.

## Operator calibration validation

The development worktree `AdaptiveOpticsCalibration` on
`codex/matrix-free-calibration` started at public `c46eddd`. It was isolated
from unrelated satellite-spot development. The applications in
`test/operator_calibration.jl` use the following independent references.
SPECULA `d36e8d20eb541b5d32341baba696fb295116b399` ran on CPU in double
precision with `specula.init(-1, 0)` and `iteras.lib.graph_matmul.matmul`.

- For the fixture matrices A and B, input [1, −2] and mask [true, false, true],
  AᵀΠA gives [5, −10] and AB gives [−12, −26, −1].
- The dense map kron(B, A) with the signed sparse entry and empirical
  first-column offset gives [−4, −13, 3, −14, −34, −5] on [2, 1, 0, −3].
  The adjoint gives [−14, −15, 25, 38] on [1, 2, 0, −1, 4, 1].
- Multiplying the three non-DC columns of the order-four Sylvester matrix
  by diag(1, 2, 3) gives the positive command rows [1, 2, 3], [−1, 2, −3],
  [1, −2, −3] and [−1, −2, 3]. Interleave their negatives for acquisition.

These references check application and ordering. The residual fit, cutoff,
streaming, failure handling and fast decoder use independent Julia checks.
CPU and CUDA sparse tests use CSC and CSR storage respectively.

For the Float32 7,720-coordinate Hadamard fixture, `Base.summarysize` on
Julia 1.13.5 measured 30,952 bytes for the indexed plan plus 30,920 for one
command buffer. The complete 16,384-row table requires 505,937,920 bytes of
coefficients. Response storage and the derivative product are separate.
On one CPU thread, with 16 measurement columns and 512 actuators, median
decoder time across 31 warmed calls was 103 µs for the butterfly and
6.34 ms for the direct sum. The input was the column-major reshape of
`sin.(Float32.(1:(plan.response_row_count * 16)))` with unit amplitudes.
These times exclude acquisition and make no deadline guarantee.

Julia 1.13.5 passed 4,656 checks with `Pkg.test()` including Aqua and
KernelAbstractions CPU. The manual and examples built with `docs/make.jl`.
With CUDA.jl 6.6.0 and KernelAbstractions 0.10.9 on an NVIDIA GeForce RTX 3080
(driver 620.70.06), 188 checks passed across the `operators`, `probes` and
`structured` CUDA selectors with scalar indexing disabled. Run each selector
as `julia --startup-file=no --project=test/cuda test/cuda/runtests.jl operators`
after instantiating the test environment, substituting the desired selector.
The fast butterfly is CPU-only. CUDA uses the direct structured decoder.
The hardware checks cover device arithmetic and storage, not RTC timing
or instrument acceptance.

### WP5 projected action

The public worktree `wp-calibration/AdaptiveOpticsCalibration` on
`codex/wp5-projected` started clean at `bbad2f9`. Its paired AOS worktree
started at `685ee6cc`. Neither the archived private checkout with separable
reconstructor edits nor the satellite-spot checkout supplied code or tests.

Julia 1.13.5 passed 4,885 package checks including Aqua and the manual
examples built without warnings. The CPU projected selector includes 225
checks. The `operators` CUDA selector passed 354 checks including 208 for
the action with CUDA.jl 6.6.0, KernelAbstractions 0.10.9 and scalar indexing
disabled on a GeForce RTX 3080, driver 620.70.06. The CPU fit used the same
command and measurement ordering for both devices. Only action factors and
the validity mask need to be transferred to the device.

The independent joint fit in `test/projected_action.jl` solves for two
command and two nuisance coefficients on five valid measurements, with
off-diagonal noise covariance. The [manual](docs/src/index.md#projected-reconstruction)
records the SPECULA application check and its limits. A supplemental
dense comparison used Xoshiro seed 404, 11×24, 24×6 and 12×12 responses
with a redundant last column, correlated noise, masked rows, zero, one
or three nuisance columns, both basis conventions and both folding options.
All 36 fits per precision agreed on retained rank at rtol 10⁻⁴. Maximum
relative Frobenius discrepancies were 3.65 × 10⁻⁶ or less in Float32 and
5.16 × 10⁻¹⁵ or less in Float64. See the paired AOS backend validation
guide for optical checks and timing at fixed shape and varying rank.

### WP6 matrix-free tomography

The public worktrees `wp-calibration/AdaptiveOpticsCalibration` and
`wp-calibration/AdaptiveOpticsSim.jl` on `codex/wp6-tomography` started
clean at AOC `1ccc8a2` and AOS `3cd97968`. The archived checkout with
separable reconstructor edits was excluded. AOC reuses its existing
von Kármán layer laws, including the accelerator approximation, and
adds covariance actions and a Jacobi-preconditioned conjugate gradient
solve. AOS supplies projected pupil coordinates, slope ordering, the
sparse gradient or measured projection, noise and output units.

For the [manual example](docs/src/tomography.md), SPECULA
`d36e8d20eb541b5d32341baba696fb295116b399` ran on CPU in Float64
with `specula.init(-1, 0)`. Evaluate `InfinitePhaseScreen.phase_covariance`
at pairwise separations in metres for each layer, with r₀ = 0.3 m and
L₀ = 15 m. Combine layers with fractions 0.25 and 0.75. In the SPECULA reference, samples
run fastest within each source. The zero-separation limit was
58.57328441931713 rad² in AOC and 58.573284419317275 rad² in SPECULA.
Average the two fit blocks with weights 0.6 and 0.4. NumPy formed the
dense inverse using the example projection, noise variances (3, 4, 2)
and output scale 0.25. Applying that reconstructor to (1, −2, 0.3) with
SPECULA `Recmat` and `Modalrec.trigger_code` gave the vector asserted
in the example. AOC converged in three iterations at tolerance 10⁻¹⁰,
with true relative residual 8.12 × 10⁻¹⁶ and absolute output difference
8.24 × 10⁻¹⁶ in Euclidean norm. This checks the covariance and dense
application. SPECULA did not supply an iterative or GPU reference.

Julia 1.13.5 passed 5,201 package checks with
`julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'`,
including Aqua and KernelAbstractions CPU. The manual examples built
without warnings. In the paired development environment from the AOS
backend validation guide, run
`julia --startup-file=no --project="$env" test/cuda/runtests.jl tomography`
from AOC. All 341 checks passed with scalar indexing disabled on an
RTX 3080, driver 620.70.06, CUDA.jl 6.6.0 and KernelAbstractions 0.10.9.
The paired AOS guide records the finite-height fixture, memory and
latency measurements from `benchmarks/matrix_free_tomography.jl`.
The sparse model reduces covariance storage at the cost of repeated
evaluations and host synchronization for scalar reductions.

## WP7–12 bounded calibration

Paired development started from clean public worktrees on
`codex/wp7-12` at AOC `ec5f521380f030f645765c19a0bce4ce40f04514`
and AOS `5f19707739cf3415e1dec69c7ca30e34cfce6c8d`. These are new
algorithms and adapters. The dense methods remain available.

The references below use SPECULA `d36e8d20eb541b5d32341baba696fb295116b399`
on CPU with `specula.init(-1, 0)` in Float64. The fixtures in
`test/bounded_calibration.jl` use the same five-row map A and vector b.
Tests use both Float32 and Float64 with precision-dependent tolerances.

* **WP7.** Apply `Intmat.pseudo_invert` to A augmented by 0.25 I,
  appending three zeros to b. The commands were
  (−1.0492207993, 2.1726790223, 1.3091828667). A separate regression
  scales a well-conditioned Float32 map by 10¹⁰. Squaring the initial
  gradient norm overflowed. Normalizing search directions recovered the
  solution in two iterations with zero recomputed normal residual.
* **WP8.** Use the four Sylvester rows without DC, scale columns by
  (0.25, 0.1, 0.5), and reshape sin(1…40) column-major to 8×5.
  Multiply the pseudoinverse of the resulting command matrix by the
  positive-minus-negative half differences. The first derivative column
  after transposition starts at −0.65644303697. The tests check the five
  entries and compare all columns with full batch decoding.
* **WP9.** A diagonal covariance gives eigenvalues 1 and 11/12 with
  the normalized pupil metric. AOS separately compares leading pupil
  subspaces with its dense finite-mirror KL builder using the doubled
  Fourier grid. No matching iterative SPECULA reference was used.
  A seven-element constant seed once returned an apparent residual
  of 1.28 × 10⁻¹⁶ after normalization amplified piston roundoff.
  Normalizing before projection and excluding projected columns with
  squared norm at or below machine epsilon rejects the pure piston
  and retains the independent direction in a mixed block.
* **WP10.** Repeating the preceding two-layer SPECULA calculation gave
  the same three values. Compare 2 and 1,025 radial samples with the
  dense solution for both sparse and dense projections. The true residual
  is evaluated using the direct covariance before accepting a solution.
* **WP11.** Use `Lift.computeReconstructor` and `Lift.applyReconstructor`
  on columns (3, 1) of A in one-based order, variances (1, 2, 4, 3, 1)
  and residual b. The linear increment was (0.2518337408, 0.8019559902).
  AOS independently perturbs a physical model and checks the weighted
  step against a dense Jacobian. This covers one fixed linearization.
* **WP12.** Add 0.1 to A[1, 2], subtract 0.2 from A[5, 3] and add
  0.25 b to column one. Applying this known map with `Recmat` and
  `Modalrec` to (0.4, 0.3, −0.5) gave (1.23, 0.9, −0.2, 1.4, 1.1).
  SPECULA checks the forward product. Separate tests check the fitted
  factors, transpose and response to noise.

Julia 1.13.5 passed 5,381 checks with the package command above, including
Aqua and KernelAbstractions CPU. The Documenter build and examples passed.
The `operators` and `tomography` selectors of `test/cuda/runtests.jl`
passed 825 checks on an RTX 3080 with scalar indexing disabled.
The AOS backend validation guide records paired commands, physical checks
and synchronized benchmarks.

## WP13–18 operator validation

Development started on `codex/wp13-18` from clean paired public worktrees
`wp-calibration/AdaptiveOpticsCalibration` at
`f0ac9dd9de293235a28e1e3656ec2943908c5c25` and
`wp-calibration/AdaptiveOpticsSim.jl` at
`404d96790a8fd2bfbfd57095031ae846ede6c4ba`. These are additional
calibration methods and simulation adapters. Existing dense paths remain.

The Float64 references in `test/operator_fits.jl` and
`test/iterative_tomography.jl` use the local SPECULA revision
`d36e8d20eb541b5d32341baba696fb295116b399` with `specula.init(-1, 0)`.
The Julia tests compare both precisions. The numerical inputs D, X, b,
weights and command transforms below use the arrays in those fixtures.

* **WP13.** Add the known local term 0.1 at row 1, column 2 of D.
  Form the signed half difference with additive bias 3, the rank-one
  perturbation and column-major sinusoidal noise. Use NumPy's thin SVD
  of X to retain two input directions. Applying the resulting map through
  SPECULA `Recmat` and `Modalrec` to (0.4, 0.3, −0.5) gave
  (1.066550, 0.981859, −0.445116, 1.318251, 0.672931). The two-direction
  test caught a broadcast mismatch during the batch refactor. Restoring
  the original column scaling of the 5×2 factor by the corresponding
  inverse singular values fixed it. The streamed and batch
  forward and adjoint products now agree. SPECULA checks the application.
* **WP14.** Sum `InfinitePhaseScreen.phase_covariance` with r₀ = 0.3 m,
  L₀ = 15 m and weights (0.25, 0.75). The two layer scales are 0.9 and
  0.8. Each guide s translates the masked (row, 2 × column) locations
  by s × (0.3, 0.6) m using one-based indices. The eight-row probe
  product begins (378.542413, 381.431379) and ends at 327.660676.
  Julia checks the full vector, block inverse and direct solve separately.
* **WP15.** Apply `Intmat.pseudo_invert` to [WDB; 0.25 I] with [Wb; 0],
  then multiply by B. The diagonal case gave (−1.953887, 3.841406,
  2.739907). The nondiagonal case gave (−1.927939, 3.436886, 2.815163).
  The dense Julia references use Cₙ = (WᵀW)⁻¹, Cₐ = BBᵀ, MAP prior
  weight 0.25² and stroke metric Cₐ⁻¹ with Tikhonov scale 0.25.
* **WP16.** `Lift.computeReconstructor` and `Lift.applyReconstructor`
  with D, variances (1, 2, 4, 3, 1) and residual b gave (−0.624506,
  1.731225, 1.403162). For EFC use `Intmat.pseudo_invert` on real
  then imaginary rows scaled by square-root intensity weights, augmented
  by half the square-root stroke diagonal. The target minus measured
  field gave (0.224189, −1.177084, −0.552531). AOS checks real adjoints,
  finite differences and the sign of the physical field correction.
* **WP17.** `Intmat.pseudo_invert(D)` applied to b gave offsets
  (−1.125 m, 2.267857 m, 1.375 degrees). Separate Julia tests check a
  deficient sensitivity matrix and a physically displaced mirror.
* **WP18.** The selection rule has no SPECULA counterpart. Tests exercise
  eligibility, explicit requests, invalid data, deterministic ties,
  amortized cost and construction of only the selected representation.

SPECULA supplied CPU products and dense solves. It did not validate the
stream readers, FFT implementation, iterative convergence, QR updates,
physical propagation or GPU execution.

On Linux x86-64 with Julia 1.13.5, the complete `Pkg.test()` run
passed 5,558 checks including Aqua and KernelAbstractions CPU. The
Documenter build ran the examples in `docs/src/bounded.md` successfully.
In the paired environment the `operators` and `tomography` selectors
of `test/cuda/runtests.jl` passed 960 checks on a GeForce RTX 3080 with
CUDA.jl 6.6.0, KernelAbstractions 0.10.9 and scalar indexing disabled.
The AOS `docs/backend-validation-guide.md` records the paired commands
and the synchronized measurements from `benchmarks/operator_fits.jl`.

## WP19–24 operator cross-checks

The paired development worktrees started at public AOC
`f33a6d8bf487a82a80ad821cd1e25b9fe668be4d` and AOS
`7df3563a558b86adfdd5f28f446f4623b8a726fe` on `codex/wp19-24`.
Both were clean before the documentation changes. The separate archived
checkout and its unpublished separable reconstructor were excluded.

The independent CPU check used SPECULA
`d36e8d20eb541b5d32341baba696fb295116b399` with `specula.init(-1, 0)`
and NumPy Float64. The following input mappings reproduce the checks.

* **WP19.** In `test/operator_calibration.jl`, use the three-by-two A
  and two-by-two B as the combined response AB. Applying
  `Intmat.pseudo_invert` to observations AB times (1, −2) recovered
  (1, −2). The separate Julia adjoint and mask tests check the composition.
  AOS compares the physical LiFT columns and field derivatives against
  sampled propagation.
* **WP20.** Multiply the two-by-three F from the same fixture by X =
  diag(1, 2, 3) and then by `Intmat.pseudo_invert(X, n_modes_to_drop=1)`.
  The rows are (0, 2, 3) and (0, 0, 2). The signed Hadamard test targets
  the same retained actuator span. Equal-energy ordering is a local rule.
* **WP21.** SPECULA `ZernikeGenerator._rnm_jacobi` with (n, |m|) = (4, 2)
  at radii (0, ¼, ½, ¾, 1) returned (0, −0.171875, −0.5, −0.421875, 1).
  AOS compares these radial values before angular and pupil normalization.
  It checks azimuth, mask, scaling and centering against the sampled optic
  because the two libraries assign single indices differently.
* **WP22.** Use the WP14 masked guide coordinates, displace both fit
  grids by (0.2, −0.3) m and weight them by (0.6, 0.4).
  Evaluate all guide and cross separations with
  `InfinitePhaseScreen.phase_covariance` at r₀ = 0.3 m and L₀ = 15 m.
  For `Pgrid` in `test/iterative_tomography.jl`, noise diag(3, 4, 2)
  and slopes (0.2, 0.3, −0.1), the dense prediction is
  (0.18035105052818, 0.06986524339612, 0.08525956793068, −0.12376933429562).
  Julia compares both fit actions, the exact residual and invalid grids.
* **WP23.** No matching SPECULA complete-frame gain estimator was used.
  The existing centered forward and inverse FFT implementation supplies
  independent complex sensitivities. The tests permute the spectral cache
  by half the grid on both axes to compare its unshifted real weights.
  They also check flux, unity on weak modes and changed frames.
* **WP24.** Use the first five valid rows of [D N] and x from
  `test/projected_action.jl`. `Lift.computeReconstructor` with variances
  (1, 4, 2, 3, 7) and `Intmat.pseudo_invert` on the whitened joint design
  both yield command entries (187/41, 62/41). The trial restriction,
  coupling diagnostic and command folding are checked by direct equations.

These comparisons cover numerical references. The actual CUDA tests check
backend execution with scalar indexing disabled. See the paired AOS
`docs/backend-validation-guide.md` for the host, commands and timings.

On `rtc`, Julia 1.13.5 on Linux x86-64 passed 5,973 checks in the full
`Pkg.test()` run, including Aqua and KernelAbstractions CPU. Documenter
built all public pages and executed the bounded-storage examples. The
`operators`, `tomography` and `gain` selectors in `test/cuda/runtests.jl`
passed 1,353 checks on the NVIDIA GeForce RTX 3080 with CUDA.jl 6.6.0,
KernelAbstractions 0.10.9, CUDA runtime 13.5.0 and driver 620.70.10.
The paired development environment loaded the public source trees by path.
These results do not qualify AMDGPU or an installed registry release.

## WP25–30 numerical checks

Both clean development checkouts in `wp-calibration` used `codex/wp19-24`.
The starting revisions were public AOC `19b0687fe858df1e879237d08562c3d225a95d25`
and AOS `4e5d0e94e53e1b3e5c9a21792ac1a5a8f1f07513`. The separate private
checkout with existing separable reconstruction edits was excluded.

The independent CPU reference used SPECULA
`d36e8d20eb541b5d32341baba696fb295116b399`, `specula.init(-1, 0)`,
NumPy Float64, astro-seeing 1.2.1 and symao 1.0.2.

* **WP25.** Use D and the squared rate model in
  `test/nonlinear_calibration.jl`. At x form a = 2 + Dx and append 0.01 I
  below 2 diag(a) D. Pass this augmented matrix and diagonal variances
  (1, 2, 3, 4, 1, 1) to `Lift.computeReconstructor`. Multiply the inverse
  by the rate residual with two appended zeros. Starting from zero and
  stopping at a step norm of 10⁻¹⁰, the fifth solve met tolerance and
  returned (0.6, −0.35). This checks the damped steps. The line search,
  publication on convergence and rejection of invalid inputs are local
  contracts. AOS also checks physical derivatives and recovery.
* **WP26.** Use AOS complex columns with the real and imaginary rows
  stacked separately. The paired tests compare the two-channel optical
  response and adjoint against these columns and reconstruct the opposite
  command with DirectionalEFC. They cover a perfect null and complex
  Lyot masks. The existing HCIPy fixture checks the optical conventions.
  We did not identify an equivalent SPECULA reverse train.
* **WP27.** For positive fields u = (1, i, 1+i) and v = −u/2, whiten
  the two real columns 2 Re(u−v), 2 Im(u−v) by dividing rows by
  √(1, 3, 4). Apply `Intmat.pseudo_invert` to the corresponding whitened,
  probe-energy-corrected differences. The recovered quadratures were
  (1, 2). Rank loss and invalid masked samples use the batch QR reference.
* **WP28.** AOS compares both actions with separately sampled bilinear
  columns at signed scale −2, command order (2, 4, 1, 3), and reversed
  source rows. A held-out vector checks the measured mirror plus a
  one-actuator residual. This registration has no direct SPECULA mapping.
* **WP29.** `Intmat.pseudo_invert` on diag(6, 3, 1) applied to (6, 6, 3)
  gave (1, 2, 3). Compare widths 1, 2 and 3. The partial KL variances
  follow from the pupil metric and three supported samples. AOS checks
  the batched FFT against scalar KL subspaces.
* **WP30.** `InfinitePhaseScreen.phase_covariance` at r₀ = 0.2 m,
  L₀ = 25 m and separations (0, 1, 2) m returned
  (269.73228097448305, 244.70621143646503, 209.4265628559268) rad².
  AOS checks the conditional factors and both signs of both shifts with
  identical random draws. The random streams are local to AOS.

The AOS backend validation guide records the paired CPU and CUDA commands,
measurements and hardware scope. No SPECULA GPU execution is implied.

On `rtc`, Julia 1.13.5 passed the full CPU Pkg.test() suite with 6,054
checks in the printed summaries and built the Documenter manual including
the new examples. The dedicated nonlinear calibration fixture passed
76 checks on each of CPU and RTX 3080 with CUDA.jl 6.6.0 and scalar
indexing disabled. Earlier CUDA operators and lift selectors passed
693 and 105 checks respectively. Counts overlap.

A regression test for a width-one KL callback failed against the first
blocked implementation. It received a reshaped matrix view. The final
scalar path reuses concrete vectors and passes the same check on both
backends. AOC accepts true matrix callbacks only on explicit wider blocks.

## WP31 review regressions

The CPU cross-check used SPECULA
`d36e8d20eb541b5d32341baba696fb295116b399`, `specula.init(-1, 0)`
and NumPy 2.4.4 Float64. For the single-sample LiFT test, pass
H = [1/(1+x), √λ]ᵀ and unit variances to `Lift.computeReconstructor`.
Apply the result to [(1−x)/(1+x), 0]ᵀ. Starting at x = 0 with λ = 9
gave 0.1. The second step with λ = 4.5 gave 0.23964313421256792.
The second normalization divisor is 1.1. For the two-column
`model_and_observation` fixture in test/phase_retrieval.jl, divide the
Jacobian and rate residual at zero by the sum of predicted rates and
append 0.5 I and two zeros. The updated coefficients were approximately
(0.08409379, −0.06054038).

Applying `Intmat.pseudo_invert` to 4 I and then (1, 1) gave recovered
quadratures (0.25, 0.25). For [a] with datum a the result was 1 at
a = 1, 10⁻²⁴ and 10⁻¹⁸⁰. SPECULA checks these floating equations.
Integer subtraction, finite extremes, storage rejection, solver
diagnostics and device execution use the local regression fixtures.
