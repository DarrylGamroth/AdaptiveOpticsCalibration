# LLM Agent Instructions for AdaptiveOpticsCalibration.jl

## Purpose

This package owns reusable scientific algorithms for adaptive-optics
calibration. Read `DESIGN.md` before changing the public interface and
`MIGRATION.md` before extracting an implementation from another repository.

The package is a numerical toolbox. It is not an RTC, plant simulator, graph
engine, equipment-control service, artifact store, or commissioning workflow.

## Public interface

Algorithms use the package-owned multiple-dispatch interface:

```julia
plan = prepare(method, specification)
result = process(plan, inputs)
process!(result, plan, inputs)
process!(result, workspace, plan, inputs)
```

`allocate_result` and `allocate_workspace` are advanced public, non-exported
extension seams. Routine examples should use `process` or the three-argument
`process!` form.

- Do not add algorithm-qualified entry points such as
  `prepare_map_reconstructor` or `measure_zonal_interaction_matrix!`.
- Put concrete scientific types in domain modules when namespacing is useful.
- Add a new generic function only when it represents a genuinely different
  semantic operation that cannot satisfy the existing contract.
- Keep public functions and types documented.

## Ownership

- A method is cold scientific configuration.
- A plan is a logically immutable prepared numerical contract.
- Persistent values that can affect later results are state.
- Workspace is replaceable scratch; recreating it cannot change a result.
- Products are caller-visible scientific results and diagnostics.
- Plans and workspaces must not retain transient caller input or product
  bindings unless a separate prepared owner explicitly documents that role.

Do not disguise state as workspace. Do not add `commit!`, `discard!`,
progressive publication, runtime properties, graph capture, or transport
metadata to the common interface. Such behavior belongs in FGA, an SRT, or a
separately justified algorithm-specific owner.

## Scientific contracts

- State equations, units, coordinate systems, bases, ordering, signs, and
  normalization in documentation and tests.
- Use the canonical AO term rather than a generic software synonym.
- Treat AOS, FGA, HEART, and SPECULA as sources to verify, not authorities to
  copy blindly.
- Record source revisions and parameter mappings when migrating algorithms.
- Preserve attribution and licensing for derived implementations and fixtures.

## Implementation

- Support Julia 1.13 and newer compatible releases. Keep package, manual,
  accelerator test environments and CI aligned with this minimum.
- Subtract integer detector counts exactly before floating division. Convert
  modal and nulling inputs to the prepared precision before the solve.
- Check structured result and scratch storage against prepared coefficients
  before writing on both scalar and KernelAbstractions paths.
- Preserve existing allocating return types. For reusable plans, supply both
  storage constructors, test `supports_inplace`, and document any difference
  between a fresh product and its writable destination.

- Use multiple dispatch and parametric concrete types.
- Do not store `Any`, abstract element types, or uninstantiated parametric
  families in execution owners.
- Provide a deterministic scalar CPU implementation as the scientific
  reference.
- Add KernelAbstractions or vendor extensions only for a measured use case.
  Keep optional accelerator dependencies in package extensions.
- Avoid scalar indexing on accelerators and undeclared host fallbacks.
- Preallocate repeatable numerical work where practical, but do not claim
  universal zero allocation or hard real-time behavior.
- Keep core free of file formats and serialization policy.

## Validation

- Check signed differences at integer limits and large common biases. Test
  both directions of mixed precision and a fit whose inverse exceeds Float32.
- Compare `process` with both `process!` forms. Reuse destinations, replace
  scratch, reject incompatible storage and verify results after rejection.
  Exercise zonal and Hadamard aliases on scalar CPU and KernelAbstractions CPU.
- Cross-check AO numerical changes with SPECULA where applicable. Record the
  revision, mapped inputs, agreement and cases needing independent checks.
- Run the manual examples with `julia --startup-file=no --project=docs docs/make.jl`
  after instantiating the docs project. CI requires line coverage above 90%
  across `src` and `ext`.

- Add focused CPU tests for normal, boundary, and invalid inputs.
- Use justified numerical tolerances and deterministic fixtures.
- Require cross-package parity before removing a source implementation.
- Test every claimed accelerator on actual supported hardware; CPU tests do not
  constitute accelerator validation.
- Run `julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'` before
  handing off a change.

## Migration boundary

- AdaptiveOpticsSim retains physical plant propagation, detector simulation,
  truth products, and simulated interaction-matrix acquisition.
- FilterGraphAlgorithms retains bounded graph adapters, ports, schemas,
  transactional state, progressive accumulation, and runtime publication.
- The SRT retains equipment sequencing, telemetry association, artifact
  provenance, acceptance, persistence, and activation.
- This package owns only reusable scientific calibration calculations and
  diagnostics.

## Operator and structured calibration

- Use real, one-based linear maps with explicit dimensions and precision.
  Exercise forward and adjoint `mul!` against independent dense references.
  Keep physical models in AOS. Never sample an entire operator as a fallback.
- Generate probes by signed exposure index or contiguous block. Test boundary
  rows, ordering, normalization, and agreement with complete sequences.
- Test Gram actions with and without a pupil mask, modal synthesis and piston
  conventions. Compare invariant subspaces for clustered eigenvalues.
- Calibrate empirical residuals on paired inputs and outputs. Use independent
  held-out data to report fit quality, noise response and storage. Separate
  exact identities from approximate model performance.
- Run CPU and applicable device tests with scalar device indexing disabled.
  Document which products and eigensolves remain dense and where they run.

## Projected reconstruction

- Keep the dense projected product as a reference. Prepare the action from
  finite CPU calibration inputs. Never form a measurement projector, projected
  covariance, full reconstructor or folded inverse in the action path.
- Check the absolute cutoff against the unsuppressed whitened spectrum.
  Cover correlated noise, masks, rank loss, nuisance rejection and both
  calibration basis conventions. Compare forward, folded and adjoint actions
  with independent references on CPU and CUDA with scalar indexing disabled.
- Measure retained storage and warmed application latency separately from
  CPU fitting. Check workspace reuse, invalid storage and coefficient aliasing.

## Matrix-free von Kármán tomography

- Keep dense covariance assembly and factorization as the independent reference.
  Never form Cxx, Cox, the measurement system or a reconstructor matrix on
  the iterative path. Preserve sparse projection storage.
- Check forward and adjoint actions, zero separation, source ordering, layer
  weights, diagonal noise and multiple fit directions. Use the same covariance
  conventions on scalar CPU and KernelAbstractions backends.
- Require positive noise, a finite iteration limit, a zero initial guess and
  explicit relative tolerance. Check the true residual before publishing.
  Exercise zero input, breakdown or exhaustion, aliases and scratch replacement.
- Compare dense and iterative predictions on CPU and actual CUDA hardware
  with scalar indexing disabled. Report iteration count, residual, retained
  storage and timing separately from setup. Disclose host reductions.

## WP7–12 bounded calibration

- WP7 checks forward and adjoint actions, least-squares stationarity, rank
  loss and failure before publication. Keep the TSVD threshold independent.
- WP8 compares ordered signed pairs with complete zonal and Hadamard batches.
  Never retain callbacks or silently collect a full observation table.
- WP9 checks KL metric orthogonality, piston, residuals and leading subspaces
  against dense solutions. Expose convergence and small host eigensolves.
- WP10 checks approximate covariance applications against the direct kernel.
  Require the direct system residual before accepting any accelerated solve.
- WP11 verifies weighted LiFT steps against dense analytic derivatives and
  independent optical perturbations. Keep physical rate and variance units.
- WP12 checks sparse and low-rank terms, adjoints, held-out error, noise
  amplification and rank selection. Do not prescribe an empirical fraction.
- Retain dense references and explicit opt-in policies. Test Float32/64,
  invalid dimensions, scratch reuse and actual CUDA with scalar access off.
  Report retained arrays, scratch, setup and synchronized repeated timings.

## WP13–18 calibration validation

- Keep all six paths opt-in and preserve the dense and WP7–12 references.
- WP13 must consume signed pairs once and publish only a complete fit.
  Compare a fixed probe subspace with batch calibration, including noisy
  data, truncation, nonuniform amplitudes, interruption and adjoints.
- WP14 must validate the grid and padding. Compare FFT and direct covariance
  actions, check the original PCG residual and retain the direct cross fit.
- WP15 must test diagonal and general linear weights against augmented
  least squares. Report the normal residual in transformed coordinates.
- WP16 must test physical directional differences, real adjoints and dense
  LiFT and EFC parity. Reject unsupported mappings and constrained solves.
- WP17 must preserve registration field order, units and rank diagnostics.
  Check streamed QR against full TSVD for full and deficient rank.
- WP18 must check explicit selection, exclusions, ties, amortization,
  budgets and that only the selected builder runs.
- Require focused CPU and real CUDA tests with scalar indexing disabled,
  independent numerical references, synchronized timings and disclosure
  of setup, workspace, backend transfers and applicability limits.

## WP19–24 validation

- Verify both directions of factored modal synthesis and analytic maps.
  Preserve pupil masking, normalization, mode order, units and work ownership.
- Compare generated signed probes with explicit commands. Check unequal
  amplitudes, repeated singular values, truncation and failed acquisition.
- Validate fused and FFT fit prediction against the direct action. Reject
  incompatible grids. Keep the direct PCG residual and restart.
- Compare real spectral products and bounded mode batches with the full
  complex reference, including sensitivity floors, weak modes and flux.
- Test projected fits on independent vectors, rank loss, masks and nuisance
  rejection. Label restrictions of the trial space and retain exact TSVD.
- Exercise both precisions on CPU and real CUDA with scalar indexing off.
  Include setup, retained bytes, peak or scoped memory, scratch, transfers,
  numerical error and synchronized reuse in the paired benchmarks.

## WP25–30 validation

- Keep nonlinear LiFT and directional field fitting opt-in. Freeze each
  linearization for its inner solve. Compare accepted coefficients, objective,
  failures and normal residual with independent small problems.
- Check real adjoints at nonzero fields and intensity derivatives at a null.
  Verify complex stacking, wavelength order, signs and weights.
- Compare streamed probe fits with complete data, including deficient rank,
  interrupted acquisition and changed inputs. Keep persistent QR state
  separate from replaceable scratch.
- Verify measured and blocked maps against independent columns and dot
  products. Check tails, width one, reused storage and rejected overlap.
- AOS owns the stochastic screen. Exercise paired CPU and CUDA fixtures on
  rtc with scalar indexing off. Record revisions, dimensions, precision,
  errors, preparation, synchronized reuse and memory scope.

## WP31 representation assessment

- Compare the same physical map and precision. Check a held-out input and
  its adjoint against an independent CPU equation before reporting timing.
  Keep model error distinct from roundoff and include all borrowed factors.
- Run one benchmark process at a time on rtc. Record versions, resource
  contention, setup, workspace, synchronized reuse, allocations and spread.
  Disable scalar CUDA indexing. Vary size, rank and reuse before recommending
  a strategy. Report inconclusive comparisons and retain explicit selection.

## Review regression checks

- Keep batch and streamed pairwise fits invariant under a common integer
  offset. Check both signs at signed and unsigned limits on CPU and CUDA.
- Reject fit destinations and scratch overlapping the backing storage of
  diagonal factors. Follow rejection with a valid solve.
- Check the first damped LiFT step against the augmented system. Exercise
  adaptive updates and report the actual load in normalized coordinates.
- Include scaled and orthogonal least-squares inputs and finite extreme
  central differences. Use independent wider arithmetic for the reference.

## WP32–33 structured products

- Check rectangular forward and adjoint grids, row weights, local corrections
  and residual rank against explicit matrices. Reject aliases before writes.
- Separate reusable workspace from borrowed factors. Check independent solves,
  allocation scaling and synchronized CPU and CUDA products at WP31 sizes.

## WP44 separable reconstruction

- Compare the assembled operator, including masked channel order, sparse
  support, protected moments and flat response. Bases can differ by sign.
- Report fit agreement, dense approximation error and application roundoff
  separately. Record the metric, ranks, precision and probe. Keep offline CPU
  fitting distinct from qualification of online application and feedback.

## WP40 and WP43 CPU replay

- Share read-only factors only. Allocate private solve results and workspace
  per lane. Verify alias rejection, signed inputs and reuse after failure.
- Compare concrete native and portable specializations with scalar equations
  on odd masked grids and views. Record instruction, library and complete
  workload evidence separately. Respect the process CPU mask.

## WP35 spatial calibration

- Compare spatial panels against the complete command SVD, including masked,
  deficient and cutoff cases. Check a single row and a short tail. Preserve
  sign order, interruption recovery, held-out response and other probe bases.
- Measure setup, acquisition, peak RSS and retained factors separately.
  Keep the batch path for unsupported backends and ambiguous truncation.
- For device panels sample on the probe backend. Compare regenerated commands
  and fitted actions against batch with scalar indexing disabled. Separate
  CUDA pool high-water usage from cumulative allocations and host workspace.
