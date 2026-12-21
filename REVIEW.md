# Public AOC review after WP31

Reviewed 2026-12-21 UTC on public AdaptiveOpticsCalibration v0.18.7,
6bdb5cc7e1e53325a6c738f30559fa0d3c36ac6a, branch codex/wp19-24 in
wp-calibration/AdaptiveOpticsCalibration. The checkout was clean before
WP31. The review covers the released implementation with the WP31
benchmark and documentation alongside it. The evidence below describes the
original failures. See the [follow-up](#follow-up-to-4c482c6) for their disposition.

## High priority

### AOC-31-01 — Probe differences disappear at large detector offsets

High confidence. Both [batch and streamed QR](src/focal_plane_wavefront_control/pairwise_probing.jl#L185)
convert the signed exposures separately to working precision (lines
195–196 and 330). For symmetric offsets ±1 and ±i, the equations are
4 Re(E) = ΔI₁ and 4 Im(E) = ΔI₂. With two unit differences both paths
return 0.25 + 0.25i at zero bias. Adding a common UInt64 bias of 2²⁴
for Float32 or 2⁵³ for Float64 produced exactly zero at unchanged rank
on CPU. Streamed QR reproduced this on the RTX 3080.

```julia
import AdaptiveOpticsCalibration as C
F = C.FocalPlaneWavefrontControl
p = C.prepare(F.PairwiseProbing(), F.ProbeSpecification(1, 2; precision=Float32))
b = UInt64(2^24)
z = ComplexF32[1 im]
a = F.PairwiseProbeInputs(fill(b+1, 1, 2), fill(b, 1, 2), z, -z)
@show C.process(p, a).field
```

Form a signed difference before narrowing. Preserve both signs and
unsigned limits, including mixed widths, without relying on an overflowing
integer subtraction. Exercise masks, asymmetric probes, variance and
batch/stream parity with an independent offset-invariance oracle. This
changes erroneous estimates without changing the input types.

### AOC-31-02 — Weighted fit can modify its own calibration

High confidence. [WeightedFit](src/reconstructors/weighted_fit.jl#L79)
passes a Diagonal wrapper to the [alias helpers](src/utilities.jl#L60).
On Julia 1.13.5, Base.mightalias(Diagonal(w), w) is false. The following
legal array types allow the final copy to write through the borrowed weight.
For unit damping the independent solution is w²b/(w²+1) per coordinate.

```julia
import AdaptiveOpticsCalibration as C
using LinearAlgebra
w = [1., 2.]
p = C.prepare(C.Reconstructors.WeightedFit(rtol=1e-9, max_iterations=5),
    (Matrix{Float64}(I, 2, 2), Diagonal(w), ones(2), zeros(2)))
r = C.allocate_result(p)
r.commands = w
C.process!(r, p, [3., 4.])
@show w C.process(p, [3., 4.]).commands
```

The first call replaced w by [1.5, 3.2]. The next independent call
returned [2.076923, 3.644128]. Reject overlap with the backing vectors
of structured factors before any write, including scratch and adjoints.
Check both weighting and command transforms, then run a disjoint solve
and verify the original coefficients. Audit other wrappers by their
storage contracts. The concrete failure above concerns Diagonal.

### AOC-31-03 — A requested LiFT damping policy can be bypassed

High confidence in behavior. [QR and Auto](src/phase_retrieval/linear_steps.jl#L109)
call the damped solve only on the fallback branch. The successful QR
path returns zero regularization. The [public policy](src/phase_retrieval/types.jl#L72)
describes fixed Levenberg–Marquardt damping. The existing solver sweep in
test/phase_retrieval.jl:298 checks convergence with weak damping and
finite diagnostics, which also passes when damping is ignored.

For one photon-rate sample f(a) = 1 + a, J = 1, observation 2, initial
a = 0, read-noise standard deviation 1, physical rate preservation,
one iteration and λ₀ = 9, CPU Auto and QR returned 1 with load 0.
Normal equations returned 0.1 with load 9, consistent with
(1 + 9)δ = 1. Decide explicitly whether damping is unconditional
or a fallback policy before changing existing trajectories. For a
fixed load, use augmented QR or a solver that honors the load.
Test the first step and reported load across CPU solvers and supported
device policies. Include the undamped control and adaptive update.

## Numerical boundaries

### AOC-31-04 — A nonzero scaled system can report exact convergence at zero

Medium priority, high confidence. [CGLS](src/reconstructors/iterative_fit.jl#L65)
forms the initial normal residual in working precision before normalizing
the direction. With a one-by-one map [a] and b = [a], damping zero,
rtol = 10⁻⁴ and five iterations, a = 10⁻²⁴ in Float32 or 10⁻¹⁸⁰ in
Float64 makes a² underflow. CPU and CUDA both reported command 0,
zero iterations and zero relative residual. The unique minimizer is 1
and the physical relative residual of the returned answer is 1.
These are extreme scales, not evidence of failure on ordinary AO units.

Scale the system consistently, including any regularizer, or report
unresolvable scaling. Preserve genuinely orthogonal right-hand sides
and zero data. Exercise the shared weighted kernel and compare with
a wider-precision reference before accepting convergence.

### AOC-31-05 — Central differences can overflow with finite answers

Medium priority, high confidence on CPU. The [generic difference](src/interaction_matrices/central_difference.jl#L35)
subtracts before promoting. At amplitude 1.0, responses ±floatmax(Float32)
yield Inf in a Float64 result whose correct value is floatmax(Float32).
For Float64 inputs ±floatmax(Float64) and amplitude 10³⁰⁰ the same
problem occurs even without mixed precision. The result should be
about 1.798 × 10⁸. Promote before subtraction and use a scaled fallback
when the difference overflows. Preserve the existing exact integer path.
Test both directions, small changes near large offsets and genuinely
unrepresentable results.

## Review coverage and disposition

The package boundary is coherent. Applications supply physical data or
operators, AOC owns numerical calibration, and plans distinguish scratch
from persistent state. Retain the four-operation interface and explicit
representation choice. The [WP31 assessment](DESIGN.md#wp31-representation-assessment)
uses held-out equations and makes no change to production selection.

The inventory covered 95 source files, 16 extension files and 52 Julia
test files. Review combined declaration and test scans with targeted
source tracing and independent numerical probes. It did not prove every
branch. Main checks included the following.

- Probe and interaction ordering, signed arithmetic, partial acquisition,
  reconstruction, projected and weighted solver storage, KL stationarity
  and covariance residual replacement. Partial KL already documents the
  seed-span limitation. A small residual alone cannot establish ordering.
- LiFT weighting, field estimation, empirical fits, optical gains, modal
  statistics and vibration, contrast budgets, sharpening, reference
  products, DO-CRIME state, registration, Shack–Hartmann and diagnostics.
  The strongest evidence outside the specific probes is the package suite.
- Project compatibility, exports, manual, extension loading and CI.
  Reflection with AOS loaded found 417 public bindings across 19 modules,
  no missing doc bindings, no unbound arguments and no detected method
  ambiguities within AOC. This count includes module names. Optional
  extension combinations were not exhaustively tested.
- Julia 1.13.5 CPU package tests including Aqua and the Documenter manual
  passed in an isolated release copy. Use the commands in AGENTS.md.
  WP31 CPU and RTX 3080 runs and focused GPU probes used the paired
  environment in DESIGN.md. No new CI, AMDGPU or full CUDA suite was run.
  The 1.13 minimum excludes earlier Julia lines.

The original recommendation prioritized the first three contracts. A reusable
grid intermediate is a measured allocation opportunity. Recheck retention
and total work against the same numerical fixtures before adopting it.

## Follow-up to 4c482c6

The public checkout on codex/wp19-24 was clean after committing WP31.
The following changes are separate from the benchmark baseline.

| Finding | Disposition | Regression |
|---|---|---|
| AOC-31-01 | Fixed signed integer subtraction in both fits | Both signs, mixed signedness, extreme offsets and streamed CUDA |
| AOC-31-02 | Check the diagonal vector behind a borrowed factor | Weight and transform overlap, scratch, valid reuse |
| AOC-31-03 | Apply the requested load through augmented QR | Scalar first step, adaptive update and two-column augmented reference |
| AOC-31-04 | Rescale a vanishing initial gradient with the regularizer | Tiny damped and undamped weighted and ordinary fits, zero and orthogonal controls |
| AOC-31-05 | Promote before subtraction and rescale overflow | Both signs, adjacent large inputs and genuine overflow |

See [review regressions](test/review_regressions.jl),
[LiFT solver tests](test/phase_retrieval.jl) and
[the SPECULA comparison](MIGRATION.md#wp31-review-regressions).
The initial focused CPU run reported 43 failed assertions. One was a
reference error in the new adaptive test. Including the current model
rate in the second step reconciled it with SPECULA and normal equations.
All 100 focused checks then passed on Julia 1.13.5. The separate LiFT
test file passed, including the two-column Float32 and Float64 solves.

Full local `Pkg.test()` including Aqua, public documentation checks and
the Documenter build passed using an isolated copy with identical src and
test files. For an additional check, use Xoshiro(31), Float32 and Float64,
n ∈ {1, 2, 5, 12}, m ∈ {n, 2n + 7} and λ ∈ {1/32, 1, 9}. Compare
the damped QR step for a Gaussian m × n system and vector to the Float64
SVD solution. Repeat with D = a U Vᵀ, data a b and damping a√λ for
a = 10⁻²⁴ or 10⁻¹⁸⁰ respectively, comparing CGLS with unscaled normal
equations. Over 48 cases per solver the maximum relative errors were
5.11 × 10⁻⁷ and 5.10 × 10⁻⁷ in Float32, and 1.73 × 10⁻¹⁵ and
2.25 × 10⁻¹⁵ in Float64.

On rtc with Julia 1.13.5, CUDA.jl 6.6.0, KernelAbstractions 0.10.9 and
the RTX 3080, scalar indexing disabled, `test/cuda/runtests.jl operators`
passed 749 checks including the 42 new device checks. The `lift` selector
passed 105 checks. The device LiFT solver uses normal equations. The
new QR implementation is CPU-only. No AMDGPU or CI run was performed.
