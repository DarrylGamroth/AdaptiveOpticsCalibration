# Calibration with bounded storage

These methods are opt-in. The existing dense and batch methods remain
useful references and are often faster for repeated application.

## Least-squares fitting

Supply a real linear map with forward and adjoint vector products. A
storage prototype selects the vector backend when the map is analytic.
The fit starts from zero and tests the recomputed normal residual.
Damping λ adds λ² times the squared command norm to the objective.
A singular-value cutoff in a TSVD fit has a different meaning.

```@example bounded
import AdaptiveOpticsCalibration as AOC
using LinearAlgebra
R = AOC.Reconstructors
M = [1.0 2; 3 1; 0 -1]
b = M * [1.0, -2.0]
fit = AOC.prepare(R.IterativeFit(rtol=1e-10, max_iterations=10), M)
result = AOC.process(fit, b)
@assert result.commands ≈ [1.0, -2.0]
result.relative_residual
```

Use separate results and scratch for concurrent applications. Solves
synchronize scalar reductions. Exhaustion throws before updating the fit.

## Signed response decoding

Supply a reader that overwrites a destination vector in measurement order.
Adjacent exposures apply opposite signs. A missing value or a nonfinite
derivative invalidates the entire call. This method returns a fresh product.
Only the derivative and two measurement buffers are needed during decoding.

```@example bounded
IM = AOC.InteractionMatrices
cycle = IM.HadamardPushPull([0.25, 0.5])
plan = AOC.prepare(IM.PairwiseDecode(cycle), (IM.ResponseSpecification(3), b))
probes = AOC.prepare(AOC.ProbeBases.ProbeBlocks(
    AOC.ProbeBases.HadamardPushPull([0.25, 0.5])), nothing)
read_pair!(dest, k) = mul!(dest, M, AOC.process(probes, k))
D = AOC.process(plan, read_pair!).matrix
@assert D ≈ M
D
```

Use the complete batch when replay or the CPU fast Hadamard transform is
needed. Streaming Hadamard decoding accumulates the full derivative at
each pair. It saves storage and can require more arithmetic.

## Partial KL basis

The sample covariance action accepts a destination and one source vector.
The trial block has command rows. It should contain components along each
desired eigendirection. Oversample repeated or clustered modes.
The reduced solve runs on the host, even for device-resident products.
The search retains at most twice the starting width in command space.
The returned synthesis plan borrows the influence map and command modes.

```@example bounded
MB = AOC.ModalBases
method = MB.PartialKL(2; rtol=1e-10, max_iterations=8, remove_piston=false)
identity_map = Matrix{Float64}(I, 8, 8)
kl = AOC.prepare(method, (identity_map, trues(8)))
seed = identity_map[:, 1:2] + 0.2 * identity_map[:, 3:4]
modes = AOC.process(kl, (Diagonal(8.0:-1:1), seed))
@assert modes.atmospheric_variances ≈ [1.0, 7/8]
AOC.process(modes.synthesis, [1.0, 0.0])
```

A small residual verifies the selected invariant subspace. Compare against
a dense reference or independent seeds before assigning physical mode order.

## Tabulated tomography

Pass `radial_samples` to `Tomography.VonKarmanTomography` in the
[tomography example](tomography.md). Zero selects direct evaluation.
A count of at least two samples the scalar covariance from zero to a
conservative bound on the guide separation. The table also stores the
inverse sample spacing. The fit always uses the original cross covariance.
If interpolation spoils curvature or the direct residual misses tolerance,
the solver resumes with direct products within the same iteration limit.

## A single LiFT increment

Prepare `PhaseRetrieval.LiFTStep(rtol=1e-6, max_iterations=50)` with
`(model, coefficients, indices, variance)`. Coefficients are in metres,
indices are unique host integers in the desired order, and variance is
positive in squared photon-rate units. Process a physical photon-rate
array. Add the returned `commands` increment only to the selected entries.
Reprepare for a changed linearization point. This path recomputes one
analytic column at a time and can use many more forward propagations.
Use the full LiFT method for adaptive damping, automatic scaling or QR.

## Hybrid residuals

Calibration columns are paired inputs and desired outputs. The optional
sparse correction is supplied in operator coordinates. The rank limit
selects leading singular directions of the inputs, independently of the
relative cutoff. Check the selected directions on held-out data and noise.

```@example bounded
X = [2.0 0; 0 1]
Y = M * X
Y[:, 1] .+= [0.2, 0.4, 0.0]
correction = AOC.prepare(R.EmpiricalCorrection(rtol=1e-8, max_rank=1), M)
hybrid = AOC.prepare(R.ResidualAction(), AOC.process(correction, (X, Y)))
x = [0.4, 0.3]
@assert dot(AOC.process(hybrid, x), b) ≈ dot(x, AOC.process(hybrid', b))
AOC.process(hybrid, x)
```

The initial empirical fit uses a thin SVD. The reusable action needs an
output-sized staging vector and a vector the length of the retained rank,
plus any scratch internal to the provided physical model.
