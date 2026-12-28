# Separable reconstruction from a calibrated inverse

Use this CPU fit when the sensor and output coordinates can be registered to
two rectangular grids. Columns of R are selected measurements ordered by site
within channel. Rows are corrector coordinates in one common unit. Keep the
original interaction matrix A and regularized inverse R for diagnostics and
fallback. The bare grid uses unweighted error on observed pairs. Noise weights
can enter upstream through R. The fit itself does not whiten the residual.

```julia
using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.Reconstructors

# R has four blocks of sensor columns. Both vectors contain CartesianIndex{2}
# values in the order used by R. Q has independent columns in output space.
grid = SeparableGrid(sensor_size, actuator_size, sites, actuators, 4)
method = SeparableReconstructor(rank=4, sparse=64, residual_rank=64)
fit = process(prepare(method, grid), (R, Q, flat))
```

The caller selects the counts. A well-sampled flat is a vector in
the same measurement convention as R. Output columns in Q describe moments
to preserve, for example the transpose of the influence-function map applied
to low-order pupil modes. Pass an m × 0 matrix for no protected columns.
Coordinates must include the measured orientation, registration and masks.

## Equations and conventions

1. For each channel c, rearrange R[(a,b),(i,j)] to M[(a,i),(b,j)] using
   one-based Julia coordinates and column-major flattening within each pair.
   Missing entries start at zero. Use the leading r left singular vectors U,
   V = MᵀU. At each refinement fill missing entries with UVᵀ, restore measured
   entries and perform three QR iterations on M(MᵀU). Recompute V. Reshape
   each pair of columns into the vertical and horizontal matrices. Scatter
   measurements onto zero-filled planes X and gather the sum of `U[c,j] X[c] V[c,j]ᵀ`
   at output sites.
2. Store up to k largest absolute residual coefficients per row across all
   channels, using one-based input indices. Let E be the remaining error.
3. Orthonormalize Q and normalize the flat f. Append p dominant left singular
   directions of (I − QQᵀ)E(I − ffᵀ), found through its row Gram matrix.
   Orthonormalize the combined columns to obtain Z. The correction is L(Hx),
   where L = [Z, (I − ZZᵀ)Ef] and H stacks ZᵀE above fᵀ. The corrected
   residual vanishes on f and in projection onto Q in exact arithmetic.
   All corrections add to the separable estimate. No controller sign, bias,
   saturation or time evolution belongs to this product.

The allocating batch method uses Float64 work arrays and returns coefficients
at the precision of R (Float32 or Float64). Grid metadata and factors belong
to the caller. The normalized errors divide by ‖R‖ꜰ. They cover the separable
part, the full residual and the full residual applied to the unit flat.
They exclude rounding from application kernels. Singular-vector orientations
and sparse ties may depend on the numerical library. Compare the reconstructed
operators to account for these ambiguities. Dense intermediates can exceed the
size of R. No bounded-allocation or accelerator execution is claimed.

Select parameters on held-out disturbances and noise, evaluating ‖(R − R̂)A‖ꜰ,
reference leakage, projected response, clipping, closed-loop residual and timing.
A good matrix norm alone cannot establish stability or optical equivalence.

## Weighting by sensor noise and physical influence

Use `SeparableMetric` in place of the bare grid to minimize the propagation of
independent measurement errors. For example, if G maps commands to pupil OPD,
include completion, mask, piston subtraction and square roots of normalized
pupil quadrature weights in G before forming its Gram matrix.

```julia
metric = SeparableMetric(grid, noise_std, G' * G, size(Q, 2), Float32)
plan = prepare(method, metric)
product = process(plan, (R, Q, flat))
process!(product, plan, (R, Q, flat))
```

Let D = diag(noise_std), W = GᵀG = UᵀU, and E = R − R̂. For zero-mean
uncorrelated measurement errors of covariance D², the expected squared
difference of physical responses is ‖U E D‖²ꜰ. The noise vector is in
measurement-column order, after normalization. In this compression objective,
a noisy column contributes more expected error. Inverse-variance weighting of
an upstream estimator addresses a different problem. The model omits
off-diagonal covariance and temporal feedback. W must be symmetric positive
definite. Remove physical null directions or explicitly specify the intended
regularization before use.

The CPU method performs the following operations in Float64, rounding factors
to the prepared Float32 or Float64 storage type.

1. Start with the ordinary masked fit, or supply two initial coefficient
   arrays as `(R, Q, flat, vertical, horizontal)`. For each weighted refinement
   form the observed-pair update W E D² / (‖W‖∞ maxᵢ Dᵢᵢ²), leaving unobserved
   pairs at their current prediction. For each rearranged channel target M,
   form an orthonormal basis A of M times the preceding horizontal factor
   and set B = MᵀA. Accept the rounded channel products as a group only if
   the weighted norm falls. This is a local search.
2. Correct the largest k values of |Eᵢⱼ|Dⱼⱼ per row. This support rule is
   exact for diagonal W with fixed base and no thin correction. Off-diagonal
   influence coupling makes it a heuristic. Recompute E after rounding.
3. With orthonormalized Q and unit flat f, subtract Q(QᵀE). For the residual
   F = (I − QQᵀ)E use flat factors Ff and bᵀ = fᵀD⁻²/(fᵀD⁻²f).
   Then bᵀf = 1. Set A = U(F − Ff bᵀ)D. Let Z contain its leading p left
   singular vectors, from the symmetric row Gram matrix. The additional
   factors are (I − QQᵀ)U⁻¹Z and ZᵀA D⁻¹. Nonzero singular directions already
   lie in the transformed complement. The repeated projection suppresses
   numerical leakage. This truncation is optimal for this *fixed* projected
   residual in the weighted norm. It gives no global optimality guarantee
   for the combined fit.

The published order is protected columns, one flat column, then residual
directions in descending order. Retain the first two blocks when truncating.
Evaluate the product in the original measurement and command coordinates as
above. No online weighting is needed. The diagnostic `weighted_error` is
‖U E D‖ꜰ / ‖U R D‖ꜰ. Multiplying all input deviations or all entries of W by
a common positive constant has no effect on that ratio.

Use the shared allocating and mutating interface. Explicit workspace is
`nothing`. Input, plan and output storage must be disjoint for writes.
The numerical tests compare the published products with direct equations,
a residual SVD, protected responses and an analytic unequal-noise support
example. The CPU method has no corresponding masked optimizer in SPECULA.

### Shared filters before sparse selection

For registered local patterns use [`SharedStencilMetric`](src/stencil_metric.md).
Between steps 1 and 2, average observed residual coefficients by group,
channel and tap, round to the output precision and subtract the stored
filter from E. Each observed coefficient contributes equally. Keep the
filters alongside the compact factors for evaluation. The [tests](../test/stencil_metric.jl)
assemble the sum on a masked grid and check sparse selection after that
subtraction. Use [`SharedStencilFit`](src/reconstruction.md#shared-residual-stencils)
for a standalone fit to an existing residual.

## Four-channel validation

### Origin and comparison of fits

The masked rearrangement and protected residual follow the four-channel
simulation study in `adaptive-optics-simulations` at
`83c846f27d515e4a23012d8e18e8c170ec53df12`. The experiment scripts were
untracked at that revision. Their SHA-256 digests identify the source files
under `benchmarks/rtc-reconstruction-20261219/gpi2-four-channel/`.

| File | SHA-256 |
|---|---|
| `fit.py` | `e7e9e8cae5c1c028cf5ceebbbcd028124c0b1927b61db8f7ba72cff93c26c4b8` |
| `protect.py` | `9f4cc986f8a6503c5b0a89d88aa7f0e8bf3c21af3a7b48670e36bd44ae3c8b6c` |

Julia uses a full initial SVD, Float64 work arrays and unscaled flat
factors. The original scripts used a randomized sketch and reciprocal
scaling by 10⁹ on the flat factors. For the example counts (4, 64, 64),
the original study reported ‖R̂Julia − R̂study‖ꜰ / ‖R‖ꜰ ≤ 1.35 × 10⁻⁷.
This compares two fits. The CPU replay below checked the script digests
and recomputed the Julia fits. It did not regenerate the randomized fit.

### Application check

The [SPECULA CPU reference](https://github.com/ArcetriAdaptiveOptics/SPECULA/blob/d36e8d20eb541b5d32341baba696fb295116b399/iteras/lib/graph_matmul.py)
uses `iteras.lib.graph_matmul.matmul` as in `Modalrec.trigger_code`.
Draw x with `numpy.random.default_rng(43).standard_normal(11104)` in
channel-major order. Apply the factors to scattered planes in Float64.
Independently expand each observed coefficient as the sum of vertical
and horizontal factor products, add the indexed sparse entries and the
dense product of the thin factors, then pass the assembled R̂ and x to
SPECULA. Compare the two output vectors. SPECULA checks multiplication
and orientation here. It has no equivalent masked optimizer.

The original record reported maximum absolute differences below
4 × 10⁻²² m OPD for the bare fit and 3.1 × 10⁻²² m OPD for the three
weighted cases below. The fresh replay produced larger absolute differences.
The cause of that discrepancy is unresolved. Treat the original figures as
observations from that run, not acceptance thresholds.

### CPU replay on the updated branch

The replay used AOC `49ec857`, Julia 1.13.5, NumPy 2.2.4 and SPECULA
`d36e8d20eb541b5d32341baba696fb295116b399`. The external calibration
inputs are not distributed with the package.

- Select the last 1,412 rows of the inverse after the first 97 commands.
  Each of four channels contributes 2,776 sites on a 60 × 60 grid. Use
  the registered 48 × 48 output grid, 28 protected moments and normalized
  flat from the study. Convert zero-based row-major grid offsets to one-based
  Cartesian coordinates, preserving the listed order.
- Fit with six bare refinements per rank. Use the resulting channel factors
  to initialize four weighted refinements for each rank. Reuse the refined
  rank-four base for the larger sparse support. Publish Float32 factors.
  Recompute the illuminated piston-removed Gram matrix and diagonal noise
  from the flat using the study's geometry and light model on the CPU
  with NumPy in place of CuPy.
- Counts are (rank per channel, sparse entries per row, extra residual rank).
  Relative application error divides the output difference norm by ‖R̂x‖₂.
  The final column measures the unweighted error against the original
  inverse, even for weighted fits.

| Fit | Counts | Max absolute difference (m OPD) | Relative application error | ‖R − R̂‖ꜰ / ‖R‖ꜰ |
|---|---|---:|---:|---:|
| Bare | 4, 64, 64 | 2.06 × 10⁻²¹ | 3.66 × 10⁻¹⁵ | 19.13% |
| Weighted | 4, 64, 64 | 2.04 × 10⁻²¹ | 3.46 × 10⁻¹⁵ | 22.20% |
| Weighted | 4, 256, 128 | 1.88 × 10⁻²¹ | 3.30 × 10⁻¹⁵ | 17.61% |
| Weighted | 16, 128, 64 | 1.77 × 10⁻²¹ | 3.60 × 10⁻¹⁵ | 19.42% |

Across these fits, ‖E f‖₂ / ‖R‖ꜰ was below 10⁻¹⁰ for the unit flat
and ‖Qᵀ E‖ꜰ / ‖R‖ꜰ was below 5.1 × 10⁻⁹ for orthonormal Q. The
application check uses one probe. It cannot establish closed-loop accuracy,
stability or execution cost. The [package tests](../test/separable.jl)
cover synthetic operators, permuted masks and protected responses without
the external data.
