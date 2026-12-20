# Separable reconstruction from a calibrated inverse

Use this CPU fit when the sensor and output coordinates can be registered to
two rectangular grids. Columns of R are selected measurements ordered by site
within channel. Rows are corrector coordinates in one common unit. Keep the
original interaction matrix D and regularized inverse R for diagnostics and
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
operator rather than individual factors. Dense intermediates can exceed the
size of R. No bounded-allocation or accelerator execution is claimed.

Select parameters on held-out disturbances and noise, evaluating ‖(R − R̂)D‖ꜰ for the interaction matrix D,
reference leakage, projected response, clipping, closed-loop residual and timing.
A good matrix norm alone cannot establish stability or optical equivalence.

## Validation and origin

The Julia reference uses a full initial SVD and Float64 work arrays.
The synthetic tests exercise the fitted operator with independent inputs.

The SPECULA CPU cross-check used revision
`d36e8d20eb541b5d32341baba696fb295116b399`, the
`iteras.lib.graph_matmul.matmul` operation used by `Modalrec.trigger_code`,
and a Float64 standard normal input (NumPy default_rng seed 43). Use the
flattened channel-major input as the slope vector and the independently
expanded sum of Kronecker, sparse and low-rank matrices as the reconstructor.
The maximum difference from applying the factors to scattered planes was
below 4 × 10⁻²² m OPD. This checks orientation and application. The SPECULA
operation has no corresponding masked factor fit. The package tests also
check exact two-channel products, permuted masks and protected responses.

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
