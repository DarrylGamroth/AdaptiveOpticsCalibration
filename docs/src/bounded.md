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

## Acquiring a hybrid correction one pair at a time

For a known command matrix, prepare the truncated command SVD once. The
reader overwrites a complete response vector for each sign. Supply raw
responses in the same units as `M*x`. Their half difference already contains
the command amplitude. A failed read must throw or leave nonfinite data.
Here a constant bias cancels and the same input directions are retained as
in the batch example above.

```@example bounded
stream = AOC.prepare(R.StreamedCorrection(rtol=1e-8, max_rank=1), (M, nothing, X))
read_signed!(dest, j, sign) = (dest .= 3 .+ sign .* view(Y, :, j))
corrected = AOC.process(stream, read_signed!)
@assert corrected * x ≈ AOC.process(hybrid, x)
size(corrected.left)
```

The plan owns the probes and singular factors and borrows the response
and optional local map. It needs three response vectors during acquisition
and stores a response-by-rank factor. The probe SVD still needs working
memory. The streaming path is useful when the full response history is
expensive or unavailable.

## Covariance on a common grid

Pass a host Boolean `grid_mask` to `Tomography.VonKarmanTomography` to
enable FFT convolution. Each guide's rows follow `findall(grid_mask)`.
The support must span a plane. Within a layer all guides share the same
two lattice vectors, with arbitrary translations. Use direct products
for differing guide rotations. The FFT and radial table are mutually
exclusive. Preparation computes the spectrum on the host and transfers it
once. A workspace owns two padded complex grids and FFT plans. Storage of
the spectrum grows quadratically with guide count.

Use `preconditioner_block=k` to invert consecutive blocks of up to k
measurement rows during preparation. The default 1 uses the diagonal.
The sparse block inverse adds storage proportional to k times the
measurement count. At the full row count the block is dense. The direct
residual check and cross covariance still incur pairwise costs.

## Weighted MAP and stroke fits

Use a whitening factor W with WᵀW = Cₙ⁻¹, and B with BBᵀ equal to the
command prior covariance. For MAP with these factors use unit damping.
For stroke penalty λ²aᵀHa choose BBᵀ = H⁻¹ and damping λ. Positive vectors
represent diagonal factors. General square factors must supply both
`mul!` directions. They are borrowed and must remain fixed.

```@example bounded
W = [1.0, 2.0, 1.0]
B = [0.5, 2.0]
weighted = AOC.prepare(R.WeightedFit(rtol=1e-10, max_iterations=12), (M, W, B, b))
a = AOC.process(weighted, b)
z = [Diagonal(W)*M*Diagonal(B); I(2)] \ [W .* b; zeros(2)]
@assert a.commands ≈ B .* z
a.relative_residual
```

The solver reports the relative normal residual in the transformed
coordinates z. It returns physical commands a = Bz.

## Directional optical fits

Provide a zero-argument factory for a matrix with forward and adjoint
products, using independent scratch per call. Allocate a fresh workspace
when changing the linearization. The following tiny matrices illustrate
the row order. AOS can supply operators that propagate a direction by FFT.

```@example bounded
step = AOC.PhaseRetrieval.DirectionalLiFTStep(rtol=1e-10, max_iterations=12)
rate = fill(10.0, 3)
linearized = AOC.prepare(step, (() -> M, rate, ones(3), 2))
@assert AOC.process(linearized, rate + b).commands ≈ M \ b
G = complex.(M, reverse(M; dims=1))
efc = AOC.FocalPlaneWavefrontControl.DirectionalEFC(regularization=0.0,
    rtol=1e-10, max_iterations=12)
control = AOC.prepare(efc, (() -> [real(G); imag(G)], zeros(ComplexF64, 3), ones(3), ones(2)))
@assert AOC.process(control, G * x).commands ≈ -x
```

LiFT uses positive variances in squared photon-rate units. Unconstrained
EFC uses a complex target, nonnegative intensity weights and positive
diagonal stroke penalties. Process the measured field. The increment
drives the field toward the target. Use the existing dense path for bounds.

## Registration and representation selection

```@example bounded
MR = AOC.Misregistration
qrfit = AOC.prepare(MR.StreamingRegistration(), (b, 1, 3, (:x, :y), ("m", "m")))
blocks = [M b]
estimate = AOC.process(qrfit, (out, i) -> copyto!(out, view(blocks, i:i, :)))
@assert MR.parameter_offsets(estimate) ≈ M \ b
choice = R.RepresentationChoice(uses=8, max_bytes=4096, max_error=1e-6)
costs = (analytic=(setup=0, apply=4, bytes=32, error=0, backend=:cpu),
         sampled=(setup=12, apply=1, bytes=48, error=0, backend=:cpu))
selection = AOC.prepare(choice, (costs, :cpu))
@assert AOC.process(selection, (analytic=() -> error(), sampled=() -> M)).name == :sampled
```

Each QR block contains sensitivity columns in the given order, then
observed minus reference response. The final square factor is copied to
the host for a small TSVD. The labels and units describe the offsets.

The example costs are illustrative. Supply measurements for the same
device, precision, geometry and error metric. Use consistent time units
and account for live workspace in the byte budget. The eligible minimum
of setup + uses × apply wins, with ties in input order. Set `requested`
to require a specific eligible candidate. Only its builder runs.

## Operator inputs for calibration

A modal synthesis plan and its adjoint borrow both maps. Prepare each
direction's workspace separately. Keep OPD samples in column-major order.
A masked Gram action places its Boolean support between the two maps.

```@example bounded
modal = AOC.prepare(AOC.ModalBases.ModalSynthesis(), (M, [1.0 0; 0 2]))
v = [0.5, -1.0]
wave = AOC.process(modal, v)
@assert dot(wave, wave) ≈ dot(v, AOC.process(modal', wave))
P = AOC.ProbeBases
signed = AOC.prepare(P.ProbeBlocks(P.HadamardPushPull([1.0, 2.0])))
fit_method = R.StreamedCorrection(; rtol=1e-9, max_rank=2)
stream = AOC.prepare(fit_method, (M, nothing, signed))
read_pair!(out, j, sign) = mul!(out, M, AOC.process(signed, 2j - (sign == 1)))
correction = AOC.process(stream, read_pair!)
@assert correction * v ≈ M * v
```

The reader supplies both signed responses in pair order. Zonal and
balanced Hadamard designs retain actuator indices and inverse row energies.
Spatial campaigns can reduce actuator panels by QR before the thin SVD.
Use `AOC.prepare(fit_method, (M, nothing, spatial); block_rows=64)` to
set the panel height below the actuator count. Zero forces batch preparation.
For tall inputs the panel path stores directions and weights, regenerating
positive commands for the nominal response. Kernel probes generate one panel on
the device, transfer it to the CPU for QR and again for recovery, then upload
the retained factors. Both passes sample in command precision. This can
reduce device memory at the cost of setup transfers. Wide or square designs
and uncertain spectral boundaries use batch SVD, so allow space for fallback.
The nominal and optional local maps, and the probe plan, must remain fixed.

For a diagonal noise model, restrict the solve to a supplied command
trial. Supply the largest unsuppressed whitened singular value when the
trial spans fewer than all commands. Use the same validity and noise model
for that scale. Trial columns need to be independent. The projection removes
whitened nuisance directions before applying the cutoff. Folding removes
the supplied command span from the result after inversion.

```@example bounded
trial = R.ProjectedTrial(M, ones(3), zeros(3, 0), reshape([1.0, 0.0], 2, 1);
    valid=trues(3), scale=opnorm(M))
inverse = AOC.prepare(R.ProjectedAction(; rtol=1e-9), trial)
@assert AOC.process(inverse, M[:, 1]) ≈ [1.0, 0.0]
inverse.diagnostics
```

A small coupling measures only retained left vectors. Test the resulting
commands against independent measurements. Use the dense inverse for a
complete spectral analysis.

## Optical gains in blocks

Supply an even square complex mask, dimensionless real modes and complete
reference and current frames on the same device. The reference determines
weak modes. The cache stores real power in unshifted FFT order. Both
impulse spectra participate in a complex contraction. A zero reference
sensitivity produces unit gain.

```@example bounded
G = AOC.OpticalGains
transmission = ComplexF64[cis(i*j/5) for i in 1:4, j in 1:4]
modes = [cos(i*j/7) for i in 1:16, j in 1:3]
frame = [1.0 + mod(i+j, 3) for i in 1:4, j in 1:4]
sensing = AOC.prepare(G.SpectralGainSensing(; block_size=2, cached=[3]),
    (transmission, modes, frame))
gains = AOC.process(sensing, G.GainSensingInputs(frame))
@assert gains.optical_gains ≈ ones(3)
```

## Weighted tomography

Set `fit_action=:fused` in `VonKarmanTomography` to accumulate the weighted
fit pupil directly. With a common grid mask and matching layer lattices,
`fit_action=:fft` also supports translations and gaps. It requires one
additional weighted spectrum per guide. The default `:direct` keeps the
individual source predictions in workspace. Every option uses the same
direct residual acceptance test.

## Nonlinear physical rates and pair acquisition

DirectionalLiFT accepts a workspace builder. The returned derivative is
fixed until the next refresh. The callback must fully overwrite both rate
and derivative, including on a retry from a different operating point.
The following tiny explicit derivative stands in for optical propagation.

```@example bounded
function rate_builder()
    J = zeros(2, 2)
    function refresh!(rate, x)
        rate .= 2 .+ x
        J .= Diagonal(2 .* rate)
        rate .= abs2.(rate)
    end
    return J, refresh!
end
method = AOC.PhaseRetrieval.DirectionalLiFT(rtol=1e-10, max_iterations=10,
    step_atol=1e-10, outer_iterations=10)
inverse = AOC.prepare(method, (rate_builder, zeros(2), [1, 2], ones(2)))
estimate = AOC.process(inverse, [6.25, 2.25])
@assert estimate.coefficients ≈ [0.5, -0.5]
```

Use the full LiFT method for flux matching, variance updates, count
conversion or explicit QR. The directional method uses fixed physical
rate variances. It backtracks by halving steps until the weighted residual
falls and stops at the prescribed absolute step norm in metres.

The acquisition callback owns the transient measurement buffers. Stream
fields relative to the realized baseline in sample order. Exclude bad
measurements with the valid mask. Explicitly declare weighted acquisition
when providing variance for every pair.

```@example bounded
FC = AOC.FocalPlaneWavefrontControl
pair_fit = AOC.prepare(FC.PairwiseProbing(), FC.ProbeSpecification(1, 2))
stream = FC.ProbeStream(zeros(1)) do consume!
    for u in (1.0 + 0im, 0.0 + 1im)
        plus = fill(u, 1, 1)
        star = 2.0 - 3im
        consume!(FC.PairwiseProbeInputs(abs2.(star .+ plus), abs2.(star .- plus),
            plus, -plus))
    end
end
@assert only(AOC.process(pair_fit, stream).field) ≈ 2 - 3im
```

The QR summary is six real values and an integer count per sample.
Finalization copies that summary to the host for rank, covariance and
field diagnostics. Raw probe images need only survive the consume call.
An acquisition that throws or delivers the wrong count leaves an existing
product unchanged.

For PartialKL, block_size above one requires a covariance callback taking
matrix columns. For ProjectedTrial it requires matrix products on both
the response and its adjoint. Width one retains vector actions. Tail
blocks can be shorter than the requested width.
