# Modal vibration identification and LQG synthesis

`AdaptiveOpticsCalibration.ModalVibration` fits one independent sampled AR(2)
oscillator per mode and synthesizes steady-state LQG coefficients for a signed
static corrector. Supply each record in sample × mode order with a common
sample interval `Δt` in seconds. The caller establishes the modal basis, units,
exposure association, corrector response, and noise variance. Both methods
use CPU Float64 arithmetic and can share a plan across independent calls with
separate result and workspace storage.

## Identify oscillators from residual telemetry

For each mode, the measured residual at exposure `n` is
`yₙ = μ + sₙ + g·uₙ + vₙ`. Here `sₙ` is the zero-mean disturbance, `g` is the
signed residual change per command unit, and `uₙ` is the realized command
associated with the exposure. For exposure-averaged telemetry, use the same
weighting for the command as for the residual measurement. For example, if the
command from frame `n−1` acts throughout frame `n`, supply that command at row
`n`. Supply zeros for open-loop acquisition. Command history and residuals
must use the same mode order throughout the complete regular record. Choose
windows with consistent exposure timing and a fixed measurement reference.

The pseudo-open-loop record is `zₙ = yₙ − g·uₙ`. Subtract the training mean
`μ̂` and compute lag-0 through lag-2 autocovariances with the common
normalization `1/N` for `N` training samples. Subtract independently measured
white noise variance `R` from lag zero. The identification assumes zero-mean
white driving and measurement noise with independent histories. With corrected
autocovariances `γ₀`, `γ₁`, `γ₂`, the equations are

```text
[ γ₀  γ₁ ] [ a₁ ]   [ γ₁ ]
[ γ₁  γ₀ ] [ a₂ ] = [ γ₂ ]
q = γ₀ − a₁ γ₁ − a₂ γ₂
```

This is a Yule–Walker fit to one oscillator in each mode. Its pole radius is
`r = √(−a₂)` and its damped pole frequency is
`f = acos(a₁ / (2r)) / (2π Δt)`. The fit requires `0 < r < 1`, `0 < f <
1/(2Δt)`, positive driving variance `q`, and the declared frequency bounds.
DC, Nyquist, aliased vibration, mixed spectral peaks, and unknown sensor
noise require separate physical or identification information. The pole
frequency can differ from the peak of the sampled power spectrum.

The steady-state filter starts from zero and is warmed with the training
samples. One-step prediction error then uses only previous observations,
including earlier holdout measurements. The holdout score compares the
predicted residual to the training-mean baseline after removal of the applied
corrector response. The fit reports squared errors in squared residual units.
The required reduction defaults to 5% and is a threshold on the supplied
holdout record. A mode requires status `:identified` to produce an oscillator.
The training mean is a separate diagnostic. To use the centered model at
runtime, subtract that mean from the residual in the same coordinates before
the estimator update, or supply residuals already centered against the
corresponding reference.

AO studies establish the use of pseudo-open-loop telemetry and sampled AR(2)
components in LQG compensation. The single-oscillator moment fit and holdout
criterion above define this implementation. [Meimon et al. (2010)](https://doi.org/10.1364/JOSAA.27.00A122) and [Wang et al. (2020)](https://doi.org/10.1093/mnras/staa1698).

## Synthesize the estimator and command row

A known oscillator can be supplied directly with `AR2Oscillator(Δt, f, r, q)`.
Use the same sample interval for all supplied modes. For each mode the
centered state is `[sₙ, sₙ₋₁]`, with companion transition
`A = [2r·cos(2π f Δt)  −r²; 1  0]`, observation `H = [1  0]`, and process
covariance `Q = diag(q, 0)`. The scalar variance `R` is in squared modal
residual units. Let `P` be the steady-state prior covariance and `P⁺` its
posterior. With independent Gaussian noises, the Kalman state is the
conditional mean. The iteration uses

```text
S = H P Hᵀ + R
K = P Hᵀ / S
P⁺ = P − K H P
P = A P⁺ Aᵀ + Q
```

When `q = 0` the stable oscillator has zero steady-state process covariance
and `K = 0`. For positive `q` and `R = 0`, `K = [1, 0]ᵀ`. For positive
`q` and `R`, iteration starts at `Q` and requires the largest covariance
entry change to be at most `32eps(Float64)` times the largest prior diagonal
entry. The method reports `:covariance_failure` if the iteration limit is
reached, the covariance result is unrepresentable, or the posterior error
transition fails the stability check. Synthesis reports the radius of `A`,
the radius of `(I − K H) A`, and innovation variance `S`. These are model
and estimator diagnostics under the specified exposure convention.

Command `u` contributes `g·u` to the scored residual exactly `d` samples
from the observation. The objective is the expected squared residual at
that exposure plus `ρ·u²`. The forecast error variance is independent of
the command. Minimization gives `L = −g/(g² + ρ)·H·Aᵈ`. Here the corrector
response `g` is signed and nonzero, `ρ ≥ 0` is in squared residual units
per squared command unit, and `d ≥ 0` is the integer horizon. This cost
assumes a scalar static additive response so each choice affects one scored
exposure. Corrector dynamics, fractional delays, cross-mode responses,
saturation, and command-history costs require their own plant and synthesis.
For `d = 0` the equation defines the algebraic current-state cost. If a
physical command can first act on the next exposure, use `d ≥ 1`.

Given the previous posterior `x`, the consuming recurrence per mode is

```text
prior = A*x
innovation = residual − g*applied_exposure_command − H*prior
x = prior + K*innovation
command = L*x
```

`residual` uses the oscillator's centered coordinates. For a missing
measurement, advance to `x = prior` and evaluate the same command row.
The graph runtimes start the first accepted measurement after a gap with a
zero prior in centered coordinates. This discards phase memory at reacquisition.
Prediction and correction can each be stable while repeated switching between
them amplifies a previous state. Restarting at reacquisition breaks that cycle.
Individual steady-state gains assume regularly available measurements.
Use the realized applied exposure command in the innovation even if it
was conditioned downstream. An exact known response and association cancel
this term in the observer error equation. The command row already includes
the correction sign. The coefficient product exposes `A11`, `A12`, `A21`,
`A22`, `H1`, `H2`, `K1`, `K2`, `L1`, `L2`, and `corrector_response` per mode.
Use coefficients with status `:synthesized`. The product uses `nothing` for
unresolved modes, so the caller can handle them according to its mode map.
Use `coefficient_bank(controller)` to produce an owned mode × 11 Float32
matrix for the runtimes in the coefficient order above. This conversion
requires all supplied modes to be synthesized, rejects coefficients outside
Float32 range, and checks that `A` and `(I − K H) A` remain strictly stable
with the rounded entries.

```julia
using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.ModalVibration

identification = prepare(AR2Identification(), AR2IdentificationSpecification(;
    samples=size(residual, 1), modes=size(residual, 2), training_samples,
    sample_interval=0.001,
))
fit = process(identification, AR2IdentificationInputs(
    residual, applied_exposure_command, corrector_response, measurement_variance,
))
synthesis = prepare(LQGSynthesis(), LQGSynthesisSpecification(;
    modes=size(residual, 2), delay_samples=2,
))
controller = process(synthesis, LQGSynthesisInputs(
    fit.oscillators, measurement_variance, corrector_response, command_penalty,
))
```
