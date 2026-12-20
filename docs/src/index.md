# From signed probes to a reconstructor

A two-mode calibration needs two signed pairs. Suppose the first mode
increases the first measurement by two units and decreases the second by
one unit per unit command. A smaller probe on the second mode helps keep
its response within range.

```@example calibration
import AdaptiveOpticsCalibration as AOC
import AdaptiveOpticsCalibration.ProbeBases as PB
import AdaptiveOpticsCalibration.InteractionMatrices as IM
import AdaptiveOpticsCalibration.Reconstructors as R

amplitudes = [0.25, 0.125]
sequence = AOC.process(AOC.prepare(PB.ZonalPushPull(amplitudes)), nothing)
commands = PB.probe_commands(sequence)
```

Each row corresponds to an exposure. The synthetic linear response has
measurements in rows and modes in columns. Adding the same reference to
each exposure tests that push–pull cancels a constant bias.

```@example calibration
response = [2.0 0.5; -1.0 1.0]
measurements = commands * transpose(response) .+ 12
plan = AOC.prepare(IM.ZonalPushPull(amplitudes), IM.ResponseSpecification(2))
result = AOC.process(plan, measurements)
@assert result.status == IM.StructuredValid
@assert AOC.interaction_matrix(result) == response
AOC.interaction_matrix(result)
```

The estimator divides each signed difference by twice the amplitude of
that mode. Supply raw measurements in acquisition order. Dividing again
would give the inverse the wrong gain.

## Fit the inverse

The inverse maps measurements to modes. The product constructor checks
the status before borrowing the matrix. Keep it unchanged through the solve.

```@example calibration
inverse = AOC.prepare(R.TSVDInverse(; rtol=1e-10), R.ReconstructorSpecification(2, 2))
fit = AOC.process(inverse, R.SVDReconstructorInputs(result))
@assert AOC.effective_rank(fit) == 2
@assert AOC.reconstructor(fit) * response ≈ [1.0 0.0; 0.0 1.0]
AOC.reconstructor(fit)
```

## Reuse storage

`process!` with a typed destination returns the same product. The three-argument
form may allocate scratch. For repeated use, allocate scratch once. A plan
contains no observation history. Replacing its scratch cannot change the answer.

```@example calibration
@assert AOC.supports_inplace(plan)
workspace = AOC.allocate_workspace(plan)
@assert AOC.process!(result, workspace, plan, measurements) === result
@assert result.status == IM.StructuredValid
AOC.interaction_matrix(result)
```

Check status after every call. Invalid structured data can leave the previous
matrix in storage. DO-CRIME can publish zeros after a conditioning rejection.
Its typed product carries the decision in `result.diagnostics.status`.
Passing a raw matrix to an inverse constructor bypasses both status checks.

A modal fit returns a named tuple from `process`. Allocate a writable
destination for repeated fits. Here the linear model gives the same derivative
at both probe amplitudes.

```@example calibration
modal = AOC.prepare(R.ModalReconstructor(1:2, 1:2; rtol=1e-10),
                    R.ReconstructorSpecification(2, 2))
pokes = R.ModalReconstructorInputs(; full_poke=response, half_poke=response)
destination = AOC.allocate_result(modal)
@assert AOC.process!(destination, modal, pokes) === destination
@assert destination.recovery ≈ [1.0 0.0; 0.0 1.0]
@assert AOC.reconstructor(destination) == AOC.process(modal, pokes).reconstructor
destination.derivative_error
```

For another package, define a method and a concrete plan, extend `AOC.prepare`,
then implement either `AOC.process` alone or both storage constructors and
four-argument `AOC.process!`. Use `nothing` for empty scratch. Verify both
call forms on identical inputs and again with fresh scratch. Store any
persistent estimator state separately and pass it explicitly.
