module ProductContractTests

using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration: allocate_result, allocate_workspace, supports_inplace
using AdaptiveOpticsCalibration.Reconstructors:
    MeasurementNulling, ModalReconstructor, ModalReconstructorInputs,
    ModalReconstructorProduct, ReconstructorSpecification, SVDReconstructorInputs, singular_values
import KernelAbstractions
using LinearAlgebra: I
using Test

const AOC = AdaptiveOpticsCalibration
const DC = DOCRIME
const IM = InteractionMatrices

# Collect families by identity so aliases and re-exports are counted once.
function plan_families(owner)
    families = Set{Type}()
    for name in names(owner; all=true)
        isdefined(owner, name) || continue
        candidate = getfield(owner, name)
        candidate isa Type && candidate <: AbstractCalibrationPlan || continue
        isabstracttype(candidate) || push!(families, candidate)
    end
    return families
end

@testset "Every plan advertises a complete execution interface" begin
    allocating = Set((
        Reconstructors.EmpiricalPlan, Reconstructors.ProjectedPlan, ShackHartmann.SlopeNoisePlan,
        Reconstructors.SeparablePlan,
        IM.PairwisePlan, ModalBases.PartialKLPlan,
        Reconstructors.StreamedPlan, Reconstructors.ChoicePlan, AOC.Misregistration.RegistrationPlan,
        Reconstructors.SharedStencilPlan,
        Reconstructors.NeighbourFitPlan, Tomography.DifferentialModePlan,
    ))
    families = Set{Type}()
    for name in names(AOC)
        owner = getfield(AOC, name)
        owner isa Module && union!(families, plan_families(owner))
    end
    extension = Base.get_extension(AOC, :AdaptiveOpticsCalibrationKernelAbstractionsExt)
    union!(families, plan_families(extension))
    @test allocating ⊆ families
    for family in families
        reusable = family ∉ allocating
        @test !isempty(methods(allocate_result, Tuple{family})) == reusable
        @test !isempty(methods(allocate_workspace, Tuple{family})) == reusable
        workers = methods(process!, Tuple{Any, Any, family, Any})
        @test !isempty(workers) == reusable
        if !reusable
            @test any(m -> m.module !== AOC, methods(process, Tuple{family, Any}))
        end
    end
end

@testset "Full and partial ownership use the plan precision" begin
    for (T, F) in ((Float32, Float64), (Float64, Float32))
        D = F[2 0 1; 0 4 1]
        spec = ReconstructorSpecification(2, 3, T)
        fit = prepare(ModalReconstructor(1:2, 1:2; rtol=1e-6), spec)
        result = process(fit, ModalReconstructorInputs(; full_poke=D, half_poke=D))
        @test result isa ModalReconstructorProduct{T}
        @test result == process(fit, (D, D))
        @test AOC.reconstructor(result) === result.reconstructor
        @test singular_values(result) === result.singular_values
        @test AOC.effective_rank(result) == result.retained_rank == 2
        @test result.reconstructor == T[0.5 0; 0 0.25; 0 0]
        @test result.derivative_error === zero(T)
        @test !applicable(AOC.reconstructor, (; reconstructor=D))
        nulling = prepare(MeasurementNulling(1:2; rtol=1e-6), spec)
        nulled = process(nulling, (Matrix{F}(I, 3, 3), D))
        @test eltype(nulled.projection) == eltype(nulled.coefficients) == T
        @test nulled.relative_null_residual === zero(T)
        @test_throws ArgumentError process(nulling, (ones(F, 3, 3), F[2 0 Inf; 0 4 1]))
    end
    p = prepare(ModalReconstructor(1:1, 1:1; rtol=1e-5),
        ReconstructorSpecification(1, 1, Float32))
    @test_throws ArgumentError process(p, (ones(1, 1), fill(floatmax(Float64), 1, 1)))
end

@testset "A finite, large reference cannot mask a derivative error" begin
    for T in (Float32, Float64)
        a = T(0.75) * floatmax(T)
        b = T(0.5) * floatmax(T)
        p = prepare(ModalReconstructor(1:1, 1:1; rtol=1e-6),
            ReconstructorSpecification(2, 2, T))
        fit = process(p, (T[a 0; 0 b], T[a 0; 0 a]))
        @test fit.derivative_error ≈ inv(3sqrt(T(2)))
    end
end

function check_product(plan, inputs, status, expected)
    @test @inferred(supports_inplace(plan))
    result = allocate_result(plan)
    workspace = allocate_workspace(plan)
    reference = process(plan, inputs)
    @test status(reference) === expected
    @test_throws ArgumentError SVDReconstructorInputs(result)
    if expected in (DC.Valid, IM.StructuredValid)
        svd_inputs = SVDReconstructorInputs(reference)
        @test svd_inputs.interaction_matrix === AOC.interaction_matrix(reference)
    else
        @test_throws ArgumentError SVDReconstructorInputs(reference)
    end
    @test process!(result, plan, inputs) === result
    @test status(result) === expected
    for scratch in (workspace, workspace, allocate_workspace(plan))
        fill!(AOC.interaction_matrix(result), NaN)
        @test process!(result, scratch, plan, inputs) === result
        @test status(result) === expected
        @test AOC.interaction_matrix(result) == AOC.interaction_matrix(reference)
    end
end

@testset "Bare output reports rejection even when the published matrix is zero" begin
    p = prepare(DC.OpenLoop(DC.ConditioningCriteria(1e-6, 0.9, 0.01)),
        DC.CovarianceSpecification(1, 1))
    raw = fill(3.0, 1, 1)
    workspace = allocate_workspace(p)
    for (n, status) in ((1, DC.InsufficientSamples), (3, DC.Valid))
        sums = DC.CovarianceSums(n, zeros(1, 1), ones(1, 1))
        check_product(p, sums, r -> r.diagnostics.status, status)
        fill!(raw, 3.0)
        @test process!(raw, p, sums) === status
        @test iszero(only(raw))
        @test process!(raw, workspace, p, sums) === nothing
        @test workspace.diagnostics.status === status
    end
    bad = DC.CovarianceSums(3, fill(NaN, 1, 1), ones(1, 1))
    fill!(raw, 3.0)
    @test process!(raw, p, bad) === DC.NonFiniteCrossCovariance
    @test only(raw) == 3.0
    @test_throws ArgumentError process(p, bad)
    zonal = prepare(IM.ZonalPushPull([0.5]), IM.ResponseSpecification(1))
    check_product(zonal, [1.0; 3.0;;], r -> r.status, IM.StructuredValid)
    @test process!(raw, zonal, [1.0; 3.0;;]) === IM.StructuredValid
    @test only(raw) == -2.0
    result = process(zonal, [1.0; 3.0;;])
    process!(result, zonal, [NaN; 3.0;;])
    @test result.status === IM.StructuredNonFiniteResponse
    @test_throws ArgumentError SVDReconstructorInputs(result)
end

end
