module SharedAccessorTests

using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.DOCRIME
using AdaptiveOpticsCalibration.InteractionMatrices
using AdaptiveOpticsCalibration.Misregistration
using AdaptiveOpticsCalibration.Reconstructors
using AdaptiveOpticsCalibration.Tomography
using Test

@testset "domain imports share scientific accessors" begin
    @test interaction_matrix === InteractionMatrices.interaction_matrix ===
        DOCRIME.interaction_matrix
    @test reconstructor === Reconstructors.reconstructor === Tomography.reconstructor
    @test condition_number === Reconstructors.condition_number ===
        Misregistration.condition_number
    @test effective_rank === Reconstructors.effective_rank ===
        Misregistration.effective_rank
    response = [1.0 0.0; 0.0 2.0]
    product = InteractionMatrices.InteractionMatrixProduct(response)
    @test DOCRIME.interaction_matrix(product) === response
    plan = prepare(TSVDInverse(; rtol=1e-8), ReconstructorSpecification(2, 2, Float64))
    inverse = process(plan, SVDReconstructorInputs(response))
    @test Tomography.reconstructor(inverse) === inverse.matrix
    @test Misregistration.condition_number(inverse) == 2
    @test Misregistration.effective_rank(inverse) == 2
end

end
