module QualityTests

using AdaptiveOpticsCalibration
using Test
using Aqua

@testset "Aqua" begin
    Aqua.test_all(AdaptiveOpticsCalibration)
end

@testset "public documentation" begin
    @test Base.isexported(AdaptiveOpticsCalibration, :prepare)
    @test Base.isexported(AdaptiveOpticsCalibration, :process)
    @test Base.isexported(AdaptiveOpticsCalibration, :process!)
    @test Base.ispublic(AdaptiveOpticsCalibration, :allocate_result)
    @test Base.ispublic(AdaptiveOpticsCalibration, :allocate_workspace)
    @test !Base.isexported(AdaptiveOpticsCalibration, :allocate_result)
    @test !Base.isexported(AdaptiveOpticsCalibration, :allocate_workspace)

    for name in names(AdaptiveOpticsCalibration)
        owner = getfield(AdaptiveOpticsCalibration, name)
        owner isa Module || continue
        for binding in names(owner; all=true, imported=true)
            Base.ispublic(owner, binding) || continue
            @test Base.Docs.hasdoc(owner, binding)
        end
    end
end

@testset "method ambiguities" begin
    @test isempty(Test.detect_ambiguities(AdaptiveOpticsCalibration; recursive=true))
end

end
