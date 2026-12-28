using AdaptiveOpticsCalibration
using Documenter: Documenter, makedocs

makedocs(;
    sitename="AdaptiveOpticsCalibration.jl",
    modules=[AdaptiveOpticsCalibration],
    checkdocs=:public,
    remotes=nothing,
    format=Documenter.HTML(;
        prettyurls=false,
        edit_link="main",
        repolink="https://github.com/DarrylGamroth/AdaptiveOpticsCalibration",
    ),
    pages=[
        "Getting started" => "index.md",
        "Extending LiFT" => "forward_models.md",
        "Calibration with bounded storage" => "bounded.md",
        "Local mirror limits and differential modes" => "differential_modes.md",
        "Public API" => [
            "api.md",
            "reconstruction.md",
            "stencil_metric.md",
            "tomography.md",
            "estimation.md",
            "observations.md",
        ],
    ],
)
