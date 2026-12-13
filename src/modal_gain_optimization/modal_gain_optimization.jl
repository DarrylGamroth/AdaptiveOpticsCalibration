# Welch (1967) periodograms and Gendron and Léna (1994) modal gain optimization. See docs/REFERENCES.md.
"""
    ModalGainOptimization

Select temporal controller gains from complete modal power spectra.
"""
module ModalGainOptimization

using FFTW: FFTW, plan_rfft
using LinearAlgebra: mul!

import ..AdaptiveOpticsCalibration:
    AbstractCalibrationMethod,
    AbstractCalibrationPlan,
    _any_cross_alias,
    _any_pair_alias,
    _checked_extent,
    allocate_result,
    allocate_workspace,
    prepare,
    process!

export PSDGainOptimization, PSDGainOptimizationSpecification, PSDGainOptimizationInputs
export PSDGainOptimizationPlan, PSDGainOptimizationWorkspace, PSDGainOptimizationProduct

include("periodogram.jl")
include("psd_gain_optimization.jl")

end
