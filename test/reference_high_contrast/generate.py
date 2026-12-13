"""Generate HCIPy focal-plane wavefront-control and modal contrast references.

Run with Python, NumPy, and HCIPy source revision
69ec95b372e3dc6fc16b34cde8291feeffb13cc9 on PYTHONPATH. Reference: HCIPy's
ElectricFieldConjugation tutorial. This script independently defines a
deterministic small optical experiment, with a periodic sampled square pupil
and explicit modes and aberrations. The Julia tests consume the TOML only.
"""

import json
from pathlib import Path

import hcipy as hp
import numpy as np


def arrays(out, name, values):
    values = np.asarray(values)
    if np.iscomplexobj(values):
        arrays(out, name + "_real", values.real)
        arrays(out, name + "_imag", values.imag)
    else:
        print(f"{name} = {json.dumps(values.tolist(), allow_nan=False)}", file=out)


def wavefront_control(out):
    print("[wavefront_control]", file=out)
    n = 12
    diameter = 1.6e-3
    wavelength = 650e-9
    distance = diameter**2 / (16 * wavelength)
    pupil = hp.make_pupil_grid(n, diameter)
    aperture = hp.Field(np.ones(pupil.size), pupil)
    cosine = hp.Field(np.cos(4 * np.pi * pupil.x / diameter), pupil)
    sine = hp.Field(np.sin(4 * np.pi * pupil.x / diameter), pupil)
    basis = hp.ModeBasis([cosine, sine])
    first_dm, second_dm = hp.DeformableMirror(basis), hp.DeformableMirror(basis)
    coronagraph = hp.PerfectCoronagraph(aperture, order=2)
    drift = hp.FresnelPropagator(pupil, distance, num_oversampling=1, zero_padding=1)
    sampling = wavelength / diameter
    focal = hp.make_uniform_grid([n, n], n * sampling, has_center=True)
    focus = hp.FraunhoferPropagator(pupil, focal, focal_length=1.)
    dark = np.flatnonzero(
        np.isclose(focal.y, 0) & np.isclose(np.abs(focal.x), 2 * sampling, rtol=1e-12, atol=0)
    )
    companion_position = np.argmin((focal.x - 3 * sampling)**2 + focal.y**2)
    peak = focus(hp.Wavefront(aperture, wavelength)).intensity.max()

    def field(command_nm, aberrated=True, companion=False, coronagraphic=True, relay=drift):
        first_dm.actuators, second_dm.actuators = command_nm[:2] * 1e-9, command_nm[2:] * 1e-9
        entrance = aperture
        if aberrated:
            entrance = entrance * (1 + .008 * cosine + .004 * sine)
            entrance = entrance * np.exp(1j * (.011 * cosine - .006 * sine))
        if companion:
            entrance = entrance * np.exp(2j * np.pi * 3 * pupil.x / diameter)
        wavefront = hp.Wavefront(entrance, wavelength)
        after_dms = relay.backward(second_dm(relay.forward(first_dm(wavefront))))
        image = focus(coronagraph(after_dms) if coronagraphic else after_dms)
        return image.electric_field / np.sqrt(peak)

    def throughput(command_nm):
        image = field(command_nm, companion=True)
        ref = field(np.zeros(4), aberrated=False, companion=True, coronagraphic=False)
        return abs(image[companion_position] / ref[companion_position])**2

    rcond, gain = .01, .85
    actuator_step_nm = .003
    pokes = np.eye(4) * actuator_step_nm
    response = np.column_stack([
        (field(poke, aberrated=False)[dark] - field(-poke, aberrated=False)[dark]) /
        (2 * actuator_step_nm) for poke in pokes
    ])
    operator = np.vstack((response.real, response.imag))
    inverse = hp.inverse_tikhonov(operator, rcond=rcond)
    beta = (rcond * np.linalg.norm(operator, 2))**2
    command = np.zeros(4)
    fields, contrasts, commands, throughputs = [], [], [command.copy()], []
    for iteration in range(5):
        electric_field = field(command)[dark]
        fields.append(electric_field)
        contrasts.append(np.mean(abs(electric_field)**2))
        throughputs.append(throughput(command))
        if iteration < 4:
            command -= gain * (inverse @ np.r_[electric_field.real, electric_field.imag])
            commands.append(command.copy())

    # Repeat on the same physical plant with one mirror controlled and with
    # a 15% separation error in the two-mirror response model.
    model_drift = hp.FresnelPropagator(
        pupil, 1.15 * distance, num_oversampling=1, zero_padding=1
    )
    mismatch = np.column_stack([
        (field(poke, aberrated=False, relay=model_drift)[dark] -
         field(-poke, aberrated=False, relay=model_drift)[dark]) /
        (2 * actuator_step_nm) for poke in pokes
    ])

    def control_case(control_response):
        real_design = np.vstack((control_response.real, control_response.imag))
        inverse = hp.inverse_tikhonov(real_design, rcond=rcond)
        offset = np.zeros(4)
        contrast_history = []
        sample_history = []
        demand_history = [offset.copy()]
        for iteration in range(5):
            electric_field = field(offset)[dark]
            sample_history.append(electric_field)
            contrast_history.append(np.mean(abs(electric_field)**2))
            if iteration < 4:
                correction = inverse @ np.r_[electric_field.real, electric_field.imag]
                offset[:len(correction)] -= gain * correction
                demand_history.append(offset.copy())
        regularization = (rcond * np.linalg.norm(real_design, 2))**2
        return regularization, contrast_history, sample_history, demand_history

    _, one_dm_contrast, _, _ = control_case(response[:, :2])
    mismatch_beta, mismatch_contrast, mismatch_fields, mismatch_commands = control_case(mismatch)

    # With asymmetric realized commands and measured nonlinear images, fit
    # the quadratures using the modeled complex response to each actual poke.
    plus_nm = np.array([[.3, 0., 0., 0.], [0., 0., -.25, 0.], [0., -.3, 0., .3]])
    minus_nm = -.86 * plus_nm
    plus, minus = response @ plus_nm.T, response @ minus_nm.T
    background = .0002
    measured_plus = np.column_stack([abs(field(poke)[dark])**2 for poke in plus_nm]) + background
    measured_minus = np.column_stack([abs(field(poke)[dark])**2 for poke in minus_nm]) + background
    fit = np.zeros(len(dark), dtype=complex)
    for sample in range(len(dark)):
        offsets = plus[sample] - minus[sample]
        design = 2 * np.column_stack((offsets.real, offsets.imag))
        rhs = measured_plus[sample] - measured_minus[sample] - (
            abs(plus[sample])**2 - abs(minus[sample])**2
        )
        fit[sample] = np.linalg.lstsq(design, rhs, rcond=None)[0] @ np.array([1, 1j])

    print(f"pupil_samples = {n}", file=out)
    print(f"diameter_m = {diameter}", file=out)
    print(f"wavelength_m = {wavelength}", file=out)
    print(f"mirror_separation_m = {distance}", file=out)
    print(f"push_pull_step_nm = {actuator_step_nm}", file=out)
    print(f"beta = {beta}", file=out)
    print(f"gain = {gain}", file=out)
    print(f"incoherent_intensity = {background}", file=out)
    arrays(out, "weights", np.ones(len(dark)))
    arrays(out, "field_response", response)
    arrays(out, "nonlinear_fields", fields)
    arrays(out, "commands_nm", commands)
    arrays(out, "mean_contrast", contrasts)
    arrays(out, "one_dm_contrast", one_dm_contrast)
    print(f"mismatch_beta = {mismatch_beta}", file=out)
    arrays(out, "mismatch_response", mismatch)
    arrays(out, "mismatch_contrast", mismatch_contrast)
    arrays(out, "mismatch_fields", mismatch_fields)
    arrays(out, "mismatch_commands_nm", mismatch_commands)
    arrays(out, "companion_peak_throughput", throughputs)
    arrays(out, "probe_field_plus", plus)
    arrays(out, "probe_field_minus", minus)
    arrays(out, "measured_plus", measured_plus)
    arrays(out, "measured_minus", measured_minus)
    arrays(out, "pairwise_fit", fit)


def contrast_budget(out):
    print("[contrast_budget]", file=out)
    n = 12
    diameter = 1.6e-3
    wavelengths = np.array([625e-9, 675e-9])
    spectral_weights = np.array([.45, .55])
    pupil = hp.make_pupil_grid(n, diameter)
    aperture = hp.Field(np.ones(pupil.size), pupil)
    coronagraph = hp.PerfectCoronagraph(aperture, order=2)
    q = np.array([[1, 0], [0, 1], [2, 1], [-2, -1], [1, -2], [-1, 2]])
    basis = []
    for cy in [-diameter / 4, diameter / 4]:
        for cx in [-diameter / 4, diameter / 4]:
            local_x = (pupil.x - cx) / (diameter / 4)
            local_y = (pupil.y - cy) / (diameter / 4)
            mask = (abs(local_x) < 1) & (abs(local_y) < 1)
            basis.extend([mask.astype(float), mask * local_x, mask * local_y])
    modes = hp.ModeBasis([hp.Field(mode, pupil) for mode in basis])
    basis = np.array(basis).T
    count = basis.shape[1]
    root = np.eye(count) + .22 * np.roll(np.eye(count), 1, axis=1)
    model = root @ root.T
    phase_variance = np.einsum("pi,ij,pj->p", basis, model, basis).mean()
    # Normalize by the pupil-average RMS phase at the shortest wavelength.
    radians_to_opd = wavelengths.min() / (2 * np.pi * np.sqrt(phase_variance))
    opd_rms_scale = .03 * radians_to_opd
    cov = model * opd_rms_scale**2
    diagonal_cov = np.diag(cov)
    spatial_weights = np.array([.25, .15, .2, .2, .15, .05])
    fields, responses, weights, means, diagonal_means = [], [], [], [], []
    pastis = np.zeros((count, count))
    for wavelength, spectral_weight in zip(wavelengths, spectral_weights):
        sampling = wavelength / diameter
        focal = hp.make_uniform_grid([n, n], n * sampling, has_center=True)
        focus = hp.FraunhoferPropagator(pupil, focal, focal_length=1.)
        indices = [np.argmin((focal.x - x * sampling)**2 + (focal.y - y * sampling)**2)
                   for x, y in q]
        peak = focus(hp.Wavefront(aperture, wavelength)).intensity.max()
        lin = hp.linearize_optical_system(
            lambda wf: focus(coronagraph(wf)), aperture, modes, wavelength, mode_type="opd"
        )
        fields.extend(lin.static_field[indices] / np.sqrt(peak))
        responses.extend(lin.field_response.transformation_matrix[indices] / np.sqrt(peak))
        means.extend(lin.intensity_from_covariance(cov)[indices] / peak)
        diagonal_means.extend(lin.intensity_from_covariance(diagonal_cov)[indices] / peak)
        weight = spectral_weight * spatial_weights
        weights.extend(weight)
        all_weights = np.zeros(focal.size)
        all_weights[indices] = weight / peak
        pastis += lin.pastis_matrix(all_weights)

    # Independent nonlinear Fraunhofer sums after removing the pupil mean.
    # Normalize by the unocculted diffraction peak in each channel.
    rng = np.random.default_rng(516722)
    size = 32768
    normal_modes = rng.standard_normal((size, count)) @ root.T
    summed_phase = normal_modes @ basis.T
    direct = np.exp(-2j*np.pi*(np.outer(pupil.x, q[:, 0]) + np.outer(pupil.y, q[:, 1])) /
                    diameter) / pupil.size
    def exact_intensity(radians):
        total = np.zeros(size)
        for wavelength, spectral_weight in zip(wavelengths, spectral_weights):
            optical_field = np.exp(2j * np.pi * radians * radians_to_opd / wavelength * summed_phase)
            optical_field -= optical_field.mean(axis=1, keepdims=True)
            total += spectral_weight * (abs(optical_field @ direct)**2 @ spatial_weights)
        return total.mean(), total.std(ddof=1) / np.sqrt(size)
    amplitudes = np.array([.01, .03, .10, .30, .60])
    mc = np.array([exact_intensity(amplitude) for amplitude in amplitudes])
    print(f"ensemble_count = {size}", file=out)
    print("seed = 516722", file=out)
    arrays(out, "wavelengths_m", wavelengths)
    arrays(out, "rms_phase_radians", amplitudes)
    arrays(out, "weights", weights)
    arrays(out, "reference", fields)
    arrays(out, "response", responses)
    arrays(out, "covariance", cov)
    arrays(out, "expected_intensity", means)
    arrays(out, "expected_diagonal_intensity", diagonal_means)
    arrays(out, "pastis_matrix", pastis)
    arrays(out, "monte_carlo_mean", mc[:, 0])
    arrays(out, "monte_carlo_standard_error", mc[:, 1])


def main():
    path = Path(__file__).with_name("hcipy.toml")
    with path.open("w") as out:
        print("# HCIPy revision 69ec95b372e3dc6fc16b34cde8291feeffb13cc9.", file=out)
        print("# Reproduce with generate.py. Matrices are stored as rows.", file=out)
        wavefront_control(out)
        contrast_budget(out)


if __name__ == "__main__":
    main()
