"""Per-period SSIP responses. Run python synthetic/responses.py for the M3 demo."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def _wrap(angle):
    """Wrap radians to (-pi, pi], including the positive endpoint."""
    return np.pi - np.remainder(np.pi - angle, 2 * np.pi)


def _harmonics(x):
    # Subtract an offset first so constant rows become exactly zero.
    centered = x - x[:, :1]
    centered -= centered.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=1)
    band = spectrum[:, 1:17]
    # Use the full AC spectrum as the scale, even if all 16 bins are empty.
    peak = np.abs(spectrum[:, 1:]).max(axis=1, keepdims=True)
    if np.any(np.abs(band) <= 8 * np.finfo(float).eps * peak):
        raise ValueError("A required harmonic is missing. Its phase is undefined.")
    return band


def estimate_responses(current, voltage, fs_hz):
    """Estimate responses for matching arrays of shape (valid periods, samples).

    Each row must contain one complete, synchronized excitation period.
    A missing harmonic in either signal raises ValueError.
    Returns center_hz (4,) and five arrays of shape (periods, 4).
    mean_abs_z and phase_rad describe harmonic groups 1-4, 5-8, 9-12, 13-16.
    relative_mrad and eta_a_percent use pairs (1,2), (2,3), (3,4), (1,4).
    eta_valid marks the signed S54 conversion branch, |C/1000| < pi/2,
    excluding a numerical margin of sqrt(float64 epsilon) radians at each pole.
    Other entries retain relative_mrad but have NaN for eta_a_percent.
    For normalized inputs mean_abs_z is dimensionless. No geometry factor,
    aggregation across periods or inversion is applied.
    """
    i, u = (np.asarray(x, dtype=float) for x in (current, voltage))
    if i.ndim != 2 or i.shape != u.shape or not len(i) or i.shape[1] < 33:
        raise ValueError("Expected matching period matrices with at least 33 samples per row")
    if not (np.isfinite(i).all() and np.isfinite(u).all() and np.isfinite(fs_hz) and fs_hz > 0):
        raise ValueError("Supply finite periods and a positive sampling rate in Hz")

    period_s = i.shape[1] / fs_hz
    centers = np.arange(1, 17).reshape(4, 4).mean(axis=1) / period_s
    z = (_harmonics(u) / _harmonics(i)).reshape(len(i), 4, 4)
    phase = np.angle(z)
    first = phase[:, :, :1]
    grouped = (first + _wrap(phase - first)).mean(axis=2)

    low, high = [0, 1, 2, 0], [1, 2, 3, 3]
    ratio = centers[high] / centers[low]
    phi_h = grouped[:, high]
    phi_l = phi_h + _wrap(grouped[:, low] - phi_h)
    relative = _wrap((phi_h - ratio * phi_l) / (ratio - 1))
    valid = np.abs(relative) < np.pi / 2 - np.sqrt(np.finfo(float).eps)
    eta = np.full_like(relative, np.nan)
    eta[valid] = 100 * np.tan(relative[valid])
    return dict(center_hz=centers, mean_abs_z=np.abs(z).mean(axis=2),
                phase_rad=grouped, relative_mrad=1000 * relative,
                eta_a_percent=eta, eta_valid=valid)


def _self_check():
    # A linear phase ramp cancels in the paired response. The third row
    # crosses the branch cut both within group 1 and between groups 1 and 2.
    pole = np.pi / 2
    offsets = np.array([0.01, -0.01, np.pi - 0.0035, pole, -pole, pole - 1e-10])[:, None]
    k = np.arange(1, 17)
    spectrum = np.zeros((len(offsets), 33), dtype=complex)
    spectrum[:, 1:17] = k * np.exp(1j * (offsets + 0.001 * k))
    current = np.zeros((len(offsets), 64))
    current[:, 0] = 1
    result = estimate_responses(current + 3, np.fft.irfft(spectrum) - 2, 32)
    means = np.array([2.5, 6.5, 10.5, 14.5])
    np.testing.assert_allclose(result["center_hz"], means / 2)
    np.testing.assert_allclose(result["mean_abs_z"], np.tile(means, (len(offsets), 1)))
    aligned = offsets + 0.001 * means
    aligned[2, 1:] -= 2 * np.pi
    np.testing.assert_allclose(result["phase_rad"], aligned)
    expected = -np.repeat(offsets, 4, axis=1)
    np.testing.assert_allclose(result["relative_mrad"], 1000 * expected)
    np.testing.assert_array_equal(result["eta_valid"][:2], True)
    np.testing.assert_array_equal(result["eta_valid"][2:], False)
    np.testing.assert_allclose(result["eta_a_percent"][:2], 100 * np.tan(expected[:2]))
    np.testing.assert_array_equal(np.isnan(result["eta_a_percent"][2:]), True)
    np.testing.assert_allclose(_wrap(np.array([-np.pi, np.pi])), np.pi)
    dc = np.full((1, 257), 0.1)
    np.testing.assert_raises(ValueError, estimate_responses, dc, dc, 32)
    spectrum[0, 4] = 0
    np.testing.assert_raises(ValueError, estimate_responses, current, np.fft.irfft(spectrum), 32)


if __name__ == "__main__":
    _self_check()
    data = loadmat(Path(__file__).parent / "data" / "waveforms" / "SSIP_M3_16.mat")
    fs = data["fs_hz"].item()
    periods = data["periods"].item()
    ns = data["samples_per_period"].item()
    row = data["label_code"].ravel().tolist().index(0b1011)
    current = np.tile(data["current_period"][row], (periods, 1))
    clean = np.tile(data["clean_period"][row], (periods, 1))
    noisy = data["noisy_voltage"][row].reshape(periods, ns)
    print(f"M3 synthetic example 1011, {ns / fs:g} s per period. Showing period 1 of {periods}.")
    for name, voltage in (("Clean", clean), ("Perturbed", noisy)):
        result = estimate_responses(current, voltage, fs)
        print(name, "group centers (Hz):", result["center_hz"])
        print("Mean |Z| (dimensionless):", result["mean_abs_z"][0])
        print("Relative phase (mrad):", result["relative_mrad"][0])
        print("S54 conversion (%):", result["eta_a_percent"][0])
