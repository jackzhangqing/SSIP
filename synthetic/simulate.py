"""Cole–Cole simulator and descriptors shared by the three feature models.

Refactored from the Syn_SSIP notebooks. Run this file to export a small data
set with all 16 label combinations. No PyTorch or measured inputs are needed.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import signal, stats

ROOT = Path(__file__).resolve().parent
LABELS = ("Trend", "Burst", "Spike", "White")
# Sampling frequency (Hz) and samples per excitation period.
SETTINGS = {"M3": (64, 16384), "M5": (15, 3840), "M6": (15, 960)}
PERIODS = 10
EPS = 1e-8


def rms(x):
    return np.sqrt(np.mean(x**2))


def forward(rho, ns, seconds):
    """Evaluate the original 8,000-harmonic sums on a uniform sample grid.

    The imaginary part of an inverse DFT gives the sine sum. Accumulating all
    harmonics in bins n mod ns retains the original sampled high harmonics,
    including those above Nyquist, without an 8,000 by ns temporary.
    """
    log_scale, charge, exponent, log_tau = rho
    n = np.arange(1, 8001)
    omega = n * (2 * np.pi / seconds)
    z = 10**log_scale * (1 - charge * (1 - 1 / (1 + (1j * omega * 10**log_tau)**exponent)))
    arg = n * np.pi
    c = (np.cos(7 * arg / 16) - np.cos(8 * arg / 16) + np.cos(11 * arg / 16)
         - np.cos(12 * arg / 16) + np.cos(13 * arg / 16))
    b = (2 / arg) * (1 - 2 * c + np.cos(arg))

    def sine_sum(coeff):
        folded = np.zeros(ns, dtype=complex)
        np.add.at(folded, n % ns, coeff)
        return -np.fft.ifft(folded).imag * ns

    return sine_sum(b * z), sine_sum(b)


def disturbances(rng, length):
    """Preserve the original draw order and shared random burst/spike envelope."""
    t = np.linspace(0, 1, length)
    f = 1 / (3 * rng.rand() + 0.5)
    sine = np.sin(2 * np.pi * f * (t + rng.rand() * length))
    a, b, c, d = rng.rand(4)
    poly = a * t**3 + b * t**2 + c * t + d
    decay = rng.rand()**t
    trend = sine + (poly - poly.mean()) + (decay - decay.mean())

    envelope = 2 * rng.rand(length) - 1
    edges = np.sort(rng.randint(0, length, 8)).reshape(4, 2)
    indices = np.concatenate([np.arange(left, right) for left, right in edges])
    burst = np.zeros(length)
    burst[indices] = rng.randn(len(indices)) * 0.4 * envelope[indices]

    spike = np.zeros(length)
    limit = max(1, length // 1000)
    count = rng.randint(1, limit + 1) if limit > 1 else 1
    indices = rng.randint(0, length, count)
    spike[indices] = envelope[indices] * (rng.rand() * 7 - 1)
    white = rng.rand() / 5 * (2 * rng.rand(length) - 1)
    return trend, burst, spike, white


def record(version, code, rng):
    """Generate one normalized record. Code 0 is clean, code 15 includes all labels."""
    if code not in range(16):
        raise ValueError("code must be between 0 and 15")
    fs, ns = SETTINGS[version]
    rho = np.array([1 + 3 * rng.rand(), rng.rand(), rng.rand(), -3 + 7 * rng.rand()])
    u, i = forward(rho, ns, ns / fs)
    u, i = np.tile(u, PERIODS), np.tile(i, PERIODS)
    clean = u / (rms(u) + EPS) * (0.8 + 0.4 * rng.rand())
    current = i / (rms(i) + EPS) * (0.8 + 0.4 * rng.rand())
    parts = disturbances(rng, len(u))
    amps = 0.7 + 0.6 * rng.rand(4)
    labels = np.array(list(map(int, format(code, "04b"))), dtype=np.uint8)
    noisy = clean.copy()
    for active, amp, part in zip(labels, amps, parts):
        if active:
            noisy += amp * part
    return current, clean, noisy, labels, rho


def descriptors(u, i, ns):
    """Return 8 physical and 12 statistical descriptors in training order.

    The physical descriptors use RMS-normalized traces. The statistics use
    u as passed by the caller. Training and archival replay scale u differently.
    """
    u, i = (np.asarray(x, dtype=float).ravel() for x in (u, i))
    if len(u) != len(i) or len(u) < max(ns, 256) or ns < 34 or len(u) % ns:
        raise ValueError("Expected matching arrays of complete periods")
    v = (u / (rms(u) + EPS)).reshape(-1, ns)
    a = (i / (rms(i) + EPS)).reshape(-1, ns)
    centered = v - v.mean(axis=1, keepdims=True)
    fft = np.fft.fft(centered, axis=1)[:, :ns // 2]
    amplitude = np.abs(fft) / (ns / 2)
    ratio = amplitude[:, [1, 2, 4, 8, 16]].sum(1) / (amplitude.sum(1) + EPS)
    corr = [np.corrcoef(x, y)[0, 1] for x, y in zip(v, a)]
    residual = (centered - centered.mean(0)) / (np.abs(centered).mean(0) + EPS)
    # Retain the original rule |v| > mean(v) + 3*std(v).
    outliers = (np.abs(v) > (v.mean(1) + 3 * v.std(1))[:, None]).mean(1)
    physical = [
        amplitude[:, 1].mean(), np.angle(np.mean(np.exp(1j * np.angle(fft[:, 1])))),
        ratio.mean(), np.mean(corr), np.percentile(np.sqrt((residual**2).mean(1)), 95),
        outliers.max(), v.mean(1).std(), np.abs(v).std(1).mean(),
    ]

    n = len(u)
    half = n // 2
    power = np.abs(np.fft.fft(signal.detrend(u)))**2
    p = power[1:half] / (power[1:half].sum() + EPS)
    entropy = -np.sum(p * np.log(p + EPS)) / np.log(len(p) + EPS)
    psd = power / n
    total = psd[1:half].sum() + EPS
    delta = np.abs(u - np.median(u))
    mad = np.median(delta) + EPS
    windows = np.lib.stride_tricks.sliding_window_view(u, 256)[::128]
    statistical = [
        u.std(), stats.kurtosis(u, fisher=True), stats.skew(u),
        np.corrcoef(u[:-1], u[1:])[0, 1], entropy,
        psd[1:1 + max(3, half // 20)].sum() / total,
        np.mean(delta > 5 * mad), np.abs(u).max() / (mad + u.std() + EPS),
        psd[half // 2:half].sum() / total, windows.mean(1).std(),
        np.percentile(windows.var(1), 95), np.mean(delta > 3 * mad),
    ]
    x = np.array(physical + statistical)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite descriptor, check for constant or invalid periods")
    return x


def dataset(version, per_class=1, seed=42, waveforms=False):
    """Generate records in binary label order, retaining waveforms only on request."""
    if per_class < 1:
        raise ValueError("per_class must be positive")
    fs, ns = SETTINGS[version]
    rng = np.random.RandomState(seed)
    count = 16 * per_class
    result = {
        "X": np.empty((count, 20)), "Y": np.empty((count, 4), dtype=np.uint8),
        "rho": np.empty((count, 4)), "labels": np.array(LABELS), "seed": seed,
        "model": version, "fs": fs, "samples_per_period": ns, "periods": PERIODS,
    }
    if waveforms:
        for key in ("current", "clean", "noisy"):
            result[key] = np.empty((count, ns * PERIODS))
    for j in range(count):
        i, clean, noisy, y, rho = record(version, j // per_class, rng)
        result["X"][j] = descriptors(noisy, i, ns)
        result["Y"][j] = y
        result["rho"][j] = rho
        if waveforms:
            result["current"][j], result["clean"][j], result["noisy"][j] = i, clean, noisy
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SETTINGS, default="M5")
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--waveforms", action="store_true", help="Retain all three traces per record.")
    args = parser.parse_args()
    target = ROOT / "runs" / f"{args.model}_{args.per_class}_{args.seed}_{'traces' if args.waveforms else 'features'}.npz"
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        parser.error(f"File exists: {target}. Choose a new seed or rename the old file.")
    arrays = dataset(args.model, args.per_class, args.seed, args.waveforms)
    with target.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(f"Wrote {len(arrays['Y'])} records to {target}")
