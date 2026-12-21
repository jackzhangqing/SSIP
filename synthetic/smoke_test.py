"""Offline CPU check, no training, no output files."""
import numpy as np
import torch

from recognizer import decide, examples, FTTransformer, RawTransformer
from simulate import PERIODS, SETTINGS, descriptors, forward
from train import partitions, youden_cutoffs


def check_protocol():
    # All 16 combinations, with positives exactly at their per-label cutoff.
    y = np.repeat(((np.arange(16)[:, None] >> [3, 2, 1, 0]) & 1), 16, axis=0)
    fit, calibration, test = partitions(y, 42, "manuscript")
    np.testing.assert_array_equal(np.sort(np.concatenate([fit, calibration, test])), np.arange(len(y)))
    for ids in (fit, calibration, test):
        assert len(np.unique(y[ids], axis=0)) == 16
    p = np.where(y, [0.3, 0.5, 0.7, 0.9], 0.1)
    t = youden_cutoffs(y[calibration], p[calibration], "manuscript")
    np.testing.assert_allclose(t, [0.3, 0.5, 0.7, 0.9])
    np.testing.assert_array_equal(decide(p[test], t), y[test])
    assert not decide(p[test], t, "archived").any()


def check_harmonics(ns, seconds):
    """Compare the memory-efficient implementation with the original direct sum."""
    rho = np.array([2.1, 0.3, 0.7, -1.2])
    u, i = forward(rho, ns, seconds)
    j = np.array([0, 1, ns // 7, ns // 2, ns - 1])
    n = np.arange(1, 8001)[:, None]
    angle = n * np.pi
    c = sum(sign * np.cos(k * angle / 16)
            for k, sign in [(7, 1), (8, -1), (11, 1), (12, -1), (13, 1)])
    b = 2 / angle * (1 - 2 * c + np.cos(angle))
    omega = 2 * angle / seconds
    z = 10**2.1 * (1 - 0.3 * (1 - 1 / (1 + (1j * omega * 10**-1.2)**0.7)))
    phase = omega * (j * seconds / ns)
    np.testing.assert_allclose(i[j], -(b * np.sin(phase)).sum(0), atol=1e-8)
    np.testing.assert_allclose(u[j], -(b * np.abs(z) * np.sin(phase + np.angle(z))).sum(0), atol=1e-6)


def main():
    torch.set_num_threads(2)
    check_protocol()
    # Shape checks only. No parameters are loaded and no predictions are reported.
    with torch.no_grad():
        assert FTTransformer().eval()(torch.zeros(2, 20)).shape == (2, 4)
        assert RawTransformer().eval()(torch.zeros(2, 64)).shape == (2, 4)
    for name, (fs, ns) in SETTINGS.items():
        check_harmonics(ns, ns / fs)
        data = examples(name)
        np.testing.assert_array_equal(data["Y"] @ [8, 4, 2, 1], np.arange(16))
        np.testing.assert_array_equal(np.tile(data["clean_period"][0], PERIODS),
                                      data["noisy_voltage"][0])
        x = np.stack([descriptors(v, np.tile(i, PERIODS), ns)
                      for v, i in zip(data["noisy_voltage"], data["current_period"])])
        np.testing.assert_allclose(x, data["X"], rtol=1e-6, atol=1e-8)
        print(name, "16 combinations, 20 descriptors verified")
    print("PASS: data split, threshold ties, two architectures and 48 synthetic waveform examples")


if __name__ == "__main__":
    main()
