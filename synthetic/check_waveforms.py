"""Check the synthetic release or the included previews against the CSV."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from build_waveforms import FEATURES, INPUTS
from simulate import LABELS, PERIODS, ROOT, SETTINGS, descriptors

BUNDLED = ROOT / "data" / "waveforms"


def verify(folder=None):
    with (BUNDLED / "features_768.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 768 or len({r["seed"] for r in rows}) != 768:
        raise ValueError("Expected 768 distinct record seeds")
    reps = 16 if folder else 1
    for model, (fs, ns) in SETTINGS.items():
        matches = [r for r in rows if r["model"] == model]
        np.testing.assert_array_equal([int(r["label_code"]) for r in matches], np.repeat(np.arange(16), 16))
        np.testing.assert_array_equal([int(r["replicate"]) for r in matches], np.tile(np.arange(1, 17), 16))
        selected = [r for r in matches if int(r["replicate"]) <= reps]
        path = (folder or BUNDLED) / f"SSIP_{model}_{len(selected)}.mat"
        data = loadmat(path)
        n = len(selected)
        np.testing.assert_equal(data["noisy_voltage"].shape, (n, ns * PERIODS))
        np.testing.assert_equal(data["current_period"].shape, (n, ns))
        np.testing.assert_equal(data["clean_period"].shape, (n, ns))
        np.testing.assert_array_equal(data["Y"] @ [8, 4, 2, 1], np.repeat(np.arange(16), reps))
        np.testing.assert_array_equal(data["Y"].sum(0), [n // 2] * 4)
        for key, names in (("X", FEATURES), ("Y", LABELS), ("cole_cole", INPUTS)):
            np.testing.assert_array_equal(data[key], [[float(r[k]) for k in names] for r in selected])
        for key in ("label_code", "seed", "replicate"):
            np.testing.assert_array_equal(data[key].ravel(), [int(r[key]) for r in selected])
        for key, value in (("fs_hz", fs), ("samples_per_period", ns), ("periods", PERIODS)):
            np.testing.assert_equal(data[key].item(), value)
        for j, y in enumerate(data["Y"]):
            current = np.tile(data["current_period"][j], PERIODS)
            clean = np.tile(data["clean_period"][j], PERIODS)
            noisy = data["noisy_voltage"][j]
            if not np.isfinite(clean).all() or np.array_equal(clean, noisy) == bool(y.any()):
                raise ValueError(f"Invalid reference or label for {model} row {j+1}")
            x = descriptors(noisy, current, ns)
            np.testing.assert_allclose(x, data["X"][j], rtol=1e-6, atol=1e-8)
        print(f"{model} checked {n} records at {fs} Hz, {reps} per combination")
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, help="Directory containing all three SSIP_M*_256.mat files")
    verify(parser.parse_args().full)
