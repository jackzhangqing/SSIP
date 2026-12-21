"""Generate the balanced SSIP waveform examples for MATLAB and Python.

Each record has an independent, deterministic random seed. One row is one
current/voltage pair. Only the exactly periodic references use compact storage.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from simulate import LABELS, PERIODS, ROOT, SETTINGS, descriptors, record

REPEATS = 16
FEATURES = (
    "fundamental_amplitude", "fundamental_phase_rad", "harmonic_ratio",
    "mean_current_voltage_r", "period_residual_p95", "max_outlier_fraction",
    "period_mean_sd", "mean_absolute_voltage_sd", "voltage_sd",
    "excess_kurtosis", "skewness", "lag1_r", "spectral_entropy",
    "low_frequency_fraction", "fraction_over_5mad", "peak_ratio",
    "high_frequency_fraction", "window_mean_sd", "window_variance_p95",
    "fraction_over_3mad",
)
INPUTS = ("log10_scale", "chargeability", "exponent", "log10_tau_s")
META = ("model", "label_code", "replicate", "seed", "fs_hz", "samples_per_period", "periods")


def build(version, reps):
    fs, n = SETTINGS[version]
    count = reps * 16
    data = {
        "model": version, "fs_hz": fs, "samples_per_period": n, "periods": PERIODS,
        "label_names": np.array(LABELS), "feature_names": np.array(FEATURES),
        "parameter_names": np.array(INPUTS),
        "label_code": np.repeat(np.arange(16, dtype=np.uint8), reps)[:, None],
        "replicate": np.tile(np.arange(1, reps+1, dtype=np.uint8), 16)[:, None],
        "seed": np.empty((count, 1), dtype=np.uint32),
        "X": np.empty((count, 20)), "Y": np.empty((count, 4), dtype=np.uint8),
        "cole_cole": np.empty((count, 4)),
        "current_period": np.empty((count, n), dtype=np.float32),
        "clean_period": np.empty((count, n), dtype=np.float32),
        "noisy_voltage": np.empty((count, n * PERIODS), dtype=np.float32),
    }
    for j in range(count):
        code, rep = divmod(j, reps)
        seed = 7300000 + int(version[1:]) * 10000 + code * 100 + rep
        i, clean, noisy, y, rho = record(version, code, np.random.RandomState(seed))
        data["seed"][j] = seed
        data["Y"][j] = y
        data["cole_cole"][j] = rho
        data["noisy_voltage"][j] = noisy
        data["clean_period"][j] = clean[:n]
        data["current_period"][j] = i[:n]
        if not np.array_equal(i, np.tile(i[:n], PERIODS)) or not np.array_equal(clean, np.tile(clean[:n], PERIODS)):
            raise ValueError("A reference waveform is not periodic")
        # Compute the features from the exact single-precision values distributed.
        data["X"][j] = descriptors(data["noisy_voltage"][j], np.tile(data["current_period"][j], PERIODS), n)
    return data


def select(data, step):
    return {k: v[::step] if isinstance(v, np.ndarray) and v.ndim == 2 else v
            for k, v in data.items()}


def write_mat(filename, data):
    # A fixed description replaces the date in the MAT v5 text header.
    with filename.open("xb") as fp:
        savemat(fp, data, do_compression=True, oned_as="row")
        fp.seek(0)
        fp.write(b"MATLAB 5.0 MAT-file, SSIP synthetic waveform examples, v1.0.0".ljust(116))
    restored = loadmat(filename)
    for k, v in data.items():
        if isinstance(v, np.ndarray) and v.ndim == 2:
            np.testing.assert_array_equal(v, restored[k])
    print(filename.name, filename.stat().st_size, "bytes", flush=True)


def rows(data):
    for j in range(len(data["Y"])):
        yield [data["model"], int(data["label_code"][j, 0]), int(data["replicate"][j, 0]),
               int(data["seed"][j, 0]), data["fs_hz"], data["samples_per_period"], data["periods"],
               *data["Y"][j], *data["cole_cole"][j], *data["X"][j]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "waveforms-v1")
    parser.add_argument("--preview", action="store_true", help="Only one record per combination and configuration")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose an empty output folder to avoid overwriting data.")
    table = []
    reps = 1 if args.preview else REPEATS
    for version in SETTINGS:
        data = build(version, reps)
        table.extend(rows(data))
        write_mat(output / f"SSIP_{version}_16.mat", select(data, reps))
        if not args.preview:
            write_mat(output / f"SSIP_{version}_256.mat", data)
        del data
    with (output / f"features_{len(table)}.csv").open("x", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(META + LABELS + INPUTS + FEATURES)
        w.writerows(table)
    with (output / "SHA256SUMS.txt").open("x", encoding="utf-8", newline="\n") as fp:
        for f in sorted(output.iterdir()):
            if f.suffix in (".csv", ".mat"):
                fp.write(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n")
    print("Total records:", len(table))


if __name__ == "__main__":
    main()
