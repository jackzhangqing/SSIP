# Synthetic SSIP records and multilabel recognition

This directory packages the `Syn_SSIP` experiments. The simulator combines a periodic coded current, a Cole–Cole voltage response and four independently selectable disturbances. The feature-token Transformer maps 20 descriptors to four sigmoid scores in the order **Trend, Burst, Spike, White**. These names denote baseline drift, transient bursts, impulsive spikes and broadband random noise.

## Run the CPU check

From the repository root, run the following commands inside a Python environment.

```bash
cd synthetic
python -m pip install -r requirements.txt
python smoke_test.py
```

The check compares the simulator with a direct harmonic sum, recomputes all 20 descriptors for 48 synthetic records, verifies model dimensions and checks split membership and threshold ties. It runs offline after installation. The [archived standardization arrays and training-loss CSVs](models/) are for reference only. Each new run estimates its own scaler. Tested with Python 3.8.19, NumPy 1.24.4, SciPy 1.10.1, PyTorch 2.3.0 and scikit-learn 1.3.2.

## Inspect or generate data

All examples are simulated. The [MAT previews](data/waveforms/) contain one record per label combination for each configuration. The files `SSIP_M3_16.mat`, `SSIP_M5_16.mat` and `SSIP_M6_16.mat` each contain 16 records. These new examples have their own seeds. The original training arrays were generated in memory and were absent from the source folder.

```python
import numpy as np
from recognizer import examples

data = examples("M5")
print(data["label_names"], data["Y"][5])  # 0101 gives Burst and White
print(data["X"][5])
current = np.tile(data["current_period"][5], data["periods"].item())
clean = np.tile(data["clean_period"][5], data["periods"].item())
noisy = data["noisy_voltage"][5]
```

Use `python build_waveforms.py --preview` to rebuild these examples in an empty output folder. Omit `--preview` to generate the full **768-record collection** with 16 replicates per combination and configuration. The previews are subsets of those 768 records. The [MAT generator](build_waveforms.py) stores one period for each repeating reference, all ten periods for the noisy voltage and the descriptors calculated from those single-precision traces.

To generate a separate NumPy data set with a chosen seed, use [simulate.py](simulate.py). A file with the same name is never overwritten. Use small batches with `--waveforms`, which holds three full traces per record in memory.

```bash
python simulate.py --model M6 --seed 31415 --per-class 1 --waveforms
python simulate.py --model M5 --seed 7 --per-class 4
```

Each compressed NumPy file under `runs/` includes the following arrays.

| Key | Meaning |
| --- | --- |
| `X`, `Y` | Unstandardized descriptors (N × 20) and binary labels (N × 4), ordered from 0000 to 1111 |
| `rho` | Cole–Cole inputs in notebook order, log10 of zero-frequency impedance in ohms, intrinsic chargeability, exponent and log10 of relaxation time in seconds |
| `labels`, `model`, `seed` | Column names, sampling configuration and random seed |
| `fs`, `samples_per_period`, `periods` | Sampling frequency in Hz, period length in samples and number of periods (10) |
| `current`, `clean`, `noisy` | Optional normalized current and voltage records before and after contamination, one row per record |

The Python modules consolidate code shared by the notebooks. The forward model uses the same 8,000 harmonics, folding their coefficients into discrete Fourier bins to reduce memory. The synthetic voltage is RMS-scaled and augmented before adding disturbances. Physical descriptors use normalized periods. Statistical descriptors use the supplied voltage trace.

## Explore the examples

| Configuration | Sample rate | Period | Notebook |
| --- | ---: | ---: | --- |
| M3 | 64 Hz | 256 s | [64 Hz descriptors](notebooks/main_fs64Hz.ipynb) |
| M5 | 15 Hz | 256 s | [15 Hz descriptors](notebooks/main_fs15Hz.ipynb) |
| M6 | 15 Hz | 64 s | [Short-period descriptors](notebooks/main_fs15Hz_Short.ipynb) |
| M4 | 15 Hz | 256 s | [Experimental raw-voltage architecture](notebooks/main.ipynb) |

The notebooks inspect the synthetic records without training by default. M3 and M5 share the 256 s period in Table 1. M3 reconstructs the 64 Hz setting from the experiment notes using the shared feature model. M6 is a short-period extension. M4 illustrates an experimental raw-voltage architecture, separate from the feature model in Figure 4.

## Optional local training

Run these commands from `synthetic/`. Each generates 256 new simulations and trains for one epoch on a CPU. Both are workflow checks.

```sh
python train.py --model M3 --per-class 16 --epochs 1 --device cpu
python train.py --model M5 --protocol archived --per-class 16 --epochs 1 --device cpu
```

| Setting | Default (`manuscript`) | `archived` |
| --- | --- | --- |
| Sampling configurations | M3, M5, M6 | M5, M6 |
| Training objective | Mean binary cross-entropy over all records and labels | Positive terms weighted by 1, 1.2, 4 and 3 |
| Records | Approximately 70% training, 15% calibration, 15% test, stratified by the 16 combinations | 70% training and 30% calibration |
| Decision | Score ≥ label cutoff | Score > label cutoff |
| Reported performance | Separate test set | Calibration set only |

The default loss and decision rule implement the manuscript equations. The three-way split is a repository choice to keep cutoff selection separate from evaluation. Both modes fit the feature scaler on training records only. Calibration maximizes Youden's J using the ROC convention of scores at or above the cutoff. The archived M5/M6 notebooks then applied a strict greater-than rule. Scores equal to the cutoff therefore change labels in that mode and the resulting J can be lower. The script prints label-wise accuracies and Hamming loss as fractions.

With no size overrides, [train.py](train.py) generates 1,600 records per combination (25,600 total) using seed 42. The optimizer is Adam with learning rate 0.001 and batch size 512. M3 and M5 default to 600 epochs, M6 to 1,000. These settings describe the public implementation. The released 768 examples are separate from the data generated by training.

Each local run writes to a new directory in `runs/`. The calibration file records the protocol, seed, configuration, training and calibration indices, thresholds, scores and labels. The default also saves `test.npz` with test indices, scores and labels. Indices refer to whole records in the generated array. No weights are bundled with the current source tree.

To score examples with your own completed run, specify its directory explicitly. Use a trusted run from the matching sampling configuration. The loader uses `weights.pth`, `mu.npy`, `sd.npy` and `calibration.npz` from that directory.

```python
from recognizer import examples, predict_labels, scores

run = input("Path to your completed M3 run: ")
x = examples("M3")["X"]
p = scores("M3", x, run_dir=run)
flags = predict_labels("M3", x, run_dir=run)
print(p.shape)  # (16, 4)
print(flags[6].astype(int))
```

The columns are Trend, Burst, Spike and White. The prediction helper uses the cutoffs and decision rule saved for the run. The [methods guide](../docs/methods.md) describes the MATLAB interface and per-period response estimates.
