# Manuscript and code

*Improving Polarizability Imaging Through Adaptive Interference Suppression in Spread-Spectrum Induced Polarization Surveys*

This consolidated reference implementation uses synthetic data throughout. It reconstructs the methods from the manuscript and experimental notebooks. New training runs and numerical checks do not replace the historical study results. Start with the [three downloadable waveform sets](../synthetic/data/waveforms/README.md) or the 48 records included in the repository.

| Manuscript topic | Code | What can be checked |
| --- | --- | --- |
| Section 2.2, Table 1 and Figure 2 | [Simulator](../synthetic/simulate.py) and [release generator](../synthetic/build_waveforms.py) | Coded current, Cole–Cole voltage, normalization, four disturbances and 16 combinations |
| Section 2.3, Figures 3–4 | [Descriptors](../synthetic/simulate.py) and [feature-token Transformer](../synthetic/recognizer.py) | Twenty features per record, four sigmoid scores and independent label decisions |
| Section 2.3, training and evaluation | [Training script](../synthetic/train.py) and [protocols](../synthetic/README.md#optional-local-training) | Loss, calibration thresholds, label-wise accuracy and Hamming loss on new simulations |
| Section 2.4, Figures 5–8 | [Selective processing](../matlab/apply_ssip_labels.m) and [worked example](../matlab/demo_selective_ssip.m) | Bypass, single corrections and combined corrections on synchronized signals |
| Section 2.5 | [Response estimates](../synthetic/responses.py) | Grouped harmonic magnitudes, phase, relative phase and the signed apparent polarizability conversion |

## Which samples to use

The synthetic period in Table 1 is 256 s. The M3 and M5 configurations use that period at 64 and 15 Hz, respectively. The experimental notes for M3 match the four Transformer accuracies in Figure 10. The M3 entry point reconstructs this configuration using the shared feature model. M6 is a supplementary 64 s example. The field acquisition described in Section 2.1 used a different period of 128 s at 15 Hz (1,920 samples).

The [released examples](synthesis.md) have new seeds. Each row has its own clean response. Figure 3 instead illustrates changes across periods when several disturbances are applied separately to a common reference. The release stores features aggregated over each complete record. The original evaluation split, per-record predictions and XGBoost and multilayer perceptron training runs are unavailable. The example scores cannot establish the numerical results in Figures 9–10.

## From a waveform to four decisions

The eight physical features summarize the fundamental amplitude and phase, the amplitude fraction at harmonics 1, 2, 4, 8 and 16, current–voltage correlation, relative RMS deviation, outliers and two measures of period variability. The reference waveform is the sample-wise mean of the aligned, individually centered voltage periods. The twelve statistical features use the supplied voltage trace and include dispersion, kurtosis, outlier fractions and spectral entropy. The [feature names](../synthetic/build_waveforms.py) follow the order used by the network.

Each scalar passes through a shared linear layer. Learned position vectors identify the features. A classification token and the 20 feature tokens enter four encoder layers with four heads, embedding width 64 and feed-forward width 128. The encoder and prediction head use dropout rates of 0.1 and 0.3. The head maps the classification token to four logits through two linear layers with a GELU activation.

The default training script minimizes mean binary cross-entropy. Each threshold maximizes the difference between true and false positive rates on calibration records. A score equal to the threshold receives the label. Cutoffs belong to a particular training run and calibration set. They should not be copied from a schematic or a field illustration. The [training guide](../synthetic/README.md#optional-local-training) explains the separate archived settings.

Two feature definitions matter when interpreting the CSV. `fundamental_phase_rad` is a circular mean of voltage phases. In contrast, the phase used for response estimation comes from the voltage-to-current ratio. The archived `max_outlier_fraction` counts samples satisfying $|v|>\operatorname{mean}(v)+3\operatorname{std}(v)$ within each RMS-scaled period and takes the largest fraction across periods. A baseline shift can affect this feature, so it cannot be interpreted as the fraction of injected spikes.

## From decisions to corrections

The four flags are ordered **Trend, Burst, Spike, White**. In MATLAB, run `addpath('matlab')` and `selection = demo_selective_ssip()` from the repository root. This demonstration uses known labels to check the processing logic. With no active flags, current and voltage pass through unchanged. For the mixed example `[0 1 1 0]`, the selector retains periods 2–7 and 10, then combines them with a Hampel estimator.

For a model-driven example, first complete the [short M3 run](../README.md#train-a-model-locally). From the repository root, run the following in Python. The code writes a new MAT file inside the ignored local run directory.

```python
import sys
from pathlib import Path
import numpy as np
from scipy.io import savemat

sys.path.insert(0, str(Path("synthetic").resolve()))
from recognizer import examples, predict_labels

run = Path(input("M3 run directory: ")).resolve()
data = examples("M3")
row = 6  # Zero-based index of the mixed example
flags = predict_labels("M3", data["X"][[row]], run_dir=run)
trace = dict(current=np.tile(data["current_period"][row], data["periods"].item()),
             voltage=data["noisy_voltage"][row], flags=flags.astype("uint8"),
             ns=data["samples_per_period"])
with (run / "example.mat").open("xb") as stream:
    savemat(stream, trace)
print(run / "example.mat")
```

In MATLAB, enter the printed file path when prompted. A short test run may predict different flags from the known labels.

```matlab
addpath('matlab')
record = load(input('Path to example.mat: ', 's'));
out = apply_ssip_labels(record.current, record.voltage, record.ns, record.flags);
disp(out.labels)
disp(find(out.keep))
```

The example applies only selected operations in the following order. Hampel estimation comes last because it reduces multiple periods to one. This order is an implementation choice for the example. The historical field processing order cannot be verified from the available logs.

| Flag | Operation and implementation details |
| --- | --- |
| Trend | [Modified EMD](../matlab/modified_emd/README.md) uses one envelope subtraction by default, up to 20 segments and quadratic edge fits. The separate square-wave demo repeats the subtraction three times. |
| Burst | [Signed Pearson correlation](../matlab/waveform_matching/README.md) removes the same periods from both traces when the correlation is at or below the robust cutoff, including short records. |
| White | [Singular-value shrinkage](../matlab/pca_wavelet/README.md) subtracts the smallest singular value. The MATLAB matrix stores periods in columns, equivalent to transposing the manuscript matrix. Wavelet comparisons are optional. |
| Spike | [Hampel estimation](../matlab/robust_estimation/README.md) uses aligned samples with breakpoints 1.2, 3.5 and 8.0. The output current is the mean of the retained current periods. |

The [MATLAB checks](../matlab/check_ssip_methods.m) cover a short record with reversed polarity in one period, a known linear drift, a matrix with known singular values and all 48 previews. They test numerical behavior under specified inputs. The current routines cover the full period when selecting extrema, apply the correlation cutoff even below five periods and check convergence of the Hampel equation directly. These implementation details differ from the earlier experimental routines.

## From phase to apparent polarizability

Run `python synthetic/responses.py` from the repository root. The script compares clean and perturbed M3 signals period by period. It computes voltage divided by current in the frequency domain for harmonics 1–16, then aligns phases within four consecutive groups of four harmonics. For relative phase, F1–F4 correspond to pairs (1, 2), (2, 3), (3, 4) and (1, 4). Center frequencies depend on the actual period length.

With $r=\nu_H/\nu_L$, the relative phase in milliradians and the apparent polarizability convention described for S54 are

$$
C=10^3\mathcal{W}\!\left(\frac{\Phi_H-r\Phi_L^*}{r-1}\right),
\qquad
\eta_a\,(\%)=100\tan(C/1000).
$$

The lower phase is aligned to the higher phase branch, and $\mathcal{W}$ wraps radians to $(-\pi,\pi]$. The signed conversion applies on the principal tangent branch. As a numerical safeguard, the example retains the phase but returns `eta_valid=False` and `eta_a_percent=NaN` at or beyond the poles, including a margin of approximately 1.5 × 10⁻⁸ rad. This guard is specific to the example. Inputs missing any required harmonic raise an error. Intrinsic chargeability $M$, apparent polarizability and polarizability inferred at depth are distinct quantities.

Independent RMS scaling of current and voltage removes the absolute impedance scale. The demo reports dimensionless magnitudes. Calibrated amplitudes and an electrode geometry factor would be needed for apparent resistivity. The public examples stop at per-period estimates. Field data, numerical field derivatives and inversion projects are excluded, so the field sections and misfits in Sections 2.6–2.7 cannot be regenerated from this repository.
