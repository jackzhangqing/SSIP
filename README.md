# Adaptive interference suppression for SSIP

[中文说明](README.zh-CN.md) · [Manuscript and code](docs/methods.md) · [Download synthetic records](synthetic/data/waveforms/README.md) · [Python models](synthetic/README.md) · [MATLAB examples](#matlab-examples)

*Improving Polarizability Imaging Through Adaptive Interference Suppression in Spread-Spectrum Induced Polarization Surveys*

In spread-spectrum induced polarization (SSIP) surveys, the transmitter repeats a coded current sequence. Comparing the voltage across periods helps distinguish a reproducible electrical response from interference. A burst can compromise an entire period, while a spike may affect only a few samples. This project explores how to choose a correction at the appropriate time scale for each recording.

[![SSIP acquisition, simulated disturbances, multilabel recognition, selective corrections and field imaging](docs/figures/01-workflow.png)](docs/figures/01-workflow.png)

**Figure 1 · From current injection to polarizability imaging.** The top row compares the spectra of a square wave and a coded current and illustrates four types of interference. The middle row links predicted labels to processing choices. The bottom row follows the analysis from waveforms to electrical responses, inversion and comparison with boreholes.

## Data access

**Synthetic data.** The [waveform guide](synthetic/data/waveforms/README.md) links to 768 newly simulated records. M3 and M5 provide 512 records with ten 256 s periods as in the manuscript. M6 adds 256 short-period records (64 s) for comparison. Each configuration covers all 16 disturbance combinations with 16 realizations each. The 48 bundled previews are a subset. See the [simulation method](docs/synthesis.md) and [features and labels](synthetic/data/waveforms/features_768.csv).

**Field data.** Only approved finished figures are included. Please direct field data inquiries to [Rujun Chen](mailto:chrujun@csu.edu.cn) (chrujun@csu.edu.cn), one of the corresponding authors.

## Quick start

Run these commands from the repository root in a Python environment. The checks run on a CPU without pretrained weights.

```sh
python -m pip install -r synthetic/requirements.txt
python synthetic/smoke_test.py
python synthetic/check_waveforms.py
python synthetic/responses.py
```

These commands check the model, data split and cutoff rule, recompute the descriptors for 48 records and illustrate relative phase and apparent polarizability on a synthetic waveform. To generate one record per combination, run the following command once.

```sh
python synthetic/simulate.py --model M3 --per-class 1 --seed 31415 --waveforms
```

The output goes to `synthetic/runs/`. A separate [NumPy example](synthetic/data/M6_demo.npz) uses seed 42. See the [simulation and model guide](synthetic/README.md) for array definitions and [portable notebooks](synthetic/notebooks/).

### Train a model locally

The [training script](synthetic/train.py) supports M3, M5 and M6. The default uses mean binary cross-entropy and assigns a label when its score reaches or exceeds its own Youden cutoff. This short CPU run checks the M3 workflow. See the [model guide](synthetic/README.md) for the archived M5/M6 settings.

```sh
python synthetic/train.py --model M3 --per-class 16 --epochs 1 --device cpu
```

Each run saves its weights and normalization statistics in a new local directory under `synthetic/runs/`. Git ignores these outputs.

### MATLAB examples

From the repository root in MATLAB, run all four demonstrations with plots.

```matlab
addpath('matlab')
results = run_ssip_demos(true);
selection = demo_selective_ssip();
check_ssip_methods
```

`run_ssip_demos(true)` shows four independent examples. Use `run_ssip_demos(false)` to skip plots. The optional wavelet comparisons in `run_ssip_demos(true, true)` require Wavelet Toolbox. The default examples use base MATLAB.

`demo_selective_ssip` checks [module selection](matlab/apply_ssip_labels.m) with known synthetic labels. The clean record passes through unchanged. For the Burst + Spike example, correlation matching retains seven of ten periods and Hampel estimation combines those seven periods. The [methods guide](docs/methods.md) shows how to supply predictions from a local model. Run [check_ssip_methods](matlab/check_ssip_methods.m) to test the four correction rules and all 48 previews.

| Label | Disturbance | Example operation | Input used in the demo |
| --- | --- | --- | --- |
| Trend | Baseline drift | [Modified empirical mode decomposition](matlab/modified_emd/README.md) | 25 periods with a known sinusoidal drift |
| Burst | Transient bursts | [Current–voltage waveform matching](matlab/waveform_matching/README.md) | 10 synthetic current–voltage periods |
| Spike | Impulsive spikes | [Hampel robust estimation](matlab/robust_estimation/README.md) | 10 aligned voltage periods |
| White | Broadband random noise | [Singular-value shrinkage](matlab/pca_wavelet/README.md) | 10 periods with added uniform noise |

## Synthetic data and recognition

[![Cole–Cole simulation, four switches for adding disturbances and the 16 possible combinations](docs/figures/02-synthetic-records.png)](docs/figures/02-synthetic-records.png)

**Figure 2 · How a record receives its labels.** A Cole–Cole response to a pseudorandom current provides a clean reference. Four binary switches produce one clean case, four single-disturbance cases and eleven mixtures. In the illustrated example, `[1, 0, 1, 1]` adds drift, spikes and broadband noise.

[![Transformer encoder acting on physical and statistical descriptors with four output scores](docs/figures/03-feature-token-transformer.png)](docs/figures/03-feature-token-transformer.png)

**Figure 4 · How the recognizer combines evidence.** The Transformer encodes eight physical and twelve statistical descriptors as individual tokens. Self-attention relates descriptors within a record. The example illustrates a joint prediction of baseline drift and impulsive spikes. Figure numbers follow the manuscript.

<!--
## Field images

### S54 and L40 · Predicted interference

[![Mean voltage by period and four model scores for six records from each survey line](docs/figures/04-field-predictions.png)](docs/figures/04-field-predictions.png)

**Figure 11 · Reading a channel across the four columns.** The orange curves show mean voltage over successive periods. A dot marks a score that reached its own label’s cutoff. Eleven of twelve records received multiple labels. S54 V5 is informative because its mean voltage fell sharply near the end, yet the model assigned only Burst. The field records have no independent interference labels.

### S54 · Apparent resistivity and relative phase

Both panels compare raw data, multiperiod stacking and adaptive suppression from left to right. Each column shows log apparent resistivity above relative phase in milliradians. Check each color scale when comparing amplitudes. The surface plots visualize the same measurements as the pseudosections.

[![S54 F1 pseudosections and surface plots for three processing schemes](docs/figures/05-s54-f1.png)](docs/figures/05-s54-f1.png)

**Figure 17 · F1.** Several large phase excursions in the raw and stacked sections are less pronounced after adaptive processing. Two broad, inclined zones of lower apparent resistivity remain visible in the right-hand column.

[![S54 F4 pseudosections and surface plots for the same three processing schemes](docs/figures/06-s54-f4.png)](docs/figures/06-s54-f4.png)

**Figure 18 · F4.** The same two bands are visible in the F4 apparent-resistivity section. Comparing the lower rows at F1 and F4 shows how the distribution of phase excursions changes with the frequency channel. These plots show apparent responses before inversion.

### L40 · Inversion and boreholes

[![L40 resistivity and polarizability sections with BH-1, BH-2 and copper-bearing intervals](docs/figures/07-l40-inversion.png)](docs/figures/07-l40-inversion.png)

**Figure 27 · Funiushan, F1.** The upper row shows inverted resistivity and the lower row shows polarizability (%). Columns (a)–(c) use raw, stacked and adaptively processed data. In (c), the elevated polarizability extends farther down BH-1 and toward the copper-bearing interval near −500 m elevation in BH-2. The red ellipses mark approximate intersections. The boreholes alone cannot establish continuity between them.
-->

## Scope and provenance

- The current source tree includes the simulator, feature-token Transformer and training code. It excludes pretrained weights. The original training arrays, exact split and baseline runs for XGBoost and the multilayer perceptron are unavailable. A new run cannot reproduce the exact comparisons in Figures 9 and 10.
- The field predictions were analyzed retrospectively. No processing log links those individual predictions to the historical inversions. Field waveforms, derived numerical tables and inversion projects are excluded.
- The module guides identify the original experiments, adaptations and relevant publications. The [figure index](docs/figure-index.md) lists the diagrams shown here. [File checksums](docs/checksums.sha256) cover the data, normalization statistics, training histories and figures.
