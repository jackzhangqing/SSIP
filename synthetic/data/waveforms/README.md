# SSIP synthetic waveforms · 768 records

[Feature table](features_768.csv) · [SHA-256 hashes](SHA256SUMS.txt) · [Generator](../../build_waveforms.py) · [Manuscript and code](../../../docs/methods.md)

**数据说明**　每个 MAT 文件按行存储记录。含噪电压保存完整的 10 个周期，电流和无干扰电压严格重复，各保存 1 个周期，使用下方代码即可无损展开。三组文件均由 Cole–Cole 正演和模拟干扰生成，不含实测信号。每组小样取自对应的 256 条记录，统计样本量时请避免重复计算。

| Configuration | Sample rate | Period | Samples per record | Included preview | Complete waveforms |
| --- | ---: | ---: | ---: | --- | --- |
| M3 | 64 Hz | 256 s | 163,840 | [16 rows](SSIP_M3_16.mat) | [256 rows, 175.8 MB](https://github.com/jackzhangqing/SSIP/releases/download/v1.0.0/SSIP_M3_256.mat) |
| M5 | 15 Hz | 256 s | 38,400 | [16 rows](SSIP_M5_16.mat) | [256 rows, 41.3 MB](https://github.com/jackzhangqing/SSIP/releases/download/v1.0.0/SSIP_M5_256.mat) |
| M6 | 15 Hz | 64 s | 9,600 | [16 rows](SSIP_M6_16.mat) | [256 rows, 10.4 MB](https://github.com/jackzhangqing/SSIP/releases/download/v1.0.0/SSIP_M6_256.mat) |

M3 and M5 together provide 512 records with the 256 s period in Table 1. M6 provides 256 supplementary records with a 64 s period. Every configuration contains 16 realizations of each of the 16 possible label combinations. Across the collection there are 48 clean records, 192 records with a single disturbance and 528 with mixtures. Each label is active in 384 records. The previews select the first replicate of each combination. The separate `M6_demo.npz` in the parent directory is a different example.

The collection uses new random seeds and the synthetic generator from the SSIP experiments. Its purpose is to demonstrate recognition and test corrections against known clean references. The original training arrays and a benchmark train/test split are not part of this collection. Keep all periods from a record together if you create a split. Avoid using the previews as a holdout alongside their parent files.

## Read a record

Run these examples from the project root. Row 5 in the M3 preview contains a transient burst. All waveforms are normalized.

**MATLAB**

```matlab
D = load('synthetic/data/waveforms/SSIP_M3_16.mat');
k = 5;
I = repmat(D.current_period(k,:), 1, double(D.periods));
U0 = repmat(D.clean_period(k,:), 1, double(D.periods));
U = D.noisy_voltage(k,:);
disp(D.Y(k,:))
t = (0:numel(U)-1) / double(D.fs_hz);
plot(t, U, t, U0)
xlabel('Time (s)')
ylabel('Normalized voltage')
legend('Perturbed', 'Clean')
```

**Python**

```python
import numpy as np
from scipy.io import loadmat

d = loadmat("synthetic/data/waveforms/SSIP_M3_16.mat")
k = 4  # Python starts at zero
n = int(d["periods"].item())
current = np.tile(d["current_period"][k], n)
clean = np.tile(d["clean_period"][k], n)
noisy = d["noisy_voltage"][k]
disturbance = noisy - clean
print(d["Y"][k], noisy.shape)
```

## Field names

| Variable | Meaning |
| --- | --- |
| `model`, `fs_hz`, `periods`, `samples_per_period` | Sampling configuration and dimensions |
| `current_period`, `clean_period` | One exactly repeating period of the source current and the clean voltage, stored in single precision |
| `noisy_voltage` | All ten voltage periods, stored in single precision |
| `Y`, `label_names` | Four binary indicators in the order Trend, Burst, Spike, White |
| `label_code` | Decimal value of the four bits, computed as `8 × Trend + 4 × Burst + 2 × Spike + White` |
| `replicate`, `seed` | One-based replicate and distinct random seed. Use the seed to join each row to the CSV |
| `cole_cole`, `parameter_names` | In order, $\log_{10}(Z_0/\Omega)$, dimensionless intrinsic chargeability $M$, exponent $c$ and $\log_{10}(\tau/\mathrm{s})$ |
| `X`, `feature_names` | 20 descriptors before model standardization. These use the stored waveform values |

The CSV contains one row per record. It stores the configuration, label code, replicate, seed, sampling parameters, four labels, four Cole–Cole parameters and 20 features. The three MAT files are independent downloads. The first example in each file is clean.

## Regeneration and validation

```sh
python synthetic/build_waveforms.py --output synthetic/runs/rebuilt
python synthetic/check_waveforms.py --full synthetic/runs/rebuilt
```

To check downloaded files instead, give `--full` the directory containing the three `_256.mat` files. Running the checker without arguments checks the bundled previews. The checker compares values, dimensions, labels and recomputed features. The [release hashes](SHA256SUMS.txt) identify the specific published files. Library versions and compression can change file bytes when regenerating data.
