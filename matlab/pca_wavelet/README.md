# Singular-value shrinkage and wavelet comparisons

Open this directory in MATLAB or add it to the search path.
The default calculation uses base MATLAB. The last call also needs
Wavelet Toolbox.

```matlab
result = demo_pca_wavelet();             % SVD and plots
result = demo_pca_wavelet(false);        % SVD without plots
comparisons = demo_pca_wavelet(false, true);
```

## Synthetic matrix example

The demo reads **only synthetic data** from
[`SSIP_M3_16.mat`](../../synthetic/data/waveforms/SSIP_M3_16.mat).
MATLAB row 2 has code 1 (White only). The script reshapes
`noisy_voltage` into 16,384 samples × 10 periods. Each column
contains one complete period of the same simulated response.

`shrink_svd` subtracts the smallest singular value from every singular
value, floors the result at zero and reconstructs the matrix. Economy
SVD avoids forming a 16,384 × 16,384 matrix. The clean Cole–Cole
period is used only for comparison. In this example, the RMSE over all
matrix entries decreases from about 0.10014 to 0.04379.

To process another synthetic record, place at least two complete,
aligned periods in the columns of a matrix and call `shrink_svd`.

## Source experiments

| Original script | Calculation available here |
| --- | --- |
| `AA_ceshiPCA.m` | Singular-value shrinkage on the perturbed matrix |
| `AA_ceshiDWT.m` | Optional 1-D wavelet denoising of the mean stack using `wdenoise` at level 10 |
| `AA_ceshi_PCA_DWT.m` | Optional multiscale PCA using `wmspca` with level 5, `sym4` and `kais`, and a separate level-3 Haar `wdenoise2` comparison |

All three optional comparisons use the same simulated noisy periods
as the SVD experiment. The 2-D branch uses three levels to accommodate
the ten columns. Each comparison runs independently. Auxiliary
coefficient plots and the external FastICA experiment are omitted.
