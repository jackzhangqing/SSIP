# Baseline drift removal with modified EMD

In MATLAB, open this folder or add it to the search path. The demo uses base MATLAB.

```matlab
result = demo_modified_emd();       % plots the input, baseline and corrected record
result = demo_modified_emd(false);  % same calculation without figures
[voltage, baseline] = detrend_periods(result.observed, 4000, 3);
```

The demo recreates the square wave and sinusoidal drift of the supplied
`data6.txt` and `trend6.txt` numerically. There are 25 periods of 4,000
samples. The analytical inputs agree with the archived, rounded values
to within 5.1e-8 in absolute amplitude. Three passes yield a trend RMSE
of about 0.00524 in this standalone example. This error measures recovery of the
known synthetic drift.

## Using other traces

Supply one voltage vector with at least four complete, aligned periods.
The second argument is the sample count per period. The default applies
the envelope subtraction once. For each pass, `detrend_periods` finds
extrema in up to 20 segments of nearly equal width that cover all samples of
the mean period and interpolates between corresponding samples across
periods. It averages these envelopes, extrapolates quadratic fits over
the end periods and subtracts the result without a separate mean removal.
The returned baseline includes all requested passes. The function rejects
partial periods to avoid fabricating samples beyond the last complete one.

## Method and provenance

The archived `main.m` credits Weiqiang Liu for `multiperiod_EMD.m`.
This folder contains a new implementation of its automatic-anchor
procedure. The optional comparison libraries for EMD, EEMD, CEEMDAN and
ICEEMDAN are omitted. The demo generates both signals in memory.

Liu et al. (2019), [A modified empirical mode decomposition method for
multiperiod time-series detrending and the application in full-waveform
induced polarization data](https://doi.org/10.1093/gji/ggz067),
*Geophysical Journal International*, 217, 1058–1079.
