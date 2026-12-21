# Waveform matching for burst rejection

The selector computes a **signed Pearson correlation** for each pair of
synchronized current and voltage periods. It removes the same columns from
both channels so that the remaining periods stay aligned for stacking.

## Run the example

Use MATLAB R2016b or later. The example requires only base MATLAB. From
this folder, run

```matlab
demo_waveform_matching
result = demo_waveform_matching(false);  % no plot
find(~result.keep)                      % 1 2 3
size(result.retainedVoltage)            % 16384 x 7
find(result.affected & result.keep)     % 6 10
```

The example uses row 5 of [SSIP_M3_16.mat](../../synthetic/data/waveforms/SSIP_M3_16.mat)
(label code 4, Burst only, seed 7330400). The [waveform generator](../../synthetic/build_waveforms.py)
simulates ten 256 s periods at 64 Hz. The demo repeats the stored current
period ten times, then compares it with the simulated noisy voltage.

The correlation cutoff is approximately 0.990386. Periods 1–3 fall below
it. After selection the demo checks the clean reference to identify
periods containing injected bursts. Periods 6 and 10 also contain bursts,
but their correlations exceed the cutoff and the selector retains them.
The clean voltage plays no part in the decision.

## Apply the selector to another record

```matlab
% U and I are vectors, L is the number of samples per excitation period.
P = floor(min(numel(U), numel(I)) / L);
[V, J, n, r, cutoff, keep] = TDSIP_Correlation(U, I, L, P);
```

- Supply voltage first and current second. Align both channels to the same
  period boundary and correct measurement polarity beforehand. Each
  period needs nonzero variance in both channels.
- The code subtracts the full-record means, then reshapes the first
  `L * P` samples into columns. The output arrays `V` and `J` have
  `n` retained columns. The vectors `r` and `keep` cover all `P` periods.
- Retain only correlations above
  `center - 3 * R(abs(r - center))`, where `center = R(r)`. The function
  `R` weights values by their distance from the median using a Gaussian
  of width 0.2 after scaling by the maximum absolute deviation. For
  fewer than three periods, `R` uses the arithmetic mean. Check `n`
  before stacking. A tie at the cutoff is rejected, which can leave no
  periods when all correlations coincide.

The code adapts `TDSIP_jidianjisuan/TDSIP_Correlation.m` and
`Robust_mean.m`. It adds input checks and diagnostic outputs and evaluates
the normalized Gaussian weights without a toolbox dependency. The cutoff
is computed from each record's period correlations and applies even to
short records. The original routine skipped rejection below five periods.
Any decision to invoke
this module based on a classifier score happens upstream.
