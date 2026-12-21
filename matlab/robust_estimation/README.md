# Robust stacking of synthetic voltage periods

Open this folder in MATLAB or add it to the search path. The demo uses base MATLAB.

```matlab
result = demo_robust_estimation();       % stacks and a sample-level comparison
result = demo_robust_estimation(false);  % no graphics
disp([result.meanRMSE, result.robustRMSE])
```

The demo reads **only synthetic data** from
[`SSIP_M3_16.mat`](../../synthetic/data/waveforms/SSIP_M3_16.mat).
MATLAB row 3 has code 2 (Spike only). The function accepts **periods ×
samples** and returns one row of estimates. It processes 10 periods of
16,384 samples each. The clean reference is used only to evaluate error.

Sample 1,939 has the largest absolute departure from the corresponding
median across periods. The arithmetic stack there is about −0.58409
and the Hampel estimate is about −0.81494. Across the full period,
the mean stack has RMSE about 0.00469. The robust stack recovers the
stored reference here because most repeats at every position are
identical. This spike-only simulation is a controlled example, and
the result does not quantify performance with mixed disturbances.

## Estimator

At each position, the estimate starts at the median across periods.
The fixed scale is the unscaled median absolute deviation with a
fallback of 1e-5 for zero scale. The Hampel influence function has
breakpoints 1.2, 3.5 and 8. The reference implementation solves the
estimating equation in double precision by iteratively reweighted least
squares. It checks the absolute mean influence at each sample against
1e-9 and raises an error if convergence fails within 200 evaluations.

## Method provenance

The estimator follows the Hampel influence function in
`LWY2_dandiancehi_robust.m`, `M_gujiqiujie22.m` and `Hampelfai.m`.
The original solver used single precision and a Huber slope count
in the update. This implementation directly checks the equation residual,
so the two solvers can give different estimates for mixed interference.
The example uses the repository's generated Cole–Cole response.

Liu et al. (2016), [Robust statistical methods for impulse noise
suppressing of spread spectrum induced polarization data, with application
to a mine site, Gansu province, China](https://doi.org/10.1016/j.jappgeo.2016.04.020),
*Journal of Applied Geophysics*, 135, 397–407.
