function results = run_ssip_demos(showPlots, runWavelets)
%RUN_SSIP_DEMOS Run four independent examples, each with its own input.
%   RESULTS = RUN_SSIP_DEMOS(false) runs in base MATLAB without plots.
%   RUN_SSIP_DEMOS(true, true) adds the Wavelet Toolbox comparisons.
if nargin < 1
    showPlots = false;
end
if nargin < 2
    runWavelets = false;
end
root = fileparts(mfilename('fullpath'));
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root,'modified_emd'), fullfile(root,'waveform_matching'), ...
        fullfile(root,'robust_estimation'), fullfile(root,'pca_wavelet'));
results.drift = demo_modified_emd(showPlots);
results.burst = demo_waveform_matching(showPlots);
fprintf('Waveform matching | retained %d of %d periods\n', ...
    results.burst.count, numel(results.burst.keep));
results.spike = demo_robust_estimation(showPlots);
results.noise = demo_pca_wavelet(showPlots, runWavelets);
end
