function out = demo_waveform_matching(showPlot)
%DEMO_WAVEFORM_MATCHING Select periods from a synthetic burst-only record.
%   Call without arguments for a plot, or use OUT = demo_waveform_matching(false)
%   to inspect the synthetic input, selected periods and matching scores.

if nargin < 1
    showPlot = nargout == 0;
end
folder = fileparts(mfilename('fullpath'));
filename = fullfile(folder, '..', '..', 'synthetic', 'data', 'waveforms', ...
    'SSIP_M3_16.mat');
data = load(filename, 'current_period', 'clean_period', 'noisy_voltage', ...
    'fs_hz', 'samples_per_period', 'periods', 'label_code', 'Y');
record = 5;
assert(data.label_code(record) == 4 && isequal(double(data.Y(record,:)), [0 1 0 0]), ...
    'Expected the Burst-only example in row 5.');
L = double(data.samples_per_period);
P = double(data.periods);
I = repmat(double(data.current_period(record,:))', P, 1);
U = double(data.noisy_voltage(record,:))';

[Ukeep, Ikeep, count, r, cutoff, keep] = TDSIP_Correlation(U, I, L, P);
assert(count == 7 && isequal(find(~keep), 1:3), 'Unexpected period selection.');
% The clean reference is used only after selection to inspect the demo.
clean = double(data.clean_period(record,:))';
affected = any(reshape(U, L, P) ~= clean, 1);
out = struct('voltage', U, 'current', I, 'retainedVoltage', Ukeep, ...
    'retainedCurrent', Ikeep, 'count', count, 'correlation', r, ...
    'cutoff', cutoff, 'keep', keep, 'affected', affected);

if showPlot
    fprintf('Kept %d of %d periods. Correlation cutoff = %.6f\n', count, P, cutoff);
    figure('Name', 'SSIP waveform matching', 'Color', 'w');
    subplot(2, 1, 1);
    plot((0:numel(U)-1) / double(data.fs_hz), U);
    xlabel('Time (s)');
    ylabel('Simulated voltage');
    subplot(2, 1, 2);
    plot(1:P, r, '.-', find(~keep), r(~keep), 'ro', [1 P], [cutoff cutoff], 'k--');
    xlim([1 P]);
    xlabel('Excitation period');
    ylabel('Pearson correlation');
    legend('Current and voltage', 'Rejected', 'Cutoff', 'Location', 'best');
end
end
