function result = demo_selective_ssip()
%DEMO_SELECTIVE_SSIP Check bypass and mixed corrections on synthetic M3 data.
%   The flags are prescribed from the simulator labels. This example tests
%   module selection without evaluating a classifier or loading weights.
root = fileparts(fileparts(mfilename('fullpath')));
file = fullfile(root,'synthetic','data','waveforms','SSIP_M3_16.mat');
D = load(file,'current_period','noisy_voltage','Y','samples_per_period','periods');
L = double(D.samples_per_period);
P = double(D.periods);

% Row 1 has no disturbances. Both traces must pass through unchanged.
assert(isequal(double(D.Y(1,:)), [0 0 0 0]));
I = repmat(D.current_period(1,:),1,P);
U = D.noisy_voltage(1,:);
result.clean = apply_ssip_labels(I,U,L,D.Y(1,:));
assert(isequal(result.clean.current,I) && isequal(result.clean.voltage,U));
assert(all(result.clean.keep) && ~result.clean.stacked);

% Row 7 has Burst and Spike. The correlation cutoff decides which periods
% to retain. The subsequent Hampel estimate uses only those periods.
assert(isequal(double(D.Y(7,:)), [0 1 1 0]));
I = repmat(D.current_period(7,:),1,P);
U = D.noisy_voltage(7,:);
result.mixed = apply_ssip_labels(I,U,L,D.Y(7,:));
mixed = result.mixed;
assert(isequal(mixed.keep, mixed.correlation > mixed.cutoff));
assert(isequal(find(mixed.keep), [2:7 10]));
assert(mixed.stacked && numel(mixed.current) == L && numel(mixed.voltage) == L);
assert(all(isfinite(mixed.current)) && all(isfinite(mixed.voltage)));
fprintf('M3 clean bypass verified. Burst retained %d of %d periods. Hampel returned %d samples.\n', ...
        nnz(mixed.keep), P, L);
end
