function out = demo_robust_estimation(showPlot)
%DEMO_ROBUST_ESTIMATION Compare ordinary and robust period stacking.
if nargin < 1
    showPlot = true;
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
source = fullfile(root,'synthetic','data','waveforms','SSIP_M3_16.mat');
data = load(source,'label_code','Y','noisy_voltage','clean_period','samples_per_period','periods');
row = 3;  % Spike only
assert(data.label_code(row)==2 && isequal(double(data.Y(row,:)),[0 0 1 0]), ...
    'Expected an isolated Spike label in synthetic M3 record 3.');
samples = double(data.samples_per_period);
repeats = double(data.periods);
periods = reshape(double(data.noisy_voltage(row,:)), samples, repeats).';
reference = double(data.clean_period(row,:));
average = mean(periods,1);
[robust, steps] = hampel_stack(periods);
assert(isequal(size(robust),size(average)) && all(isfinite(robust)), ...
    'Invalid robust stack.');

% Choose a demonstration sample from the observations alone.
[~,pos] = max(max(abs(periods-median(periods,1)),[],1));
out = struct('meanStack',average,'robustStack',robust,'iterations',steps, ...
             'sampleIndex',pos,'observations',periods(:,pos),'reference',reference, ...
             'meanRMSE',sqrt(mean((average-reference).^2)), ...
             'robustRMSE',sqrt(mean((double(robust)-reference).^2)));
fprintf('Synthetic Spike | sample %d | mean RMSE %.7g | Hampel RMSE %.7g\n', ...
    pos, out.meanRMSE, out.robustRMSE);

if showPlot
    figure('Name','Robust estimation');
    subplot(2,1,1)
    plot(1:samples, [average-reference;double(robust)-reference].')
    xlabel('Sample within a period')
    ylabel('Voltage error')
    legend('Mean','Hampel')
    subplot(2,1,2)
    k = (1:size(periods,1)).';
    plot(k,periods(:,pos),'ko',k,repmat([average(pos),double(robust(pos))],numel(k),1))
    xlabel('Period')
    ylabel(sprintf('Synthetic voltage at sample %d',pos))
    legend('Observation','Mean','Hampel')
end
end
