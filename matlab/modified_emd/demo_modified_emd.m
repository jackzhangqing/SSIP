function out = demo_modified_emd(showPlot)
%DEMO_MODIFIED_EMD Recover a known slow trend in a repeated square wave.
if nargin < 1
    showPlot = true;
end

% Analytical reconstruction of the supplied data6 / trend6 example.
period = 4000;
count = 25*period;
index = (1:count).';
reference = 2*double(mod(index, period) < period/2) - 1;
trend = sin(linspace(0, 5*pi, count).');
observed = reference + trend;
[corrected, baseline] = detrend_periods(observed, period, 3);
rmse = sqrt(mean((baseline - trend).^2));
assert(isfinite(rmse) && rmse < 0.01, 'Unexpected trend error in the square-wave example.');
out = struct('observed',observed, 'reference',reference, 'trend',trend, ...
             'baseline',baseline, 'corrected',corrected, 'trendRMSE',rmse);
fprintf('Modified EMD | 25 periods | trend RMSE %.6g\n', rmse);

if showPlot
    figure('Name','Modified EMD');
    subplot(3,1,1)
    plot(index,observed)
    ylabel('Input')
    subplot(3,1,2)
    plot(index,trend,'k-',index,baseline,'r--')
    legend('Added drift','Estimated drift')
    ylabel('Baseline')
    subplot(3,1,3)
    plot(index,corrected)
    ylabel('Corrected')
    xlabel('Sample index')
end
end
