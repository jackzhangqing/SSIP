function [corrected, baseline] = detrend_periods(voltage, period, passes)
%DETREND_PERIODS Modified EMD for a trace with aligned, complete periods.
%   [CORRECTED, BASELINE] = DETREND_PERIODS(VOLTAGE, PERIOD, PASSES)
%   returns two column vectors. PERIOD is a sample count. PASSES defaults
%   to one envelope subtraction. Extra passes repeat the same operation.
%   See Liu et al. (2019), doi:10.1093/gji/ggz067.

if nargin < 3
    passes = 1;
end
validateattributes(voltage, {'double','single'}, {'vector','real','finite','nonempty'});
validateattributes(period, {'numeric'}, {'scalar','real','finite','integer','>=',3});
validateattributes(passes, {'numeric'}, {'scalar','real','finite','integer','positive'});
period = double(period);
voltage = double(voltage(:));
count = numel(voltage);
assert(mod(count, period) == 0 && count >= 4*period, ...
    'Provide at least four complete periods of equal length.');

segments = max(1, min(20, floor(period/10)));
edges = floor((0:segments)*period/segments);
interior = (period+1:count-period).';
starts = (0:period:count-period).';
corrected = voltage;

for pass = 1:passes
    average = mean(reshape(corrected, period, []), 2);
    % Use all samples, even when the period length is not divisible by J.
    anchors = zeros(1,2*segments);
    for j = 1:segments
        block = average(edges(j)+1:edges(j+1));
        [~, upper] = max(block);
        [~, lower] = min(block);
        anchors([j j+segments]) = edges(j) + [upper lower];
    end

    % Only the interior needs interpolation. The first and last periods
    % are replaced by quadratic fits from their adjacent interior periods.
    drift = zeros(count, 1);
    for anchor = anchors
        idx = starts + anchor;
        drift(interior) = drift(interior) + ...
            interp1(idx, corrected(idx), interior, 'linear');
    end
    drift(interior) = drift(interior) / numel(anchors);
    left = 1:period;
    right = count-period+1:count;
    drift(left) = extend(drift, left+period, left);
    drift(right) = extend(drift, right-period, right);
    corrected = corrected - drift;
end
baseline = voltage - corrected;
end

function values = extend(drift, interior, edge)
% Evaluate the fit at the actual sample positions, including the edge.
[coefficients, ~, center] = polyfit(interior(:), drift(interior), 2);
values = polyval(coefficients, edge(:), [], center);
end
