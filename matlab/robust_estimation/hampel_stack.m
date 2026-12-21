function [stack, steps] = hampel_stack(periods)
%HAMPEL_STACK Estimate one voltage at each sample position across periods.
%   PERIODS has one aligned period per row. STACK is a row vector.
%   Solve the Hampel estimating equation at each sample by iteratively
%   reweighted least squares. See also doi:10.1016/j.jappgeo.2016.04.020.

validateattributes(periods, {'single','double'}, {'2d','real','finite','nonempty'});
repeats = size(periods,1);
if repeats == 1
    stack = periods;
    steps = 0;
    return
end

% Keep the location relative to its starting median in units of the MAD.
periods = double(periods);
center = median(periods,1);
scale = median(abs(periods-center),1);
scale(scale == 0) = 1e-5;
samples = (periods-center)./scale;
offset = zeros(size(center));
active = 1:numel(center);
for steps = 1:200
    z = samples(:,active)-offset(active);
    distance = abs(z);
    % Hampel influence, with breakpoints 1.2, 3.5 and 8.
    psi = z;
    clipped = distance > 1.2 & distance <= 3.5;
    psi(clipped) = 1.2*sign(z(clipped));
    tapered = distance > 3.5 & distance < 8;
    psi(tapered) = 1.2*(8-distance(tapered))./(8-3.5).*sign(z(tapered));
    psi(distance >= 8) = 0;

    score = sum(psi,1);
    pending = abs(score) > repeats*1e-9;
    if ~any(pending)
        stack = center + scale.*offset;
        return
    end
    weights = ones(size(z));
    tail = distance > 1.2;
    weights(tail) = psi(tail)./z(tail);
    active = active(pending);
    offset(active) = offset(active) + score(pending)./sum(weights(:,pending),1);
end
error('SSIP:HampelConvergence', 'Hampel estimates did not converge at %d sample positions.',numel(active));
end
