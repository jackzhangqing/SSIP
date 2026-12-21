function Y = Robust_mean(X)
%ROBUST_MEAN Gaussian-weighted location for each column.
%   Adapted from TDSIP_jidianjisuan/Robust_mean.m.
if size(X, 1) < 3
    Y = mean(X, 1);
    return
end
residual = X - median(X, 1);
scale = max(abs(residual), [], 1);
scale(scale == 0) = 1;
% The normal density factor cancels when normalizing each column.
% This is equivalent to normpdf(residual ./ scale, 0, 0.2).
weights = exp(-0.5 * ((residual ./ scale) / 0.2).^2);
Y = sum(X .* (weights ./ sum(weights, 1)), 1);
end
