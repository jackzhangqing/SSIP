function [estimate, original, shrunk] = shrink_svd(X)
%SHRINK_SVD Subtract the smallest singular value from the full spectrum.
%   Each column of X contains an aligned trace. Transposing the matrix
%   before and after processing gives the same estimator for row traces.
validateattributes(X, {'double','single'}, {'2d','real','finite','nonempty'});
assert(min(size(X)) >= 2, 'Use at least two traces with at least two samples.');
[U,S,V] = svd(X,'econ');
original = diag(S);
shrunk = max(original-original(end),0);
estimate = (U.*shrunk.')*V.';
end
