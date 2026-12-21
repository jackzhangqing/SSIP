function out = apply_ssip_labels(current, voltage, samplesPerPeriod, labels)
%APPLY_SSIP_LABELS Apply selected corrections to one synchronized record.
%   Supply aligned vectors and four binary flags [Trend Burst Spike White].
%   A 1-by-4 or 4-by-1 array exported from Python is accepted. Threshold
%   model scores before calling this function.
%
%   This example uses Trend -> Burst -> White -> Spike. Hampel stacking
%   runs last because it collapses the retained periods into one waveform.
%   The order illustrates the method and does not reconstruct a field run.
%   OUT.keep indexes input periods before stacking. OUT.current and
%   OUT.voltage contain matched traces in their original vector orientations.

validateattributes(current, {'single','double'}, {'vector','real','finite','nonempty'});
validateattributes(voltage, {'single','double'}, {'vector','real','finite','nonempty'});
validateattributes(samplesPerPeriod, {'numeric'}, {'scalar','integer','finite','>=',2});
validateattributes(labels, {'numeric','logical'}, {'vector','real','numel',4});
if any(labels(:) ~= 0 & labels(:) ~= 1)
    error('SSIP:InvalidLabels', 'Each flag must be zero or one.');
end
L = double(samplesPerPeriod);
P = numel(current) / L;
if numel(voltage) ~= numel(current) || P ~= floor(P)
    error('SSIP:UnalignedRecord', 'Supply equal lengths covering complete periods.');
end
labels = logical(reshape(labels,1,4));
out = struct('current',current, 'voltage',voltage, 'labels',labels, ...
             'keep',true(1,P), 'stacked',false, 'correlation',[], 'cutoff',[]);
if ~any(labels)
    return
end

root = fileparts(mfilename('fullpath'));
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root,'modified_emd'), fullfile(root,'waveform_matching'), ...
        fullfile(root,'pca_wavelet'), fullfile(root,'robust_estimation'));

I = double(current(:));
U = double(voltage(:));
if labels(1)
    U = detrend_periods(U, L);
end
if labels(2)
    [U, I, P, out.correlation, out.cutoff, out.keep] = TDSIP_Correlation(U, I, L, P);
else
    U = reshape(U,L,P);
    I = reshape(I,L,P);
end
if P == 0
    error('SSIP:NoPeriods', 'Correlation matching retained no periods.');
elseif P < 2 && (labels(3) || labels(4))
    error('SSIP:TooFewPeriods', 'Stacking and SVD need at least two retained periods.');
end
if labels(4)
    U = shrink_svd(U);  % One period per column.
end
if labels(3)
    U = hampel_stack(U.');  % Hampel expects one period per row.
    I = mean(I,2);          % Average the same retained current periods.
    out.stacked = true;
end
out.current = I(:);
out.voltage = U(:);
if isrow(current)
    out.current = out.current.';
end
if isrow(voltage)
    out.voltage = out.voltage.';
end
end
