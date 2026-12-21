function [UU0, II0, NT, r, cutoff, keep] = TDSIP_Correlation(UU, II, zhouqi, NT)
%TDSIP_CORRELATION Select complete current-voltage periods by waveform match.
%   [U, I, N, R, C, KEEP] = TDSIP_Correlation(UU, II, L, P) takes voltage
%   first, then current. L is samples per period and P is the input count.
%   The columns of U and I are the N retained, record-centered periods.
%   R and KEEP correspond to the original P periods, in their input order.
%
%   Adapted from TDSIP_jidianjisuan/TDSIP_Correlation.m. The manuscript
%   cutoff applies to every period, including records shorter than five.

validateattributes(UU, {'double','single'}, {'vector','real','finite'});
validateattributes(II, {'double','single'}, {'vector','real','finite'});
validateattributes(zhouqi, {'numeric'}, {'scalar','integer','>=',2,'finite'});
validateattributes(NT, {'numeric'}, {'scalar','integer','positive','finite'});
zhouqi = double(zhouqi);
NT = double(NT);
samples = zhouqi * NT;
if numel(UU) < samples || numel(II) < samples
    error('SSIP:ShortRecord', 'Both inputs must contain %d samples.', samples);
end

% The archive subtracts the full-record mean before selecting periods.
UU = UU - mean(UU);
II = II - mean(II);
UU0 = reshape(UU(1:samples), zhouqi, NT);
II0 = reshape(II(1:samples), zhouqi, NT);
r = zeros(1, NT);
for k = 1:NT
    cc = corrcoef(UU0(:, k), II0(:, k));
    r(k) = cc(2, 1);
end
if any(~isfinite(r))
    error('SSIP:UndefinedCorrelation', ...
        'Check both input channels for constant or invalid periods.');
end
center = Robust_mean(r(:));
cutoff = center - 3 * Robust_mean(abs(r(:) - center));
keep = r > cutoff;
UU0 = UU0(:, keep);
II0 = II0(:, keep);
NT = nnz(keep);
end
