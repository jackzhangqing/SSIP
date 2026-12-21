function check_ssip_methods()
%CHECK_SSIP_METHODS Verify the correction rules on the 48 synthetic previews.
%   Run from the repository root with addpath('matlab'); check_ssip_methods
root = fileparts(mfilename('fullpath'));
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(root,'modified_emd'), fullfile(root,'waveform_matching'), ...
        fullfile(root,'pca_wavelet'), fullfile(root,'robust_estimation'));

% A four-period record contains one reversed period. The cutoff is strict.
I = repmat([1;-1;1;-1],4,1);
U = I;
U(1:4) = -U(1:4);
[~,~,n,r,cut,keep] = TDSIP_Correlation(U,I,4,4);
assert(n == 3 && isequal(keep,[false true true true]) && isequal(keep,r>cut));
[~,~,n,r,cut] = TDSIP_Correlation(I,I,4,4);
assert(n == 0 && all(r == cut));

% Subtract a known linear baseline using symmetric anchors in each period.
L = 8;
signal = repmat([0;1;0;-1;0;0;0;0],6,1);
trend = (1:numel(signal)).' / 100;
[clean,baseline] = detrend_periods(signal+trend,L);
assert(max(abs(baseline-trend)) < 1e-10 && max(abs(clean-signal)) < 1e-10);

% The period matrix in the manuscript is transposed in shrink_svd.
A = [4 0 0 0; 0 2 0 0; 0 0 1 0];
B = shrink_svd(A.');
assert(norm(B.' - [3 0 0 0; 0 1 0 0; 0 0 0 0],'fro') < 1e-10);

for configuration = [3 5 6]
    name = sprintf('SSIP_M%d_16.mat',configuration);
    D = load(fullfile(root,'..','synthetic','data','waveforms',name));
    P = double(D.periods);
    L = double(D.samples_per_period);
    maxError = 0;
    for row = 1:16
        I = repmat(D.current_period(row,:),1,P);
        U = D.noisy_voltage(row,:);
        flags = D.Y(row,:);
        out = apply_ssip_labels(I,U,L,flags);
        assert(numel(out.current) == numel(out.voltage) && all(isfinite(out.voltage)));
        assert(out.stacked == logical(flags(3)));
        if ~any(flags)
            assert(isequal(I,out.current) && isequal(U,out.voltage));
        end
        if flags(2)
            assert(isequal(out.keep,out.correlation>out.cutoff));
        end
        if flags(3)
            % Recover the aligned matrix just before robust stacking.
            flags(3) = 0;
            before = apply_ssip_labels(I,U,L,flags);
            V = reshape(double(before.voltage),L,[]).';
            scale = median(abs(V-median(V,1)),1);
            scale(scale == 0) = 1e-5;
            z = (V-out.voltage)./scale;
            d = abs(z);
            psi = sign(z).*max(0,min(min(d,1.2),1.2*(8-d)/4.5));
            maxError = max(maxError,max(abs(mean(psi,1))));
        end
    end
    assert(maxError < 1e-8, 'Hampel residual exceeds tolerance.');
    fprintf('M%d: 16 combinations passed, maximum absolute mean influence %.3g\n', ...
        configuration,maxError);
end
end
