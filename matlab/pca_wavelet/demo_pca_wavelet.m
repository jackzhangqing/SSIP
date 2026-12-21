function out = demo_pca_wavelet(showPlot, runWavelets)
%DEMO_PCA_WAVELET Compare SVD shrinkage with optional wavelet examples.
%   DEMO_PCA_WAVELET(FALSE) runs the SVD experiment without graphics.
%   DEMO_PCA_WAVELET(FALSE, TRUE) also runs the Wavelet Toolbox examples.
if nargin < 1
    showPlot = true;
end
if nargin < 2
    runWavelets = false;
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
source = fullfile(root,'synthetic','data','waveforms','SSIP_M3_16.mat');
data = load(source,'label_code','Y','noisy_voltage','clean_period','samples_per_period','periods');
row = 2;  % White only
assert(data.label_code(row)==1 && isequal(double(data.Y(row,:)),[0 0 0 1]), ...
    'Expected an isolated White label in synthetic M3 record 2.');
samples = double(data.samples_per_period);
repeats = double(data.periods);
noisy = reshape(double(data.noisy_voltage(row,:)), samples, repeats);
reference = double(data.clean_period(row,:)).';
X = repmat(reference,1,repeats);
[estimate,original,shrunk] = shrink_svd(noisy);
assert(isequal(size(X),size(estimate)) && all(isfinite(estimate(:))) && ...
    shrunk(end) == 0, 'Invalid SVD reconstruction.');
out = struct('noisy',noisy,'reference',reference,'estimate',estimate,'singularValues',original, ...
             'shrunkValues',shrunk,'inputRMSE',sqrt(mean((noisy(:)-X(:)).^2)), ...
             'outputRMSE',sqrt(mean((estimate(:)-X(:)).^2)));
fprintf('Synthetic White | %d periods | RMSE relative to clean voltage | %.6g -> %.6g\n', ...
    size(X,2), out.inputRMSE, out.outputRMSE);

if runWavelets
    % Each comparison uses the noisy matrix or its mean stack directly.
    out.noisyMean = mean(noisy,2);
    out.waveletMean = wdenoise(out.noisyMean,10);
    out.multiscalePCA = wmspca(noisy,5,'sym4','kais');
    % Ten periods support at most three levels along the column dimension.
    out.wavelet2D = wdenoise2(noisy,3,'Wavelet','haar');
    assert(isequal(size(out.waveletMean),size(reference)) && ...
        isequal(size(out.multiscalePCA),size(X)) && isequal(size(out.wavelet2D),size(X)), ...
        'Unexpected wavelet output shape.');
end

if showPlot
    figure('Name','Singular-value shrinkage');
    subplot(2,1,1)
    plot([X(:,1),noisy(:,1),estimate(:,1)])
    ylabel('Synthetic voltage')
    xlabel('Sample index, period 1')
    legend('Clean','Perturbed','SVD estimate')
    subplot(2,1,2)
    plot([original,shrunk])
    ylabel('Singular value')
    xlabel('Component index')
    legend('Original','After shrinkage')
    if runWavelets
        figure('Name','Optional wavelet comparisons');
        subplot(2,1,1)
        plot([reference,out.noisyMean,out.waveletMean])
        legend('Clean','Mean stack','1-D wavelet')
        ylabel('Synthetic voltage')
        xlabel('Sample index')
        subplot(2,1,2)
        plot([X(:,1),out.multiscalePCA(:,1),out.wavelet2D(:,1)])
        legend('Clean','Multiscale PCA','2-D wavelet')
        ylabel('Synthetic voltage')
        xlabel('Sample index, period 1')
    end
end
end
