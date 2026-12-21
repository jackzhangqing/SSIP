# How the synthetic SSIP records were generated

[中文说明](#合成步骤) · [Waveform files and array names](../synthetic/data/waveforms/README.md) · [Source code](../synthetic/simulate.py)

The released collection is a fresh simulation with one distinct random seed per record. All currents and voltages are synthetic. M3 (64 Hz) and M5 (15 Hz) use ten 256 s periods, matching the period length in Table 1. M6 (15 Hz) adds a short-period experiment with ten 64 s periods. No field waveform, site geometry or measured current template enters the generation process.

## 1. Define one excitation period

For each sampling configuration, let $T$ be the period in seconds and $N$ its sample count. Evaluate the coded excitation with 8,000 harmonics. The coefficient of harmonic $n$ is

$$
b_n=\frac{2}{n\pi}\left[1-2\left(
\cos\frac{7n\pi}{16}-\cos\frac{8n\pi}{16}
+\cos\frac{11n\pi}{16}-\cos\frac{12n\pi}{16}
+\cos\frac{13n\pi}{16}\right)+\cos(n\pi)\right].
$$

The simulator retains the sine sign convention of the original experiments. An inverse discrete Fourier transform evaluates the sampled sums efficiently. Harmonics in the same discrete frequency bin are added together, including those above the sampling Nyquist frequency that fold onto the sampled grid. This reproduces the original discrete series.

## 2. Calculate the clean voltage

Draw independent uniform variates for $\log_{10}(Z_0/\Omega)$ in $[1,4)$, intrinsic chargeability $M$ in $[0,1)$, exponent $c$ in $[0,1)$ and $\log_{10}(\tau/\mathrm{s})$ in $[-3,4)$. Here $Z_0$ is the zero-frequency impedance and $\tau$ the relaxation time. For angular frequency $\omega_n=2\pi n/T$, the complex impedance is

$$
Z_n = Z_0\left[1-M\left(1-\frac{1}{1+(\mathrm{i}\omega_n\tau)^c}\right)\right].
$$

The current and clean voltage at sample $k$ follow from the same coefficients.

$$
I_k=-\operatorname{Im}\sum_{n=1}^{8000} b_n e^{2\pi\mathrm{i} n k/N},
\qquad
U_k^0=-\operatorname{Im}\sum_{n=1}^{8000} b_n Z_n e^{2\pi\mathrm{i} n k/N}.
$$

Repeat the two templates ten times. Divide each trace by its own RMS amplitude plus $10^{-8}$ and multiply it by an independent random scale in $[0.8,1.2)$. This normalization removes absolute amplitude information. The waveforms support interference experiments and should not be interpreted as calibrated voltage or current measurements.

## 3. Add disturbances to the voltage

The four-bit code selects the active terms in the order **Trend, Burst, Spike, White**. Current is unchanged. For $L=10N$ samples, let $t$ span the unit interval and let $e$ be a length-$L$ vector of independent uniform draws on $[-1,1)$.

| Term | Implementation |
| --- | --- |
| Trend | A sinusoid with random phase origin and frequency, a centered cubic polynomial and a centered exponential decay |
| Burst | Eight sorted random sample positions define four intervals. Within them, multiply independent standard normal draws by $0.4e$. Values outside the intervals are zero |
| Spike | Draw between 1 and $\lfloor L/1000\rfloor$ sample positions with replacement. At those positions, multiply the same envelope $e$ by one random factor in $[-1,6)$ |
| White | An independent uniform sequence on $[-1,1)$ times a random amplitude in $[0,0.2)$ |

The code draws all four components before selecting the active ones. Each active component receives a further independent scale in $[0.7,1.3)$. Burst and Spike share the random envelope. White denotes broadband uniform noise in these simulations. Labels record which terms were switched on, independently of how visible they appear in a plot.

## 4. Balance and reproduce the sample

Three configurations × 16 combinations × 16 replicates give **768 records**. The seed for a record is `7300000 + 10000 * model_number + 100 * label_code + replicate - 1`. The model number is 3, 5 or 6. Replicates start at one. For example, M3 with code 4 and replicate 1 uses seed 7330400 and contains only Burst. A clean record has code 0. Code 15 activates every term.

The [generator](../synthetic/build_waveforms.py) stores the clean reference and current as single periods because they repeat exactly. It stores the entire perturbed voltage. Repeating each reference ten times recovers the full stored waveforms. Subtract the repeated clean reference from the perturbed trace to obtain the summed interference.

## 合成步骤

1. 每条记录独立抽取一组 Cole–Cole 参数，在对应采样网格上用 8,000 个谐波计算编码电流和无干扰电压。M3、M5 采用论文表 1 的 256 秒周期，M6 是 64 秒周期的扩展示例。
2. 将电流和电压各重复 10 个周期，独立按均方根归一化并随机缩放。输出为归一化量，不能直接当作有物理单位的实测幅值。
3. 按基线漂移、突发干扰、尖峰和宽带随机噪声的顺序生成四个分量，再按四位标签叠加到电压。突发干扰和尖峰共用随机包络。White 在这批模拟中采用均匀分布。
4. 每种采样配置均包含全部 16 种组合，每种组合有 16 个独立种子。每条样本可通过配置、标签和种子追溯。三个小样文件各选取每种组合的第一条，包含在 768 条之内。
