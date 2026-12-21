# 扩频激电测量中的自适应干扰压制与极化率成像

[English](README.md) · [论文与代码对照](docs/methods.md) · [合成数据与模型](synthetic/README.md) · [波形数据集](synthetic/data/waveforms/README.md) · [图号对照](docs/figure-index.md)

*Improving Polarizability Imaging Through Adaptive Interference Suppression in Spread-Spectrum Induced Polarization Surveys*

扩频激电（SSIP）测量反复发射同一段编码电流。比较不同周期的电压响应，可以观察哪些变化会随激励重复，哪些变化只出现在个别时段。一次突发干扰可能污染整个周期，孤立尖峰则可能只影响几个采样点。这个项目研究如何根据一条记录中同时出现的干扰，选择合适的处理方法，并检查处理后相位和极化率图像的变化。

![从扩频激电采集、合成数据生成、干扰识别到成像验证的流程](docs/figures/01-workflow.png)

**图 1　研究思路。** 上部展示发射波形、谐波和四类干扰。中部展示合成训练数据和多标签识别如何指导处理。下部从波形和相位估计延伸到反演图像与钻孔对照。

## 数据获取

**合成数据**　[合成方法与参数](docs/synthesis.md) · [下载完整波形并查看读入示例](synthetic/data/waveforms/README.md) · [查看 768 条记录的特征和标签](synthetic/data/waveforms/features_768.csv)

公开样例共 768 条，均为重新生成的合成记录。M3 和 M5 共 512 条，采用论文中的 10 个周期、每周期 256 秒。M6 另有 256 条，每周期 64 秒，用于扩展实验。每种配置均覆盖 16 种干扰组合，每种组合各 16 条。仓库内的 48 条预览已计入总数。

**实测数据**　仓库只展示已获准公开的成图。申请获取实测数据，请联系通讯作者 [Rujun Chen](mailto:chrujun@csu.edu.cn)（chrujun@csu.edu.cn）。

## 快速运行

在仓库根目录用 Python 环境执行以下命令。两项测试都可以在 CPU 上运行，无需预训练权重。

```sh
python -m pip install -r synthetic/requirements.txt
python synthetic/smoke_test.py
python synthetic/check_waveforms.py
python synthetic/responses.py
```

上述命令检查正演、模型结构、数据划分和阈值判定，复算 48 条合成波形的特征，并演示相对相位与视极化率的计算。还可以读取单独提供的 [M6 NumPy 示例](synthetic/data/M6_demo.npz)，或运行以下命令将新生成的数据保存到 `synthetic/runs/`。

```sh
python synthetic/simulate.py --model M3 --per-class 1 --seed 31415 --waveforms
```

### 在本地训练模型

本版本提供[训练代码](synthetic/train.py)和模型结构，不附预训练权重。默认采用论文公式中的平均二元交叉熵。各标签的判定阈值由校准集上的 Youden 指数确定，分数达到或超过阈值时赋予该标签。下列命令在 CPU 上训练一轮 M3，用于检查流程。

```sh
python synthetic/train.py --model M3 --per-class 16 --epochs 1 --device cpu
```

默认按约 70%、15%、15% 划分训练集、校准集和测试集。这是公开示例采用的划分。M5 和 M6 可加 `--protocol archived` 使用原笔记本中的加权损失和严格大于判据。该模式仅报告校准集表现。详见[训练设置](synthetic/README.md)。每次训练生成的权重和标准化参数均留在本地的 `synthetic/runs/` 下，Git 默认忽略该目录。

### MATLAB 示例

在 MATLAB 中将当前目录设为仓库根目录，运行以下命令。

```matlab
addpath('matlab')
results = run_ssip_demos(true);
selection = demo_selective_ssip();
check_ssip_methods
```

四个示例各用一组输入，便于独立观察每种处理的作用。把参数改为 `false` 可关闭绘图。运行 `run_ssip_demos(true, true)` 可另外比较小波方法，需要 Wavelet Toolbox。[check_ssip_methods](matlab/check_ssip_methods.m) 检查四种处理规则及 48 条合成样例。

`demo_selective_ssip` 使用已知合成标签检验[模块选择](matlab/apply_ssip_labels.m)。全零标签保留输入原样。对同时含 Burst 和 Spike 的示例，先筛选出 10 个周期中的 7 个，再做 Hampel 稳健叠加。[方法对照](docs/methods.md)另附如何传入本地模型预测的示例。

| 标签 | 干扰与方法 | 可检查的结果 |
| --- | --- | --- |
| Trend | [改进经验模态分解去除基线漂移](matlab/modified_emd/README.md) | 25 个周期的已知趋势与估计趋势 |
| Burst | [波形匹配筛选周期](matlab/waveform_matching/README.md) | 每个周期的电流–电压相关系数、阈值和保留标记 |
| Spike | [Hampel 稳健估计](matlab/robust_estimation/README.md) | 同一采样位置上 10 个周期的普通均值与稳健估计 |
| White | [奇异值收缩及可选小波对比](matlab/pca_wavelet/README.md) | 10 个周期在加噪前、加噪后和重建后的波形 |

## 模型如何识别干扰

![Cole–Cole 正演、叠加干扰和标签组合](docs/figures/02-synthetic-records.png)

**图 2　合成数据与标签。** 以 Cole–Cole 模型生成的电压为参考，分别控制四种干扰是否加入，共有 1 种无干扰、4 种单一干扰和 11 种混合干扰。图中的 `[1, 0, 1, 1]` 表示同时加入基线漂移、尖峰和宽带随机噪声。

![特征标记 Transformer 结构](docs/figures/03-feature-token-transformer.png)

**图 4　特征之间的联系。** 图号沿用论文。模型把 8 个物理特征和 12 个统计特征分别编码，通过自注意力分析它们在同一条记录中的关系。图中以同时预测基线漂移和尖峰为例，分数仅作示意。

<!--
## 从野外预测到反演图像

![S54 与 L40 各六道记录的周期电压均值和模型输出](docs/figures/04-field-predictions.png)

**图 11　S54 与 L40 的干扰预测。** 橙线显示每个周期的电压均值。圆点表示分数达到该列的判定阈值。12 道中有 11 道同时获得多个标签。S54 的 V5 末段电压均值明显下降，模型仅给出 Burst 标签。野外数据缺少独立干扰真值，因此不能把分数直接当作识别准确率。

以下两幅 S54 图从左到右依次是原始数据、多周期叠加和自适应压制。上排为视电阻率的常用对数，下排为相对相位（mrad）。比较幅值时需留意各子图的色标。

![S54 测线 F1 视电阻率和相对相位](docs/figures/05-s54-f1.png)

**图 17　S54 的 F1 通道。** 右列部分相位突变减弱，上排仍能辨认出两条倾斜的低视电阻率带。

![S54 测线 F4 视电阻率和相对相位](docs/figures/06-s54-f4.png)

**图 18　S54 的 F4 通道。** 两条低视电阻率带在 F4 上同样可见。与图 17 下排对照，可以观察不同频率通道的相位起伏。两幅图均展示反演前的视响应。

![伏牛山 L40 测线反演结果与 BH-1 和 BH-2 钻孔对照](docs/figures/07-l40-inversion.png)

**图 27　伏牛山 L40 的 F1 通道。** 上排为反演电阻率，下排为极化率（%），红色虚线圈标出钻孔揭露的铜矿化区段。右列的高极化率异常沿 BH-1 向下延伸，并在 BH-2 附近接近标高 −500 m 的矿化区段。两孔之间的矿化连续性仍需其他资料约束。
-->

## 资料范围

- [可运行的笔记本](synthetic/notebooks/) 默认关闭训练。M3 按实验笔记中的采样配置和共享模型重建。原始训练数组、数据划分和 XGBoost、MLP 对比实验的完整实现尚未找到，不能据此精确复现论文图 9 和图 10 的数值。
<!--
- 图 11 的干扰标签来自事后分析，无法据此确定历史反演时实际调用了哪些处理模块。图 17、18、27 为既有结果，运行示例不会重新生成这些视响应图与反演图。
-->
- 所有演示均使用合成输入。实测波形、野外数据的衍生数值表和反演工程均不公开。
