# 贝叶斯决策作业 · 航拍图像水体分割

本作业用 Fig1–Fig3 的人工标注训练水体分类器，在 Fig4 上按像素评估分割。第 1 问使用批量训练的多元高斯贝叶斯，第 2 问使用逐图更新的 Dirichlet 朴素贝叶斯，第 3 问使用线性和 RBF SVM 作对照。

## 运行指南

以下命令在仓库根目录执行。当前结果的记录环境为 Python 3.10.12。已有 Python 环境时可直接安装依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 1. 查看或修改人工标注

四张原图在 [picture/](picture/)，多边形坐标保存在 [annotations.json](annotations.json)，训练和评估读取 [masks/](masks/) 中对应的二值掩膜。项目已提供这三类输入，直接复现实验可跳到训练步骤。

```bash
# 从现有多边形重新生成 Fig1–Fig4 的掩膜
python annotate.py

# 导出标注总览、边界叠加图和多边形图
python annotate.py --preview

# 在桌面窗口编辑一张图，可将 Fig1 换成 Fig2、Fig3 或 Fig4
python annotate.py --edit Fig1
```

交互编辑需要支持 Tkinter 的 Python 和可用的桌面显示。左键依次放置多边形顶点，至少三个点后按 `W` 添加水体，或按 `L` 从已有水体中扣除非水体区域。右键撤销最后一个待提交顶点，`U` 撤销待提交顶点或最近一个多边形，`R` 清空当前图的编辑内容。提交完当前多边形后按 `S` 保存，`Esc` 放弃该次编辑。保存会更新 `annotations.json` 中对应图像的坐标及其掩膜。

![Fig1–Fig4 人工标注总览](annotation_preview/overview.png)

*标注预览。青色为水体，绿色线框为水体多边形，红色线框为扣除的非水体多边形。*

### 2. 训练、测试和生成结果图

```bash
# 完整复现三问，包含最小风险、形态学以及第一问总对比图
python experiments.py --risk-comparison --morphology

# 输出到新目录，保留仓库中已有的结果
python experiments.py --risk-comparison --morphology --output results_reproduced

# 单独复现第 2 问的分箱对照
python compare_sequential_binning.py --output results_reproduced/02_sequential_dirichlet_bayes/binning_comparison

# 单独复现第 2 问的首图分箱纹理特征补充对照
python compare_dirichlet_texture.py
```

完整流程已包含分箱对照。主脚本默认从 `picture/` 和 `masks/` 读取数据，可用 `--images` 和 `--masks` 指定其他输入目录。独立分箱脚本默认读取仓库中的这两个目录。主脚本写入三个分题目录，独立分箱脚本的 `--output` 指向分箱对照子目录本身。纹理补充对照由独立脚本生成，默认写入第二问的 `texture_comparison/`，也可用 `--output` 指定目录。

| 代码 | 用途 |
|---|---|
| [annotate.py](annotate.py) | 编辑多边形、栅格化掩膜、导出预览 |
| [features.py](features.py) | 切分图像块、提取 Lab 及纹理特征、生成训练标签 |
| [bayes.py](bayes.py) | 高斯贝叶斯、Dirichlet 朴素贝叶斯和风险阈值 |
| [experiments.py](experiments.py) | 训练与评估三问模型，导出表格、掩膜及拼图 |
| [compare_sequential_binning.py](compare_sequential_binning.py) | 比较序贯分箱策略、阶段表现及风险设置 |
| [compare_dirichlet_texture.py](compare_dirichlet_texture.py) | 比较首图分箱 Dirichlet 贝叶斯的原始 5 维与纹理 9 维特征 |

各模型目录的 `mask.png` 是白水体、黑非水体的二值预测，`overlay.png` 是青色水体叠加图，`errors.png` 用红色标误报、蓝色标漏检。贝叶斯模型还保存 `water_probability.png` 热图和 `water_probability.npy` 概率矩阵。

## 数据和评估设置

每张图为 1,000 × 1,000 像素，切成 15,625 个 8 × 8 图像块。每块提取 5 个特征，即 Lab 三通道均值、亮度标准差和亮度平均绝对相邻差。训练块的水体覆盖率达到 80% 时标为水体，低于或等于 20% 时标为非水体，中间的混合块不参与训练。

| 图像 | 用途 | 水体训练块 | 非水体训练块 | 忽略训练块 | 标注水体像素 |
|---|---|---:|---:|---:|---:|
| Fig1 | 训练 | 9,488 | 6,012 | 125 | 610,057 |
| Fig2 | 训练 | 6,496 | 8,950 | 179 | 420,679 |
| Fig3 | 训练 | 6,564 | 8,858 | 203 | 425,346 |
| Fig4 | 测试 | — | — | — | 171,598 |

共使用 **46,368 个有效训练块**。Fig4 的 171,598 个水体像素占全图 **17.16%**。预测时把块级标签展开到像素，再和 Fig4 人工掩膜比较。以下表格中的 IoU、F1、精确率、召回率和准确率均以百分比表示。IoU 为预测水体与人工水体的交集除以并集。分箱数、漏检代价和 SVM 参数的验证在 Fig1–Fig3 上按图留一进行。原始数据统计见 [data_summary.csv](results/03_svm_linear_rbf/cross_question_comparison/data_summary.csv)。

## 第 1 问 · 多元高斯贝叶斯

合并 Fig1–Fig3 训练，对水体和非水体分别拟合多元高斯分布，用训练样本的类别频率估计先验，再计算每块是水体的后验概率。误报代价固定为 1，漏检代价越高，判为水体的阈值越低。后处理从阈值 0.5 的原始预测出发，在块网格上用 3 × 3 结构元先开后闭。

| 方案 | 阈值 | IoU | F1 | 精确率 | 召回率 | 准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 最小错误率 | 0.500 | 56.70% | 72.37% | 73.03% | 71.72% | 90.60% |
| 最小风险 · 固定两倍漏检代价 | 0.333 | 56.90% | 72.53% | 69.83% | 75.45% | 90.19% |
| 最小风险 · 留一验证选四倍漏检代价 | 0.200 | 56.50% | 72.20% | 66.61% | 78.82% | 89.59% |
| 原始预测 + 形态学 | 0.500 | 58.77% | 74.03% | 88.30% | 63.73% | 92.33% |

![第一问高斯贝叶斯总对比](results/01_gaussian_bayes/gaussian_comparison.png)

*图 1 · (a) Fig4 人工真值，(b) 最小错误率，(c) 固定两倍漏检代价，(d) 留一验证选代价，(e) 形态学后处理。*

固定两倍漏检代价将召回率从 **71.72%** 提高到 **75.45%**，IoU 仅增加 **0.20 个百分点**。形态学后处理将误报从 **45,449** 个降到 **14,486** 个像素，IoU 提升至本问最高的 **58.77%**，召回率降至 **63.73%**。逐项指标见 [风险决策表](results/01_gaussian_bayes/minimum_risk/risk_comparison.csv)和[形态学结果表](results/01_gaussian_bayes/morphology_comparison.csv)。

## 第 2 问 · 序贯 Dirichlet 朴素贝叶斯

按 Fig1 → Fig2 → Fig3 到达顺序累计训练，每个阶段都在 Fig4 上评估。模型将连续特征分箱后统计每类各箱频数，采用 Dirichlet 加 1 平滑。首图分箱用第一张到达图的特征分位数设定边界，固定物理分箱使用预先给定的数值边界，累计重分箱每次用已到达样本重新估计边界并重算计数。首图分箱的序贯累加与同边界下的批量训练得到完全相同的计数和后验概率。

### 序贯阶段

下表统一使用 8 箱和 0.5 阈值，表内为 Fig4 水体 IoU。

| 分箱策略 | Fig1 · 15,500 块 | Fig1–2 · 30,946 块 | Fig1–3 · 46,368 块 |
|---|---:|---:|---:|
| 首图分箱 | 67.66% | 71.04% | 57.86% |
| 固定物理分箱 | 71.68% | 65.79% | 74.98% |
| 累计重分箱 | 67.66% | 65.38% | 72.06% |

![第二问首图分箱的三阶段预测](results/02_sequential_dirichlet_bayes/sequential_stages/sequential_comparison.png)

*图 2 · (a) 人工真值，(b)–(d) 首图分箱模型依次用 Fig1、Fig1–2、Fig1–3 累计更新后的预测。*

![第二问三种分箱的原始预测](results/02_sequential_dirichlet_bayes/binning_comparison/comparison.png)

*图 3 · (a) 人工真值，(b) 首图分箱，(c) 固定物理分箱，(d) 累计重分箱。三个模型均已使用 Fig1–Fig3，并采用 0.5 阈值。*

### 最终模型的决策与后处理

| 分箱策略 | 设置 | 阈值 | IoU | F1 | 精确率 | 召回率 |
|---|---|---:|---:|---:|---:|---:|
| 首图分箱 | 最小错误率 | 0.500 | 57.86% | 73.31% | 86.82% | 63.44% |
| 首图分箱 | 固定两倍漏检代价 | 0.333 | 60.09% | 75.07% | 84.79% | 67.36% |
| 首图分箱 | 留一验证选代价 | 0.333 | 60.09% | 75.07% | 84.79% | 67.36% |
| 首图分箱 | 形态学后处理 | 0.500 | 43.11% | 60.25% | 98.11% | 43.47% |
| 固定物理分箱 | 最小错误率 | 0.500 | 74.98% | 85.70% | 87.69% | 83.79% |
| 固定物理分箱 | 固定两倍漏检代价 | 0.333 | 74.14% | 85.15% | 84.73% | 85.58% |
| 固定物理分箱 | 留一验证选代价 | 0.200 | 69.98% | 82.34% | 78.91% | 86.08% |
| 固定物理分箱 | 形态学后处理 | 0.500 | 78.47% | 87.94% | 96.69% | 80.64% |
| 累计重分箱 | 最小错误率 | 0.500 | 72.06% | 83.76% | 85.99% | 81.65% |
| 累计重分箱 | 固定两倍漏检代价 | 0.333 | 71.31% | 83.25% | 83.51% | 83.00% |
| 累计重分箱 | 留一验证选代价 | 0.250 | 70.41% | 82.63% | 81.91% | 83.37% |
| 累计重分箱 | 形态学后处理 | 0.500 | 77.37% | 87.24% | 97.71% | 78.79% |

![第二问三种分箱在同一组决策与后处理设置下的对比](results/02_sequential_dirichlet_bayes/binning_comparison/aligned_comparison.png)

*图 4 · 三行依次为首图分箱、固定物理分箱、累计重分箱。每行从左到右为人工真值、最小错误率、固定两倍漏检代价、留一验证选代价、形态学后处理。*

加入 Fig3 后，首图分箱的 IoU 从 **71.04%** 降至 **57.86%**，固定物理分箱则从 **65.79%** 升至 **74.98%**。固定物理分箱加形态学取得本问最高的 **78.47% IoU**，精确率为 **96.69%**，召回率为 **80.64%**。同一后处理在首图分箱上使召回率降至 **43.47%**。

首图分箱和累计重分箱各试验了 4、6、8、12、16 箱，两者均在 8 箱取得各自最高的平均留一 IoU，分别为 **84.01%** 和 **83.43%**。固定物理 8 箱的平均留一 IoU 为 **83.58%**。三种模型留一验证选出的漏检代价依次为 **2、4、3**。完整记录见 [阶段结果](results/02_sequential_dirichlet_bayes/binning_comparison/stages.csv)、[最终对照](results/02_sequential_dirichlet_bayes/binning_comparison/aligned_comparison.csv)、[分箱数验证](results/02_sequential_dirichlet_bayes/binning_comparison/validation_summary.csv)和[批量一致性核验](results/02_sequential_dirichlet_bayes/sequential_stages/batch_check.json)。

### 补充实验 · 首图分箱的 5 维与 9 维纹理特征

9 维方案在原始特征上增加四项块内统计量，即 `a*` 和 `b*` 的标准差、亮度的 P90−P10、水平与垂直方向平均绝对亮度差之差的绝对值。两组都沿用首图分位数 8 箱、0.5 判定阈值和 3 × 3 块网格先开后闭。留一验证的每一折都用该折的首张训练图确定分箱边界。

| 特征 | 输出 | 平均留一 IoU | Fig4 IoU | Fig4 召回率 |
|---|---|---:|---:|---:|
| 原始 5 维 | 原始预测 | 84.01% | 57.86% | 63.44% |
| 纹理 9 维 | 原始预测 | 84.78% | 68.14% | 80.81% |
| 原始 5 维 | 形态学后处理 | 86.46% | 43.11% | 43.47% |
| 纹理 9 维 | 形态学后处理 | 87.39% | 74.63% | 78.36% |

![首图分箱的 5 维与 9 维纹理特征对比](results/02_sequential_dirichlet_bayes/texture_comparison/comparison.png)

*图 5 · (a) Fig4 人工真值，(b) 原始 5 维预测，(c) 纹理 9 维预测，(d) 原始 5 维加形态学，(e) 纹理 9 维加形态学。*

同样做形态学后处理时，纹理扩展使首图分箱的 Fig4 IoU 提高 **31.52 个百分点**。本组最高 IoU 为 **74.63%**，第 2 问所有方案中最高的是原始 5 维固定物理分箱加形态学，IoU 为 **78.47%**。完整结果见 [Fig4 指标](results/02_sequential_dirichlet_bayes/texture_comparison/fig4_metrics.csv)、[留一验证汇总](results/02_sequential_dirichlet_bayes/texture_comparison/validation_summary.csv)和[逐折明细](results/02_sequential_dirichlet_bayes/texture_comparison/validation_folds.csv)。

## 第 3 问 · 线性与 RBF SVM

SVM 使用相同的 5 维块特征，标准化器在各留一折的训练图上独立拟合。线性 SVM 选中 `C=0.1`，平均留一 IoU 为 **84.39%**。RBF SVM 选中 `C=0.1、gamma=0.1`，平均留一 IoU 为 **93.25%**。选定参数后，用 Fig1–Fig3 全部有效训练块拟合最终模型。

| 方案 | IoU | F1 | 精确率 | 召回率 | 准确率 |
|---|---:|---:|---:|---:|---:|
| 线性 SVM · 原始 | 70.21% | 82.50% | 79.32% | 85.94% | 93.74% |
| 线性 SVM + 形态学 | 78.68% | 88.07% | 91.93% | 84.52% | 96.07% |
| RBF SVM · 原始 | 69.28% | 81.85% | 78.43% | 85.59% | 93.49% |
| RBF SVM + 形态学 | 76.84% | 86.90% | 90.28% | 83.77% | 95.67% |

![第三问 SVM 与两种贝叶斯模型的原始预测对比](results/03_svm_linear_rbf/cross_question_comparison/model_comparison.png)

*图 6 · (a) 人工真值，(b) 高斯贝叶斯，(c) 序贯 Dirichlet 贝叶斯（固定物理 8 箱），(d) 线性 SVM，(e) RBF SVM。四种模型的原始 IoU 分别为 56.70%、74.98%、70.21%、69.28%。*

线性 SVM 加形态学后的 **78.68% IoU** 是本次 Fig4 已测方案中的最高值，比固定物理分箱加形态学的 **78.47%** 高约 **0.21 个百分点**。前者漏检更少（26,566 对 33,227 个像素），后者误报更少（4,733 对 12,728 个像素）。可直接查看[线性 SVM 后处理叠加图](results/03_svm_linear_rbf/linear/morphology/overlay.png)和[RBF SVM 后处理叠加图](results/03_svm_linear_rbf/rbf/morphology/overlay.png)。指标与参数见 [SVM 验证表](results/03_svm_linear_rbf/svm_validation.csv)、[SVM 后处理表](results/03_svm_linear_rbf/morphology_comparison.csv)和[跨模型对照表](results/03_svm_linear_rbf/cross_question_comparison/model_comparison.csv)。

### 跨题补充 · 第 1、2 问的风险决策

![高斯贝叶斯与固定物理分箱贝叶斯的风险决策对比](results/03_svm_linear_rbf/cross_question_comparison/risk_comparison.png)

*图 7 · (a) 人工真值，(b)–(d) 高斯贝叶斯，(e)–(g) 固定物理 8 箱 Dirichlet 贝叶斯。两组均依次展示最小错误率、固定两倍漏检代价、留一验证选代价。*

跨题拼图按三种 8 箱策略在 Fig4 上的原始 IoU 选择固定物理分箱作展示代表。风险图中该模型的三种决策 IoU 依次为 **74.98%、74.14%、69.98%**，对应召回率为 **83.79%、85.58%、86.08%**。降阈值使它检出更多水体，同时增加误报。所有排名均描述当前 Fig4 的结果，Fig4 曾用于早期探索，模型间的小幅差异仍需更多独立图像验证。完整数据见[跨题风险对照表](results/03_svm_linear_rbf/cross_question_comparison/risk_comparison.csv)。
