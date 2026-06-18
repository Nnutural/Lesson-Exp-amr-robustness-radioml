# 第四章 实验与分析

## 4.1 实验设置（Experimental Setup）

本章实验旨在以可复现的方式系统评估基于深度学习的自动调制识别（Automatic Modulation Recognition，AMR）模型在通信约束下对对抗扰动的脆弱性，以及推理阶段防御的有效性。所有结果均来自单次完整 run（`run_id = 20260618-110327`），配置文件 `configs/standard.yaml` 与运行时落盘的 `outputs/20260618-110327/config_resolved.yaml`、运行摘要 `outputs/20260618-110327/summary.json` 共同给出本实验的最终口径。下述各小节按数据集、模型、训练、攻击、防御、指标和复现信息依次说明，确保仅依本节内容即可复现主要实验结果。

### 4.1.1 数据集与预处理

本研究使用公开 RadioML 2016.10A 数据集（`data/RML2016.10a_dict.pkl`），其内容以 `(modulation, snr)` 元组为键、对应一段 I/Q 采样块为值，符合 `src/amr_robustness/data/radioml.py` 中 `load_radioml2016a` 的加载约束。数据集涵盖 11 类调制方式，按 `per_class_accuracy.csv` 中的命名为：8PSK、AM-DSB、AM-SSB、BPSK、CPFSK、GFSK、PAM4、QAM16、QAM64、QPSK 与 WBFM<!-- per_class_accuracy.csv -->。信噪比（Signal-to-Noise Ratio，SNR）覆盖 $-20$ dB 至 $+18$ dB，步长 2 dB，共 20 个 SNR 点；每个样本以 2 维 I/Q 复采样表示，最终统一形状为 `(num_examples, 2, 128)`，即每个样本由长度 $L=128$ 的同相分量与正交分量组成。本轮数据规模为 220 000 个样本，全部读入内存。

加载器在 `(n, 2, L)` 与 `(n, L, 2)` 两种存储顺序之间做了自适应转换（参见 `_coerce_signal_block`），统一对外暴露 `(N, 2, L)` 的张量布局，从而保证 1D 卷积模型的输入维度一致性。`load_radioml2016a` 完成读入后，本实验未对 I/Q 信号做额外的幅度归一化、滤波或重采样：当前材料中也未显示存在其他预处理步骤，因此模型直接以原始 RadioML I/Q 样本作为输入。

数据划分采用分层随机抽样，由 `src/amr_robustness/data/splits.py` 中的 `stratified_train_val_test_split` 实现，按 `(modulation, snr)` 联合分层，使每个层内训练/验证/测试比例严格为 `0.6/0.2/0.2`；随机种子在 `configs/standard.yaml` 中固定为 `seed = 42`。最终测试集每个 SNR 点包含 2 200 个样本，11 类 × 20 SNR 共 220 000 个样本中约 44 000 个进入测试集，与 `accuracy_by_snr.csv` 中每行 `num_examples=2200` 一致<!-- accuracy_by_snr.csv -->。

### 4.1.2 模型架构

本轮主结果训练并评估了一种轻量级 1D 卷积神经网络（CNN），实现位于 `src/amr_robustness/models/cnn.py` 的 `SimpleCNN` 类。该模型接受形状为 `(B, 2, 128)` 的 I/Q 张量，特征提取部分由三段「Conv1d $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU」级联构成，通道数依次为 32、64 与 128，卷积核大小分别为 7、5、3，对应填充使每段输出长度在池化前与输入对齐；前两段后接 `MaxPool1d(kernel_size=2)`，第三段后接 `AdaptiveAvgPool1d(1)`，将时间维压缩为长度 1。分类头为「`Flatten` → `Dropout(p=0.2)` → `Linear(128, 11)`」，输出 11 类调制方式的 logits。所有卷积层禁用偏置项，逐层 BN 稳定 I/Q 信号在低 SNR 区的统计分布。

项目代码 `src/amr_robustness/models/resnet.py` 中预留了 Lightweight ResNet1D 作为扩展模型，配置文件 `models: [cnn, resnet]` 中亦同时声明了 CNN 与 ResNet 两个模型，但 `summary.json` 表明本轮 `attacks_completed` 与 `defenses_completed` 均仅在 `model = cnn` 上执行；ResNet 在本次主结果中未参与训练与评估，因此后续报告与分析均围绕 CNN 展开。

### 4.1.3 训练配置

训练流程由 `src/amr_robustness/training/train.py` 的 `fit` 函数驱动，每个 epoch 依次执行 `train_one_epoch` 与 `evaluate_model`，并以验证集 accuracy 为监控指标维护两份 checkpoint：`best_model.pt` 对应历史最高验证准确率（`monitor = "accuracy"`、`maximize = True`），`last_model.pt` 对应最后一轮权重。两者均落盘于 `outputs/20260618-110327/checkpoints/`，最终评估与攻击均加载 `best_model.pt`。

本轮实际训练超参数完整落盘于 `config_resolved.yaml`：

| 配置项 | 值 | 来源 |
|---|---|---|
| 模型 | `cnn`（`SimpleCNN`） | `summary.json`, `config_resolved.yaml` |
| 训练样本规模 | 132 000（划分比 0.6） | `splits.py`、`accuracy_by_snr.csv` 反推 |
| 训练轮数 | 20 epochs | `config_resolved.yaml` |
| 批量大小 | 256 | `config_resolved.yaml` |
| 学习率 | $1.0\times 10^{-3}$ | `config_resolved.yaml` |
| 随机种子 | 42 | `config_resolved.yaml` |
| 监控指标 | 验证 accuracy（取最大） | `training/train.py` |

具体优化器、损失函数与梯度裁剪策略由 `fit` 的调用方在 CLI 中传入；本节仅引述 `train.py` 中通用框架与 `config_resolved.yaml` 中实际生效的参数，硬件平台（GPU 型号、CUDA 版本、训练耗时）在当前 `summary.json`、`config_resolved.yaml` 与 `RESULTS_20260618-110327.md` 中均未给出，本文不作猜测，留作后续可复现报告补充。

### 4.1.4 攻击方法与参数

为反映通信侧的真实约束，本研究刻意避开图像领域常用的 $L_\infty$/$L_2$ 球形约束，转而以 **信号扰动比（Signal-to-Perturbation Ratio，SPR）** 作为对抗扰动的功率上限。SPR 在 `src/amr_robustness/attacks/constraints.py` 中由 `compute_spr_db` 实现，对于干净信号 $x$ 与扰动 $\delta$ 定义为：

$$
\mathrm{SPR}_{\mathrm{dB}} = 10\log_{10}\frac{P_{\mathrm{signal}}}{P_{\mathrm{perturbation}}}
= 10\log_{10}\frac{\mathbb{E}\big[\lVert x\rVert_2^2\big]}{\mathbb{E}\big[\lVert\delta\rVert_2^2\big]}.
$$

SPR 越高扰动越弱，与通信链路中常用的「干扰功率比信号功率低多少 dB」的工程口径直接对应。`scale_perturbation_to_spr` 与 `project_perturbation_to_spr` 分别提供「精确缩放」与「功率投影」两种约束方式：前者将一次性扰动严格调到目标 SPR，后者保证迭代步内扰动功率不超出预算。

具体攻击：

- **FGSM（Fast Gradient Sign Method）**：实现位于 `src/amr_robustness/attacks/fgsm.py` 的 `fgsm_attack`。其工作流程为对干净样本上的损失求一阶梯度，取符号方向 $\mathrm{sign}(\nabla_x \mathcal{L})$ 作为扰动方向，再调用 `scale_perturbation_to_spr` 将该方向上的扰动精确缩放到目标 SPR；扰动结果经 `nan_to_num` 处理后与原信号相加。本轮在 `spr_db = 10` dB 下实际执行了 FGSM 攻击，结果记为 `fgsm@10dB`。
- **PGD（Projected Gradient Descent）**：实现位于 `src/amr_robustness/attacks/pgd.py` 的 `pgd_attack`。每步沿梯度符号方向以步长 $\alpha = 1/\mathrm{steps}$ 增量更新扰动，并在每步末用 `scale_perturbation_to_spr` 与 `project_perturbation_to_spr` 双重约束保证总扰动功率不超过 SPR 预算；本轮使用 $\mathrm{steps}=5$，未启用随机初始化（`random_start = False`），在 `spr_db = 10` dB 下完成，结果记为 `pgd@10dB`。

`standard.yaml` 与 `config_resolved.yaml` 中均预留了 `spr_db: [10, 15, 20]` 的 SPR 网格，但 `summary.json` 的 `attacks_completed` 字段明确显示本轮仅落盘了 `fgsm@10dB` 与 `pgd@10dB`，因此本文不报告 15 dB 与 20 dB 网格上的攻击结果，相关讨论亦严格限定在 10 dB 这一最强约束点。

### 4.1.5 防御方法

本轮主结果围绕一种推理阶段防御：**高斯平滑（Gaussian Smoothing）**。实现位于 `src/amr_robustness/defenses/noise.py` 的 `predict_with_smoothing`：对每个测试样本独立采样 $n$ 份加性高斯噪声 $\eta\sim\mathcal{N}(0,\sigma^2 I)$ 注入到 I/Q 信号上，分别得到 logits 后做平均再取 argmax；本轮 `defense_metrics.csv` 落盘的高斯标准差为 $\sigma = 0.01$<!-- defense_metrics.csv -->。它属于推理阶段的随机化防御，**不修改训练过程，也不重新训练模型**，不应被解释为对抗训练。作为无防御参考的标准训练（Standard Training）即第 4.1.3 节中描述的 `SimpleCNN`，用于和高斯平滑直接对比。

源码 `src/amr_robustness/defenses/adv_training.py`（FGSM adversarial training）与 `src/amr_robustness/defenses/label_smoothing.py`（label smoothing）均已实现为可调用模块，`standard.yaml` 中也声明了 `fgsm_adv_training` 防御项；然而 `summary.json` 的 `defenses_completed` 字段表明本轮仅完成了 `gaussian_noise`，并未产出对抗训练或 label smoothing 的最终指标。因此本文不会引用、不会描述这两种防御的「结果」，仅在 4.2.4 节末尾作为后续工作方向提及。

### 4.1.6 评估指标

本研究的核心指标分类指标实现于 `src/amr_robustness/metrics/classification.py`，通信指标实现于 `src/amr_robustness/metrics/communication.py`，定义如下：

- **Clean Accuracy**：无任何对抗扰动时，测试集上的整体识别准确率，由 `overall_accuracy` 计算，对应 `clean_accuracy.csv` 中的 `accuracy` 字段<!-- clean_accuracy.csv -->。
- **Robust Accuracy**：对抗扰动条件下的识别准确率，仍以 `overall_accuracy` 为基础，按攻击与 SNR 分层落盘到 `attack_metrics.csv` 的 `robust_accuracy` 列<!-- attack_metrics.csv -->。
- **Attack Success Rate（ASR）**：仅在 clean 分类正确的样本上统计攻击使其改判的比例，由 `attack_success_rate` 给出，公式为

$$
\mathrm{ASR}=\frac{\big|\{i:\,\hat{y}_i^{\mathrm{clean}}=y_i\ \wedge\ \hat{y}_i^{\mathrm{adv}}\neq y_i\}\big|}{\big|\{i:\,\hat{y}_i^{\mathrm{clean}}=y_i\}\big|}.
$$

- **SPR（信号扰动比）**：见第 4.1.4 节定义，由 `compute_spr_db` 计算，并以 dB 为单位汇总到 `communication_metrics.csv` 的 `mean_spr_db` 列<!-- communication_metrics.csv -->。
- **EVM（Error Vector Magnitude，误差矢量幅度）**：由 `compute_evm` 实现，定义为

$$
\mathrm{EVM} = \sqrt{\frac{\mathbb{E}\big[\lVert x_{\mathrm{adv}}-x\rVert_2^2\big]}{\mathbb{E}\big[\lVert x\rVert_2^2\big]}},
$$

即扰动均方功率相对信号均方功率的 RMS 比，与 SPR 在数学上互为反对数。

- **PSD Delta**：由 `compute_psd_delta` 给出 FFT 后干净信号与对抗信号的功率谱差，再由 `communication_summary` 取整体平均绝对值 $\overline{|\Delta\mathrm{PSD}|}$ 写入 `mean_psd_delta` 列。
- **Per-SNR Accuracy**：按 SNR 值分层报告的准确率，对应 `accuracy_by_snr.csv` 与攻击文件 `attack_metrics.csv` 的逐 SNR 行。
- **Per-Class Accuracy**：按 11 类调制方式分层报告的准确率，由 `per_class_accuracy` 计算并写入 `per_class_accuracy.csv`<!-- per_class_accuracy.csv -->。
- **Confusion Matrix**：11 × 11 的类别混淆矩阵，由 `confusion_matrix` 通过 `sklearn` 给出，落盘到 `confusion_matrix.csv` 与对应的 `.npy`<!-- confusion_matrix.csv -->。

### 4.1.7 计算环境与复现信息

整个实验通过 `python -m amr_robustness.cli` 命令族驱动，子命令 `train`、`evaluate`、`attack`、`make-figures` 与本节描述的训练、评估、攻击、图表生成一一对应，所有输出统一组织到 `outputs/<run_id>/` 子目录。本轮 `run_id = 20260618-110327`，对应的 `config_resolved.yaml`、`summary.json` 与 `metrics/`、`figures/`、`checkpoints/` 三个子目录共同构成可被同行复核的最小证据集合。复现该 run 的 PowerShell 命令记录于 `README.md` 与 `EXPERIMENTS.md` 的「Standard」章节，主要为：

```powershell
python -m amr_robustness.cli train  --config configs/standard.yaml --dataset-path "data\RML2016.10a_dict.pkl" --model cnn
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack fgsm --spr-db 10
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack pgd  --spr-db 10 --pgd-steps 5
python -m amr_robustness.cli make-figures --latest
```

如前所述，本次硬件信息（GPU 型号、CUDA 版本、CPU、内存、训练耗时）在输入材料中未提供，本文不作猜测；后续正式复现报告应在此处补全设备清单与端到端 wall-clock 时间。

---

## 4.2 实验结果与分析（Results and Analysis）

本节围绕四个研究问题展开：（i）深度调制识别在不同 SNR 下表现如何；（ii）对抗扰动能否在通信级 SPR 约束下显著降低识别性能；（iii）对抗扰动在信号层面表现为何种变化；（iv）推理阶段高斯平滑能否兑现「以微小 clean 代价换鲁棒性」的直觉。最后两小节分别讨论评测可信性与本轮所能支撑的敏感性分析。

### 4.2.1 基线模型性能分析

CNN 在干净测试集上的整体准确率为 **57.07 %**<!-- clean_accuracy.csv -->，对应训练阶段的最佳验证 accuracy 为 56.96 %（`summary.json`）。绝对量级低于在更深层 ResNet/Transformer 上常见的 60 % 上下区间，但与一个 20 epoch、批量 256、无 ResNet 替换的轻量 CNN 基线相符。整体准确率被低 SNR 拖累的结构特征非常清晰，如图 1 所示<!-- clean_accuracy_by_snr.png -->：在 $-20$ 至 $-12$ dB 之间，模型几乎只能在随机猜测水平上下浮动（$-20$ dB 准确率 9.14 %，$-12$ dB 准确率 14.27 %），与 11 类均匀随机基线 $1/11\approx 9.1\%$ 几乎相同；从 $-8$ dB 开始准确率快速攀升至 34.18 %，在 $-2$ dB 提升至 75.59 %，并在 $0$ dB 以上稳定在 82–86 % 的高位平台。

表 1 列出 `accuracy_by_snr.csv` 中代表性 SNR 点的准确率<!-- accuracy_by_snr.csv -->：

| SNR (dB) | $-20$ | $-12$ | $-6$ | $-2$ | $0$ | $+6$ | $+10$ | $+18$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean Acc. | 9.1 % | 14.3 % | 48.4 % | 75.6 % | 82.0 % | 84.6 % | 86.0 % | 85.2 % |

该曲线呈现典型的 S 形过渡：极低 SNR 区噪声功率主导信号、星座点之间的判决距离被高斯噪声完全淹没，深度网络无法从二维 I/Q 序列中提取出可靠的调制结构；过渡区（$-8$ 至 $0$ dB）准确率随 SNR 提升迅速恢复；高 SNR 区准确率饱和在 85 % 上下，距离 100 % 的差距主要由两类「结构性混淆」造成，本节稍后讨论。

按调制类别分层（如表 2 所示<!-- per_class_accuracy.csv -->），最易识别的两类为 AM-SSB（91.5 %）与 PAM4（68.3 %），最难识别的两类为 WBFM（23.0 %）与 QAM64（41.0 %）。这一排序具备明确的通信意义：AM-SSB 仅承载单边带的解析信号、星座结构最为稀疏，PAM4 与 BPSK 在 I 路上为离散电平，频域与时域均易区分；WBFM 的瞬时频偏与 AM-DSB 的双边带包络在 I/Q 数据帧内的可区分模式较弱；QAM64 的星座点密集，与 QAM16 之间仅以星座点数量与最小欧氏距离区分，对低 SNR 噪声极为敏感。

| Class | AM-SSB | PAM4 | AM-DSB | CPFSK | GFSK | BPSK | QPSK | 8PSK | QAM16 | QAM64 | WBFM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Per-class Acc. | 91.5 % | 68.3 % | 66.3 % | 63.4 % | 62.7 % | 60.8 % | 56.5 % | 51.8 % | 42.7 % | 41.0 % | 23.0 % |

混淆矩阵（如图 2 所示<!-- confusion_matrix_clean.png -->；同时见 `confusion_matrix.csv`）进一步揭示两组典型互混<!-- confusion_matrix.csv -->：（a）WBFM 与 AM-DSB：WBFM 行中有 1 881 个样本被预测为 AM-DSB（远高于其本身的 920 个 TP），反向地 AM-DSB 行中有 908 个被预测为 AM-SSB，反映模拟调制三者之间在 RadioML 2016.10A 中的内在标注/包络相似性；（b）QAM16 与 QAM64：QAM16 行中 872 个样本被预测为 QAM64、QAM64 行中 1 318 个被预测为 QAM16，证实星座阶数升高带来的判决边界紧缩在低/中 SNR 区难以克服。此外，几乎所有类都向 AM-SSB 「过度倾斜」（每行的 AM-SSB 列普遍非零），这是 AM-SSB 训练样本特征最易被网络学到的副作用，也是后续模型升级的优化方向。

### 4.2.2 对抗攻击脆弱性评估

在 SPR=10 dB 的通信约束下，单步 FGSM 与五步 PGD 已经能够将 CNN 的鲁棒准确率从 clean 的 57.07 % 分别压制到 6.89 % 与 0.19 %，对应 ASR 分别为 89.20 % 与 99.70 %（数据来源于 `RESULTS_20260618-110327.md` 的关键指标汇总，以及由 `attack_metrics.csv` 按测试集均值加权后得到的整体准确率）。表 3 给出主结果汇总：

| 评测方式 | Overall Accuracy | ASR |
|---|---:|---:|
| Clean（无攻击） | 57.07 % | — |
| FGSM @ SPR=10 dB | 6.89 % | 89.20 % |
| PGD-5 @ SPR=10 dB | 0.19 % | 99.70 % |

PGD 的成功率几乎完全饱和：99.70 % 的「原本分类正确」样本在 5 步迭代后被改判，这一压制强度大幅超过单步 FGSM，与对抗机器学习文献中「迭代攻击在等扰动预算下严格强于单步攻击」的预期一致；本实验通过统一的 SPR 预算（10 dB）保证两者在通信学意义下的「扰动功率」一致，使得 PGD 的强势不能被解释为「使用了更大扰动」，而只能归因于其反复利用模型梯度逼近最坏方向。

按 SNR 分层看（如图 3 所示<!-- attack_accuracy_by_snr.png -->，数据来源 `attack_metrics.csv`），攻击效果与 SNR 表现出强非对称：

- 在低 SNR（$\le -10$ dB）区，clean 模型本身已接近随机基线，FGSM 后准确率坍缩到 $\le 0.5\%$，PGD 则全部为 0.00 %，意味着「信道噪声 + 对抗扰动」的合成压力下，模型几乎对所有样本误判；
- 在中等 SNR（$-4$ 至 $+2$ dB）区，clean 准确率从 62.5 % 攀升到 83.6 %，FGSM 后准确率仅 1.4 %–6.1 %，PGD 进一步降到 0.05 %–0.09 %，鲁棒-clean gap 在 $0$ dB 处达到 $\sim 82$ 个百分点；
- 在高 SNR（$\ge +10$ dB）区，clean 准确率稳定在 85 % 上下，但 FGSM 后仍只回升到约 15.5–16.9 %，PGD 全部 $<1$ %。这说明 **高 SNR 并不能为模型提供任何「对抗鲁棒」红利**——高 SNR 只是减少了背景高斯噪声，而对抗扰动是定向的最坏情况扰动，能精确把样本推过判决边界。

攻击后的混淆模式（如图 4 所示<!-- confusion_matrix_attack.png -->）显示，PGD 把绝大多数样本「吸到」少数几个易混类上，与 clean 混淆矩阵中的 AM-SSB / AM-DSB 倾斜方向高度一致，但被放大到了「整张矩阵塌缩到一两列」的程度，这一现象与 AMR 文献中观察到的 universal adversarial perturbation 行为定性吻合。

需要明确的是，本轮未运行 AutoAttack、EOT 多采样白盒攻击或迁移/查询型黑盒攻击，因此上述结论只能被理解为「在 FGSM/PGD 两个白盒攻击下，10 dB SPR 即足以将本 CNN 基线击穿」，而非更广义鲁棒性宣称的上界。

### 4.2.3 通信约束下的对抗扰动分析

通信约束下的对抗扰动有别于图像 $L_\infty$ 球：扰动必须满足功率预算、不能跨越合理的信道幅度范围、且最好在频谱形态上不显著偏离原信号，否则会被频域监听者识别。`communication_metrics.csv` 给出本轮 PGD@10 dB 的通信级指标<!-- communication_metrics.csv -->：

| Attack | Target SPR (dB) | Mean SPR (dB) | Mean EVM | Mean $\overline{\|\Delta\mathrm{PSD}\|}$ |
|---|---:|---:|---:|---:|
| PGD (5 steps) | 10.000 | 10.000 | 0.3162 | $3.07\times 10^{-3}$ |

可见 PGD 的实际 SPR 与目标 SPR 完全相等（10.00 dB），表明 `scale_perturbation_to_spr` 与 `project_perturbation_to_spr` 在每步迭代中将扰动功率严格约束在预算上；mean EVM 约为 0.316，恰好等于 $10^{-\mathrm{SPR}/20} = 10^{-0.5} \approx 0.316$，与 SPR/EVM 的解析关系完全自洽，进一步交叉验证攻击实现没有功率泄漏。换言之，10 dB SPR 对应的 EVM 已接近 31.6 %，**单从星座失真量级看，这已经是一种较为「显眼」的扰动**——绝非传统对抗样本意义下「肉眼不可见」的级别。

星座视图（图 5 与图 6）<!-- constellation_clean.png --><!-- constellation_clean_vs_attack.png -->进一步证实这一点：在 `constellation_clean.png` 中干净 I/Q 样本沿调制方式各自的星座结构紧密聚集，PSK/QAM 的环状/格点结构清晰可辨；而在 `constellation_clean_vs_attack.png` 中 PGD 扰动后样本明显散开到星座点之外的环带上，部分样本跨越到了相邻类别的判决域，从信号层面解释了为什么 PGD 能使 ASR 达到 99.70 %——扰动并非破坏单个采样点的细节，而是把整段 I/Q 序列在 I-Q 平面上「整体平移、旋转或拉伸」，使其落入另一调制的特征流形附近。

频域视图（如图 7 所示<!-- psd_clean_vs_attack.png -->）则给出另一类隐蔽性线索：mean $|\Delta\mathrm{PSD}|$ 仅为 $3.07\times 10^{-3}$，远小于原始信号 PSD 的典型量级；视觉上 `psd_clean_vs_attack.png` 中对抗与干净 PSD 曲线几乎重合，仅在带内若干频点出现微小起伏。这意味着 **PGD 扰动在频域上分布相对平坦**，未集中在某个易被频谱监测识别的窄带上，对一个仅观察 PSD 的频谱监听器而言，10 dB SPR 的 PGD 扰动几乎不会引起明显告警。这一对比恰好刻画了「时域上 EVM 显著、频域上 PSD 几乎不变」的攻击隐蔽性结构，是 AMR 安全研究中区别于图像领域的关键现象。

SPR / EVM 汇总图（如图 8 所示<!-- evm_spr_summary.png -->）把 SPR 与 EVM 的关系直接呈现给读者，与上述解析关系 $\mathrm{EVM} = 10^{-\mathrm{SPR}/20}$ 一致。需要明确的是，`communication_metrics.csv` 在本轮只保存了**最后一次攻击命令**（即 PGD@10 dB）的通信指标，因此对 FGSM@10 dB 在 SPR/EVM/PSD 上的逐项数值，本轮并无独立行；后续若要对照 FGSM 与 PGD 在等 SPR 下的扰动谱形差异，需要在评估流水线中分别保存。

### 4.2.4 防御方法比较

`defense_metrics.csv` 显示，在推理时启用 $\sigma=0.01$ 的高斯平滑后，整体识别准确率为 **18.11 %**（图 9）<!-- defense_metrics.csv --><!-- defense_comparison.png -->。结合表 3，可将四种评测条件并列：

| 评测条件 | Overall Accuracy |
|---|---:|
| Clean（无防御、无攻击） | 57.07 % |
| Gaussian Smoothing（无攻击） | 18.11 % |
| FGSM @ 10 dB（无防御） | 6.89 % |
| PGD-5 @ 10 dB（无防御） | 0.19 % |

由此可读出两个互相牵制的事实：

- **「Clean 代价显著」**：仅仅在推理阶段叠加 $\sigma=0.01$ 的加性噪声并对 5 份样本平均 logits，就已把 clean 准确率从 57.07 % 拉低到 18.11 %（降幅约 38.96 个百分点）。这远超图像领域常见的高斯平滑代价（通常只有几个百分点）。原因来自 AMR 任务的本质：模型在低 SNR 区已经被噪声压制，再注入额外幅度的高斯噪声相当于把所有样本「人为下调」若干 dB，跨过模型本就脆弱的过渡 SNR 区后整体崩塌。
- **「攻击在防御下并未变得不可击穿」**：本轮未在「防御开启」状态下重跑 FGSM / PGD，因此无法直接报告防御后的 robust accuracy；但 18.11 % 这一 clean-defended 数字已经低于一个「未防御 + 仅做随机猜测」的 11 类基线（$1/11\approx 9.1\%$）以上不多，表明该防御并未稳健地恢复 clean 性能，更无法承诺在 10 dB SPR 的 PGD 下提升鲁棒性。

综合来看，高斯平滑作为推理阶段防御在本实验设置下**收益十分有限**：它以接近 39 个百分点的 clean 代价换取一个不到 19 % 的 defended-clean 准确率，未提供可证明的对抗鲁棒收益。这一现象与「随机化防御在通信信号上不一定起作用」的工程直觉一致——加性噪声本身就是 AMR 模型最熟悉的退化模式之一，它既不能消除对抗扰动方向、也不能恢复被破坏的星座结构。源码中 `adv_training.py`、`label_smoothing.py` 提供的对抗训练与 label smoothing 实现是更有可能产生正向收益的方向，但本轮未运行，故本文不报告其结果。

### 4.2.5 评测可信性与局部限制

本轮共使用两种白盒攻击：单步的 FGSM 与五步迭代的 PGD。`attack_metrics.csv` 中 PGD@10 dB 在每个 SNR 点的 robust accuracy 均严格不大于 FGSM@10 dB，且整体上 PGD 的 ASR（99.70 %）显著高于 FGSM（89.20 %）。**「迭代攻击在同 SPR 下严格强于单步攻击」** 这一单调性是判断 AMR 模型未发生明显梯度遮蔽（gradient masking）最朴素却也最关键的局部证据：若两种攻击同等强度，反而是模型梯度可能不可靠的信号。

但需要诚实指出本轮评测的几个局部边界：

1. 未运行 AutoAttack / AA-Lite 集成，也未运行 EOT 多采样白盒，因此无法宣称完成了完整的梯度遮蔽诊断；
2. 未运行任何黑盒攻击（如 MI-FGSM 迁移、Square 查询攻击），无法对照「黑盒强于白盒」这一典型可信性指标；
3. 攻击仅在 SPR=10 dB 一档完成，无法形成 SPR 单调性下的鲁棒-预算曲线。

因此本研究只把 4.2.2–4.2.4 中的发现限制在「**FGSM/PGD 白盒、SPR=10 dB、CNN 单一模型**」的范围内表述，未做更广义鲁棒性宣称。

### 4.2.6 敏感性与消融分析

本轮材料能够支撑的敏感性分析以 **SNR 分层** 为主：4.2.1–4.2.2 节已逐 SNR 报告 clean 与 attack 准确率，形成图 1 与图 3 的两条曲线，足以支撑「SNR 越高 clean 越强、但 SNR 不能提供对抗鲁棒红利」这一核心观察。

`standard.yaml` 与 `config_resolved.yaml` 中预留的另外两组消融——SPR 网格（10/15/20 dB）与 ResNet vs CNN 模型对比——在本轮 `summary.json` 中均**未完整运行**：`attacks_completed` 只记录了 SPR=10 dB 的 FGSM 与 PGD，`models` 列出 `[cnn, resnet]` 但仅 `cnn` 进入了后续攻击与防御。本节因此不报告 15/20 dB SPR、不同模型、不同训练预算下的数值，相关消融留作 4.3.4 节中的未来工作。

---

## 4.3 讨论与局限性（Discussion and Limitations）

### 4.3.1 主要发现总结

第一，**深度调制识别在低 SNR 下的失败本质上是信噪比受限问题**：CNN 在 $\le -12$ dB 几乎落在随机基线水平，从 $-8$ dB 开始进入快速上升区，在 $0$ dB 以上稳定在 82–86 % 的高位平台。这条 S 形曲线说明任何关于「调制识别绝对性能」的讨论都必须把 SNR 维度作为前置条件。

第二，**通信约束下的 SPR=10 dB 已足以把白盒攻击下的 CNN 击穿**。单步 FGSM 把整体准确率从 57.07 % 压制到 6.89 %，五步 PGD 进一步压到 0.19 %、ASR 高达 99.70 %。PGD 在所有 SNR 点上的鲁棒准确率严格不高于 FGSM，迭代攻击在同 SPR 下严格更强，这一单调性既符合理论预期，也作为评测可信性的局部证据。

第三，**高 SNR 不能提供对抗鲁棒红利**。即便信道几乎无噪声、clean 准确率达到 85 % 以上，5 步 PGD 仍能把鲁棒准确率压到 1 % 以下，说明对抗扰动的破坏来自定向的最坏情况方向，而非随机噪声叠加的统计效应——信道质量好与「能抗对抗扰动」是两件独立的事。

第四，**信号层证据从星座/PSD 两端解释了对抗扰动的隐蔽结构**。10 dB SPR 对应 EVM 约 0.316，星座图上扰动样本明显散开并跨越判决边界；但 mean $|\Delta\mathrm{PSD}|$ 仅约 $3.07\times 10^{-3}$，频域上几乎与原信号重合。换言之，PGD 在时域/星座域「显著但定向」、在频域「极度低调」，这一非对称性是 AMR 安全研究区别于图像对抗样本研究的关键特征。

第五，**推理阶段的高斯平滑在本设置下收益十分有限**。$\sigma=0.01$ 即让 clean 准确率从 57.07 % 跌到 18.11 %，远超图像领域常见的几百分点级 clean 代价，且本轮没有证据表明它能稳健提升 PGD 下的 robust accuracy。该结论是「通信任务上随机化防御并不自动起作用」的具体证据，提示后续防御研究应优先考虑对抗训练与频域去噪等方向。

### 4.3.2 与已有研究的对比

本研究的发现与 AMR 鲁棒性领域的几条共识性结论定性一致：（i）深度 AMR 模型在通信约束下的小扰动面前显著脆弱；（ii）SNR 与对抗鲁棒性是两个相互独立的轴；（iii）从星座失真与频谱形变两个层面解释扰动可帮助识别防御方向。然而由于输入材料未提供具体文献的数值结果，本节仅做定性对照，不引用具体准确率数字，以避免编造文献数据。

从通信原理视角看，本实验中的现象可以用三对概念统一解释：（i）噪声 vs 信号——SNR 决定模型在「随机噪声」面前的稳健性；（ii）星座点距离 vs 判决边界——对抗扰动通过把样本平移/缩放到相邻类别的判决域，制造定向误判，与最小欧氏距离决定误码率的经典数字通信结论同构；（iii）频谱形态 vs 隐蔽性——攻击者可以通过让 $|\Delta\mathrm{PSD}|$ 接近 0 实现频域隐蔽，与传统通信对抗中「干扰要看起来像噪声」的工程经验一致。

### 4.3.3 局限性

为避免过度承诺，本节按数据、模型、攻击、防御、指标保存、泛化六个维度逐一说明本轮主结果的局限。

- **数据局限**：RadioML 2016.10A 是基准数据集，由 GNU Radio 仿真生成，未覆盖真实空口信道（多径、Doppler、硬件非理想性、I/Q 不平衡、相位噪声等）。所有 11 类调制的标签也来自仿真定义。
- **模型覆盖局限**：本轮 `summary.json` 记录的可用模型仅为 `cnn`，源码中预留的 Lightweight ResNet1D 与更强的 Transformer 类 AMR 模型未参与对比，无法回答「更深模型是否同样脆弱」的问题。
- **攻击覆盖局限**：本轮 `attacks_completed` 字段只包含 `fgsm@10dB` 与 `pgd@10dB`，未完成 SPR=15 dB、SPR=20 dB 的网格，未运行黑盒攻击（MI-FGSM、Square、迁移攻击）、未运行 AutoAttack 集成，也未涉及物理层空口攻击（如 over-the-air FGSM、UAP）。
- **防御覆盖局限**：本轮 `defenses_completed` 字段只包含 `gaussian_noise`。源码中 `adv_training.py` 与 `label_smoothing.py` 已实现可调用接口，但本轮未输出对应实验结果，因此本文不报告这两种防御的有效性。
- **通信指标保存局限**：`communication_metrics.csv` 只保存了本轮最后一次攻击命令（PGD@10 dB）的 SPR/EVM/PSD 行。FGSM 在等 SPR 下的扰动谱形差异未单独落盘，无法在等 SPR 下做 FGSM vs PGD 的频域对比。
- **泛化性局限**：所有实验均限于 RadioML 2016.10A、单随机种子 `seed=42`、单一数据划分；未在 RadioML 2018.01A、真实 SDR 采集数据或其他无线信号数据集上验证，亦未做多种子统计显著性分析。

### 4.3.4 对未来工作的建议

针对上述局限，未来工作可在以下方向逐步补全证据链：

1. **模型扩展**：补齐 Lightweight ResNet1D、增加 ResNet / 1D-Transformer / 复值 CNN 等模型与 CNN 的对照，回答「结构性鲁棒性差异是否成立」；
2. **攻击网格**：在 SPR=10/15/20 dB 上完整运行 FGSM 与 PGD，并把每一组的通信指标独立保存，形成 SPR-vs-robust accuracy 曲线，作为评测可信性的核心证据；
3. **更强攻击**：加入 MI-FGSM 迁移攻击、Square 查询攻击与 EOT 多采样白盒，作为梯度遮蔽诊断的必要条件；
4. **更强防御**：执行源码中已预留的 FGSM adversarial training、label smoothing 与频域去噪/带通滤波，建立「clean 代价 vs robust 收益」的均衡分析；
5. **真实数据迁移**：在 RadioML 2018.01A 与真实 SDR 采集信号上重做核心矩阵，引入信道与硬件非理想性，验证基于 RadioML 2016.10A 的结论是否仍然成立；
6. **空口攻击**：把对抗扰动从离线 I/Q 注入扩展到 SDR 发射端，验证 SPR 约束在真实信道中的等效物理意义。

以上方向的逐步推进将把本课程实验中初步建立的「**通信约束 + 信号层证据 + 防御代价**」三位一体的评测框架，扩展为可投稿同行评审会议的 AMR 鲁棒性基准。
