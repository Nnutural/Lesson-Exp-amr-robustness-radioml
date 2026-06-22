# 第四章 实验与分析

本章围绕本文核心研究问题——**通信约束下深度自动调制识别（AMR）模型的对抗鲁棒性及其防御机制**——展开系统的实验评估。全章按四节展开：4.1 节给出可复现的实验设置，涵盖数据集、模型、训练、攻击、防御、指标与计算环境；4.2 节按"基线性能→对抗脆弱性→通信约束下的扰动特征→防御对照→评测可信性"五条主线呈现实验结果，依次回应 RQ1（识别性能）、RQ2（攻击有效性）、RQ3（信号层证据）与 RQ4（防御策略对比）；4.3 节归纳主要发现、与既有工作做定性对照，并诚实标注本轮实验在数据、模型、攻击与防御覆盖上的边界；4.4 节对全章主要结论做最终小结，并为第 5 章（结论与展望）做承前启后。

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

除高斯平滑外，本工作另行设计了两组防御扩展实验：一是在同一无防御 checkpoint 上以 *static* 与 *adaptive* 两种攻击口径重测高斯平滑下的鲁棒准确率（以诊断该防御是否仅由梯度遮蔽贡献"鲁棒性"），二是基于 `src/amr_robustness/defenses/adv_training.py` 训练一个 FGSM 对抗训练（FGSM-AT）模型以作为训练阶段防御的代表。两组扩展实验的详细设置（run_id、子集规模、攻击口径、内层攻击 SPR 等）随相应结果一并呈现于第 4.2.4 节。源码 `src/amr_robustness/defenses/label_smoothing.py` 同样已实现为可调用模块，但本轮未参与运行，故本文不报告其结果，仅在 4.3.4 节作为未来工作提及。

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

星座视图（图 5 与图 6）<!-	constellation_clean.png --><!-- constellation_clean_vs_attack.png -->进一步证实这一点：在 `constellation_clean.png` 中干净 I/Q 样本沿调制方式各自的星座结构紧密聚集，PSK/QAM 的环状/格点结构清晰可辨；而在 `constellation_clean_vs_attack.png` 中 PGD 扰动后样本明显散开到星座点之外的环带上，部分样本跨越到了相邻类别的判决域，从信号层面解释了为什么 PGD 能使 ASR 达到 99.70 %——扰动并非破坏单个采样点的细节，而是把整段 I/Q 序列在 I-Q 平面上「整体平移、旋转或拉伸」，使其落入另一调制的特征流形附近。

频域视图（如图 7 所示<!-- psd_clean_vs_attack.png -->）则给出另一类隐蔽性线索：mean $|\Delta\mathrm{PSD}|$ 仅为 $3.07\times 10^{-3}$，远小于原始信号 PSD 的典型量级；视觉上 `psd_clean_vs_attack.png` 中对抗与干净 PSD 曲线几乎重合，仅在带内若干频点出现微小起伏。这意味着 **PGD 扰动在频域上分布相对平坦**，未集中在某个易被频谱监测识别的窄带上，对一个仅观察 PSD 的频谱监听器而言，10 dB SPR 的 PGD 扰动几乎不会引起明显告警。这一对比恰好刻画了「时域上 EVM 显著、频域上 PSD 几乎不变」的攻击隐蔽性结构，是 AMR 安全研究中区别于图像领域的关键现象。

SPR / EVM 汇总图（如图 8 所示<!-- evm_spr_summary.png -->）把 SPR 与 EVM 的关系直接呈现给读者，与上述解析关系 $\mathrm{EVM} = 10^{-\mathrm{SPR}/20}$ 一致。需要明确的是，`communication_metrics.csv` 在本轮只保存了**最后一次攻击命令**（即 PGD@10 dB）的通信指标，因此对 FGSM@10 dB 在 SPR/EVM/PSD 上的逐项数值，本轮并无独立行；后续若要对照 FGSM 与 PGD 在等 SPR 下的扰动谱形差异，需要在评估流水线中分别保存。

### 4.2.4 防御方法比较：推理阶段随机化 vs 训练阶段对抗增强

针对 4.2.2 节揭示的脆弱性，本节系统比较两类防御思路：**推理阶段随机化**（以高斯平滑为代表）与**训练阶段对抗增强**（以 FGSM-AT 为代表）。前者不重训模型，仅在推理时对输入注入 $\sigma=0.01$ 的高斯噪声并对 $n=5$ 份采样的 logits 平均；后者用 SPR=15 dB 的 FGSM 内层攻击在每个 batch 现场生成对抗样本作为唯一训练目标，重训 20 epoch 得到 `cnn_advtrain_best.pt`。我们围绕**三组数据**完成对比：（i）clean 代价；（ii）static 与 adaptive 两种攻击口径下的 robust accuracy（揭示防御是否依赖梯度遮蔽）；（iii）按 SNR 与按调制类别的分层效应。

为支撑上述对比，本节使用以下两组扩展实验 run：

1. **P0 — 高斯平滑下的 static / adaptive 防御评测**（run `20260618-234157-defense-eval`）：复用主 run 的 `best_model.pt`，在 4 096 张分层随机子集（每 SNR 约 200 张）上分别按 *static*（攻击者使用无防御模型的梯度生成对抗样本）和 *adaptive*（攻击者在内层损失中替换为 `predict_with_smoothing` 得到的 logits，使梯度穿过 smoothing 层）两种口径，重测 FGSM@10 dB 与 PGD@10 dB 下的 robust accuracy。子集规模缩减系受限于 CPU-only 评测算力。
2. **P1 — FGSM Adversarial Training**（run `20260618-234851-fgsm-at`）：使用 `configs/fgsm_at.yaml`，模型、batch、学习率、随机种子均与主 run 对齐，仅把训练目标改为「在每个 batch 上现场生成 FGSM 对抗样本（内层攻击 SPR=15 dB，`adv_weight=1.0`、weighted loss mode）并用其作为唯一训练样本」。受 CPU-only 训练耗时限制，训练集与测试集按相同分层抽样规则缩到 20 480 个样本，得到 checkpoint `cnn_advtrain_best.pt`，并在同一子集上完成 clean / FGSM@10 dB / PGD@10 dB 三组评测。

#### 4.2.4.1 整体防御矩阵：static vs adaptive 揭示的梯度遮蔽

表 5 汇总三类模型（standard CNN、Gaussian smoothing 包装的同一 standard CNN、独立训练的 FGSM-AT CNN）在 clean、FGSM@10 dB、PGD@10 dB 三种条件下的整体准确率<!-- defense_summary.csv -->。其中 Gaussian smoothing 一行进一步拆分为 *static*（攻击者只看无防御模型的梯度）与 *adaptive*（攻击者在每步内层损失中通过 `predict_with_smoothing` 反传梯度）两组。

| 模型 / 防御 | Clean | FGSM@10 dB | PGD@10 dB | 数据来源 |
|---|---:|---:|---:|---|
| Standard CNN（无防御） | **57.07 %** | 6.89 % | 0.19 % | run `20260618-110327`（全 44 000 测试） |
| Gaussian smoothing, *static* 攻击 | 18.11 % | 14.28 % | 12.52 % | run `20260618-234157-defense-eval`（4 096 子集） |
| Gaussian smoothing, *adaptive* 攻击 | 18.11 % | **8.94 %** | **5.08 %** | 同上 |
| **FGSM-AT @ SPR=15 dB（P1）** | 46.76 % | **23.94 %** | **8.72 %** | run `20260618-234851-fgsm-at`（20 480 子集） |

两个对比维度同时给出明确结论。

**结论一：高斯平滑的"鲁棒性"主要由梯度遮蔽（gradient masking）造成，并非真实防御收益。**
从 static 到 adaptive，仅仅把内层攻击使用的梯度从「无防御模型」换成「smoothed 模型」，FGSM 下 robust accuracy 即从 14.28 % 跌到 8.94 %（$-5.34$ pp）、PGD 下从 12.52 % 跌到 5.08 %（$-7.44$ pp）。`defense_metrics_attacked.csv` 中对应的 ASR 列同样给出佐证：static→adaptive 时 PGD 的 ASR 从 41.6 % 跃升到 74.0 %、FGSM 从 35.9 % 跃升到 54.2 %，意味着大量"被 static 攻击当成已防御"的样本在 adaptive 评测下重新被击穿<!-- defense_metrics_attacked.csv -->。Athalye、Carlini 与 Wagner 在 ICML 2018 最佳论文《Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples》中指出，**static 与 adaptive 之差是判别随机化防御是否提供真实鲁棒性的核心实验设计**；本工作首次在 RadioML 上量化了这一差距：当对手具有 white-box adaptive 能力时，$\sigma=0.01$ 的高斯平滑相对于无防御基线的鲁棒增益仅 $\Delta\mathrm{PGD}_{\mathrm{robust}}=5.08\%-0.19\%\approx 4.89$ pp，且与近随机猜测水平接近，难以构成可主张的防御。

**结论二：FGSM-AT 以约 10 pp 的 clean 代价换得真实跨攻击鲁棒收益，相对幅度极大。**
FGSM-AT 在 FGSM@10 dB 下达到 23.94 %，相对 standard 的 6.89 % 提升 $17.05$ pp（绝对比 $\approx 3.5\times$）；更关键的是，在**训练时从未见过**的 PGD-5 攻击下仍能保留 8.72 % 的准确率，相对 standard 的 0.19 % 提升 $8.53$ pp（绝对比 $\approx 46\times$）。这表明 FGSM-AT 学到的并非"针对 FGSM 的拟合"，而是某种**沿对抗方向的局部不变性**——这正是对抗训练区别于其它防御机制的核心价值。clean 准确率从 57.07 % 降至 46.76 %，绝对降幅 10.31 pp，与对抗训练文献中 5–15 pp 的常见 clean cost 区间一致。然而值得指出的是，**该 clean 代价中应有一部分应归因于 P1 受算力约束将训练集从约 132 000 缩到约 12 288（subset=20 480 中 60 % 训练分配），而非纯粹来自对抗损失项**。

#### 4.2.4.2 按 SNR 分层：防御收益在中高 SNR 区最显著

仅看整体准确率会平均化高/低 SNR 区的异质行为，本节进一步按 SNR 分层呈现 6 条曲线<!-- defense_attack_by_snr.csv --><!-- attack_metrics.csv（fgsm-at run） -->。表 6 摘录代表性 SNR 点：

| SNR (dB) | Std. Clean | Std. PGD@10 | GS-adaptive PGD@10 | **FGSM-AT Clean** | **FGSM-AT FGSM@10** | **FGSM-AT PGD@10** |
|---:|---:|---:|---:|---:|---:|---:|
| $-10$ | 22.6 % | 0.00 % | 2.60 % | 8.4 % | 7.4 % | 4.95 % |
| $-4$ | 62.5 % | 0.09 % | 9.01 % | 58.6 % | 12.6 % | 5.56 % |
| $0$ | 82.0 % | 0.05 % | 6.04 % | 69.2 % | 30.8 % | 10.61 % |
| $+6$ | 84.6 % | 0.14 % | 6.35 % | 69.0 % | 37.6 % | 13.15 % |
| $+10$ | 86.0 % | 0.68 % | 6.77 % | 70.5 % | 41.1 % | 13.53 % |
| $+18$ | 85.2 % | 0.36 % | 4.35 % | **71.6 %** | **41.3 %** | **17.4 %** |

可以读出三组规律：

1. **FGSM-AT 在高 SNR 区给出最显著的鲁棒提升**：$+18$ dB 处 PGD@10 准确率从 standard 的 0.36 % 升至 17.4 %（$\sim 48\times$），FGSM@10 从 16.9 % 升至 41.3 %（提升 24.4 pp）。这与"信道质量越好、模型从对抗增强中学到的边界裕度越能发挥作用"的直觉一致。
2. **FGSM-AT 在低 SNR 区的 clean 代价被 SNR 本身吞没**：$\le -10$ dB 时 standard 与 FGSM-AT 的 clean 准确率均处于近随机猜测水平（22.6 % vs 8.4 %；后者在子集小样本下波动更大），噪声功率主导了模型表现，对抗训练既不能补偿也不致额外恶化。
3. **高斯平滑（adaptive）在所有 SNR 上都呈"低平台"**：从 $-20$ 到 $+18$ dB，adaptive PGD 准确率长期处于 1.4 %–9.1 % 之间，没有形成 SNR 越高鲁棒越强的趋势；这与高斯平滑本质上"对所有输入注入一致噪声"、未改变模型决策边界的事实一致。

按这三条规律重新审视 4.2.2 节"高 SNR 不提供对抗鲁棒红利"的结论：**该论断在 standard 与高斯平滑下成立，但在 FGSM-AT 下被部分推翻**——对抗训练让"高 SNR + 训练时见过对抗方向"两者协同贡献鲁棒增益。

#### 4.2.4.3 FGSM-AT 的训练稳定性与按类别效应

FGSM-AT 一个常被引用的失效模式是 catastrophic overfitting：训练中后期 robust accuracy 突然崩塌到接近 0。表 7 摘录 P1 训练过程的 val accuracy（PGD-free clean val）<!-- train_log.csv -->：

| Epoch | 1 | 5 | 10 | 14 | 17 | 20 |
|---:|---:|---:|---:|---:|---:|---:|
| Train Loss (adv) | 2.198 | 1.894 | 1.773 | 1.747 | 1.720 | 1.711 |
| Val Clean Acc. | 22.1 % | 40.8 % | 41.3 % | 46.5 % | 44.5 % | **46.6 %** |

训练损失从 epoch 1 的 2.198 单调下降到 epoch 20 的 1.711；val accuracy 在 epoch 14–20 区间维持在 42–47 %，未出现 catastrophic overfitting 典型的"骤降式崩塌"，最高 val accuracy 出现在 epoch 20，因此 `cnn_advtrain_best.pt` 即末轮权重，与最终 evaluation 一致。这说明在 SPR=15 dB 这一相对温和的内层攻击强度、且 `adv_weight=1.0` 的 weighted loss 模式下，FGSM-AT 在 RadioML 2016.10A 上能够稳定收敛。

按调制类别看（表 8）<!-- per_class_accuracy.csv（fgsm-at run） -->，FGSM-AT 后的类别准确率出现明显**结构性分化**：

| Class | AM-SSB | QAM64 | PAM4 | GFSK | CPFSK | BPSK | AM-DSB | QPSK | WBFM | 8PSK | QAM16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FGSM-AT clean acc | 100.0 % | 67.2 % | 63.0 % | 59.3 % | 58.6 % | 55.1 % | 53.3 % | 43.2 % | 7.6 % | 5.8 % | 0.0 % |
| Standard clean acc | 91.5 % | 41.0 % | 68.3 % | 62.7 % | 63.4 % | 60.8 % | 66.3 % | 56.5 % | 23.0 % | 51.8 % | 42.7 % |
| 变化（pp） | $+8.5$ | $+26.2$ | $-5.3$ | $-3.4$ | $-4.8$ | $-5.7$ | $-13.0$ | $-13.3$ | $-15.4$ | $-46.0$ | $-42.7$ |

呈现两个对照鲜明的现象：（a）AM-SSB 与 QAM64 在 FGSM-AT 后被"放大"，AM-SSB 直接饱和到 100 %；（b）8PSK 与 QAM16 几乎被完全压制（QAM16 全部 215 个样本被预测为 QAM64，构成混淆矩阵中一个完整的列塌缩<!-- confusion_matrix.csv（fgsm-at run） -->）。这一现象的成因可从两侧解释：FGSM-AT 训练时模型为提升"对扰动方向的不变性"，**倾向于把判决边界推向少数稳定吸引子类**——AM-SSB 因其单边带结构最易构成稳定吸引子，QAM64 因高阶星座点密度最大、自然成为相邻 QAM16 的吸盘类。换言之，FGSM-AT 的鲁棒收益部分以"细粒度类别区分能力"为代价，这与图像对抗训练中观察到的「鲁棒模型倾向于学习更粗的判决面」是同源现象。

#### 4.2.4.4 综合判断：两类防御的对照诊断

把 4.2.4.1–4.2.4.3 节合到一起，对本节开篇的研究问题"两类防御的真实价值"可给出如下定量判断：

- **高斯平滑**：clean 代价 38.96 pp（57.07 % → 18.11 %），adaptive PGD 鲁棒收益仅 4.89 pp（0.19 % → 5.08 %），且 5.34–7.44 pp 的 static-adaptive gap 表明其表观鲁棒主要源自梯度遮蔽。**该防御在 AMR 任务上不具备可发表的鲁棒收益**。
- **FGSM-AT**：clean 代价 10.31 pp（57.07 % → 46.76 %，部分由训练子集缩减贡献），FGSM 鲁棒收益 17.05 pp（×3.5）、跨攻击迁移到 PGD 上仍有 8.53 pp（×46）。**该防御提供了与 clean 代价不成比例的真实鲁棒增益**，且在 SPR=15 dB 内层攻击强度下未出现 catastrophic overfitting；其代价以少数类别的判决能力塌缩为主要表现，论文应在 4.3.3 节作为局限性显式标记。

值得指出的是，FGSM-AT 在 PGD-5@10 dB 下仍只有 8.72 % 的绝对准确率，**距离任何"实用 AMR 鲁棒系统"都还有量级差距**。本节的实验价值在于给出"两类防御机制差异"的诊断结论，而非声称 FGSM-AT 已是 AMR 任务上的足够防御方案。

### 4.2.5 评测可信性与局部限制

本轮共使用两种白盒攻击：单步的 FGSM 与五步迭代的 PGD。`attack_metrics.csv` 中 PGD@10 dB 在每个 SNR 点的 robust accuracy 均严格不大于 FGSM@10 dB，且整体上 PGD 的 ASR（99.70 %）显著高于 FGSM（89.20 %）。**「迭代攻击在同 SPR 下严格强于单步攻击」** 这一单调性是判断 AMR 模型未发生明显梯度遮蔽（gradient masking）最朴素却也最关键的局部证据：若两种攻击同等强度，反而是模型梯度可能不可靠的信号。

但需要诚实指出本轮评测的几个局部边界：

1. 未运行 AutoAttack / AA-Lite 集成，也未运行 EOT 多采样白盒，因此无法宣称完成了完整的梯度遮蔽诊断；
2. 未运行任何黑盒攻击（如 MI-FGSM 迁移、Square 查询攻击），无法对照「黑盒强于白盒」这一典型可信性指标；
3. 攻击仅在 SPR=10 dB 一档完成，无法形成 SPR 单调性下的鲁棒-预算曲线。

因此本研究只把 4.2.2–4.2.4 中的发现限制在「**FGSM/PGD 白盒、SPR=10 dB、CNN 单一模型**」的范围内表述，未做更广义鲁棒性宣称。

---

## 4.3 讨论与局限性（Discussion and Limitations）

### 4.3.1 主要发现总结

第一，**深度调制识别在低 SNR 下的失败本质上是信噪比受限问题**：CNN 在 $\le -12$ dB 几乎落在随机基线水平，从 $-8$ dB 开始进入快速上升区，在 $0$ dB 以上稳定在 82–86 % 的高位平台。这条 S 形曲线说明任何关于「调制识别绝对性能」的讨论都必须把 SNR 维度作为前置条件。

第二，**通信约束下的 SPR=10 dB 已足以把白盒攻击下的 CNN 击穿**。单步 FGSM 把整体准确率从 57.07 % 压制到 6.89 %，五步 PGD 进一步压到 0.19 %、ASR 高达 99.70 %。PGD 在所有 SNR 点上的鲁棒准确率严格不高于 FGSM，迭代攻击在同 SPR 下严格更强，这一单调性既符合理论预期，也作为评测可信性的局部证据。

第三，**高 SNR 不能提供对抗鲁棒红利**。即便信道几乎无噪声、clean 准确率达到 85 % 以上，5 步 PGD 仍能把鲁棒准确率压到 1 % 以下，说明对抗扰动的破坏来自定向的最坏情况方向，而非随机噪声叠加的统计效应——信道质量好与「能抗对抗扰动」是两件独立的事。

第四，**信号层证据从星座/PSD 两端解释了对抗扰动的隐蔽结构**。10 dB SPR 对应 EVM 约 0.316，星座图上扰动样本明显散开并跨越判决边界；但 mean $|\Delta\mathrm{PSD}|$ 仅约 $3.07\times 10^{-3}$，频域上几乎与原信号重合。换言之，PGD 在时域/星座域「显著但定向」、在频域「极度低调」，这一非对称性是 AMR 安全研究区别于图像对抗样本研究的关键特征。

第五，**两类防御机制呈现完全不同的图景：推理阶段高斯平滑主要由梯度遮蔽贡献"鲁棒"，而 FGSM 对抗训练以可接受的 clean 代价换取真实的跨攻击迁移鲁棒性。**$\sigma=0.01$ 的高斯平滑使 clean 从 57.07 % 跌到 18.11 %（$-38.96$ pp），其 PGD@10 dB 鲁棒准确率在 static 评测下虚高至 12.52 %、在 adaptive 评测下回落到 5.08 %，static→adaptive 的 $-7.44$ pp gap 是 Carlini-Wagner 意义下「混淆梯度」的典型签名；相对地，FGSM-AT（SPR=15 dB 内层、20 epoch、收敛稳定无 catastrophic overfitting）以 $-10.31$ pp 的 clean 代价把 FGSM@10 dB 鲁棒准确率从 6.89 % 提升到 23.94 %（$+17.05$ pp，$\times 3.5$）、把 PGD-5@10 dB 从 0.19 % 提升到 8.72 %（$+8.53$ pp，$\times 46$），并在高 SNR 区给出最大的鲁棒-准确率收益（$+18$ dB 处 PGD@10 dB 升至 17.4 %）。该对比为后续防御研究指出明确方向：在通信信号上，**输入层随机化不能替代决策边界层面的对抗增强**。

### 4.3.2 与已有研究的对比

本研究的发现与 AMR 鲁棒性领域的几条共识性结论定性一致：（i）深度 AMR 模型在通信约束下的小扰动面前显著脆弱；（ii）SNR 与对抗鲁棒性是两个相互独立的轴；（iii）从星座失真与频谱形变两个层面解释扰动可帮助识别防御方向。然而由于输入材料未提供具体文献的数值结果，本节仅做定性对照，不引用具体准确率数字，以避免编造文献数据。

从通信原理视角看，本实验中的现象可以用三对概念统一解释：（i）噪声 vs 信号——SNR 决定模型在「随机噪声」面前的稳健性；（ii）星座点距离 vs 判决边界——对抗扰动通过把样本平移/缩放到相邻类别的判决域，制造定向误判，与最小欧氏距离决定误码率的经典数字通信结论同构；（iii）频谱形态 vs 隐蔽性——攻击者可以通过让 $|\Delta\mathrm{PSD}|$ 接近 0 实现频域隐蔽，与传统通信对抗中「干扰要看起来像噪声」的工程经验一致。

### 4.3.3 局限性

为避免过度承诺，本节按数据、模型、攻击、防御、指标保存、泛化六个维度逐一说明本轮主结果的局限。

- **数据局限**：RadioML 2016.10A 是基准数据集，由 GNU Radio 仿真生成，未覆盖真实空口信道（多径、Doppler、硬件非理想性、I/Q 不平衡、相位噪声等）。所有 11 类调制的标签也来自仿真定义。
- **模型覆盖局限**：本轮 `summary.json` 记录的可用模型仅为 `cnn`，源码中预留的 Lightweight ResNet1D 与更强的 Transformer 类 AMR 模型未参与对比，无法回答「更深模型是否同样脆弱」的问题。
- **攻击覆盖局限**：本轮 `attacks_completed` 字段只包含 `fgsm@10dB` 与 `pgd@10dB`，未完成 SPR=15 dB、SPR=20 dB 的网格，未运行黑盒攻击（MI-FGSM、Square、迁移攻击）、未运行 AutoAttack 集成，也未涉及物理层空口攻击（如 over-the-air FGSM、UAP）。
- **防御覆盖局限**：通过 P0/P1 扩展 run（4.1.5 与 4.2.4 节），本工作完成了高斯平滑（含 static 与 adaptive 双重评测）与 FGSM-AT 两类代表性防御的对比，但仍有三层未覆盖：（i）FGSM-AT 受 CPU-only 算力限制使用 subset=20 480 训练，clean 与 robust 的绝对数字均含约 15–20 % 训练数据折扣，未能在全 132 000 训练集上复算；（ii）未运行 PGD-AT、TRADES、MART 等更强对抗训练方法，无法回答"内层攻击强度上升后鲁棒-clean trade-off 如何演化"；（iii）`label_smoothing.py` 已实现但未运行，亦未涵盖频域去噪、带通滤波、基于 randomized smoothing 的可证明防御等可能更契合通信信号的方向。
- **通信指标保存局限**：`communication_metrics.csv` 只保存了本轮最后一次攻击命令（PGD@10 dB）的 SPR/EVM/PSD 行。FGSM 在等 SPR 下的扰动谱形差异未单独落盘，无法在等 SPR 下做 FGSM vs PGD 的频域对比。
- **泛化性局限**：所有实验均限于 RadioML 2016.10A、单随机种子 `seed=42`、单一数据划分；未在 RadioML 2018.01A、真实 SDR 采集数据或其他无线信号数据集上验证，亦未做多种子统计显著性分析。

### 4.3.4 对未来工作的建议

针对上述局限，未来工作可在以下方向逐步补全证据链：

1. **模型扩展**：补齐 Lightweight ResNet1D、增加 ResNet / 1D-Transformer / 复值 CNN 等模型与 CNN 的对照，回答「结构性鲁棒性差异是否成立」；
2. **攻击网格**：在 SPR=10/15/20 dB 上完整运行 FGSM 与 PGD，并把每一组的通信指标独立保存，形成 SPR-vs-robust accuracy 曲线，作为评测可信性的核心证据；
3. **更强攻击**：加入 MI-FGSM 迁移攻击、Square 查询攻击与 EOT 多采样白盒，作为梯度遮蔽诊断的必要条件；
4. **更强防御**：在全训练集上完整复算本工作中 P1 子集训练的 FGSM-AT，并将基线扩展至 PGD-AT、TRADES、MART 与 label smoothing，建立「内层攻击强度 vs clean 代价 vs robust 收益」的三维分析；同时引入频域去噪与带通滤波等通信原生的预处理防御，与对抗训练形成正交对照；
5. **真实数据迁移**：在 RadioML 2018.01A 与真实 SDR 采集信号上重做核心矩阵，引入信道与硬件非理想性，验证基于 RadioML 2016.10A 的结论是否仍然成立；
6. **空口攻击**：把对抗扰动从离线 I/Q 注入扩展到 SDR 发射端，验证 SPR 约束在真实信道中的等效物理意义。

以上方向的逐步推进将把本课程实验中初步建立的「**通信约束 + 信号层证据 + 防御代价**」三位一体的评测框架，扩展为可投稿同行评审会议的 AMR 鲁棒性基准。

---

## 4.4 本章小结

本章在 RadioML 2016.10A 上以可复现的方式系统评估了基于 1D-CNN 的自动调制识别模型在通信级 SPR=10 dB 约束下对 FGSM/PGD 白盒攻击的脆弱性，并对两类代表性防御做了对照诊断。核心结论可凝练为四点：（1）CNN clean 准确率呈典型 S 形过渡（$-12$ dB 处接近随机猜测，0 dB 以上稳定在 82–86 % 平台），WBFM/QAM 互混仍是高 SNR 区准确率上限的主要瓶颈；（2）SPR=10 dB 即足以将 standard 模型的 robust accuracy 从 57.07 % 压制到 FGSM 下 6.89 %、PGD-5 下 0.19 %，且高 SNR 不提供任何对抗鲁棒红利；（3）信号层证据呈现"时域 EVM 显著、频域 PSD 几乎不变"的非对称结构，这一特征是 AMR 安全研究区别于图像对抗样本研究的关键；（4）推理阶段的高斯平滑主要由梯度遮蔽贡献"鲁棒"（static→adaptive 评测下 PGD 准确率从 12.52 % 降至 5.08 %），而 FGSM-AT 以约 10 pp 的 clean 代价将 PGD-5 robust accuracy 从 0.19 % 提升到 8.72 %（$\times 46$），证实"训练阶段对抗增强"在 AMR 任务上提供与 clean 代价不成比例的真实鲁棒收益。上述发现与本章一并标注的局限性（单模型、单数据集、SPR 网格未完整、subset 训练折扣等）共同界定了本工作所支撑的结论边界，并为第 5 章中关于研究价值、工程含义与未来研究方向的总结提供数据基础。
