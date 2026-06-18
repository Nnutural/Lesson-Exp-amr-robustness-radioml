# EXPERIMENTS.md

以下命令默认在项目根目录执行：

```powershell
cd "D:\Nnutural\Desktop\BUPT_6\数字通信原理\期末结课论文\Exp\amr-robustness-radioml"
```

## 实验分级

| Level | 目的 | 数据要求 | 预计耗时 | 输出 |
|---|---|---|---|---|
| smoke | 验证代码闭环 | synthetic | CPU 数十秒到数分钟 | checkpoint、clean/attack metrics、核心图 |
| minimal | 形成最低论文证据 | RadioML 2016.10A | CPU 较久，GPU 更快 | CNN clean + FGSM + Gaussian smoothing |
| standard | 推荐课程论文主实验 | RadioML 2016.10A | 取决于 GPU/子集 | CNN/ResNet、FGSM/PGD、SPR 网格、防御 |
| full | 高标准扩展 | RadioML 2016.10A | 长时间 | 更多 SPR、更多防御、dashboard |

## Smoke

目的：确保无真实数据时仍能训练 1 epoch、运行 FGSM、计算 EVM/SPR/PSD 并生成图表。

推荐在 PowerShell 中执行：

```powershell
python -m pip install -e .
pytest -q
python -m amr_robustness.cli train --config configs/smoke.yaml --synthetic --epochs 1 --subset 512 --model cnn
python -m amr_robustness.cli attack --latest --synthetic --attack fgsm --spr-db 15
python -m amr_robustness.cli make-figures --latest
```

也可以用 Git Bash 明确运行脚本：

```powershell
& 'D:\Git\Git\bin\bash.exe' scripts/run_smoke.sh
```

不要直接运行 `bash scripts/run_smoke.sh`，除非确认 Windows 默认 `bash` 不是异常 WSL。

## Minimal

目的：生成最小课程论文证据链。

先把真实数据放到：

```text
data/RML2016.10a_dict.pkl
```

确认文件存在：

```powershell
Test-Path "data\RML2016.10a_dict.pkl"
```

推荐在 PowerShell 中执行：

```powershell
python -m pip install -e .
python -m amr_robustness.cli data-info --dataset-path "data\RML2016.10a_dict.pkl"
python -m amr_robustness.cli train --config configs/minimal.yaml --dataset-path "data\RML2016.10a_dict.pkl" --model cnn
python -m amr_robustness.cli evaluate --latest --dataset-path "data\RML2016.10a_dict.pkl"
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack fgsm --spr-db 10
python -m amr_robustness.cli make-figures --latest
```

Git Bash 脚本写法：

```powershell
& 'D:\Git\Git\bin\bash.exe' scripts/run_minimal.sh "data/RML2016.10a_dict.pkl"
```

推荐输出：

- `accuracy_by_snr.csv`
- `attack_metrics.csv`
- `communication_metrics.csv`
- `clean_accuracy_by_snr.png`
- `attack_accuracy_by_snr.png`
- `confusion_matrix_clean.png`
- `confusion_matrix_attack.png`

## Standard

目的：支撑完整论文章节，包括模型对比、攻击强度对比和防御效果。

推荐在 PowerShell 中执行：

```powershell
python -m pip install -e .
python -m amr_robustness.cli data-info --dataset-path "data\RML2016.10a_dict.pkl"
python -m amr_robustness.cli train --config configs/standard.yaml --dataset-path "data\RML2016.10a_dict.pkl" --model cnn
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack fgsm --spr-db 10
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack pgd --spr-db 10 --pgd-steps 5
python -m amr_robustness.cli make-figures --latest
```

Git Bash 脚本写法：

```powershell
& 'D:\Git\Git\bin\bash.exe' scripts/run_standard.sh "data/RML2016.10a_dict.pkl"
```

建议实验矩阵：

- Models: CNN, Lightweight ResNet1D
- Attacks: FGSM, PGD
- SPR: 10, 15, 20 dB
- Defenses: Gaussian smoothing, FGSM adversarial training
- Metrics: clean accuracy, robust accuracy, ASR, EVM, SPR, PSD delta, confusion matrix

## Full

目的：作为后续扩展，不建议课堂交付默认运行。

```powershell
python -m amr_robustness.cli train --config configs/full.yaml --dataset-path "data\RML2016.10a_dict.pkl" --model cnn
```

可扩展 UAP、频域去噪、多随机种子和 LaTeX 表格导出。

## Windows 路径注意事项

- `/path/to/RML2016.10a_dict.pkl` 是占位符，不能直接复制执行。
- Git Bash 会把 `/path/to/...` 解释成类 Unix 绝对路径，在本机上可能转换成 `D:\Git\Git\path\to\...`。
- PowerShell 中推荐使用 `"data\RML2016.10a_dict.pkl"`。
- Git Bash 脚本参数推荐使用 `"data/RML2016.10a_dict.pkl"`。
- 如果出现 `ModuleNotFoundError: amr_robustness`，先在项目根目录执行 `python -m pip install -e .`。

## 如何解释结果

- accuracy-by-SNR：说明低 SNR 下噪声和对抗扰动叠加后识别更脆弱。
- SPR：扰动功率相对信号功率的通信约束，SPR 越低攻击越强。
- EVM：描述信号空间失真，配合星座图解释扰动是否改变调制结构。
- PSD：观察攻击是否引入频域能量异常，可用于讨论隐蔽性。
- confusion matrix：说明哪些调制类别更容易互相混淆。
- defense comparison：同时报告 clean accuracy 代价和 robust accuracy 收益。

## 如果结果不好怎么办

- 如果 clean accuracy 很低，先增加 epochs 或减小学习率，并确认 RadioML 数据 shape 为 `[N, 2, 128]`。
- 如果 FGSM/PGD 效果不明显，降低 SPR 到 5 或 10 dB。
- 如果 PGD 太慢，减少 `--pgd-steps` 或使用 subset。
- 如果图表缺失，先运行 `python -m amr_robustness.cli make-figures --latest`。

## 如何降档

- 从 `standard.yaml` 降到 `minimal.yaml`。
- 从真实数据降到 `--synthetic` 检查代码。
- 从 ResNet 降到 CNN。
- 从 PGD steps=5 降到 steps=2。
- 从全量 RadioML 降到 `--subset 4096` 或更小。
