# AMR Robustness RadioML

实验名：**RadioML-IQGuard: Communication-Aware AMR Robustness Benchmark**

本项目用于《数字通信原理》课程论文实验：基于 RadioML 2016.10A 的深度学习自动调制识别鲁棒性评估。项目训练 CNN / Lightweight ResNet1D 调制识别模型，并在 FGSM / PGD 对抗扰动下从 accuracy、SNR、SPR、EVM、PSD、星座图和混淆矩阵解释模型脆弱性与防御效果。

## 研究目标

- 建立可复现、可降档的 AMR 鲁棒性实验闭环。
- 支持本地 RadioML 2016.10A pickle 数据集，不下载、不提交真实数据。
- 在无真实数据时使用 synthetic smoke dataset 验证训练、攻击、指标和图表。
- 比较 clean、FGSM、PGD、Gaussian smoothing 和 FGSM adversarial training。
- 输出课程论文可直接引用的 CSV、PNG/PDF 和 summary.json。

## 项目结构

```text
configs/                 smoke/minimal/standard/full 配置
src/amr_robustness/      Python 源码包
scripts/                 smoke/minimal/standard 一键脚本
tests/                   pytest 测试
dashboard/               Streamlit 展示页面
outputs/                 每次运行输出，已被 gitignore 忽略
data/                    用户本地数据目录，已被 gitignore 忽略
```

## 安装

建议在项目根目录执行。项目采用 `src/` 布局，安装为 editable package 后，`python -m amr_robustness.cli ...` 才能在普通 PowerShell 子进程中稳定找到源码包。

```powershell
cd "D:\Nnutural\Desktop\BUPT_6\数字通信原理\期末结课论文\Exp\amr-robustness-radioml"
python -m pip install -r requirements.txt
python -m pip install -e .
```

PyTorch 默认不强制 GPU 版本。如果需要 CUDA，请按本机 CUDA 版本参考 PyTorch 官网安装对应 wheel，再安装其余依赖。

## RadioML 数据准备

将真实的 RadioML 2016.10A pickle 文件 `RML2016.10a_dict.pkl` 放到项目的 `data/` 目录：

```text
amr-robustness-radioml/
└── data/
    └── RML2016.10a_dict.pkl
```

数据集文件不会提交到仓库，`.gitignore` 已忽略 `data/*`、`*.pkl`、`*.h5`、`*.pt`、`*.pth`。

先确认文件存在：

```powershell
Test-Path "data\RML2016.10a_dict.pkl"
```

输出应为 `True`。如果是 `False`，说明数据文件还没有放到上述位置。

检查数据：

```powershell
python -m amr_robustness.cli data-info --dataset-path "data\RML2016.10a_dict.pkl"
```

注意：文档中的旧式 `/path/to/RML2016.10a_dict.pkl` 只是占位符，不能直接复制执行。在 Windows 的 Git Bash 中，`/path/to/...` 还可能被转换成 `D:\Git\Git\path\to\...`，导致 `FileNotFoundError`。

项目加载器要求 pickle 内容是 RadioML 2016.10A 风格的字典：key 为 `(modulation, snr)`，value 为 I/Q 数组，数组形状为 `(n, 2, L)` 或 `(n, L, 2)`。

## Smoke Test

不依赖真实数据：

```powershell
pytest -q
python -m amr_robustness.cli train --config configs/smoke.yaml --synthetic --epochs 1 --subset 512 --model cnn
python -m amr_robustness.cli attack --latest --synthetic --attack fgsm --spr-db 15
python -m amr_robustness.cli make-figures --latest
```

也可以用 Git Bash 脚本：

```powershell
& 'D:\Git\Git\bin\bash.exe' scripts/run_smoke.sh
```

Windows 上不建议直接运行 `bash scripts/run_smoke.sh`，因为默认 `bash` 可能指向异常的 WSL。

## 最小实验

推荐使用 PowerShell：

```powershell
python -m amr_robustness.cli data-info --dataset-path "data\RML2016.10a_dict.pkl"
python -m amr_robustness.cli train --config configs/minimal.yaml --dataset-path "data\RML2016.10a_dict.pkl" --model cnn
python -m amr_robustness.cli evaluate --latest --dataset-path "data\RML2016.10a_dict.pkl"
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack fgsm --spr-db 10
python -m amr_robustness.cli make-figures --latest
```

也可以用 Git Bash 脚本。注意这里传入的是真实相对路径 `data/RML2016.10a_dict.pkl`，不是 `/path/to/...`：

```powershell
& 'D:\Git\Git\bin\bash.exe' scripts/run_minimal.sh "data/RML2016.10a_dict.pkl"
```

## 标准实验

```powershell
python -m amr_robustness.cli data-info --dataset-path "data\RML2016.10a_dict.pkl"
python -m amr_robustness.cli train --config configs/standard.yaml --dataset-path "data\RML2016.10a_dict.pkl" --model cnn
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack fgsm --spr-db 10
python -m amr_robustness.cli attack --latest --dataset-path "data\RML2016.10a_dict.pkl" --attack pgd --spr-db 10 --pgd-steps 5
python -m amr_robustness.cli make-figures --latest
```

Git Bash 脚本等价命令：

```powershell
& 'D:\Git\Git\bin\bash.exe' scripts/run_standard.sh "data/RML2016.10a_dict.pkl"
```

标准配置包含 CNN/ResNet 预留、FGSM/PGD、SPR 网格、Gaussian smoothing 和 FGSM adversarial training。默认脚本优先跑可控闭环，长时间扩展可按 `configs/standard.yaml` 手动拆分执行。

## 输出文件

每次运行生成：

```text
outputs/<run_id>/
├── config_resolved.yaml
├── summary.json
├── metrics/
│   ├── clean_accuracy.csv
│   ├── accuracy_by_snr.csv
│   ├── per_class_accuracy.csv
│   ├── confusion_matrix.csv
│   ├── attack_metrics.csv
│   └── communication_metrics.csv
├── figures/
│   ├── clean_accuracy_by_snr.png
│   ├── attack_accuracy_by_snr.png
│   ├── confusion_matrix_clean.png
│   ├── confusion_matrix_attack.png
│   ├── constellation_clean_vs_attack.png
│   ├── psd_clean_vs_attack.png
│   └── evm_spr_summary.png
└── checkpoints/
    ├── best_model.pt
    └── last_model.pt
```

## 论文建议图表

优先使用：

- clean accuracy-by-SNR；
- FGSM/PGD robust accuracy-by-SNR；
- clean 与 attack 混淆矩阵；
- clean vs attack 星座图；
- clean vs attack PSD；
- EVM / SPR summary；
- defense comparison。

## Streamlit

```powershell
streamlit run dashboard/streamlit_app.py
```

页面会读取 `outputs/<run_id>`，缺少某些图或 CSV 时只显示提示，不会崩溃。

## 常见问题

- `ModuleNotFoundError: amr_robustness`：在项目根目录执行 `python -m pip install -e .`；临时方案是在当前 PowerShell 中执行 `$env:PYTHONPATH = "$PWD\src"`。
- `FileNotFoundError: D:\Git\Git\path\to\RML2016.10a_dict.pkl`：复制了占位路径 `/path/to/...`。请把真实数据放到 `data\RML2016.10a_dict.pkl`，并传入 `"data\RML2016.10a_dict.pkl"` 或 `"data/RML2016.10a_dict.pkl"`。
- `bash scripts/run_smoke.sh` 在 Windows 失败：默认 bash 可能是坏掉的 WSL，改用 `& 'D:\Git\Git\bin\bash.exe' scripts/run_smoke.sh` 或直接使用上面的 PowerShell 命令。
- 训练慢：降低 `epochs`、`subset`、`batch_size`，先跑 `configs/smoke.yaml`。
- 没有 GPU：项目默认支持 CPU，smoke 不需要 GPU。

## 降档方案

- 只跑 CNN，不跑 ResNet。
- 只跑 FGSM，PGD 改为 subset 或 steps=2。
- 只取部分 SNR 点。
- 只使用 Gaussian smoothing，不跑 adversarial training。
- 只生成 Matplotlib 静态图，不启动 Streamlit。

## 后续扩展

- 加入 UAP、频域扰动和频域去噪。
- 增加更强的 ResNet/Transformer AMR 模型。
- 加入多随机种子统计显著性。
- 导出 LaTeX 表格和论文自动报告。
