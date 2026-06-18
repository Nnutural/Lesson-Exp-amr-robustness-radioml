from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml


def test_cli_smoke_train_attack_and_figures(tmp_path: Path) -> None:
    config = {
        "seed": 123,
        "synthetic": True,
        "subset": 64,
        "epochs": 1,
        "batch_size": 16,
        "model": "cnn",
        "learning_rate": 0.001,
        "num_classes": 4,
        "sample_length": 64,
        "split": {"train": 0.5, "val": 0.25, "test": 0.25},
        "attacks": [{"name": "fgsm", "spr_db": 15}],
        "defenses": [],
        "figures": {"save_png": True, "save_pdf": False},
        "output_dir": str(tmp_path / "outputs"),
    }
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    root = Path(__file__).resolve().parents[1]
    train_cmd = [
        sys.executable,
        "-m",
        "amr_robustness.cli",
        "train",
        "--config",
        str(config_path),
        "--synthetic",
        "--epochs",
        "1",
        "--subset",
        "64",
        "--model",
        "cnn",
        "--device",
        "cpu",
    ]
    subprocess.run(train_cmd, cwd=root, check=True, capture_output=True, text=True)

    attack_cmd = [
        sys.executable,
        "-m",
        "amr_robustness.cli",
        "attack",
        "--latest",
        "--output-dir",
        str(tmp_path / "outputs"),
        "--synthetic",
        "--attack",
        "fgsm",
        "--spr-db",
        "15",
        "--device",
        "cpu",
    ]
    subprocess.run(attack_cmd, cwd=root, check=True, capture_output=True, text=True)

    figures_cmd = [
        sys.executable,
        "-m",
        "amr_robustness.cli",
        "make-figures",
        "--latest",
        "--output-dir",
        str(tmp_path / "outputs"),
    ]
    subprocess.run(figures_cmd, cwd=root, check=True, capture_output=True, text=True)

    run_dirs = [p for p in (tmp_path / "outputs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "checkpoints" / "best_model.pt").exists()
    assert (run_dir / "metrics" / "accuracy_by_snr.csv").exists()
    assert (run_dir / "metrics" / "attack_metrics.csv").exists()
    assert (run_dir / "figures" / "accuracy_by_snr.png").exists()
    assert (run_dir / "figures" / "attack_accuracy_by_snr.png").exists()
    assert (run_dir / "figures" / "confusion_matrix_clean.png").exists()
