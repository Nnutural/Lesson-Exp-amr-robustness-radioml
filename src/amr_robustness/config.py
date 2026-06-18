from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return data


def save_config(config: dict[str, Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        elif value is not None:
            result[key] = value
    return result


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    metrics_dir: Path
    figures_dir: Path
    checkpoints_dir: Path


def make_run_id(prefix: str | None = None) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}" if prefix else stamp


def create_run_dirs(output_dir: str | Path, run_name: str | None = None) -> RunPaths:
    output_path = Path(output_dir)
    run_dir = output_path / (run_name or make_run_id())
    metrics_dir = run_dir / "metrics"
    figures_dir = run_dir / "figures"
    checkpoints_dir = run_dir / "checkpoints"
    for path in (metrics_dir, figures_dir, checkpoints_dir):
        path.mkdir(parents=True, exist_ok=False)
    return RunPaths(
        run_dir=run_dir,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
        checkpoints_dir=checkpoints_dir,
    )


def find_latest_run(output_dir: str | Path = "outputs") -> Path:
    base = Path(output_dir)
    if not base.exists():
        raise FileNotFoundError(f"Output directory does not exist: {base}")
    runs = [p for p in base.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No run directories found under: {base}")
    return max(runs, key=lambda p: p.stat().st_mtime)


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(config)
    cfg.setdefault("seed", 42)
    cfg.setdefault("synthetic", False)
    cfg.setdefault("subset", None)
    cfg.setdefault("epochs", 1)
    cfg.setdefault("batch_size", 64)
    cfg.setdefault("learning_rate", 1e-3)
    cfg.setdefault("sample_length", 128)
    cfg.setdefault("output_dir", "outputs")
    cfg.setdefault("split", {"train": 0.6, "val": 0.2, "test": 0.2})
    cfg.setdefault("attacks", [])
    cfg.setdefault("defenses", [])
    cfg.setdefault("metrics", {})
    cfg.setdefault("figures", {"save_png": True, "save_pdf": False})
    if "model" not in cfg and "models" in cfg:
        models = cfg.get("models") or ["cnn"]
        cfg["model"] = models[0]
    cfg.setdefault("model", "cnn")
    return cfg
