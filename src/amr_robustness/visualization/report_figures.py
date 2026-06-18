from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plots import (
    CLASS_NAMES,
    plot_accuracy_by_snr,
    plot_attack_accuracy_by_snr,
    plot_clean_vs_adv_constellation,
    plot_confusion_matrix,
    plot_constellation,
    plot_defense_comparison,
    plot_evm_spr_summary,
    plot_psd_clean_vs_adv,
    save_figure,
)


FIGURE_SPECS: dict[str, tuple[str, tuple[str, ...], Callable[[pd.DataFrame], plt.Figure]]] = {
    "accuracy_by_snr": (
        "accuracy_by_snr.png",
        (
            "clean_accuracy_by_snr.csv",
            "accuracy_by_snr.csv",
            "clean_metrics.csv",
            "metrics.csv",
            "clean_accuracy_by_snr.json",
            "accuracy_by_snr.json",
            "clean_metrics.json",
            "metrics.json",
        ),
        plot_accuracy_by_snr,
    ),
    "attack_accuracy_by_snr": (
        "attack_accuracy_by_snr.png",
        (
            "attack_accuracy_by_snr.csv",
            "robust_accuracy_by_snr.csv",
            "attack_metrics.csv",
            "adversarial_metrics.csv",
            "attack_accuracy_by_snr.json",
            "robust_accuracy_by_snr.json",
            "attack_metrics.json",
            "adversarial_metrics.json",
        ),
        plot_attack_accuracy_by_snr,
    ),
    "defense_comparison": (
        "defense_comparison.png",
        (
            "defense_comparison.csv",
            "defense_metrics.csv",
            "defenses.csv",
            "defense_comparison.json",
            "defense_metrics.json",
            "defenses.json",
        ),
        plot_defense_comparison,
    ),
    "evm_spr_summary": (
        "evm_spr_summary.png",
        (
            "evm_spr_summary.csv",
            "communication_metrics.csv",
            "attack_metrics.csv",
            "evm_spr_summary.json",
            "communication_metrics.json",
            "attack_metrics.json",
        ),
        plot_evm_spr_summary,
    ),
}

SEARCH_SUBDIRS = ("metrics", "results", "figures_data", "artifacts", "")


def generate_report_figures(
    run_dir: str | Path,
    *,
    save_pdf: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    figures_dir = run_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    skipped: dict[str, str] = {}

    for name, (filename, candidates, plotter) in FIGURE_SPECS.items():
        source = _first_existing(run_path, candidates)
        if source is None:
            skipped[name] = "missing source"
            continue
        try:
            df = _load_table(source)
            fig = plotter(df)
            save_figure(fig, figures_dir / filename, save_pdf=save_pdf)
            for alias in _figure_aliases(filename):
                save_figure(fig, figures_dir / alias, save_pdf=save_pdf)
            plt.close(fig)
            generated.append(str(figures_dir / filename))
        except Exception as exc:  # noqa: BLE001 - report generation should degrade gracefully.
            if strict:
                raise
            skipped[name] = f"{source.name}: {exc}"

    generated.extend(_generate_confusion_matrices(run_path, figures_dir, save_pdf, strict, skipped))
    generated.extend(_generate_signal_figures(run_path, figures_dir, save_pdf, strict, skipped))

    summary = {"run_dir": str(run_path), "generated": generated, "skipped": skipped}
    with (figures_dir / "figure_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def _first_existing(run_path: Path, names: tuple[str, ...]) -> Path | None:
    search_roots = tuple(run_path / subdir for subdir in SEARCH_SUBDIRS)
    for root in search_roots:
        for name in names:
            path = root / name
            if path.exists():
                return path
    return None


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = _json_rows(payload)
        if rows is None:
            raise ValueError("JSON does not contain a table-like metrics payload.")
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported table format: {path.suffix}")


def _json_rows(payload: Any) -> list[dict[str, Any]] | None:
    if isinstance(payload, list):
        if all(isinstance(item, dict) for item in payload):
            return payload
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("rows", "data", "metrics", "results", "records"):
        value = payload.get(key)
        if isinstance(value, list) and all(isinstance(item, dict) for item in value):
            return value
    if "snr" in payload or "snr_db" in payload:
        return [payload]
    rows: list[dict[str, Any]] = []
    for outer_key, value in payload.items():
        if isinstance(value, dict):
            row = {"name": outer_key}
            row.update(value)
            rows.append(row)
    return rows or None


def _generate_confusion_matrices(
    run_path: Path,
    figures_dir: Path,
    save_pdf: bool,
    strict: bool,
    skipped: dict[str, str],
) -> list[str]:
    generated: list[str] = []
    candidates = [
        (
            "confusion_matrix_clean",
            (
                "confusion_matrix_clean.npy",
                "clean_confusion_matrix.npy",
                "confusion_matrix.npy",
            ),
        ),
        (
            "confusion_matrix_attack",
            (
                "confusion_matrix_attack.npy",
                "attack_confusion_matrix.npy",
                "adversarial_confusion_matrix.npy",
                "robust_confusion_matrix.npy",
            ),
        ),
    ]
    for name, files in candidates:
        source = _first_existing(run_path, files)
        if source is None:
            source = _first_existing(run_path, tuple(file.replace(".npy", ".json") for file in files))
        if source is None:
            skipped[name] = "missing source"
            continue
        try:
            matrix, labels = _load_matrix(source)
            label = "Clean Confusion Matrix" if "clean" in name else "Attack Confusion Matrix"
            fig = plot_confusion_matrix(matrix, class_names=labels or CLASS_NAMES, title=label)
            out = figures_dir / f"{name}.png"
            save_figure(fig, out, save_pdf=save_pdf)
            plt.close(fig)
            generated.append(str(out))
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            skipped[name] = f"{source.name}: {exc}"
    return generated


def _generate_signal_figures(
    run_path: Path,
    figures_dir: Path,
    save_pdf: bool,
    strict: bool,
    skipped: dict[str, str],
) -> list[str]:
    generated: list[str] = []
    clean = _first_existing(
        run_path,
        (
            "constellation_clean.npy",
            "clean_iq.npy",
            "clean_samples.npy",
            "x_clean.npy",
            "clean_signal.npy",
        ),
    )
    adv = _first_existing(
        run_path,
        (
            "constellation_adv.npy",
            "adv_iq.npy",
            "adversarial_samples.npy",
            "x_adv.npy",
            "adv_samples.npy",
            "adversarial_signal.npy",
        ),
    )

    if clean is None:
        skipped["constellation_clean"] = "missing source"
    else:
        try:
            clean_samples = np.load(clean)
            fig = plot_constellation(clean_samples, title="Clean Constellation")
            out = figures_dir / "constellation_clean.png"
            save_figure(fig, out, save_pdf=save_pdf)
            plt.close(fig)
            generated.append(str(out))
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            skipped["constellation_clean"] = f"{clean.name}: {exc}"

    if clean is not None and adv is not None:
        try:
            clean_samples = np.load(clean)
            adv_samples = np.load(adv)
            fig = plot_clean_vs_adv_constellation(clean_samples, adv_samples)
            out = figures_dir / "constellation_clean_vs_adv.png"
            save_figure(fig, out, save_pdf=save_pdf)
            save_figure(fig, figures_dir / "constellation_clean_vs_attack.png", save_pdf=save_pdf)
            plt.close(fig)
            generated.append(str(out))

            fig = plot_psd_clean_vs_adv(clean_samples, adv_samples)
            out = figures_dir / "psd_clean_vs_adv.png"
            save_figure(fig, out, save_pdf=save_pdf)
            save_figure(fig, figures_dir / "psd_clean_vs_attack.png", save_pdf=save_pdf)
            plt.close(fig)
            generated.append(str(out))
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            skipped["clean_vs_adv_signal"] = f"{clean.name}/{adv.name}: {exc}"
    elif adv is None:
        skipped["clean_vs_adv_signal"] = "missing adversarial source"

    return generated


def _load_matrix(path: Path) -> tuple[np.ndarray, list[str] | None]:
    if path.suffix.lower() == ".npy":
        return np.load(path), None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    labels = None
    if isinstance(data, dict):
        raw_labels = data.get("class_names") or data.get("labels") or data.get("classes")
        if isinstance(raw_labels, list):
            labels = [str(label) for label in raw_labels]
        for key in ("matrix", "confusion_matrix", "values"):
            if key in data:
                return np.asarray(data[key]), labels
    return np.asarray(data), labels


def _figure_aliases(filename: str) -> tuple[str, ...]:
    aliases = {
        "accuracy_by_snr.png": ("clean_accuracy_by_snr.png",),
        "defense_comparison.png": ("defense_accuracy_by_snr.png",),
    }
    return tuple(dict.fromkeys(aliases.get(filename, ())))


def image_files(run_dir: str | Path) -> list[Path]:
    figures_dir = Path(run_dir) / "figures"
    if not figures_dir.exists():
        return []
    suffixes = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(p for p in figures_dir.iterdir() if p.suffix.lower() in suffixes)


def load_manifest(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "figures" / "figure_manifest.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_run_dirs(output_dir: str | Path = "outputs") -> list[Path]:
    base = Path(output_dir)
    if not base.exists():
        return []
    candidates: Iterable[Path] = (p for p in base.iterdir() if p.is_dir())
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
