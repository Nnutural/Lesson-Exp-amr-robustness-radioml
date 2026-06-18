from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_DPI = 300
CLASS_NAMES = [
    "8PSK",
    "AM-DSB",
    "AM-SSB",
    "BPSK",
    "CPFSK",
    "GFSK",
    "PAM4",
    "QAM16",
    "QAM64",
    "QPSK",
    "WBFM",
]


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(
    fig: plt.Figure,
    output_path: str | Path,
    *,
    save_pdf: bool = False,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    saved.append(path)
    if save_pdf:
        pdf_path = path.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight")
        saved.append(pdf_path)
    return saved


def _as_frame(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(list(data))


def _column(df: pd.DataFrame, names: Iterable[str], *, required: bool = True) -> str | None:
    normalized = {str(c).strip().lower().replace("-", "_"): c for c in df.columns}
    for name in names:
        key = name.strip().lower().replace("-", "_")
        if key in normalized:
            return str(normalized[key])
    if required:
        raise ValueError(f"Missing required column. Tried: {', '.join(names)}")
    return None


def _accuracy_values(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.dropna().empty:
        return numeric
    if numeric.max(skipna=True) > 1.5:
        numeric = numeric / 100.0
    return numeric


def _format_snr_label(value: Any) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return str(value)
    return f"SPR {numeric:g} dB" if "spr" not in str(value).lower() else str(value)


def _line_by_snr(
    data: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    title: str,
    ylabel: str = "Accuracy",
    label_column_candidates: Sequence[str] = ("model", "attack", "defense", "method", "name"),
) -> plt.Figure:
    apply_paper_style()
    df = _as_frame(data)
    snr_col = _column(df, ("snr", "snr_db", "SNR"))
    acc_col = _column(df, ("accuracy", "acc", "clean_accuracy", "robust_accuracy", "test_accuracy"))
    label_col = _column(df, label_column_candidates, required=False)

    plot_df = df[[snr_col, acc_col] + ([label_col] if label_col else [])].copy()
    plot_df[snr_col] = pd.to_numeric(plot_df[snr_col], errors="coerce")
    plot_df[acc_col] = _accuracy_values(plot_df[acc_col])
    plot_df = plot_df.dropna(subset=[snr_col, acc_col]).sort_values(snr_col)
    if plot_df.empty:
        raise ValueError("No valid SNR/accuracy rows to plot.")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    if label_col:
        for label, group in plot_df.groupby(label_col, dropna=False):
            label_text = "unknown" if pd.isna(label) else str(label)
            if "spr" in str(label_col).lower():
                label_text = _format_snr_label(label)
            series = group.groupby(snr_col, as_index=False)[acc_col].mean()
            ax.plot(series[snr_col], series[acc_col], marker="o", label=label_text)
        ax.legend(frameon=False)
    else:
        series = plot_df.groupby(snr_col, as_index=False)[acc_col].mean()
        ax.plot(series[snr_col], series[acc_col], marker="o", color="#1f77b4")

    ax.set_title(title)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.02)
    fig.tight_layout()
    return fig


def plot_accuracy_by_snr(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> plt.Figure:
    return _line_by_snr(data, title="Clean Accuracy by SNR")


def plot_attack_accuracy_by_snr(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> plt.Figure:
    return _line_by_snr(
        data,
        title="Attack Accuracy by SNR",
        ylabel="Robust Accuracy",
        label_column_candidates=("attack", "spr_db", "epsilon", "method", "model"),
    )


def plot_defense_comparison(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> plt.Figure:
    apply_paper_style()
    df = _as_frame(data)
    method_col = _column(df, ("defense", "method", "name", "model"))
    metric_col = _column(df, ("accuracy", "robust_accuracy", "clean_accuracy", "acc", "value"))
    group_col = _column(df, ("setting", "split", "attack", "metric"), required=False)

    plot_df = df[[method_col, metric_col] + ([group_col] if group_col else [])].copy()
    plot_df[metric_col] = _accuracy_values(plot_df[metric_col])
    plot_df = plot_df.dropna(subset=[method_col, metric_col])
    if plot_df.empty:
        raise ValueError("No valid defense comparison rows to plot.")

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    if group_col:
        pivot = plot_df.pivot_table(
            index=method_col, columns=group_col, values=metric_col, aggfunc="mean"
        ).sort_index()
        pivot.plot(kind="bar", ax=ax, width=0.78)
        ax.legend(frameon=False)
    else:
        summary = plot_df.groupby(method_col)[metric_col].mean().sort_values(ascending=False)
        ax.bar(summary.index.astype(str), summary.values, color="#4c78a8")
    ax.set_title("Defense Comparison")
    ax.set_xlabel("")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    apply_paper_style()
    cm = np.asarray(matrix, dtype=float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("Confusion matrix must be a square 2D array.")
    if normalize:
        denom = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, denom, out=np.zeros_like(cm), where=denom != 0)

    labels = list(class_names or CLASS_NAMES[: cm.shape[0]])
    if len(labels) != cm.shape[0]:
        labels = [str(i) for i in range(cm.shape[0])]

    fig_size = max(4.8, 0.42 * cm.shape[0] + 2.2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0 if normalize else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(cm.shape[0]), labels=labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(cm.shape[0]), labels=labels)
    ax.grid(False)
    threshold = (cm.max() + cm.min()) / 2.0 if cm.size else 0.5
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            text = f"{cm[row, col]:.2f}" if normalize else f"{cm[row, col]:.0f}"
            color = "white" if cm[row, col] > threshold else "#222222"
            ax.text(col, row, text, ha="center", va="center", color=color, fontsize=7)
    fig.tight_layout()
    return fig


def _iq_array(samples: Sequence[Any] | np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.ndim == 1 and np.iscomplexobj(arr):
        return np.column_stack([arr.real, arr.imag])
    if arr.ndim == 2 and np.iscomplexobj(arr):
        return np.column_stack([arr.reshape(-1).real, arr.reshape(-1).imag])
    if arr.ndim == 3 and arr.shape[1] == 2:
        return np.moveaxis(arr, 1, -1).reshape(-1, 2)
    if arr.ndim >= 2 and arr.shape[-1] == 2:
        return arr.reshape(-1, 2)
    if arr.ndim >= 2 and arr.shape[0] == 2:
        return np.moveaxis(arr, 0, -1).reshape(-1, 2)
    raise ValueError("IQ samples must be complex values, (..., 2), or (2, ...).")


def plot_constellation(
    samples: Sequence[Any] | np.ndarray,
    *,
    title: str = "Constellation",
    max_points: int = 5000,
) -> plt.Figure:
    apply_paper_style()
    iq = _iq_array(samples)
    if len(iq) > max_points:
        idx = np.linspace(0, len(iq) - 1, max_points).astype(int)
        iq = iq[idx]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.scatter(iq[:, 0], iq[:, 1], s=8, alpha=0.45, edgecolors="none", color="#1f77b4")
    lim = max(1e-6, float(np.nanmax(np.abs(iq)))) * 1.08
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("In-phase")
    ax.set_ylabel("Quadrature")
    fig.tight_layout()
    return fig


def plot_clean_vs_adv_constellation(
    clean_samples: Sequence[Any] | np.ndarray,
    adv_samples: Sequence[Any] | np.ndarray,
    *,
    title: str = "Clean vs. Adversarial Constellation",
    max_points: int = 4000,
) -> plt.Figure:
    apply_paper_style()
    clean = _iq_array(clean_samples)
    adv = _iq_array(adv_samples)
    n = min(len(clean), len(adv), max_points)
    if n == 0:
        raise ValueError("No constellation samples to plot.")
    idx = np.linspace(0, min(len(clean), len(adv)) - 1, n).astype(int)
    clean = clean[idx]
    adv = adv[idx]

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.scatter(clean[:, 0], clean[:, 1], s=8, alpha=0.42, edgecolors="none", label="Clean")
    ax.scatter(adv[:, 0], adv[:, 1], s=8, alpha=0.42, edgecolors="none", label="Adversarial")
    lim = max(1e-6, float(np.nanmax(np.abs(np.vstack([clean, adv]))))) * 1.08
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("In-phase")
    ax.set_ylabel("Quadrature")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_psd_clean_vs_adv(
    clean_samples: Sequence[Any] | np.ndarray,
    adv_samples: Sequence[Any] | np.ndarray,
    *,
    sample_rate: float = 1.0,
    title: str = "PSD: Clean vs. Adversarial",
) -> plt.Figure:
    apply_paper_style()
    clean = _iq_array(clean_samples)
    adv = _iq_array(adv_samples)
    clean_complex = clean[:, 0] + 1j * clean[:, 1]
    adv_complex = adv[:, 0] + 1j * adv[:, 1]

    def spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(x) == 0:
            raise ValueError("Cannot plot PSD for empty samples.")
        window = np.hanning(len(x)) if len(x) > 1 else np.ones(len(x))
        spec = np.fft.fftshift(np.fft.fft(x * window))
        freq = np.fft.fftshift(np.fft.fftfreq(len(x), d=1.0 / sample_rate))
        psd = 20.0 * np.log10(np.maximum(np.abs(spec) / max(len(x), 1), 1e-12))
        return freq, psd

    clean_freq, clean_psd = spectrum(clean_complex)
    adv_freq, adv_psd = spectrum(adv_complex)
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.plot(clean_freq, clean_psd, label="Clean")
    ax.plot(adv_freq, adv_psd, label="Adversarial")
    ax.set_title(title)
    ax.set_xlabel("Normalized Frequency" if sample_rate == 1.0 else "Frequency")
    ax.set_ylabel("Magnitude (dB)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_evm_spr_summary(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> plt.Figure:
    apply_paper_style()
    df = _as_frame(data)
    evm_col = _column(
        df,
        ("evm", "evm_percent", "evm_pct", "mean_evm", "evm_rms", "mean_evm_rms"),
        required=False,
    )
    spr_col = _column(df, ("spr_db", "spr", "mean_spr_db"), required=False)
    method_col = _column(df, ("attack", "method", "defense", "name"), required=False)
    if not evm_col and not spr_col:
        raise ValueError("Need at least one EVM or SPR column.")

    columns = [c for c in (method_col, evm_col, spr_col) if c]
    plot_df = df[columns].copy()
    if method_col is None:
        plot_df["metric_group"] = "summary"
        method_col = "metric_group"
    if evm_col:
        plot_df[evm_col] = pd.to_numeric(plot_df[evm_col], errors="coerce")
        if plot_df[evm_col].max(skipna=True) <= 1.5:
            plot_df[evm_col] = plot_df[evm_col] * 100.0
    if spr_col:
        plot_df[spr_col] = pd.to_numeric(plot_df[spr_col], errors="coerce")

    summary = plot_df.groupby(method_col).mean(numeric_only=True)
    if summary.empty:
        raise ValueError("No valid EVM/SPR rows to plot.")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    if evm_col:
        axes[0].bar(summary.index.astype(str), summary[evm_col], color="#59a14f")
        axes[0].set_ylabel("EVM (%)")
    else:
        axes[0].axis("off")
    axes[0].set_title("EVM")
    axes[0].tick_params(axis="x", rotation=25)

    if spr_col:
        axes[1].bar(summary.index.astype(str), summary[spr_col], color="#f28e2b")
        axes[1].set_ylabel("SPR (dB)")
    else:
        axes[1].axis("off")
    axes[1].set_title("SPR")
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle("EVM / SPR Summary", y=1.02)
    fig.tight_layout()
    return fig
