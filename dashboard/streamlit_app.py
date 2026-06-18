from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def main() -> None:
    st.set_page_config(page_title="AMR Robustness RadioML", layout="wide")
    st.title("AMR Robustness RadioML")
    st.write(
        "基于 RadioML / synthetic I/Q 数据的自动调制识别鲁棒性实验展示："
        "clean accuracy、FGSM/PGD attack、EVM、SPR、PSD、星座图和混淆矩阵。"
    )

    run_dirs = sorted([p for p in OUTPUTS.glob("*") if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not run_dirs:
        st.info("outputs/ 下还没有 run。请先运行 bash scripts/run_smoke.sh。")
        return

    selected = st.selectbox("选择 run", run_dirs, format_func=lambda p: p.name)
    render_summary(selected)
    render_metrics(selected)
    render_figures(selected)


def render_summary(run_dir: Path) -> None:
    st.subheader("Summary")
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        st.warning("缺少 summary.json")
        return
    with summary_path.open("r", encoding="utf-8") as f:
        st.json(json.load(f))


def render_metrics(run_dir: Path) -> None:
    st.subheader("Metrics")
    metrics_dir = run_dir / "metrics"
    cols = st.columns(2)
    show_csv(cols[0], metrics_dir / "accuracy_by_snr.csv", "Clean accuracy-vs-SNR")
    show_csv(cols[1], metrics_dir / "attack_metrics.csv", "Attack accuracy-vs-SNR")
    cols = st.columns(2)
    show_csv(cols[0], metrics_dir / "defense_metrics.csv", "Defense comparison")
    show_csv(cols[1], metrics_dir / "communication_metrics.csv", "Communication metrics")


def show_csv(container, path: Path, title: str) -> None:
    with container:
        st.markdown(f"**{title}**")
        if path.exists():
            st.dataframe(pd.read_csv(path), use_container_width=True)
        else:
            st.caption(f"缺少 {path.name}")


def render_figures(run_dir: Path) -> None:
    st.subheader("Figures")
    figures_dir = run_dir / "figures"
    specs = [
        ("accuracy_by_snr.png", "Clean accuracy by SNR"),
        ("attack_accuracy_by_snr.png", "Attack accuracy by SNR"),
        ("defense_comparison.png", "Defense comparison"),
        ("confusion_matrix_clean.png", "Clean confusion matrix"),
        ("confusion_matrix_attack.png", "Attack confusion matrix"),
        ("constellation_clean.png", "Clean constellation"),
        ("constellation_clean_vs_adv.png", "Clean vs adversarial constellation"),
        ("psd_clean_vs_adv.png", "PSD clean vs adversarial"),
        ("evm_spr_summary.png", "EVM / SPR summary"),
    ]
    for left, right in zip(specs[0::2], specs[1::2]):
        cols = st.columns(2)
        show_image(cols[0], figures_dir / left[0], left[1])
        show_image(cols[1], figures_dir / right[0], right[1])
    if len(specs) % 2:
        show_image(st, figures_dir / specs[-1][0], specs[-1][1])


def show_image(container, path: Path, title: str) -> None:
    with container:
        st.markdown(f"**{title}**")
        if path.exists():
            st.image(str(path), use_container_width=True)
        else:
            st.caption(f"缺少 {path.name}")


if __name__ == "__main__":
    main()
