"""Paper-ready visualization utilities."""

from .plots import (
    CLASS_NAMES,
    apply_paper_style,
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
from .report_figures import (
    find_run_dirs,
    generate_report_figures,
    image_files,
    load_manifest,
)

__all__ = [
    "CLASS_NAMES",
    "apply_paper_style",
    "find_run_dirs",
    "generate_report_figures",
    "image_files",
    "load_manifest",
    "plot_accuracy_by_snr",
    "plot_attack_accuracy_by_snr",
    "plot_clean_vs_adv_constellation",
    "plot_confusion_matrix",
    "plot_constellation",
    "plot_defense_comparison",
    "plot_evm_spr_summary",
    "plot_psd_clean_vs_adv",
    "save_figure",
]
