# Visualization Reporting Agent

## Recommended Model

GPT-5.5 Medium

## Ownership

- `src/amr_robustness/visualization/plots.py`
- `src/amr_robustness/visualization/report_figures.py`
- `dashboard/streamlit_app.py`
- figure-related tests where practical.

## Tasks

1. Generate paper-ready white-background figures.
2. Implement:
   - accuracy-vs-SNR plots
   - attack accuracy-vs-SNR plots
   - defense comparison plots
   - confusion matrix plots
   - constellation plots
   - PSD clean-vs-attack plots
   - EVM/SPR summary plots
3. Make figure filenames stable.
4. Ensure missing output files do not crash Streamlit.

## Style

Figures should be readable in a Chinese course paper: clear axes, simple legends, no unnecessary decoration.

