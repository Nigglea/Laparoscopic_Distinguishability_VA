# MATLAB

Envelope figures of the paper (Figs. 3-6).

## Requirements

- MATLAB R2024b
- Signal Processing Toolbox (`hilbert`, `resample`)

Run all scripts from this folder. Each script adds the `tool/` folder to the path with `addpath('tool')`.

The scripts read `groundtruth_ieee_access.csv` and the recordings from the `data/` folder (see the main README). `fig5_examples.m` also needs `fig5_examples.csv`, produced by `python/09_select_fig5_examples.py`.

All figures use the LaTeX interpreter, so that the text matches the font of the Python figures.

## Scripts

| Script | What it does | Output | Figure |
|---|---|---|---|
| `fig3_fig4_envelopes_3d.m` | Homomorphic envelopes of the first ten events of each action, centered in blocks of 1.5 s and displayed in 3D, with a 0.5 s scale bar | `figs_qualitative/fig3_*.pdf`, `figs_qualitative/fig4_*.pdf` | Figs. 3 and 4 |
| `fig5_examples.m` | Raw signal and envelope of the refined event for the two events of each action closest to the median | `figs_examples/fig5_grasper.pdf`, `figs_examples/fig5_scissor.pdf` | Fig. 5 |
| `fig6a_grasper_envelopes.m` | Envelopes of all 100 events of Grasp close free and Grasp close, in a window of +-0.75 s around the event center, color coded | `fig6_grasper_env.pdf` | Fig. 6a |
| `fig6b_scissor_envelopes.m` | Envelopes of all 100 events of Cut close free and Cut foam, in a window of +-0.5 s around the event center, color coded | `fig6_scissor_env.pdf` | Fig. 6b |

## Helper functions (`tool/`)

| File | Content |
|---|---|
| `Homomorphic_Envelope_with_Hilbert.m` | Homomorphic envelope of a signal with a given low-pass cutoff (100 Hz in the paper) |
| `despliegue3d.m` | Three-dimensional display of a matrix of envelopes, one row per event |
