# Python

Event subset, MFCC features, UMAP embedding, separability metrics, envelope statistics, and the UMAP figures.

## Requirements

```
pip install -r requirements.txt
```

cuML is not installed with pip in most systems. Install it with RAPIDS (conda) following the instructions at https://docs.rapids.ai/install, version 25.08. It requires an NVIDIA GPU.

Run all scripts from this folder, so that `from tool import ...` works.

## Scripts

Run them in this order. Each script writes its outputs to the current folder unless stated otherwise.

| # | Script | What it does | Output | Used in the paper |
|---|---|---|---|---|
| 1 | `05_build_datasets.py` | Builds the full annotation file and the subset of 1500 events (100 per action, seed 42) | `groundtruth_extended.csv`, `groundtruth_ieee_access.csv` | Dataset (already included in the Mendeley data) |
| 2 | `MFCC_progressive_umap.py` | Extracts the MFCC of each event from a 2.54 s window centered on the refined event | `mfcc_feats_progressive.npy`, `progressive_order.csv` | Section II-B4 |
| 3 | `MFCC_umap_paper.py` | Standardizes the features (z-score) and computes the UMAP embedding | `umap_MFCC_paper.csv` | Embedding of Figs. 7 and 8 |
| 4 | `40_revision_metrics.py` | Silhouette and kNN purity in the original space and in UMAP, per action and per pair; UMAP sensitivity to n_neighbors and seeds | `revision_metrics/*.csv` | Section III-B, Table 4 |
| 5 | `43_feature_comparison.py` | Compares MFCC with simple descriptors and short-time band energies using the same protocol | `comparison_global.csv`, `comparison_pairs.csv` | Section III-B1, Table 3 |
| 6 | `44_neighbor_confusion.py` | Fraction of neighbors of each action that belong to each other action | `neighbor_confusion_original.csv`, `neighbor_confusion_umap.csv` | Section III-B |
| 7 | `42_envelope_stats.py` | Envelope descriptors for the pairs with and without contact; Mann-Whitney U, Holm correction, Cliff's delta | `envelope_descriptors.csv`, `envelope_stats.csv` | Section III-A, Table 2 |
| 8 | `45_fig5_examples.py` | Selects the two events of each action closest to the median of the envelope descriptors | `fig5_examples.csv` | Fig. 5 (read by `matlab/plot_ejemplos_v2.m`) |
| 9 | `plot_umap_paper.py` | Plots the UMAP embedding of all actions | `fig7` (PNG, PDF) | Fig. 7 |
| 10 | `plot_umap_panels_v2.py` | Plots the same embedding with subsets of actions highlighted | `fig8_umap_panels` (PNG, PDF) | Fig. 8 |

## Helper functions (`tool/`)

| File | Content |
|---|---|
| `preprocess.py` | Event refinement with the continuous wavelet transform of the `fantasma` library (Morse wavelet, gamma = 3, beta = 20, 100-2500 Hz, 1% and 99% of the cumulative magnitude) |
| `feat.py` | MFCC extraction (librosa) |
| `metrics.py` | Clustering metrics for the embedding |
| `revision.py` | kNN purity, per-label and pair metrics, envelope descriptors, Cliff's delta, Holm correction, band-energy and STFT features |
| `figstyle.py` | Color palette, action names, and figure style shared by all figures |

## Main parameters

| Step | Parameters |
|---|---|
| Refinement | Morse wavelet (gamma = 3, beta = 20), 100-2500 Hz, 10 voices per octave, thresholds 1% and 99% (5% and 95% as sensitivity check) |
| MFCC | 2.54 s window centered on the event, Hann window of 16384 samples, hop 512, 64 Mel bands from 0 Hz to Nyquist, 40 coefficients including c0, 83 frames, 3320 features |
| Scaling | z-score per feature across all events |
| UMAP | cuML, n_neighbors = 5, cosine distance, 2 components, seed 42 |
| Metrics | Silhouette, kNN purity with k = 5 |
| Envelope | Homomorphic envelope, 100 Hz low-pass |
| Statistics | Two-sided Mann-Whitney U, Holm correction across the seven descriptors of each pair, Cliff's delta |
