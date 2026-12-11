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
| 1 | `01_refine_events.py` | Refines the event boundaries with the continuous wavelet transform and computes the event center t3, used to extract the fixed 2.54 s window with the surrounding signal (context padding) | `groundtruth_centered_cwt.csv` (annotations with t1, t2 and t3) | Section II-B1 |
| 2 | `02_build_datasets.py` | Builds the full annotation file and the subset of 1500 events (100 per action, seed 42) | `../annotations/groundtruth_extended.csv`, `../annotations/groundtruth_ieee_access.csv`, `availability_ieee_access.csv` | Dataset (already included in the Mendeley data) |
| 3 | `03_extract_mfcc.py` | Extracts the MFCC of each event from a 2.54 s window centered on the refined event | `mfcc_feats_progressive.npy`, `progressive_order.csv`, `umap_progressive2/` | Section II-B4 |
| 4 | `04_umap_embedding.py` | Standardizes the features (z-score) and computes the UMAP embedding | `umap_MFCC_paper.csv`, `umap_MFCC_paper.png`, `clustering_metrics_MFCC_paper.csv`, `clustering_metrics_per_label_MFCC_paper.csv` | Embedding of Figs. 7 and 8 |
| 5 | `05_separability_metrics.py` | Silhouette and kNN purity in the original space and in UMAP, per action and per pair; UMAP sensitivity to n_neighbors and seeds | `revision_metrics/` | Section III-B, Table 4 |
| 6 | `06_feature_comparison.py` | Compares MFCC with simple descriptors and short-time band energies using the same protocol | `revision_features/` | Section III-B1, Table 3 |
| 7 | `07_neighbor_confusion.py` | Fraction of neighbors of each action that belong to each other action | `neighbor_confusion_original.csv`, `neighbor_confusion_umap.csv` | Section III-B |
| 8 | `08_envelope_stats.py` | Envelope descriptors for the pairs with and without contact; Mann-Whitney U, Holm correction, Cliff's delta | `revision_envelope/` (`envelope_descriptors.csv`, `envelope_stats.csv`, `envelope_boxplots.png`) | Section III-A, Table 2 |
| 9 | `09_select_fig5_examples.py` | Selects the two events of each action closest to the median of the envelope descriptors | `fig5_examples.csv` | Fig. 5 (read by `matlab/fig5_examples.m`) |
| 10 | `10_plot_fig7_umap.py` | Plots the UMAP embedding of all actions | `umap_MFCC_paper_v2.png`, `umap_MFCC_paper_v2.pdf` | Fig. 7 |
| 11 | `11_plot_fig8_umap_panels.py` | Plots the same embedding with subsets of actions highlighted | `fig8_umap_panels.png`, `fig8_umap_panels.pdf` | Fig. 8 |

Step 2 is already done: its outputs are included in `../annotations/`. Run it only to rebuild the annotation files.

## Helper functions (`tool/`)

| File | Content |
|---|---|
| `read.py` | Reading of the recordings and of the annotation files |
| `preprocess.py` | Event refinement with the continuous wavelet transform of the `fantasma` library (Morse wavelet, gamma = 3, beta = 20, 100-2500 Hz, 1% and 99% of the cumulative magnitude) |
| `feat.py` | MFCC extraction (librosa) |
| `filters.py` | Wavelet decomposition filters and homomorphic envelope filtering |
| `metrics.py` | Clustering metrics for the embedding |
| `postprocess.py` | Symmetric padding utilities for signal segments |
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
