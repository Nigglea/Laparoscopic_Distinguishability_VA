# Laparoscopic_Distinguishability_VA

Analysis code for the paper:

> D. Espejo, S. Kaabachi, N. Esmaeili, A. Boese, L. Weikert, F. von Bechtolsheim, C. Hansen, M. Unger, T. Neumuth, and A. Illanes, "Laparoscopic Surgical Actions Distinguishability Based on Proximal Vibroacoustic Sensing," *IEEE Access*, submitted.

The code characterizes vibroacoustic (VA) signals recorded at the proximal end of a laparoscopic grasper and scissor during 15 actions (spatial motion, tool actuation without contact, and gestures), and compares the same instrument with and without material contact.

## Data

The recordings are available on Mendeley Data: https://doi.org/10.17632/nsj3pzvmdh.1. The dataset contains all recordings, including recordings that were not annotated for this study.

The annotations used in the paper are in the `annotations/` folder of this repository:

```
annotations/
├── groundtruth_extended.csv      all annotated events (manual onset and offset, refined t1, t2, t3, action, instrument, material)
└── groundtruth_ieee_access.csv   1500 events used in the paper (15 actions x 100, random selection with seed 42)
```

Download the recordings into a folder named `data/` at the root of this repository. The scripts read the recordings from `data/` and the annotations from `annotations/`.

## Repository structure

```
Laparoscopic_Distinguishability_VA/
├── README.md
├── annotations/  annotation files used in the paper
├── python/     event subset, MFCC features, UMAP, metrics, statistics, Figs. 7-8
│   └── tool/   helper functions
└── matlab/     envelope figures, Figs. 3-6
    └── tool/   envelope and 3D display functions
```

Each folder has its own README with the scripts, their outputs, and the figure or table they produce.

## Order of execution

1. Run the Python scripts as described in `python/README.md`.
2. Run the MATLAB scripts as described in `matlab/README.md`. `fig5_examples.m` (Fig. 5) reads `fig5_examples.csv`, which is produced by `python/09_select_fig5_examples.py`.

## Reproducibility

- Python 3.12, librosa 0.11.0, cuML 25.08 (GPU), MATLAB R2024b.
- Event subset: random selection with seed 42.
- UMAP: n_neighbors = 5, cosine distance, two components, seed 42 for the figures; seeds 0, 1, 2, 3 and 42 for the sensitivity analysis.
- All parameters are set in the configuration block at the top of each script.

## Citation

If you use this code or the dataset, please cite the paper above and the Mendeley dataset.

## License

This code is released under the MIT License (see `LICENSE`).
