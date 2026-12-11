import numpy as np
import pandas as pd
import os
import gc
import cuml
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tool import read, feat

# ================= CONFIG =================
metadata_path = "./groundtruth_ieee_access.csv"
signal_dirs = ["../proof_of_concept/labels", "./tissue_interaction"]   # agrega las carpetas que falten
window_s = 2.54379069        # ventana de contexto fija (s)
sr_ref = 16667               # frecuencia de referencia para fijar el largo de la ventana
n_samples = int(np.round(window_s * sr_ref))   # mismo numero de muestras para todos los eventos
n_mfcc = 40
umap_neighbors = 5
umap_metric = "cosine"
umap_seed = 42
out_dir = "umap_progressive2"

feats_path = "mfcc_feats_progressive.npy"
order_path = "progressive_order.csv"

label_progression = [
    "in", "out", "approach", "retract",
    "grasp-open-free", "grasp-close-free", "cut-open-free", "cut-close-free",
    "palp", "coag", "grasp-open", "grasp-close",
    "cut-foam", "cut-string", "cut-teflon",
]

# ================= METADATA =================
metadata = pd.read_csv(metadata_path)
print("Eventos:", len(metadata))
print(metadata["action"].value_counts().sort_index())

# ================= FEATURES =================
feats_list, rows, sr_log = [], [], {}

for m in metadata.itertuples():
    path = next((os.path.join(d, m.filename) for d in signal_dirs
                 if os.path.exists(os.path.join(d, m.filename))), None)
    if path is None:
        print("No encontrado:", m.filename)
        continue

    signal, sr = read.read_signal(path)
    sr_log[m.filename] = sr

    # ventana fija centrada en el evento refinado (t1-t2), completada con la senal de alrededor
    center = int(np.round((m.t1 + m.t2) / 2 * sr))
    start_idx = center - n_samples // 2
    end_idx = start_idx + n_samples
    sig = signal[max(0, start_idx):min(len(signal), end_idx)]

    # si la ventana toca el borde del archivo, completar con ceros (se informa abajo)
    pad_left = max(0, -start_idx)
    pad_right = n_samples - len(sig) - pad_left
    if pad_left or pad_right:
        sig = np.pad(sig, (pad_left, pad_right), mode="constant")

    feats = feat.mfcc(sig, sr, n_mfcc=n_mfcc)
    feats_list.append(feats.flatten())
    rows.append({"filename": m.filename, "label": m.action, "t1": m.t1, "t2": m.t2,
                 "sr": sr, "pad_samples": pad_left + pad_right})

    del signal, sig, feats
    gc.collect()

order_df = pd.DataFrame(rows)
shapes = pd.Series([f.shape[0] for f in feats_list])
print("\nDimension de features:", shapes.value_counts().to_dict())
print("Frecuencias de muestreo:", pd.Series(sr_log).value_counts().to_dict())
print("Eventos con relleno en el borde del archivo:", int((order_df["pad_samples"] > 0).sum()))

# todas las features deben tener la misma dimension; si no, se detiene en vez de descartar
assert shapes.nunique() == 1, "Hay eventos con dimension distinta: revisar antes de seguir"

mfcc_feats = np.array(feats_list, dtype=np.float32)
labels = order_df["label"].to_numpy()
filenames_used = order_df["filename"].to_numpy()

order_df["idx"] = range(len(order_df))
order_df.to_csv(order_path, index=False)
np.save(feats_path, mfcc_feats)
print("MFCC matrix shape:", mfcc_feats.shape)
print(order_df["label"].value_counts().sort_index())

# ================= PROGRESSIVE UMAP =================
print("\nStarting progressive UMAP generation...")

# estandarizacion por feature (z-score) antes de UMAP; las features guardadas quedan sin escalar
mfcc_scaled = StandardScaler().fit_transform(mfcc_feats)

global_labels = sorted(np.unique(labels))
cmap = plt.cm.get_cmap("tab20", len(global_labels))
np.random.seed(42)
icolors = np.random.permutation(np.arange(len(global_labels)))
color_dict = {lab: cmap(icolors[i]) for i, lab in enumerate(global_labels)}

os.makedirs(out_dir, exist_ok=True)

for i in range(len(label_progression)):
    active_labels = label_progression[:i + 1]
    print(f"\n=== UMAP with labels: {active_labels} ===")

    mask = np.isin(labels, active_labels)
    feats_subset = mfcc_scaled[mask]
    labels_subset = labels[mask]
    filenames_subset = filenames_used[mask]

    if len(feats_subset) == 0:
        print("Skipping (no samples)")
        continue

    umap_model = cuml.UMAP(n_neighbors=umap_neighbors, n_components=2,
                           metric=umap_metric, random_state=umap_seed)
    data_umap = np.asarray(umap_model.fit_transform(feats_subset))
    name = "_".join(active_labels)

    df_umap = pd.DataFrame(data_umap, columns=["UMAP1", "UMAP2"])
    df_umap["label"] = labels_subset
    df_umap["filename"] = filenames_subset
    df_umap.to_csv(f"{out_dir}/umap_{name}.csv", index=False)

    cm = 1 / 2.54
    fig = plt.figure(figsize=(20 * cm, 15 * cm), dpi=600)
    for lab in sorted(np.unique(labels_subset)):
        idx = labels_subset == lab
        plt.scatter(data_umap[idx, 0], data_umap[idx, 1],
                    label=lab.replace("-", " ").capitalize(),
                    s=40, color=color_dict[lab], alpha=0.9, rasterized=True)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{out_dir}/umap_{name}.png", dpi=600)
    plt.close(fig)
    print(f"Saved: {out_dir}/umap_{name}.png")

# ================= LEGEND ONLY =================
from matplotlib.font_manager import FontProperties

fig_leg = plt.figure(figsize=(20, 5), dpi=600)
ordered_labels = [lab for lab in label_progression if lab in global_labels]
handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color_dict[lab], markersize=10)
           for lab in ordered_labels]
plt.legend(handles, [lab.replace("-", " ").capitalize() for lab in ordered_labels],
           prop=FontProperties(size=14), loc="center", ncol=1, frameon=False)
plt.axis("off")
plt.tight_layout()
plt.savefig(f"{out_dir}/legend_only.png", dpi=600, bbox_inches="tight")
plt.close()

print("\nProgressive UMAP finished.")
