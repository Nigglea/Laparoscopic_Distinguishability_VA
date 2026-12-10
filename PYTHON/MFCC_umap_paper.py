import numpy as np
import pandas as pd
import cuml
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.preprocessing import StandardScaler
from tool import metrics

# ================= CONFIG =================
feats_path = "mfcc_feats_progressive.npy"   # generado por MFCC_progressive_umap.py
order_path = "progressive_order.csv"
ft = "MFCC"
n_neighbors = 5
n_components = 2
umap_metric = "cosine"
umap_seed = 42
knn_k = 5

# ================= DATOS =================
mfcc_feats = np.load(feats_path)
order = pd.read_csv(order_path)
labels = order["label"].to_numpy()
filenames_used = order["filename"].to_numpy()

assert len(mfcc_feats) == len(order), "Features y order no coinciden"
print("Features:", mfcc_feats.shape)

# estandarizacion por feature (z-score), igual que en las metricas del espacio original
mfcc_feats = StandardScaler().fit_transform(mfcc_feats)
print(order["label"].value_counts().sort_index())

# ================= UMAP =================
umap_model = cuml.UMAP(n_neighbors=n_neighbors, n_components=n_components,
                       metric=umap_metric, random_state=umap_seed)
data_umap = np.asarray(umap_model.fit_transform(mfcc_feats))
print("UMAP reduced data shape:", data_umap.shape)

df_umap = pd.DataFrame(data_umap, columns=["UMAP1", "UMAP2"])
df_umap["label"] = labels
df_umap["filename"] = filenames_used
df_umap.to_csv(f"umap_{ft}_paper.csv", index=False)

# ================= PLOT =================
cm = 1 / 2.54
fig = plt.figure(figsize=(50 * cm, 40 * cm))

unique_labels = sorted(np.unique(labels))
cmap = plt.cm.get_cmap("tab20", len(unique_labels))

for i, label in enumerate(unique_labels):
    idx = labels == label
    plt.scatter(data_umap[idx, 0], data_umap[idx, 1],
                label=label.replace("-", " ").capitalize(),
                s=80, alpha=1, color=cmap(i), rasterized=True)

plt.xlabel("UMAP projection 1", family="cmr10", fontsize=44)
plt.ylabel("UMAP projection 2", family="cmr10", fontsize=44)
plt.xticks([])
plt.yticks([])

handles, labels_legend = plt.gca().get_legend_handles_labels()
labels_sorted, handles_sorted = zip(*sorted(zip(labels_legend, handles), key=lambda x: x[0]))
plt.legend(handles=handles_sorted, labels=labels_sorted,
           prop=FontProperties(family="cmr10", size=54), markerscale=3,
           loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3,
           handletextpad=0.05, columnspacing=0.2, borderpad=0.25,
           labelspacing=0.05, handlelength=0.8)

plt.grid(False)
fig.tight_layout()
fig.subplots_adjust(bottom=0.4)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995)
plt.savefig(f"umap_{ft}_paper.png", bbox_inches="tight")
plt.close(fig)

# ================= METRICAS EN UMAP 2D =================
met = metrics.clustering_metrics(data_umap, labels, knn_k=knn_k)
print(f"Clustering metrics ({ft}):", met)
pd.DataFrame([met]).to_csv(f"clustering_metrics_{ft}_paper.csv", index=False)

met_per_label = metrics.clustering_metrics_per_label(data_umap, labels, knn_k=knn_k)
print(f"Clustering metrics per label ({ft}):")
for label, m in met_per_label.items():
    print(f"  {label}: {m}")
pd.DataFrame.from_dict(met_per_label, orient="index").to_csv(
    f"clustering_metrics_per_label_{ft}_paper.csv", index=True)

print("cuML version:", cuml.__version__)
