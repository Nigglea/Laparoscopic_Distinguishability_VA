import numpy as np
import pandas as pd
import os
import cuml
from sklearn.preprocessing import StandardScaler
from tool import revision

# ================= CONFIG =================
feats_path = "mfcc_feats_progressive.npy"   # guardado por MFCC_progressive_umap.py
order_path = "progressive_order.csv"
out_dir = "revision_metrics"
k = 5
metrics_original = ["euclidean", "cosine"]
umap_neighbors = [5, 10, 15, 30, 50]
umap_seeds = [0, 1, 2, 3, 42]
umap_metric = "cosine"                      # el mismo del paper

pairs = [
    ["grasp-close-free", "grasp-close"],
    ["grasp-open-free", "grasp-open"],
    ["cut-close-free", "cut-foam"],
    ["cut-foam", "cut-teflon"],
    ["cut-foam", "cut-string"],
    ["cut-teflon", "cut-string"],
    ["cut-foam", "cut-teflon", "cut-string"],
]

os.makedirs(out_dir, exist_ok=True)

# ================= DATOS =================
X = np.load(feats_path).astype(np.float64)
order = pd.read_csv(order_path)
y = order["label"].to_numpy()
print("Features:", X.shape)
print(order["label"].value_counts().sort_index())

# estandarizacion por feature (z-score) antes de las metricas en el espacio original
X_std = StandardScaler().fit_transform(X)

# ================= 1) ESPACIO MFCC ORIGINAL =================
rows_global, rows_label, rows_pair = [], [], []
for metric in metrics_original:
    g = revision.global_metrics(X_std, y, k, metric)
    g["metric"] = metric
    rows_global.append(g)
    print(f"\n[original, {metric}]", g)

    for r in revision.per_label_metrics(X_std, y, k, metric):
        r["metric"] = metric
        rows_label.append(r)

    for p in pairs:
        r = revision.group_metrics(X_std, y, p, k, metric)
        r["metric"] = metric
        rows_pair.append(r)

pd.DataFrame(rows_global).to_csv(f"{out_dir}/original_global.csv", index=False)
pd.DataFrame(rows_label).to_csv(f"{out_dir}/original_per_label.csv", index=False)
pd.DataFrame(rows_pair).to_csv(f"{out_dir}/original_pairs.csv", index=False)

# ================= 2) SENSIBILIDAD DE UMAP =================
rows_umap = []
for nn in umap_neighbors:
    for seed in umap_seeds:
        emb = cuml.UMAP(n_neighbors=nn, n_components=2, metric=umap_metric,
                        random_state=seed).fit_transform(X_std)
        emb = np.asarray(emb)
        g = revision.global_metrics(emb, y, k, "euclidean")
        g.update({"n_neighbors": nn, "seed": seed})
        rows_umap.append(g)

        for p in pairs:
            r = revision.group_metrics(emb, y, p, k, "euclidean")
            r.update({"n_neighbors": nn, "seed": seed})
            rows_pair.append({**r, "metric": "umap2d"})
        print(f"UMAP nn={nn} seed={seed}:", {kk: round(v, 3) for kk, v in g.items()})

df_umap = pd.DataFrame(rows_umap)
df_umap.to_csv(f"{out_dir}/umap_sensitivity.csv", index=False)
summary = df_umap.groupby("n_neighbors")[["silhouette", "davies_bouldin", "knn_purity"]].agg(["mean", "std"])
summary.to_csv(f"{out_dir}/umap_sensitivity_summary.csv")
print("\n", summary)

pd.DataFrame([r for r in rows_pair if r["metric"] == "umap2d"]).to_csv(
    f"{out_dir}/umap_pairs.csv", index=False)

print(f"\nResultados en {out_dir}/")
print("cuML version:", cuml.__version__)
