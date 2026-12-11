import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ================= CONFIG =================
order_path = "progressive_order.csv"
mfcc_path = "mfcc_feats_progressive.npy"
umap_path = "umap_MFCC_paper.csv"     # embedding de las figuras (seed 42)
k = 5
focus = ["grasp-open", "grasp-close", "cut-foam", "cut-teflon", "cut-string", "palp", "coag"]

y = pd.read_csv(order_path)["label"].to_numpy()
X_std = StandardScaler().fit_transform(np.load(mfcc_path))
emb = pd.read_csv(umap_path)
emb = emb[[c for c in emb.columns if c.lower().startswith(("umap", "x", "y", "dim"))][:2]].to_numpy()

for name, X, metric in [("original", X_std, "cosine"), ("umap", emb, "euclidean")]:
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    labels = np.unique(y)
    conf = pd.DataFrame(0, index=labels, columns=labels)
    for i in range(len(y)):
        for j in idx[i]:
            conf.loc[y[i], y[j]] += 1
    conf = conf.div(conf.sum(axis=1), axis=0)      # fraccion de vecinos por fila
    conf.to_csv(f"neighbor_confusion_{name}.csv")

    print(f"\n===== {name} =====")
    for lab in focus:
        row = conf.loc[lab].drop(lab)
        row = row[row > 0].sort_values(ascending=False)
        print(f"{lab:12s} purity={conf.loc[lab, lab]:.3f} | errores: "
              + ", ".join(f"{c} {v:.3f}" for c, v in row.head(4).items()))
