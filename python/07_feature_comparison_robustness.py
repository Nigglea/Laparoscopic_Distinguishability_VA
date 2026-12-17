import numpy as np
import pandas as pd
import os
from sklearn.metrics import pairwise_distances

# Table 4 (kNN purity per feature set) repeated under recording and session restrictions:
#   standard        : all events eligible as neighbours (as in Table 4)
#   excl_recording  : neighbours from the same WAV file excluded
#   excl_session    : neighbours from the same session excluded (cutting materials only)
#   within_session  : only events of one session that contains all three materials
# If the ranking simple < STFT < MFCC for the cutting materials holds within the session,
# the improvement of the MFCC cannot be explained by session differences.

# ================= CONFIG =================
metadata_path = "./groundtruth_ieee_access.csv"   # mismo orden de filas que las features
feature_files = {
    "simple": "revision_features/baseline.npy",
    "stft": "revision_features/stft.npy",
    "mfcc": "mfcc_feats_progressive.npy",
}
combine = {"simple+stft": ["simple", "stft"]}
out_dir = "revision_feature_robustness"
k = 5
metric = "cosine"
session_col = "recording_date"
within_session = "2026-01-12"     # sesion con los tres materiales

contact_pairs = [
    ["grasp-close-free", "grasp-close"],
    ["grasp-open-free", "grasp-open"],
    ["cut-close-free", "cut-foam"],
]
material_groups = [
    ["cut-foam", "cut-teflon"],
    ["cut-foam", "cut-string"],
    ["cut-teflon", "cut-string"],
    ["cut-foam", "cut-teflon", "cut-string"],
]


def zscore(X):
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def knn_purity(D, y, groups=None):
    # fraccion de los k vecinos con la misma etiqueta; el propio evento siempre se excluye,
    # y si se dan grupos, tambien los vecinos del mismo grupo (archivo o sesion)
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    if groups is not None:
        D[groups[:, None] == groups[None, :]] = np.inf
    idx = np.argsort(D, axis=1)[:, :k]
    valid = np.isfinite(np.take_along_axis(D, idx, axis=1))
    same = (y[idx] == y[:, None]) & valid
    n = valid.sum(axis=1)
    return np.where(n > 0, same.sum(axis=1) / np.maximum(n, 1), np.nan)


# ================= DATOS =================
os.makedirs(out_dir, exist_ok=True)
meta = pd.read_csv(metadata_path)
y_all = meta["action"].to_numpy()
files_all = meta["filename"].to_numpy()
sess_all = meta[session_col].astype(str).to_numpy()

feats = {}
for name, path in feature_files.items():
    X = np.load(path).reshape(len(np.load(path)), -1).astype(np.float64)
    assert len(X) == len(meta), f"{name}: {len(X)} filas, metadata {len(meta)}"
    feats[name] = zscore(X)
for name, parts in combine.items():
    feats[name] = np.hstack([feats[p] for p in parts])

# control de orden: la primera columna de los descriptores simples es la duracion refinada
r = np.corrcoef(np.load(feature_files["simple"])[:, 0], meta["t2"] - meta["t1"])[0, 1]
print(f"Control de orden (duracion simple vs t2-t1): r = {r:.4f}  (debe ser ~1)")

# ================= PURITY POR RESTRICCION =================
rows = []
for fname, Xz in feats.items():
    D_all = pairwise_distances(Xz, metric=metric)

    # todas las acciones
    rows.append({"features": fname, "comparison": "all 15 actions", "restriction": "standard",
                 "purity": np.nanmean(knn_purity(D_all, y_all)), "n": len(y_all)})
    rows.append({"features": fname, "comparison": "all 15 actions", "restriction": "excl_recording",
                 "purity": np.nanmean(knn_purity(D_all, y_all, files_all)), "n": len(y_all)})

    for grp in contact_pairs + material_groups:
        m = np.isin(y_all, grp)
        D, y = D_all[np.ix_(m, m)], y_all[m]
        name = " vs ".join(grp)
        rows.append({"features": fname, "comparison": name, "restriction": "standard",
                     "purity": np.nanmean(knn_purity(D, y)), "n": int(m.sum())})
        rows.append({"features": fname, "comparison": name, "restriction": "excl_recording",
                     "purity": np.nanmean(knn_purity(D, y, files_all[m])), "n": int(m.sum())})
        if grp in material_groups:
            rows.append({"features": fname, "comparison": name, "restriction": "excl_session",
                         "purity": np.nanmean(knn_purity(D, y, sess_all[m])), "n": int(m.sum())})
            ms = m & (sess_all == within_session)
            if len(np.unique(y_all[ms])) == len(grp):
                Ds, ys = D_all[np.ix_(ms, ms)], y_all[ms]
                rows.append({"features": fname, "comparison": name, "restriction": "within_session",
                             "purity": np.nanmean(knn_purity(Ds, ys)), "n": int(ms.sum())})
                rows.append({"features": fname, "comparison": name,
                             "restriction": "within_session_excl_recording",
                             "purity": np.nanmean(knn_purity(Ds, ys, files_all[ms])), "n": int(ms.sum())})

res = pd.DataFrame(rows)
res.to_csv(f"{out_dir}/feature_robustness_long.csv", index=False)

order = ["simple", "stft", "simple+stft", "mfcc"]
tab = res.pivot_table(index=["comparison", "restriction"], columns="features", values="purity")[order]
tab.to_csv(f"{out_dir}/feature_robustness_table.csv")
n_tab = res.drop_duplicates(["comparison", "restriction"]).set_index(["comparison", "restriction"])["n"]
tab["n_events"] = n_tab
pd.set_option("display.width", 200)
print("\nkNN purity (k = 5, cosine) por representacion y restriccion")
print(tab.round(3).to_string())
print(f"\nResultados en {out_dir}/")
