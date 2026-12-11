import numpy as np
import pandas as pd
import os
import cuml
from sklearn.preprocessing import StandardScaler
from tool import read, revision, preprocess,filters

# ================= CONFIG =================
order_path = "progressive_order.csv"          # mismo orden que las MFCC
mfcc_path = "mfcc_feats_progressive.npy"
signal_dirs = ["../proof_of_concept/labels", "./tissue_interaction"]   # agrega las carpetas que falten
out_dir = "revision_features"
window_s, sr_ref = 2.54379069, 16667
n_samples = int(np.round(window_s * sr_ref))   # misma ventana de contexto que las MFCC
lpf_hz = 100
bands = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8333)]
stft_nperseg = 512            # ~31 ms
n_intervals = 20
k = 5
umap_seeds = [0, 1, 2, 3, 42]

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
order = pd.read_csv(order_path)
y = order["label"].to_numpy()

# ================= FEATURES ALTERNATIVAS =================
base_path, stft_path = f"{out_dir}/baseline.npy", f"{out_dir}/stft.npy"
if not (os.path.exists(base_path) and os.path.exists(stft_path)):
    base, stft, current = [], [], None
    for m in order.itertuples():
        if m.filename != current:
            path = next(os.path.join(d, m.filename) for d in signal_dirs
                        if os.path.exists(os.path.join(d, m.filename)))
            signal, sr = read.read_signal(path)
            current = m.filename

        # linea base: descriptores simples sobre el evento refinado
        seg = signal[int(np.round(m.t1 * sr)):int(np.round(m.t2 * sr))]
        env = filters.Homomorphic_Envelope_with_Hilbert(seg, sr, lpf_hz)
        base.append(np.r_[m.t2 - m.t1, env.max(), env.mean(), revision.band_log_energy(seg, sr, bands)])

        # STFT de ventana corta sobre la misma ventana de contexto que las MFCC
        win = revision.context_window(signal, sr, m.t1, m.t2, n_samples)
        stft.append(revision.stft_band_features(win, sr, bands, stft_nperseg, n_intervals))

    np.save(base_path, np.array(base))
    np.save(stft_path, np.array(stft))

feature_sets = {
    "baseline": np.load(base_path),
    "stft": np.load(stft_path),
    "mfcc": np.load(mfcc_path),
}
feature_sets["baseline+stft"] = np.hstack([feature_sets["baseline"], feature_sets["stft"]])
for name, X in feature_sets.items():
    print(f"{name}: {X.shape}")

# ================= MISMO PROTOCOLO DE EVALUACION =================
rows_global, rows_pair = [], []
for name, X in feature_sets.items():
    X_std = StandardScaler().fit_transform(X)

    # espacio original (coseno)
    g = revision.global_metrics(X_std, y, k, "cosine")
    rows_global.append({"features": name, "space": "original", "dims": X.shape[1],
                        "silhouette": g["silhouette"], "knn_purity": g["knn_purity"]})
    for p in pairs:
        r = revision.group_metrics(X_std, y, p, k, "cosine")
        rows_pair.append({"features": name, "space": "original", **r})

    # UMAP 2D (n_neighbors = 5, cinco semillas)
    sils, purs = [], []
    for seed in umap_seeds:
        emb = np.asarray(cuml.UMAP(n_neighbors=5, n_components=2, metric="cosine",
                                   random_state=seed).fit_transform(X_std))
        g = revision.global_metrics(emb, y, k, "euclidean")
        sils.append(g["silhouette"])
        purs.append(g["knn_purity"])
    rows_global.append({"features": name, "space": "umap2d", "dims": X.shape[1],
                        "silhouette": f"{np.mean(sils):.3f} ± {np.std(sils):.3f}",
                        "knn_purity": f"{np.mean(purs):.3f} ± {np.std(purs):.3f}"})

df_global = pd.DataFrame(rows_global)
df_pair = pd.DataFrame(rows_pair)
df_global.to_csv(f"{out_dir}/comparison_global.csv", index=False)
df_pair.to_csv(f"{out_dir}/comparison_pairs.csv", index=False)

pd.set_option("display.width", 200)
print("\n", df_global)
print("\nkNN purity por par (espacio original, coseno):")
print(df_pair.pivot(index="group", columns="features", values="knn_purity").round(3))
