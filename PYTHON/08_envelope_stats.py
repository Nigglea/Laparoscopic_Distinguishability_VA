import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from tool import read, revision, preprocess,filters   # Homomorphic_Envelope_with_Hilbert esta en preprocess (ajustar si no)

# ================= CONFIG =================
metadata_path = "./groundtruth_ieee_access.csv"
signal_dirs = ["../proof_of_concept/labels", "./tissue_interaction"]   # agrega las carpetas que falten
out_dir = "revision_envelope"
lpf_hz = 100
f_min, f_max = 100, 2500      # rango de la CWT para el refinamiento (igual que t1/t2)
q_paper = 0.01                # umbral usado en t1/t2 (1-99 %)
q_alt = 0.05                  # umbral alternativo (5-95 %)

pairs = [
    ("grasp-close-free", "grasp-close"),
    ("grasp-open-free", "grasp-open"),
    ("cut-close-free", "cut-foam"),
]

descriptors = ["peak_amplitude", "mean_amplitude", "high_energy_s", "n_peaks",
               "dur_manual_s", "dur_refined_1_99_s", "dur_refined_5_95_s"]

os.makedirs(out_dir, exist_ok=True)
metadata = pd.read_csv(metadata_path)
acciones = sorted({a for p in pairs for a in p})
metadata = metadata[metadata["action"].isin(acciones)]

# ================= DESCRIPTORES POR EVENTO =================
rows, cache = [], {}
for m in metadata.itertuples():
    if m.filename not in cache:
        path = next((os.path.join(d, m.filename) for d in signal_dirs
                     if os.path.exists(os.path.join(d, m.filename))), None)
        if path is None:
            print("No encontrado:", m.filename)
            continue
        cache = {m.filename: read.read_signal(path)}   # un archivo en memoria a la vez
    signal, sr = cache[m.filename]

    # segmento refinado (t1-t2), como en el paper
    seg = signal[int(np.round(m.t1 * sr)):int(np.round(m.t2 * sr))]
    env = filters.Homomorphic_Envelope_with_Hilbert(seg, sr, lpf_hz)
    d = revision.envelope_descriptors(env, sr)

    # duraciones con distintas segmentaciones (refinamiento CWT, igual que t1/t2)
    t1_a, t2_a, _ = preprocess.recenter_interval_center_cwt(signal, sr, m.start, m.end, f_min, f_max, q=q_paper)
    t1_b, t2_b, _ = preprocess.recenter_interval_center_cwt(signal, sr, m.start, m.end, f_min, f_max, q=q_alt)
    d.update({"dur_manual_s": m.end - m.start,
              "dur_refined_1_99_s": t2_a - t1_a,
              "dur_refined_5_95_s": t2_b - t1_b,
              "check_t1_diff_s": abs(t1_a - m.t1),
              "check_t2_diff_s": abs(t2_a - m.t2)})
    d.update({"action": m.action, "filename": m.filename, "start": m.start})
    rows.append(d)

desc = pd.DataFrame(rows)
desc.to_csv(f"{out_dir}/envelope_descriptors.csv", index=False)
print("Control t1 (s):\n", desc["check_t1_diff_s"].describe().round(4))
print("Control t2 (s):\n", desc["check_t2_diff_s"].describe().round(4))

# ================= ESTADISTICA POR PAR =================
stats = []
for free, contact in pairs:
    a = desc[desc["action"] == free]
    b = desc[desc["action"] == contact]
    filas = []
    for col in descriptors:
        u, p = mannwhitneyu(a[col], b[col], alternative="two-sided")
        filas.append({"pair": f"{free} vs {contact}", "descriptor": col,
                      "median_free": a[col].median(),
                      "iqr_free": a[col].quantile(0.75) - a[col].quantile(0.25),
                      "median_contact": b[col].median(),
                      "iqr_contact": b[col].quantile(0.75) - b[col].quantile(0.25),
                      "U": u, "p": p, "cliffs_delta": revision.cliffs_delta(a[col], b[col])})
    p_adj = revision.holm([f["p"] for f in filas])
    for f, pa in zip(filas, p_adj):
        f["p_holm"] = pa
    stats.extend(filas)

stats = pd.DataFrame(stats)
stats.to_csv(f"{out_dir}/envelope_stats.csv", index=False)
pd.set_option("display.width", 200)
print(stats[["pair", "descriptor", "median_free", "median_contact", "p_holm", "cliffs_delta"]].round(4))

# ================= BOXPLOTS =================
cols_plot = ["peak_amplitude", "high_energy_s", "n_peaks", "dur_refined_5_95_s"]
fig, axes = plt.subplots(len(pairs), len(cols_plot), figsize=(24 / 2.54, 6 * len(pairs) / 2.54), dpi=300)
for i, (free, contact) in enumerate(pairs):
    for j, col in enumerate(cols_plot):
        ax = axes[i, j]
        ax.boxplot([desc.loc[desc["action"] == free, col], desc.loc[desc["action"] == contact, col]],
                   tick_labels=["free", "contact"], widths=0.6)
        if i == 0:
            ax.set_title(col, fontsize=8)
        if j == 0:
            ax.set_ylabel(f"{free}\nvs {contact}", fontsize=7)
        ax.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(f"{out_dir}/envelope_boxplots.png")
plt.close(fig)
print(f"\nResultados en {out_dir}/")
