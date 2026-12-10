import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.signal import welch
from tool import read, revision

# ================= CONFIG =================
extended_path = "groundtruth_extended.csv"
signal_dirs = ["../proof_of_concept/labels", "./tissue_interaction"]   # agrega las carpetas que falten
out_dir = "revision_rest"
min_dur = 1.0          # duracion minima de un segmento de reposo (s)
margin = 0.3           # margen respecto de cada evento anotado (s)
max_ratio = 20.0        # pico / MAD maximo para aceptar el segmento
nperseg = 4096
fmax_plot = 4000

os.makedirs(out_dir, exist_ok=True)

ext = pd.read_csv(extended_path)
ext["session"] = ext["recording_date"].fillna("sin fecha").astype(str)
files = ext.loc[ext["ieee_access_subset"], "filename"].unique()

# ================= PSD DE SEGMENTOS DE REPOSO =================
rows, psd_list = [], []
for f in files:
    path = next((os.path.join(d, f) for d in signal_dirs if os.path.exists(os.path.join(d, f))), None)
    if path is None:
        print("No encontrado:", f)
        continue
    signal, sr = read.read_signal(path)
    events = ext[ext["filename"] == f]   # todas las anotaciones del archivo, no solo el subconjunto
    session = events["session"].iloc[0]

    n_cand, n_ok = 0, 0
    for a, b in revision.rest_segments(events, len(signal), sr, min_dur, margin):
        n_cand += 1
        seg = revision.quietest_window(signal[a:b], sr, win_s=0.5)
        if seg is None:
            continue
        n_ok += 1
        freqs, p = welch(seg, fs=sr, nperseg=nperseg)
        psd_list.append(p)
        rows.append({"filename": f, "session": session, "start_s": a / sr, "dur_s": len(seg) / sr,
                     "rms": np.sqrt(np.mean(seg ** 2))})
    print(f"{f}: {n_ok}/{n_cand} segmentos aceptados")

info = pd.DataFrame(rows)
psd = np.array(psd_list)
psd_db = 10 * np.log10(psd + 1e-20)
info.to_csv(f"{out_dir}/rest_segments.csv", index=False)
print(info.groupby("session").agg(n_segments=("dur_s", "size"), total_s=("dur_s", "sum")))

# ================= MEDIANA E IQR POR SESION =================
sessions = sorted(info["session"].unique())
summary = {"freq_hz": freqs}
fig = plt.figure(figsize=(18 / 2.54, 10 / 2.54), dpi=300)
for s in sessions:
    m = (info["session"] == s).to_numpy()
    med = np.median(psd_db[m], axis=0)
    q1, q3 = np.percentile(psd_db[m], [25, 75], axis=0)
    summary[f"{s}_median_db"] = med
    plt.plot(freqs, med, lw=1, label=f"{s} (n={m.sum()})")
    plt.fill_between(freqs, q1, q3, alpha=0.15)
plt.xlim(0, fmax_plot)
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (dB)")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{out_dir}/rest_psd_by_session.png")
plt.close(fig)
pd.DataFrame(summary).to_csv(f"{out_dir}/rest_psd_by_session.csv", index=False)

# ================= DIFERENCIA ENTRE SESIONES =================
# diferencia de la mediana de cada sesion respecto de la sesion de agosto, por bandas
ref = "2025-08-07"
bands = [(0, 250), (250, 1000), (1000, 2000), (2000, 4000), (4000, sr / 2)]
diff_rows = []
for s in sessions:
    if s == ref:
        continue
    for lo, hi in bands:
        b = (freqs >= lo) & (freqs < hi)
        d = summary[f"{s}_median_db"][b] - summary[f"{ref}_median_db"][b]
        diff_rows.append({"session": s, "band_hz": f"{lo:.0f}-{hi:.0f}",
                          "mean_diff_db": d.mean(), "max_abs_diff_db": np.abs(d).max()})
pd.DataFrame(diff_rows).to_csv(f"{out_dir}/rest_psd_diff_vs_august.csv", index=False)
print(pd.DataFrame(diff_rows).round(2))
