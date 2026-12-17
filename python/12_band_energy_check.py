import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch
from tool import read

# ================= CONFIG =================
signal_dir = "./tissue_interaction"
metadata_path = "./groundtruth_ieee_access.csv"
out_dir = "revision_band"
band = (100, 2500)          # rango usado en el refinamiento CWT
nperseg = 1024              # ventana de Welch (~61 ms a 16.67 kHz)
min_len_s = 0.1             # eventos mas cortos se rellenan con ceros hasta este largo

os.makedirs(out_dir, exist_ok=True)
meta = pd.read_csv(metadata_path)
meta = meta.sort_values(["filename", "start"]).reset_index(drop=True)

rows = []
psd_sum = {}
psd_n = {}
current = None
for i, row in meta.iterrows():
    # leer el archivo solo cuando cambia
    if row["filename"] != current:
        try:
            signal, fs = read.read_signal(os.path.join(signal_dir, row["filename"]))
        except:
            signal, fs = read.read_signal(os.path.join("../proof_of_concept/labels", row["filename"]))
        signal = np.asarray(signal, dtype=float)
        current = row["filename"]

    # intervalo anotado a mano: es el que recibe el refinamiento CWT
    i1 = max(0, int(round(row["start"] * fs)))
    i2 = min(len(signal), int(round(row["end"] * fs)))
    seg = signal[i1:i2] - np.mean(signal[i1:i2])
    if len(seg) < int(min_len_s * fs):
        seg = np.pad(seg, (0, int(min_len_s * fs) - len(seg)))

    f, pxx = welch(seg, fs=fs, nperseg=min(nperseg, len(seg)), nfft=nperseg)
    total = np.trapz(pxx, f)
    in_band = np.trapz(pxx[(f >= band[0]) & (f <= band[1])], f[(f >= band[0]) & (f <= band[1])])
    below = np.trapz(pxx[f < band[0]], f[f < band[0]])
    cum = np.cumsum(pxx) / np.sum(pxx)

    rows.append({
        "action": row["action"],
        "filename": row["filename"],
        "start": row["start"],
        "frac_in_band": in_band / total,
        "frac_below_band": below / total,
        "frac_above_band": 1 - (in_band + below) / total,
        "f50_hz": f[np.searchsorted(cum, 0.50)],
        "f90_hz": f[np.searchsorted(cum, 0.90)],
        "f95_hz": f[np.searchsorted(cum, 0.95)],
    })

    a = row["action"]
    psd_sum[a] = psd_sum.get(a, 0) + pxx / total          # espectro normalizado por evento
    psd_n[a] = psd_n.get(a, 0) + 1
    print(f"{i + 1}/{len(meta)}", end="\r")

df = pd.DataFrame(rows)
df.to_csv(f"{out_dir}/band_energy_per_event.csv", index=False)

# resumen por accion: medianas
summary = (df.groupby("action")[["frac_in_band", "frac_below_band", "frac_above_band", "f50_hz", "f90_hz", "f95_hz"]]
             .median().sort_values("frac_in_band"))
summary.loc["ALL"] = df[summary.columns].median()
summary.to_csv(f"{out_dir}/band_energy_summary.csv")
print("\n", summary.round(3))

# espectro promedio por accion (normalizado), con la banda marcada
fig, ax = plt.subplots(figsize=(8, 4.5))
for a in sorted(psd_sum):
    ax.semilogy(f, psd_sum[a] / psd_n[a], lw=0.8, label=a)
ax.axvspan(*band, color="0.85", zorder=0)
ax.set_xlim(0, fs / 2)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Normalized PSD")
ax.legend(fontsize=6, ncol=3)
fig.tight_layout()
fig.savefig(f"{out_dir}/band_energy_psd.png", dpi=200)
