import numpy as np
import pandas as pd
import os
from scipy.stats import mannwhitneyu
from tool import read, revision, preprocess, filters

# Envelope descriptors with the paper pipeline (Homomorphic_Envelope_with_Hilbert, 100 Hz,
# revision.envelope_descriptors) under three event boundaries, and their variation
# between recording sessions for the actions recorded in more than one session.
#   1) Contact effect per boundary: manual, refined 1-99 % (t1, t2), refined 5-95 %
#   2) Medians and IQR per action and boundary (distributions for Table 2)
#   3) Between-session variation of the same action (Cliff's delta between sessions)

# ================= CONFIG =================
metadata_path = "./groundtruth_ieee_access.csv"
signal_dirs = ["../proof_of_concept/labels", "./tissue_interaction"]   # agrega las carpetas que falten
out_dir = "revision_envelope_robustness"
lpf_hz = 100
cwt_band = (100, 2500)
q_alt = 0.05                  # refinamiento alternativo 5-95 %
session_col = "recording_date"

pairs = [
    ("grasp-close-free", "grasp-close"),
    ("grasp-open-free", "grasp-open"),
    ("cut-close-free", "cut-foam"),
]
session_actions = ["cut-foam", "cut-string", "cut-teflon", "palp"]   # acciones con >1 sesion

descriptors = ["peak_amplitude", "mean_amplitude", "high_energy_s", "n_peaks", "duration_s"]

os.makedirs(out_dir, exist_ok=True)
metadata = pd.read_csv(metadata_path)
acciones = sorted({a for p in pairs for a in p} | set(session_actions))
metadata = metadata[metadata["action"].isin(acciones)].reset_index(drop=True)
print("Eventos:", len(metadata))
print(metadata.groupby("action")[session_col].nunique().rename("n_sesiones"))

# ================= DESCRIPTORES POR EVENTO Y SEGMENTACION =================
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

    a5, b5, _ = preprocess.recenter_interval_center_cwt(signal, sr, m.start, m.end,
                                                        cwt_band[0], cwt_band[1], q=q_alt)
    bounds = {"manual": (m.start, m.end), "refined_1_99": (m.t1, m.t2), "refined_5_95": (a5, b5)}

    for bname, (b0, b1) in bounds.items():
        seg = signal[int(np.round(b0 * sr)):int(np.round(b1 * sr))]
        env = filters.Homomorphic_Envelope_with_Hilbert(seg, sr, lpf_hz)
        d = revision.envelope_descriptors(env, sr)
        d.update({"boundaries": bname, "duration_s": b1 - b0, "action": m.action,
                  "session": str(getattr(m, session_col)), "filename": m.filename, "start": m.start})
        rows.append(d)

desc = pd.DataFrame(rows)
desc.to_csv(f"{out_dir}/descriptors_per_event.csv", index=False)

# control: 1-99 % debe reproducir la Tabla 2
print("\nControl (refined_1_99, mediana de high_energy_s en ms):")
print((desc[desc["boundaries"] == "refined_1_99"].groupby("action")["high_energy_s"].median() * 1000).round(1))

# ================= 1) EFECTO DEL CONTACTO POR SEGMENTACION =================
stats = []
for bname, g in desc.groupby("boundaries"):
    for free, contact in pairs:
        a = g[g["action"] == free]
        b = g[g["action"] == contact]
        filas = []
        for col in descriptors:
            p = mannwhitneyu(a[col], b[col], alternative="two-sided").pvalue
            filas.append({"boundaries": bname, "pair": f"{free} vs {contact}", "descriptor": col,
                          "median_free": a[col].median(), "median_contact": b[col].median(),
                          "cliffs_delta": revision.cliffs_delta(a[col], b[col]), "p": p})
        for f, pa in zip(filas, revision.holm([f["p"] for f in filas])):
            f["p_holm"] = pa
        stats.extend(filas)
stats = pd.DataFrame(stats)
stats.to_csv(f"{out_dir}/contact_effect_by_boundaries.csv", index=False)

pd.set_option("display.width", 220)
hai = stats[stats["descriptor"] == "high_energy_s"].copy()
hai[["median_free", "median_contact"]] *= 1000
print("\n1) High-amplitude interval (ms) por segmentacion")
print(hai[["boundaries", "pair", "median_free", "median_contact", "cliffs_delta", "p_holm"]]
      .round(4).to_string(index=False))

# ================= 2) DISTRIBUCIONES (MEDIANA E IQR) =================
q = desc.groupby(["boundaries", "action"])[descriptors].quantile([0.25, 0.5, 0.75]).unstack()
q.columns = [f"{c}_q{int(p * 100)}" for c, p in q.columns]
q.to_csv(f"{out_dir}/descriptor_quartiles.csv")
print("\n2) Cuartiles guardados en descriptor_quartiles.csv")

# ================= 3) VARIACION ENTRE SESIONES =================
d1 = desc[(desc["boundaries"] == "refined_1_99") & desc["action"].isin(session_actions)]
med = d1.groupby(["action", "session"])[descriptors].median()
med["n"] = d1.groupby(["action", "session"]).size()
med.to_csv(f"{out_dir}/session_medians.csv")

deltas = []
for act, g in d1.groupby("action"):
    ses = sorted(g["session"].unique())
    for i in range(len(ses)):
        for j in range(i + 1, len(ses)):
            A, B = g[g["session"] == ses[i]], g[g["session"] == ses[j]]
            row = {"action": act, "session_a": ses[i], "session_b": ses[j], "n_a": len(A), "n_b": len(B)}
            for col in descriptors[:4]:
                row[f"delta_{col}"] = revision.cliffs_delta(A[col], B[col])
            deltas.append(row)
deltas = pd.DataFrame(deltas)
deltas.to_csv(f"{out_dir}/between_session_deltas.csv", index=False)

print("\n3) Medianas por sesion (refined_1_99)")
print(med.round(4).to_string())
print("\nCliff's delta entre sesiones de la misma accion")
print(deltas.round(3).to_string(index=False))
print(f"\nResultados en {out_dir}/")
