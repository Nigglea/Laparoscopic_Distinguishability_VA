import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from tool import read, preprocess
from tool.revision import cliffs_delta

# ================= CONFIG =================
signal_dir = "./tissue_interaction"
metadata_path = "./groundtruth_ieee_access.csv"
out_dir = "revision_band"
actions = ["cut-open-free", "cut-close-free", "cut-foam", "grasp-open-free", "grasp-close-free"]
bands = {"narrow": (100, 2500), "wide": (100, 8000)}   # banda del paper vs banda ampliada (Nyquist ~8333 Hz)
q = 0.01                                               # umbrales 1% y 99%, igual que en el paper
tol_ms = 10                                            # cambio considerado relevante

os.makedirs(out_dir, exist_ok=True)
meta = pd.read_csv(metadata_path)
meta = meta[meta["action"].isin(actions)].sort_values(["filename", "start"]).reset_index(drop=True)

rows = []
current = None
for i, row in meta.iterrows():
    if row["filename"] != current:
        try:
            signal, fs = read.read_signal(os.path.join(signal_dir, row["filename"]))
        except:
            signal, fs = read.read_signal(os.path.join("../proof_of_concept/labels", row["filename"]))
        current = row["filename"]

    res = {"action": row["action"], "filename": row["filename"], "start": row["start"]}
    for name, (f_min, f_max) in bands.items():
        t1, t2, t3 = preprocess.recenter_interval_center_cwt(signal, fs, row["start"], row["end"],
                                                             f_min=f_min, f_max=f_max, q=q)
        res[f"t1_{name}"], res[f"t2_{name}"], res[f"t3_{name}"] = t1, t2, t3
    rows.append(res)
    print(f"{i + 1}/{len(meta)}", end="\r")

df = pd.DataFrame(rows)
for t in ["t1", "t2", "t3"]:
    df[f"d{t}_ms"] = (df[f"{t}_wide"] - df[f"{t}_narrow"]) * 1000
df["dur_narrow_s"] = df["t2_narrow"] - df["t1_narrow"]
df["dur_wide_s"] = df["t2_wide"] - df["t1_wide"]
df.to_csv(f"{out_dir}/band_sensitivity_per_event.csv", index=False)

# 1) cuanto se mueven los limites al ampliar la banda
summary = df.groupby("action").agg(
    med_abs_dt1_ms=("dt1_ms", lambda x: np.median(np.abs(x))),
    med_abs_dt2_ms=("dt2_ms", lambda x: np.median(np.abs(x))),
    med_abs_dt3_ms=("dt3_ms", lambda x: np.median(np.abs(x))),
    pct_t3_over_tol=("dt3_ms", lambda x: 100 * np.mean(np.abs(x) > tol_ms)),
    dur_narrow_med_s=("dur_narrow_s", "median"),
    dur_wide_med_s=("dur_wide_s", "median"),
)
summary.to_csv(f"{out_dir}/band_sensitivity_summary.csv")
print("\n===== Cambio de limites al ampliar la banda a 100-8000 Hz =====")
print(summary.round(3))

# 2) se mantiene la comparacion de duracion sin vs con contacto (tijera)?
print("\n===== Duracion refinada: Cut close free vs Cut foam =====")
for name in bands:
    a = df.loc[df["action"] == "cut-close-free", f"dur_{name}_s"].to_numpy()
    b = df.loc[df["action"] == "cut-foam", f"dur_{name}_s"].to_numpy()
    p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    print(f"{name:6s} {bands[name]}: mediana {np.median(a):.3f} vs {np.median(b):.3f} s | "
          f"Cliff's delta = {cliffs_delta(a, b):.2f} | p = {p:.2e}")
