import numpy as np
import pandas as pd

# ================= CONFIG =================
desc_path = "revision_envelope/envelope_descriptors.csv"      # salida de 42_envelope_stats.py
out_path = "fig5_examples.csv"              # lo lee matlab/plot_ejemplos_v2.m
actions = ["grasp-close-free", "grasp-close", "cut-close-free", "cut-foam"]
descriptors = ["peak_amplitude", "mean_amplitude", "high_energy_s", "n_peaks", "dur_refined_1_99_s"]
n_examples = 2

d = pd.read_csv(desc_path)
rows = []
for a in actions:
    da = d[d["action"] == a].copy()
    ranks = da[descriptors].rank(pct=True)                    # normalizacion por rangos (0-1)
    da["dist"] = np.sqrt(((ranks - 0.5) ** 2).sum(axis=1))    # distancia a la mediana
    rows.append(da.nsmallest(n_examples, "dist")[["action", "filename", "start", "dist"]])

out = pd.concat(rows)
out.to_csv(out_path, index=False)
print(out)
