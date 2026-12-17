import os
import numpy as np
import pandas as pd
from tool import read

# ================= CONFIG =================
signal_dir = "./tissue_interaction"
metadata_path = "./groundtruth_ieee_access.csv"
out_dir = "revision_coag"
window_s = 2.54379069          # ventana de las MFCC, centrada en t3
min_run_ms = 5                 # largo minimo de un tramo de ceros para contarlo
compare_action = "palp"        # accion de referencia (no deberia tener ceros)

os.makedirs(out_dir, exist_ok=True)
meta = pd.read_csv(metadata_path)
meta = meta[meta["action"].isin(["coag", compare_action])].sort_values(["filename", "start"]).reset_index(drop=True)


def zero_runs(x, min_len):
    """Tramos de muestras exactamente cero de largo >= min_len: (n_tramos, muestras en tramos)."""
    z = np.concatenate([[0], (x == 0).astype(int), [0]])
    d = np.diff(z)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lens = ends - starts
    lens = lens[lens >= min_len]
    return len(lens), int(lens.sum())


rows = []
file_rows = []
current = None
for i, row in meta.iterrows():
    if row["filename"] != current:
        try:
            signal, fs = read.read_signal(os.path.join(signal_dir, row["filename"]))
        except:
            signal, fs = read.read_signal(os.path.join("../proof_of_concept/labels", row["filename"]))
        signal = np.asarray(signal)
        current = row["filename"]
        min_len = int(min_run_ms / 1000 * fs)
        n_f, z_f = zero_runs(signal, min_len)
        file_rows.append({"filename": current, "action": row["action"], "dur_s": len(signal) / fs,
                          "n_zero_runs": n_f, "frac_zero_in_runs": z_f / len(signal)})

    # ventana de las MFCC (centrada en t3, igual que 03_extract_mfcc.py)
    n_win = int(round(window_s * fs))
    c = int(round(row["t3"] * fs))
    w1, w2 = c - n_win // 2, c - n_win // 2 + n_win
    win = signal[max(0, w1):min(len(signal), w2)]
    pad = max(0, -w1) + max(0, w2 - len(signal))           # muestras fuera del archivo (relleno)
    n_w, z_w = zero_runs(win, min_len)

    # evento refinado t1-t2
    ev = signal[int(row["t1"] * fs):int(row["t2"] * fs)]
    n_e, z_e = zero_runs(ev, min_len)

    rows.append({"action": row["action"], "filename": row["filename"], "t3": row["t3"],
                 "win_zero_runs": n_w, "win_frac_zero": (z_w + pad) / n_win, "win_pad_samples": pad,
                 "event_zero_runs": n_e, "event_frac_zero": z_e / max(len(ev), 1)})

ev_df = pd.DataFrame(rows)
f_df = pd.DataFrame(file_rows)
ev_df.to_csv(f"{out_dir}/zero_check_per_event.csv", index=False)
f_df.to_csv(f"{out_dir}/zero_check_per_file.csv", index=False)

print("===== Por archivo (grabacion completa) =====")
print(f_df.round(4).to_string(index=False))

print("\n===== Por evento: resumen por archivo =====")
summ = ev_df.groupby(["action", "filename"]).agg(
    n_events=("t3", "size"),
    events_with_zeros_in_window=("win_zero_runs", lambda x: int((x > 0).sum())),
    median_frac_zero_window=("win_frac_zero", "median"),
    max_frac_zero_window=("win_frac_zero", "max"),
    events_with_zeros_in_event=("event_zero_runs", lambda x: int((x > 0).sum())),
    events_with_padding=("win_pad_samples", lambda x: int((x > 0).sum())),
)
summ.to_csv(f"{out_dir}/zero_check_summary.csv")
print(summ.round(4).to_string())
