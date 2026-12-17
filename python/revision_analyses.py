"""
Additional analyses for the IEEE Access revision (Access-2026-60950).

A0  Protocol table: events, WAV files and sessions per label
A1  kNN purity in the original MFCC space: standard, excluding neighbours from
    the same WAV file, and excluding neighbours from the same session
A2a Overlap of the 2.54 s context windows with other annotated events
A2b kNN purity after recomputing MFCCs with (i) full window, (ii) signal outside
    the refined event set to zero, (iii) signal inside the refined event set to zero
A3  High-amplitude interval under manual, 1-99 % and (optional) 5-95 % boundaries
A4  Distributions (median, IQR) and boxplots of the envelope descriptors

Run:  python -I revision_analyses.py
Outputs are written to OUT_DIR as CSV and PNG files.
"""

# =============================================================================
# CONFIG
# =============================================================================
ANNOT_CSV = "groundtruth_ieee_access.csv"                 # table with start,end,label,filename,...,t1,t2,t3,...
FEATS_NPY = "mfcc_feats_progressive.npy"      # MFCC features, rows in the order of the subset rows
WAV_DIR = "./tissue_interaction"                               # folder with the 66 WAV files
OUT_DIR = "revision_out"

LABEL_COL = "label"                           # column with the 15 action labels
FILE_COL = "filename"
SESSION_COL = "recording_date"                # used as session identifier
SUBSET_COL = "ieee_access_subset"             # rows used in the paper

# Optional: refined boundaries with the 5-95 % thresholds.
# CSV with columns: filename, start, t1, t2  (start = manual start, used to match rows)
REFINED_5_95_CSV = None

# kNN / Silhouette
K = 5
METRIC = "cosine"

# MFCC (as in the manuscript)
EXPECTED_SR = 16667                           # only used for a warning
CONTEXT_S = 2.54
N_FFT = 16384
WIN_LENGTH = 16384
HOP = 512
N_MELS = 64
N_MFCC = 40

# Envelope and descriptors (A3, A4)
# Replace homomorphic_envelope() and envelope_descriptors() below with your own
# implementation if the medians do not reproduce Table 2.
BANDPASS_HZ = (100, 2500)                     # None to skip
ENV_LP_HZ = 50.0                              # low-pass cutoff of the homomorphic envelope
HAI_THRESHOLD = 0.5                           # fraction of the envelope maximum
PEAK_PROMINENCE = 0.1                         # relative to envelope maximum

# The 15 actions of the paper = label + material for events with material contact
# (e.g. close-scissor-tissue -> close-scissor-tissue_foam / _ptfe / _cotton).
MATERIAL_COL = "material"
NO_MATERIAL = {"none", "nan", ""}
EXPECTED_N_LABELS = 15

# Pairs compared in Table 2. Left: label without contact. Right: prefix of the
# label with contact; if several materials match, the one containing CONTACT_KEY is used.
PAIR_PREFIXES = [
    ("grasper_close", "grasper-close-tissue"),
    ("grasper_open", "grasper-open-tissue"),
    ("scissors_close", "close-scissor-tissue"),
]
CONTACT_KEY = "foam"
PAIRS = []   # filled automatically from PAIR_PREFIXES; or write explicit pairs here

# Extra A2b variant: MFCC computed only on the refined event with short frames,
# summarised by mean and std over frames (fixed size, independent of event length)
SHORT_N_FFT = 1024
SHORT_HOP = 256

RUN_A2B = True                                # needs the WAV files; slowest part
SEED = 0

# =============================================================================
# IMPORTS
# =============================================================================
import os
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from scipy.signal import hilbert, butter, sosfiltfilt, find_peaks
from scipy.stats import mannwhitneyu
from sklearn.metrics import pairwise_distances, silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR_FREE = "#257de0"     # without contact
COLOR_CONTACT = "#f47230"  # with contact


# =============================================================================
# LOADING
# =============================================================================
def load_events():
    df = pd.read_csv(ANNOT_CSV)
    full = df.copy()
    if SUBSET_COL in df.columns:
        df = df[df[SUBSET_COL].astype(str).str.lower() == "true"].reset_index(drop=True)
    for d in (full, df):
        if MATERIAL_COL in d.columns:
            mat = d[MATERIAL_COL].astype(str).str.strip()
            has = ~mat.str.lower().isin(NO_MATERIAL)
            d.loc[has, LABEL_COL] = d.loc[has, LABEL_COL].astype(str) + "_" + mat[has]
    n = df[LABEL_COL].nunique()
    if n != EXPECTED_N_LABELS:
        warnings.warn(f"{n} labels found, {EXPECTED_N_LABELS} expected")
    return full, df


def resolve_pairs(df):
    if PAIRS:
        return PAIRS
    labs = sorted(df[LABEL_COL].unique())
    out = []
    for free, prefix in PAIR_PREFIXES:
        cand = [l for l in labs if l.startswith(prefix)]
        if len(cand) > 1:
            cand = [l for l in cand if CONTACT_KEY in l.lower()] or cand[:1]
        if free in labs and cand:
            out.append((free, cand[0]))
        else:
            warnings.warn(f"pair not found: {free} / {prefix}*")
    return out


def load_features(n_expected):
    X = np.load(FEATS_NPY)
    X = X.reshape(X.shape[0], -1).astype(np.float64)
    if X.shape[0] != n_expected:
        raise ValueError(f"Feature rows ({X.shape[0]}) != subset events ({n_expected}). "
                         "Check that the npy rows follow the subset order of the CSV.")
    return X


def zscore(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


_wav_cache = {}


def read_wav(fname):
    if fname not in _wav_cache:
        try:
            x, sr = sf.read(os.path.join(WAV_DIR, fname), always_2d=False)
        except RuntimeError as e:
            x, sr = sf.read(os.path.join("../proof_of_concept/labels", fname), always_2d=False)
        if x.ndim > 1:
            x = x[:, 0]
        _wav_cache[fname] = (x.astype(np.float64), sr)
    return _wav_cache[fname]


# =============================================================================
# A0 PROTOCOL TABLE
# =============================================================================
def protocol_table(df):
    g = df.groupby(LABEL_COL)
    tab = pd.DataFrame({
        "n_events": g.size(),
        "n_files": g[FILE_COL].nunique(),
        "n_sessions": g[SESSION_COL].nunique(),
        "sessions": g[SESSION_COL].apply(lambda s: ", ".join(sorted(map(str, s.unique())))),
        "events_per_file_min": g[FILE_COL].apply(lambda s: s.value_counts().min()),
        "events_per_file_max": g[FILE_COL].apply(lambda s: s.value_counts().max()),
    })
    return tab


# =============================================================================
# A1 kNN PURITY (standard and group-excluded)
# =============================================================================
def knn_purity(D, labels, exclude_groups=None, k=K):
    """Per-event fraction of the k nearest neighbours with the same label.
    The event itself is always excluded. If exclude_groups is given,
    neighbours from the same group (file or session) are also excluded."""
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    if exclude_groups is not None:
        same = exclude_groups[:, None] == exclude_groups[None, :]
        D[same] = np.inf
    idx = np.argsort(D, axis=1)[:, :k]
    valid = np.isfinite(np.take_along_axis(D, idx, axis=1))
    same_lab = labels[idx] == labels[:, None]
    n_valid = valid.sum(axis=1)
    pur = np.where(n_valid > 0, (same_lab & valid).sum(axis=1) / np.maximum(n_valid, 1), np.nan)
    return pur


def a1(X, df):
    labels = df[LABEL_COL].to_numpy()
    files = df[FILE_COL].to_numpy()
    sessions = df[SESSION_COL].astype(str).to_numpy()
    Xz = zscore(X)
    D = pairwise_distances(Xz, metric=METRIC)

    p_std = knn_purity(D, labels)
    p_file = knn_purity(D, labels, files)
    p_sess = knn_purity(D, labels, sessions)
    sil = silhouette_score(D, labels, metric="precomputed")

    per = pd.DataFrame({LABEL_COL: labels, "standard": p_std,
                        "excl_same_file": p_file, "excl_same_session": p_sess})
    tab = per.groupby(LABEL_COL).mean()

    # A label recorded in a single file (or session) cannot have same-label
    # neighbours from another file (session): its excluded purity is 0 by design.
    n_files = df.groupby(LABEL_COL)[FILE_COL].nunique()
    n_sess = df.groupby(LABEL_COL)[SESSION_COL].nunique()
    tab["n_files"] = n_files
    tab["n_sessions"] = n_sess
    tab.loc[tab["n_files"] < 2, "excl_same_file"] = np.nan
    tab.loc[tab["n_sessions"] < 2, "excl_same_session"] = np.nan

    ok_f = df[LABEL_COL].map(n_files).to_numpy() >= 2
    ok_s = df[LABEL_COL].map(n_sess).to_numpy() >= 2
    summary = pd.DataFrame({
        "metric": ["silhouette", "purity_standard_all",
                   "purity_standard_labels_with_>=2_files", "purity_excl_file_same_labels",
                   "purity_standard_labels_with_>=2_sessions", "purity_excl_session_same_labels"],
        "value": [sil, np.nanmean(p_std),
                  np.nanmean(p_std[ok_f]), np.nanmean(p_file[ok_f]),
                  np.nanmean(p_std[ok_s]) if ok_s.any() else np.nan,
                  np.nanmean(p_sess[ok_s]) if ok_s.any() else np.nan],
    })
    return tab, summary


# =============================================================================
# A2a CONTEXT-WINDOW OVERLAP
# =============================================================================
def overlap_len(a0, a1_, b0, b1):
    return max(0.0, min(a1_, b1) - max(a0, b0))


def a2a(full, df):
    half = CONTEXT_S / 2
    rows = []
    for i, r in df.iterrows():
        w0, w1 = r["t3"] - half, r["t3"] + half
        others = full[(full[FILE_COL] == r[FILE_COL]) &
                      ~((full["start"] == r["start"]) & (full["end"] == r["end"]))]
        cover_same, cover_diff, n_ev = 0.0, 0.0, 0
        for _, o in others.iterrows():
            ol = overlap_len(w0, w1, o["start"], o["end"])
            if ol > 0:
                n_ev += 1
                if o[LABEL_COL] == r[LABEL_COL]:
                    cover_same += ol
                else:
                    cover_diff += ol
        # windows of other subset events in the same file
        sub_same_file = df[(df[FILE_COL] == r[FILE_COL]) & (df.index != i)]
        shared = sum(overlap_len(w0, w1, t - half, t + half) for t in sub_same_file["t3"])
        rows.append({LABEL_COL: r[LABEL_COL],
                     "event_fraction_of_window": (r["t2"] - r["t1"]) / CONTEXT_S,
                     "n_other_events_in_window": n_ev,
                     "frac_window_other_event_same_label": cover_same / CONTEXT_S,
                     "frac_window_other_event_diff_label": cover_diff / CONTEXT_S,
                     "shares_samples_with_other_window": shared > 0})
    per = pd.DataFrame(rows)
    tab = per.groupby(LABEL_COL).agg(
        event_fraction_median=("event_fraction_of_window", "median"),
        pct_windows_with_other_event=("n_other_events_in_window", lambda s: 100 * (s > 0).mean()),
        frac_diff_label_mean=("frac_window_other_event_diff_label", "mean"),
        frac_same_label_mean=("frac_window_other_event_same_label", "mean"),
        pct_windows_sharing_samples=("shares_samples_with_other_window", lambda s: 100 * s.mean()),
    )
    return tab


# =============================================================================
# A2b MASKING
# =============================================================================
def cut_window(x, sr, center_s):
    n = int(round(CONTEXT_S * sr))
    c = int(round(center_s * sr))
    s0 = c - n // 2
    out = np.zeros(n)
    a, b = max(s0, 0), min(s0 + n, len(x))
    out[a - s0:b - s0] = x[a:b]
    padded = (a != s0) or (b != s0 + n)
    return out, s0, padded


def mfcc_vec(seg, sr):
    m = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, win_length=WIN_LENGTH,
                             hop_length=HOP, window="hann", n_mels=N_MELS, center=True)
    return m.ravel()


def mfcc_short_stats(event, sr):
    """MFCC on the event samples only (no zero padding), short frames,
    summarised by mean and std over frames -> 2 * N_MFCC values."""
    m = librosa.feature.mfcc(y=event, sr=sr, n_mfcc=N_MFCC, n_fft=SHORT_N_FFT,
                             hop_length=SHORT_HOP, window="hann", n_mels=N_MELS, center=True)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def a2b(X_stored, df):
    labels = df[LABEL_COL].to_numpy()
    feats = {"full": [], "event_only": [], "context_only": []}
    srs, n_padded = set(), 0
    for _, r in df.iterrows():
        x, sr = read_wav(r[FILE_COL])
        srs.add(sr)
        seg, s0, padded = cut_window(x, sr, r["t3"])
        n_padded += padded
        e0 = int(round(r["t1"] * sr)) - s0
        e1 = int(round(r["t2"] * sr)) - s0
        e0, e1 = max(e0, 0), min(e1, len(seg))
        ev = np.zeros_like(seg); ev[e0:e1] = seg[e0:e1]
        ctx = seg.copy(); ctx[e0:e1] = 0.0
        feats["full"].append(mfcc_vec(seg, sr))
        feats["event_only"].append(mfcc_vec(ev, sr))
        feats["context_only"].append(mfcc_vec(ctx, sr))
        feats.setdefault("event_short_stats", []).append(mfcc_short_stats(seg[e0:e1], sr))
        feats.setdefault("duration_only", []).append(np.array([r["t2"] - r["t1"]]))

    files = df[FILE_COL].to_numpy()
    rows, per = [], {LABEL_COL: labels}
    for name, F in feats.items():
        F = np.vstack(F)
        metric = "euclidean" if F.shape[1] == 1 else METRIC
        D = pairwise_distances(zscore(F), metric=metric)
        p = knn_purity(D, labels)
        pf = knn_purity(D, labels, files)
        per[name] = p
        rows.append({"variant": name, "n_dims": F.shape[1],
                     "knn_purity": np.nanmean(p), "knn_purity_excl_file": np.nanmean(pf),
                     "silhouette": silhouette_score(D, labels, metric="precomputed")})
    res = pd.DataFrame(rows)
    res_label = pd.DataFrame(per).groupby(LABEL_COL).mean()
    feats_full = feats["full"]

    # Sanity check: recomputed full-window MFCC vs stored features
    F_full = np.vstack(feats_full)
    if F_full.shape == X_stored.shape:
        n_fr = F_full.shape[1] // N_MFCC
        F_t = F_full.reshape(-1, N_MFCC, n_fr).transpose(0, 2, 1).reshape(F_full.shape)
        r1 = np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(F_full, X_stored)])
        r2 = np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(F_t, X_stored)])
        order = "coef x frame" if r1 >= r2 else "frame x coef"
        check = (f"median per-event correlation recomputed vs stored: {max(r1, r2):.4f} "
                 f"(stored order: {order}). Values < 0.99 mean the MFCC settings differ from "
                 "yours; the three A2b variants are still comparable with each other.")
    else:
        check = f"shape mismatch recomputed {F_full.shape} vs stored {X_stored.shape}"
    info = {"sample_rates": sorted(srs), "n_windows_zero_padded": int(n_padded), "check": check}
    return res, res_label, info


# =============================================================================
# A3/A4 ENVELOPE DESCRIPTORS
# =============================================================================
def homomorphic_envelope(x, sr):
    if BANDPASS_HZ is not None:
        sos = butter(4, BANDPASS_HZ, btype="bandpass", fs=sr, output="sos")
        x = sosfiltfilt(sos, x)
    a = np.abs(hilbert(x)) + 1e-12
    sos = butter(1, ENV_LP_HZ, btype="lowpass", fs=sr, output="sos")
    return np.exp(sosfiltfilt(sos, np.log(a)))


def envelope_descriptors(x_event, sr):
    env = homomorphic_envelope(x_event, sr)
    mx = env.max()
    above = np.flatnonzero(env >= HAI_THRESHOLD * mx)
    hai = (above[-1] - above[0]) / sr if above.size else 0.0
    peaks, _ = find_peaks(env / mx, prominence=PEAK_PROMINENCE)
    return {"peak_amplitude": mx, "mean_amplitude": env.mean(),
            "high_amplitude_interval_ms": 1000 * hai, "n_peaks": len(peaks)}


def boundary_sets(df):
    sets = {"manual": (df["start"].to_numpy(), df["end"].to_numpy()),
            "refined_1_99": (df["t1"].to_numpy(), df["t2"].to_numpy())}
    if REFINED_5_95_CSV:
        r5 = pd.read_csv(REFINED_5_95_CSV)
        m = df[[FILE_COL, "start"]].assign(start_r=df["start"].round(4)).merge(
            r5.assign(start_r=r5["start"].round(4))[[FILE_COL, "start_r", "t1", "t2"]],
            on=[FILE_COL, "start_r"], how="left")
        if m["t1"].isna().any():
            warnings.warn(f"{m['t1'].isna().sum()} events without 5-95 % boundaries")
        sets["refined_5_95"] = (m["t1"].to_numpy(), m["t2"].to_numpy())
    return sets


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def a3_a4(df):
    global PAIRS
    PAIRS = resolve_pairs(df)
    print("\nPairs used in A3/A4:", PAIRS)
    pair_labels = {l for pr in PAIRS for l in pr}
    use = df[df[LABEL_COL].isin(pair_labels)] if PAIRS else df
    rows = []
    for bname, (b0, b1) in boundary_sets(df).items():
        for i, r in use.iterrows():
            if np.isnan(b0[i]) or np.isnan(b1[i]):
                continue
            x, sr = read_wav(r[FILE_COL])
            seg = x[int(round(b0[i] * sr)):int(round(b1[i] * sr))]
            d = envelope_descriptors(seg, sr)
            d.update({"boundaries": bname, LABEL_COL: r[LABEL_COL], "duration_s": b1[i] - b0[i]})
            rows.append(d)
    desc = pd.DataFrame(rows)

    cols = ["peak_amplitude", "mean_amplitude", "high_amplitude_interval_ms", "n_peaks", "duration_s"]
    q = desc.groupby(["boundaries", LABEL_COL])[cols].quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = [f"{c}_q{int(p * 100)}" for c, p in q.columns]

    tests = []
    for bname, g in desc.groupby("boundaries"):
        block = []
        for free, contact in PAIRS:
            a = g[g[LABEL_COL] == free]
            b = g[g[LABEL_COL] == contact]
            for c in cols:
                if len(a) and len(b):
                    p = mannwhitneyu(a[c], b[c], alternative="two-sided").pvalue
                    block.append({"boundaries": bname, "pair": f"{free} vs {contact}",
                                  "descriptor": c, "median_free": a[c].median(),
                                  "median_contact": b[c].median(),
                                  "cliffs_delta": cliffs_delta(a[c], b[c]), "p": p})
        if block:
            blk = pd.DataFrame(block)
            blk["p_holm"] = holm(blk["p"])
            tests.append(blk)
    tests = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    return desc, q, tests


def plot_boxplots(desc, path):
    if not PAIRS:
        return
    d = desc[desc["boundaries"] == "refined_1_99"]
    cols = [("peak_amplitude", "Peak amplitude"), ("mean_amplitude", "Mean amplitude"),
            ("high_amplitude_interval_ms", "High-amplitude interval (ms)"), ("n_peaks", "Number of peaks")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (c, title) in zip(axes, cols):
        data, pos, colors = [], [], []
        for j, (free, contact) in enumerate(PAIRS):
            for k_, (lab, col) in enumerate([(free, COLOR_FREE), (contact, COLOR_CONTACT)]):
                data.append(d.loc[d[LABEL_COL] == lab, c].to_numpy())
                pos.append(3 * j + k_)
                colors.append(col)
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True,
                        medianprops=dict(color="#191919", linewidth=1.5),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor="#666666",
                                        markeredgecolor="none"))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col); patch.set_edgecolor(col); patch.set_alpha(0.85)
        ax.set_xticks([3 * j + 0.5 for j in range(len(PAIRS))])
        ax.set_xticklabels([pr[1] for pr in PAIRS], rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10, color="#191919")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_FREE), plt.Rectangle((0, 0), 1, 1, color=COLOR_CONTACT)]
    fig.legend(handles, ["Without contact", "With contact"], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# =============================================================================
# A5 WITHIN-SESSION SEPARABILITY
# =============================================================================
def a5_within_session(X, df):
    """kNN purity computed only among events of the same session.
    Features are z-scored on the full subset; neighbours come from the same session."""
    Xz = zscore(X)
    rows = []
    for sess, g in df.groupby(SESSION_COL):
        if g[LABEL_COL].nunique() < 2:
            continue
        idx = g.index.to_numpy()
        D = pairwise_distances(Xz[idx], metric=METRIC)
        lab = g[LABEL_COL].to_numpy()
        p = knn_purity(D, lab)
        pf = knn_purity(D, lab, g[FILE_COL].to_numpy())
        t = pd.DataFrame({LABEL_COL: lab, "purity": p, "purity_excl_file": pf}).groupby(LABEL_COL).mean()
        t["n_events"] = g.groupby(LABEL_COL).size()
        t["n_files"] = g.groupby(LABEL_COL)[FILE_COL].nunique()
        t.loc[t["n_files"] < 2, "purity_excl_file"] = np.nan
        t.insert(0, "n_labels_in_session", g[LABEL_COL].nunique())
        t.insert(0, "session", str(sess))
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


# =============================================================================
# A6 BETWEEN-SESSION VARIABILITY OF ENVELOPE DESCRIPTORS
# =============================================================================
def a6_between_session(df):
    """For labels recorded in >= 2 sessions: descriptor medians per session and
    Cliff's delta between sessions (refined 1-99 % boundaries). Compare these
    deltas with the contact effects of Table 2."""
    cols = ["peak_amplitude", "mean_amplitude", "high_amplitude_interval_ms", "n_peaks"]
    multi = df.groupby(LABEL_COL)[SESSION_COL].nunique()
    multi = multi[multi >= 2].index
    rows = []
    for i, r in df[df[LABEL_COL].isin(multi)].iterrows():
        x, sr = read_wav(r[FILE_COL])
        d = envelope_descriptors(x[int(round(r["t1"] * sr)):int(round(r["t2"] * sr))], sr)
        d.update({LABEL_COL: r[LABEL_COL], "session": str(r[SESSION_COL])})
        rows.append(d)
    desc = pd.DataFrame(rows)
    med = desc.groupby([LABEL_COL, "session"])[cols].median()
    med["n"] = desc.groupby([LABEL_COL, "session"]).size()
    deltas = []
    for lab, g in desc.groupby(LABEL_COL):
        sess = sorted(g["session"].unique())
        for a_i in range(len(sess)):
            for b_i in range(a_i + 1, len(sess)):
                A = g[g["session"] == sess[a_i]]
                B = g[g["session"] == sess[b_i]]
                row = {LABEL_COL: lab, "session_a": sess[a_i], "session_b": sess[b_i],
                       "n_a": len(A), "n_b": len(B)}
                for c in cols:
                    row[f"delta_{c}"] = cliffs_delta(A[c], B[c])
                deltas.append(row)
    return med, pd.DataFrame(deltas)


# =============================================================================
# MAIN
# =============================================================================
def main():
    np.random.seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    full, df = load_events()
    print(f"Subset events: {len(df)}  labels: {df[LABEL_COL].nunique()}  "
          f"files: {df[FILE_COL].nunique()}  sessions: {df[SESSION_COL].nunique()}")
    print("Labels:", sorted(df[LABEL_COL].unique()))

    tab0 = protocol_table(df)
    tab0.to_csv(os.path.join(OUT_DIR, "A0_protocol_table.csv"))
    print("\nA0 protocol table\n", tab0.to_string())

    X = load_features(len(df))
    tab1, sum1 = a1(X, df)
    tab1.to_csv(os.path.join(OUT_DIR, "A1_knn_per_label.csv"))
    sum1.to_csv(os.path.join(OUT_DIR, "A1_summary.csv"), index=False)
    print("\nA1 summary (check: silhouette ~0.19, standard purity ~0.958)\n", sum1.to_string(index=False))
    print("\nA1 per label\n", tab1.round(3).to_string())

    tab2a = a2a(full, df)
    tab2a.to_csv(os.path.join(OUT_DIR, "A2a_context_overlap.csv"))
    print("\nA2a context overlap\n", tab2a.round(3).to_string())

    if RUN_A2B:
        res2b, res2b_lab, info = a2b(X, df)
        res2b.to_csv(os.path.join(OUT_DIR, "A2b_masking.csv"), index=False)
        res2b_lab.to_csv(os.path.join(OUT_DIR, "A2b_masking_per_label.csv"))
        print("\nA2b masking\n", res2b.round(3).to_string(index=False))
        print("\nA2b kNN purity per label\n", res2b_lab.round(3).to_string())
        print("Sample rates in WAV files:", info["sample_rates"], f"(expected {EXPECTED_SR})")
        print("Windows zero-padded at file edges:", info["n_windows_zero_padded"])
        print(info["check"])

    desc, q, tests = a3_a4(df)
    desc.to_csv(os.path.join(OUT_DIR, "A3A4_descriptors_per_event.csv"), index=False)
    q.to_csv(os.path.join(OUT_DIR, "A4_descriptor_quartiles.csv"))
    if len(tests):
        tests.to_csv(os.path.join(OUT_DIR, "A3_tests.csv"), index=False)
        print("\nA3 tests\n", tests.round(4).to_string(index=False))
    plot_boxplots(desc, os.path.join(OUT_DIR, "A4_boxplots.png"))

    t5 = a5_within_session(X, df)
    t5.to_csv(os.path.join(OUT_DIR, "A5_within_session.csv"), index=False)
    print("\nA5 kNN purity within each session\n", t5.round(3).to_string(index=False))

    med6, d6 = a6_between_session(df)
    med6.to_csv(os.path.join(OUT_DIR, "A6_session_medians.csv"))
    d6.to_csv(os.path.join(OUT_DIR, "A6_between_session_deltas.csv"), index=False)
    print("\nA6 descriptor medians per session\n", med6.round(4).to_string())
    print("\nA6 Cliff's delta between sessions (compare with contact effects in A3)\n",
          d6.round(3).to_string(index=False))
    print(f"\nDone. Results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
