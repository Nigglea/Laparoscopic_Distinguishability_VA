import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score


def knn_purity_samples(X, y, k=5, metric="euclidean"):
    # fraccion de los k vecinos (sin contar el propio punto) con la misma etiqueta
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
    _, idx = nn.kneighbors(X)
    idx = idx[:, 1:]
    return (y[idx] == y[:, None]).mean(axis=1)


def global_metrics(X, y, k=5, metric="euclidean"):
    res = {
        "silhouette": silhouette_score(X, y, metric=metric),
        "knn_purity": knn_purity_samples(X, y, k, metric).mean(),
    }
    # Davies-Bouldin solo esta definido con distancia euclidiana
    if metric == "euclidean":
        res["davies_bouldin"] = davies_bouldin_score(X, y)
    return res


def per_label_metrics(X, y, k=5, metric="euclidean"):
    sil = silhouette_samples(X, y, metric=metric)
    pur = knn_purity_samples(X, y, k, metric)
    rows = []
    for lab in np.unique(y):
        m = y == lab
        rows.append({"label": lab, "n": int(m.sum()),
                     "silhouette": sil[m].mean(), "knn_purity": pur[m].mean()})
    return rows


def group_metrics(X, y, group, k=5, metric="euclidean"):
    # metricas calculadas solo con los eventos de las etiquetas del grupo
    m = np.isin(y, group)
    Xs, ys = X[m], y[m]
    return {"group": " vs ".join(group),
            "silhouette": silhouette_score(Xs, ys, metric=metric),
            "knn_purity": knn_purity_samples(Xs, ys, k, metric).mean()}


def rest_segments(events, n_samples, sr, min_dur=1.0, margin=0.3):
    # intervalos sin eventos anotados (con margen a cada lado), en muestras
    ev = events.sort_values("start")[["start", "end"]].to_numpy()
    segs, t = [], 0.0
    for s, e in ev:
        a, b = t + margin, s - margin
        if b - a >= min_dur:
            segs.append((int(a * sr), int(b * sr)))
        t = max(t, e)
    a, b = t + margin, n_samples / sr - margin
    if b - a >= min_dur:
        segs.append((int(a * sr), int(b * sr)))
    return segs


def robust_rest(sig, max_ratio=8.0):
    # descarta segmentos con picos grandes (golpes de sincronizacion, toques)
    mad = np.median(np.abs(sig - np.median(sig))) + 1e-12
    return np.max(np.abs(sig - np.median(sig))) / mad < max_ratio


def refine_bounds(seg, sr, q=0.05):
    # limites donde la amplitud absoluta acumulada alcanza q y 1-q del total (en s, relativos al segmento)
    c = np.cumsum(np.abs(seg))
    c = c / c[-1]
    return np.searchsorted(c, q) / sr, np.searchsorted(c, 1 - q) / sr


def envelope_descriptors(env, sr, peak_prom=0.2):
    from scipy.signal import find_peaks
    peak = env.max()
    above = env >= 0.5 * peak
    idx = np.flatnonzero(above)
    n_peaks = len(find_peaks(env, prominence=peak_prom * peak)[0])
    return {"peak_amplitude": peak,
            "mean_amplitude": env.mean(),
            "high_energy_s": (idx[-1] - idx[0] + 1) / sr if len(idx) else 0.0,
            "n_peaks": n_peaks}


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def context_window(signal, sr, t1, t2, n_samples):
    # ventana fija centrada en el evento refinado, completada con la senal de alrededor
    center = int(np.round((t1 + t2) / 2 * sr))
    a = center - n_samples // 2
    b = a + n_samples
    seg = signal[max(0, a):min(len(signal), b)]
    pad_left = max(0, -a)
    pad_right = n_samples - len(seg) - pad_left
    if pad_left or pad_right:
        seg = np.pad(seg, (pad_left, pad_right), mode="constant")
    return seg


def band_log_energy(seg, sr, bands):
    # energia logaritmica por banda del segmento completo
    spec = np.abs(np.fft.rfft(seg)) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1 / sr)
    return np.array([np.log10(spec[(freqs >= lo) & (freqs < hi)].sum() + 1e-20) for lo, hi in bands])


def stft_band_features(seg, sr, bands, nperseg=512, n_intervals=20):
    # energia por banda y flujo espectral en intervalos sucesivos (STFT de ventana corta)
    from scipy.signal import spectrogram
    freqs, _, S = spectrogram(seg, fs=sr, nperseg=nperseg, noverlap=nperseg // 2, mode="psd")
    band_E = np.array([S[(freqs >= lo) & (freqs < hi)].sum(axis=0) for lo, hi in bands])  # (bandas, frames)
    mag = np.sqrt(S)
    mag = mag / (mag.sum(axis=0, keepdims=True) + 1e-20)
    flux = np.r_[0.0, np.sqrt((np.diff(mag, axis=1) ** 2).sum(axis=0))]
    idx = np.array_split(np.arange(band_E.shape[1]), n_intervals)
    band_int = np.array([np.log10(band_E[:, i].mean(axis=1) + 1e-20) for i in idx]).T   # (bandas, intervalos)
    flux_int = np.array([flux[i].mean() for i in idx])
    return np.concatenate([band_int.flatten(), flux_int])
