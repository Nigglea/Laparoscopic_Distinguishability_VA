import librosa
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences
from fantasma.wave import ContinuousWaveletTransform
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import yule_walker
from scipy.signal import freqz
from math import factorial

import gc

# === Función: energía por tiempo con ghost ===
def energy_time_cwt(segment, sr, voices_per_octave=10):
    sig_time = np.arange(len(segment)) / sr
    CWT = ContinuousWaveletTransform()
    CWT.transform(segment, fs=sr, timestamps=sig_time,
                  voices_per_octave=voices_per_octave,
                  verbose=False, parallel=False)
    coeffs = CWT.amplitude  # [frecuencias x tiempo]
    coeffs = np.array(coeffs)
    energy_time = np.sum(coeffs**2, axis=0)
    del CWT, sig_time
    del coeffs
    gc.collect()
    return energy_time


# === Función: elegir pico robusto ===
def choose_peak_from_energy(energy, orig_center_sample,
                            smoothing_sigma=3,
                            min_prominence_frac=0.2,
                            local_width_samples=200):
    """
    energy: 1D array con energía por muestra
    orig_center_sample: índice del centro original (para desempatar)
    """
    # suavizar
    energy_smooth = gaussian_filter1d(energy, sigma=smoothing_sigma)

    # detectar picos sin restricciones
    peaks, _ = find_peaks(energy_smooth)
    if len(peaks) == 0:
        # fallback: centroide
        return int(np.round(np.sum(np.arange(len(energy)) * energy) / (np.sum(energy) + 1e-12)))

    # calcular prominencias
    prominences, _, _ = peak_prominences(energy_smooth, peaks)

    # filtrar por prominencia relativa
    max_prom = np.max(prominences)
    thr_prom = max_prom * min_prominence_frac
    cand_idx = np.where(prominences >= thr_prom)[0]

    if len(cand_idx) == 0:
        # fallback: centroide
        return int(np.round(np.sum(np.arange(len(energy)) * energy) / (np.sum(energy) + 1e-12)))

    # energía integrada alrededor de cada candidato
    energies = []
    for ci in cand_idx:
        p = peaks[ci]
        L = local_width_samples
        left = max(0, p - L)
        right = min(len(energy)-1, p + L)
        energies.append(np.sum(energy[left:right+1]))

    # elegir el de mayor energía integrada
    best = np.argmax(energies)
    best_peak = peaks[cand_idx[best]]

    # si hay empate, usar el más cercano al centro original
    ties = [i for i, v in enumerate(energies) if abs(v - energies[best]) < 1e-9]
    if len(ties) > 1:
        tie_peaks = peaks[cand_idx[ties]]
        dists = np.abs(tie_peaks - orig_center_sample)
        best_peak = int(tie_peaks[np.argmin(dists)])
    
    del energy_smooth, peaks, prominences, cand_idx, energies
    gc.collect()

    return int(best_peak)


# === Función: recentrar intervalo manteniendo duración ===
def recenter_interval(y, sr, start, end,
                      voices_per_octave=10,
                      smoothing_sigma=3,
                      min_prominence_frac=0.1,
                      local_width_sec=0.02):
    """
    y: señal completa
    sr: sample rate
    start, end: en segundos
    """
    s = int(np.round(start * sr))
    e = int(np.round(end * sr))
    seg = y[s:e]
    if len(seg) == 0:
        return start, end, (start+end)/2

    # energía con ghost
    energy = energy_time_cwt(seg, sr, voices_per_octave=voices_per_octave)

    # centro original en muestras
    orig_center = len(seg) // 2
    local_width_samples = int(local_width_sec * sr)

    # elegir pico robusto
    chosen_idx = choose_peak_from_energy(
        energy,
        orig_center_sample=orig_center,
        smoothing_sigma=smoothing_sigma,
        min_prominence_frac=min_prominence_frac,
        local_width_samples=local_width_samples
    )

    # convertir a tiempo absoluto
    peak_sample_abs = s + chosen_idx
    peak_time = peak_sample_abs / sr

    # nuevo intervalo con misma duración
    L = (end - start)
    new_start = peak_time - L/2
    new_end   = peak_time + L/2

    # clamp a señal
    total_dur = len(y) / sr
    if new_start < 0:
        new_start = 0.0
        new_end = L
    if new_end > total_dur:
        new_end = total_dur
        new_start = total_dur - L
    
    del seg, energy
    gc.collect()

    return new_start, new_end, peak_time

def preprocess_segment(y: np.ndarray, sr: int, start: float, end: float) -> tuple:
    """
    Preprocess a single segment by recentering it based on energy peaks.

    Parameters:
    y (np.ndarray): The audio signal.
    sr (int): The sample rate of the audio signal.
    start (float): Start time of the segment (in seconds).
    end (float): End time of the segment (in seconds).

    Returns:
    tuple: A tuple containing the recentered start and end times for the segment.
    """
    #new_start, new_end, peak_time = recenter_interval(y, sr, start, end)
    new_start, new_end, peak_time = recenter_interval_center(y, sr, start, end, rel_thresh=0.2)

    return (new_start, new_end)


def recenter_interval_center(signal, fs, t_start, t_end, rel_thresh=0.2):
    """
    Recentra un intervalo de señal de modo que la parte energética quede en el centro.
    
    Parámetros
    ----------
    signal : np.ndarray
        Señal completa.
    fs : int o float
        Frecuencia de muestreo (Hz).
    t_start : float
        Tiempo inicial del intervalo (s).
    t_end : float
        Tiempo final del intervalo (s).
    rel_thresh : float
        Umbral relativo (0–1) respecto al máximo para definir regiones energéticas.
    
    Retorna
    -------
    new_start, new_end : float
        Intervalo recienteado (s).
    energy_center : float
        Tiempo central estimado del evento dentro del intervalo.
    """

    # Extraer segmento
    idx_start = int(t_start * fs)
    idx_end = int(t_end * fs)
    seg = signal[idx_start:idx_end]
    times = np.linspace(t_start, t_end, len(seg))

    # Energía instantánea
    energy = seg**2
    thr = rel_thresh * np.max(energy) if np.max(energy) > 0 else 0

    # Detectar regiones sobre umbral
    above = energy > thr
    if np.any(above):
        # Buscar inicios y finales de regiones
        diff = np.diff(above.astype(int))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1

        # Correcciones de borde
        if above[0]:
            starts = np.r_[0, starts]
        if above[-1]:
            ends = np.r_[ends, len(above)]

        # Calcular energía por región y centroid
        region_energies = []
        region_centers = []
        for s, e in zip(starts, ends):
            e_region = np.sum(energy[s:e])
            if e_region > 0:
                center_t = np.sum(times[s:e] * energy[s:e]) / e_region
                region_energies.append(e_region)
                region_centers.append(center_t)

        # Elegir región con mayor energía total
        if region_energies:
            idx_max = np.argmax(region_energies)
            energy_center = region_centers[idx_max]
        else:
            energy_center = np.sum(times * energy) / np.sum(energy)  # fallback
    else:
        # Fallback: centroid global
        energy_center = np.sum(times * energy) / np.sum(energy) if np.sum(energy) > 0 else (t_start + t_end) / 2

    # Definir nuevo intervalo centrado
    dur = t_end - t_start
    new_start = energy_center - dur / 2
    new_end = energy_center + dur / 2

    return new_start, new_end, energy_center

def savitzky_golay(y, window_size, order, deriv=0, rate=1):
    r"""Smooth (and optionally differentiate) data with a Savitzky-Golay filter.
    The Savitzky-Golay filter removes high frequency noise from data.
    It has the advantage of preserving the original shape and
    features of the signal better than other types of filtering
    approaches, such as moving averages techniques.
    Parameters
    ----------
    y : array_like, shape (N,)
        the values of the time history of the signal.
    window_size : int
        the length of the window. Must be an odd integer number.
    order : int
        the order of the polynomial used in the filtering.
        Must be less then `window_size` - 1.
    deriv: int
        the order of the derivative to compute (default = 0 means only smoothing)
    Returns
    -------
    ys : ndarray, shape (N)
        the smoothed signal (or it's n-th derivative).
    Notes
    -----
    The Savitzky-Golay is a type of low-pass filter, particularly
    suited for smoothing noisy data. The main idea behind this
    approach is to make for each point a least-square fit with a
    polynomial of high order over a odd-sized window centered at
    the point.
    Examples
    --------
    t = np.linspace(-4, 4, 500)
    y = np.exp( -t**2 ) + np.random.normal(0, 0.05, t.shape)
    ysg = savitzky_golay(y, window_size=31, order=4)
    import matplotlib.pyplot as plt
    plt.plot(t, y, label='Noisy signal')
    plt.plot(t, np.exp(-t**2), 'k', lw=1.5, label='Original signal')
    plt.plot(t, ysg, 'r', label='Filtered signal')
    plt.legend()
    plt.show()
    References
    ----------
    .. [1] A. Savitzky, M. J. E. Golay, Smoothing and Differentiation of
       Data by Simplified Least Squares Procedures. Analytical
       Chemistry, 1964, 36 (8), pp 1627-1639.
    .. [2] Numerical Recipes 3rd Edition: The Art of Scientific Computing
       W.H. Press, S.A. Teukolsky, W.T. Vetterling, B.P. Flannery
       Cambridge University Press ISBN-13: 9780521880688  [Add to Citavi project by ISBN] 
    """

    try:
        window_size = np.abs(int(window_size))
        order = np.abs(int(order))
    except ValueError:
        raise ValueError("window_size and order have to be of type int")
    if window_size % 2 != 1 or window_size < 1:
        raise TypeError("window_size size must be a positive odd number")
    if window_size < order + 2:
        raise TypeError("window_size is too small for the polynomials order")
    order_range = range(order+1)
    half_window = (window_size -1) // 2
    # precompute coefficients
    b = np.mat([[k**i for i in order_range] for k in range(-half_window, half_window+1)])
    m = np.linalg.pinv(b).A[deriv] * rate**deriv * factorial(deriv)
    # pad the signal at the extremes with
    # values taken from the signal itself
    firstvals = y[0] - np.abs( y[1:half_window+1][::-1] - y[0] )
    lastvals = y[-1] + np.abs(y[-half_window-1:-1][::-1] - y[-1])
    y = np.concatenate((firstvals, y, lastvals))
    return np.convolve( m[::-1], y, mode='valid')

def recenter_interval_center_cwt(signal, fs, t_start, t_end, f_min, f_max,rel_thresh=0.2, q=0.01):
    """
    Recentra un intervalo de señal de modo que la parte energética quede en el centro,
    usando transformada wavelet continua para estimar energía.

    Parámetros
    ----------
    signal : np.ndarray
        Señal completa.
    fs : int o float
        Frecuencia de muestreo (Hz).
    t_start : float
        Tiempo inicial del intervalo (s).
    t_end : float
        Tiempo final del intervalo (s).
    f_min : float
        Frecuencia mínima para CWT (Hz).
    f_max : float
        Frecuencia máxima para CWT (Hz).
    rel_thresh : float
        Umbral relativo (0–1) respecto al máximo para definir regiones energéticas.

    Retorna
    -------
    new_start, new_end : float
        Intervalo recienteado (s).
    energy_center : float
        Tiempo central estimado del evento dentro del intervalo.
    """

    # Extraer segmento
    idx_start = int(t_start * fs)
    idx_end = int(t_end * fs)
    seg = signal[idx_start:idx_end]
    times = np.linspace(t_start, t_end, len(seg))

    # Energía con CWT
    cwt_transform = ContinuousWaveletTransform()
    cwt_transform.transform(seg, fs=fs, timestamps=times, freq_limits=[f_min, f_max],
                            voices_per_octave=10,
                            verbose=False, parallel=False)
    coeffs = np.array(cwt_transform.amplitude)
    energy = np.sum(coeffs, axis=0)
    del cwt_transform, coeffs
    gc.collect()
    energy /= np.max(energy)
    csum = cusum(energy,norm=True)
    # get position for 5% and 95% of csum
    idx_start = np.searchsorted(csum, q)
    idx_end = np.searchsorted(csum, 1-q)
    idx_half = (idx_end + idx_start)//2
    times = np.arange(len(energy)) / fs + t_start
    t1 = times[idx_start]
    t2 = times[idx_end]
    t3 = times[idx_half]
    return t1, t2, t3

def pyulear(x, p, nfft=None, fs=1.0, method="mle"):
    """
    Python equivalent of MATLAB's pyulear, including PSD length behavior.

    Returns a one-sided PSD for real input and full PSD for complex input,
    matching MATLAB behavior exactly.
    """
    x = np.asarray(x)

    # Default nfft = 256 (MATLAB behavior)
    if nfft is None:
        nfft = 256

    # --- Estimate AR model with Yule–Walker ---
    rho, sigma2 = yule_walker(x, order=p, method=method)

    # AR polynomial A(z)
    a = np.concatenate(([1], -rho))

    # --- Frequency response ---
    w, h = freqz(np.sqrt(sigma2), a, worN=nfft, fs=fs)

    # Full PSD
    PSD = np.abs(h)**2

    # ======================================================
    # MATLAB behavior: One-sided PSD for real signals
    # ======================================================
    #if np.isrealobj(x):
    #    if nfft % 2 == 0:
    #        # Even nfft: keep nfft/2 + 1 points
    #        PSD = PSD[: nfft//2 + 1]
    #        w = w[: nfft//2 + 1]
    #    else:
    #        # Odd nfft: keep (nfft+1)/2 points
    #        PSD = PSD[: (nfft + 1)//2]
    #        w = w[: (nfft + 1)//2]
    #    # Note: MATLAB does NOT double the energy on interior bins → we keep as is
    # otherwise keep the full PSD (complex case)

    return PSD, w

def cusum(x,norm=True):
    """
    Cálculo de la suma acumulada (cumulative sum).

    Parámetros
    ----------
    x : array_like
        Vector de entrada.

    Retorna
    -------
    y : ndarray
        Vector con la suma acumulada.
    """
    x = np.asarray(x)
    y = np.zeros_like(x)
    total = 0
    for i in range(len(x)):
        total += x[i]
        y[i] = total
    if norm:
        y = y / np.max(np.abs(y)) if np.max(np.abs(y)) > 0 else y
    return y