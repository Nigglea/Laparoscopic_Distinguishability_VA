import numpy as np
from fantasma.wave import ContinuousWaveletTransform
import librosa

def cwt(sig,sr):
    sig_time = np.linspace(0,len(sig)/sr,len(sig))
    CWT = ContinuousWaveletTransform()
    CWT.transform(sig, fs=sr, timestamps=sig_time, voices_per_octave=10,
                verbose=False, parallel=False)
    print("CWT Done.")
    X = np.asarray(CWT.amplitude)
    frq = np.asarray(CWT.frequencies)
    del CWT
    return X, frq

def cepstrum(segments, n_fft=2**14, eps=1e-10):
    """Calcula el cepstrum de un segmento de señal.
    
    Args:
        segment (array): Segmento de señal de audio.
        n_fft (int): Tamaño de la FFT. Debe ser suficientemente grande para cubrir el segmento.
        eps (float): Pequeño valor para evitar log(0).
    
    Returns:
        array: Cepstrum del segmento.
    """
    if len(segments.shape) == 2:
        # assert the axis, the bigger axis should be the time axis
        if segments.shape[0] < segments.shape[1]:
            segments = segments.T
        # Aplicar Transformada de Fourier en el eje con mas características
        spectrum = np.fft.fft(segments, n=n_fft, axis=0)

        # Aplicar Logaritmo con estabilización numérica
        log_spectrum = np.log(np.abs(spectrum) + eps)

        # Aplicar Transformada Inversa de Fourier
        cepstrum = np.fft.ifft(log_spectrum, axis=0).real  # Tomamos solo la parte real

        # Devolver el valor absoluto del cepstrum (opcional)
        # the axis with more features should be the cepstrum axis
        if cepstrum.shape[0] > cepstrum.shape[1]:
            cepstrum = cepstrum.T
    else:
        # Caso de un solo segmento
        spectrum = np.fft.fft(segments, n=n_fft)

        # Aplicar Logaritmo con estabilización numérica
        log_spectrum = np.log(np.abs(spectrum) + eps)

        # Aplicar Transformada Inversa de Fourier
        cepstrum = np.fft.ifft(log_spectrum).real
    return np.abs(cepstrum)

def mfcc(segments, sr, n_mfcc=40, n_fft=2**14, n_mels=64):
    # original 2**14
    """Calcula los coeficientes MFCC de un segmento de señal.
    
    Args:
        segment (array): Segmento de señal de audio.
        sr (int): Frecuencia de muestreo de la señal.
        n_mfcc (int): Número de coeficientes MFCC a calcular.
        n_fft (int): Tamaño de la FFT.
        n_mels (int): Número de filtros mel a utilizar.
    
    Returns:
        array: Coeficientes MFCC del segmento.
    """
    

    if len(segments.shape) == 2:
        # assert the axis, the bigger axis should be the time axis
        if segments.shape[0] < segments.shape[1]:
            segments = segments.T
        mfccs = []
        for seg in segments:
            mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=n_mfcc,
                                        n_fft=n_fft, n_mels=n_mels)
                                        #,hop_length=n_fft//4,win_length=n_fft)
            mfcc = np.abs(np.abs(mfcc) / np.max(np.abs(mfcc), axis=0, keepdims=True))
            mfcc = np.clip(mfcc, 0, np.max(mfcc)*0.98)  # asegurar que los valores estén entre 0 y 1
            mfccs.append(mfcc.flatten())
        mfccs = np.array(mfccs)
    else:
        mfcc = librosa.feature.mfcc(y=segments, sr=sr, n_mfcc=n_mfcc,
                                    n_fft=n_fft, n_mels=n_mels)
        mfccs = np.abs(np.abs(mfcc) / np.max(np.abs(mfcc), axis=0, keepdims=True))
        mfccs = np.clip(mfccs, 0, np.max(mfccs)*0.98)  # asegurar que los valores estén entre 0 y 1
        mfccs = mfcc.flatten()
    
    return mfccs