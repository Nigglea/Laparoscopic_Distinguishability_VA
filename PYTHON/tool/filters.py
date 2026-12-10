import scipy
from scipy.fftpack import fft, ifft
from scipy.signal import hilbert, butter, filtfilt, lfilter
import numpy as np
import pywt as pywt
from scipy.io import wavfile


def extdinamicas(sig, nivel, tipo):
    """
    :param sig: input data (array or list)
    :param nivel: decomposition level
    :param tipo: wavelet type
    :return: Approximation vector (A) and Detail matrix (D)
    """
    # Validar entrada
    if not isinstance(sig, (list, np.ndarray)):
        raise ValueError("La señal debe ser un array o lista numérica.")
    sig = np.asarray(sig).flatten()  # Asegúrate de que sea un vector unidimensional

    if len(sig) < 2**nivel:
        raise ValueError(f"La longitud de la señal ({len(sig)}) es insuficiente para el nivel de descomposición ({nivel}).")

    if tipo not in pywt.wavelist():
        raise ValueError(f"Wavelet '{tipo}' no es válido. Usa uno de: {pywt.wavelist()}.")

    # Coeficientes wavelet
    coeficientes = pywt.wavedec(sig, tipo, mode='sym', level=nivel)

    # Reconstrucción de señales
    reconstrucciones = [
        pywt.waverec([c if i == j else np.zeros_like(c) for i, c in enumerate(coeficientes)], tipo, mode='sym')
        for j in range(len(coeficientes))
    ]

    A = reconstrucciones[0]  # Componente de aproximación
    D = np.array(reconstrucciones[1:][::-1])  # Matriz de detalles, invertida para mantener orden Matlab

    return A, D

def filtbydwt(x, level, scales):
    """
    :param x: signal or input data
    :param level: wavelet decomposition level
    :param scales: indices of detail levels to sum
    :return: Filtered signal (xf)
    """
    _, D = extdinamicas(x, level, 'db4')

    # Sumar los niveles seleccionados en 'scales'
    xf = D[scales, :].sum(axis=0)

    return xf

def Homomorphic_Envelope_with_Hilbert(input_signal, sampling_frequency,lpf_frequency):
    '''

    :param input_signal:
    :param sampling_frequency:
    :param lpf_frequency:
    :return: homomorphic envelope
    '''

    def hilbert(u):
        '''
        :param u: input data
        :return: hilbert transformoation on data
        '''
        # N : fft length
        N = len(u)
        # take forward Fourier transform, U : DFT of u
        U = fft(u)
        # M : number of elements to zero out
        M = N - N // 2 - 1
        # zero out negative frequency components
        U[N // 2 + 1:] = [0] * M
        # double fft energy except @ DC0
        U[1:N // 2] = 2 * U[1:N // 2]
        # take inverse Fourier transform,  IDFT of H(U)
        v = ifft(U)
        return v

    b, a = butter(1, ((2 * lpf_frequency) / sampling_frequency), btype='lowpass')
    homomorphic_envelope = np.exp(filtfilt(b, a, np.log(np.abs(hilbert(input_signal))), padtype='odd',
                           padlen=3 * (max(len(b), len(a)) - 1)))

    return homomorphic_envelope

    
def linfilt(x,fs):
    #https: // stackoverflow.com / questions / 16936558 / matlab - filter -not -compatible -with-python - lfilter

    #Design a bandpass filter that filters out between 700 to 12000 Hz
    n = 7
    beginFreq = 3000 / (fs/2); # default SciRep 5000
    endFreq = 6000 / (fs/2); # default SciRep 8000

    b, a = butter(n, [beginFreq, endFreq], btype='bandpass')

    '''
    Matlab has filter while scipy has similar function named lfilter
    Matlab's filter operates on the first dimension of the array, 
    while scipy.signal.lfilter by default operates on the the last dimension, so we need mention axis=0 or squeeze data
    '''
    # Filter the signal
    xf = lfilter(b, a, x)
    
    return xf
