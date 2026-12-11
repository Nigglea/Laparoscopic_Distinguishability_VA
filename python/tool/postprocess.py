import numpy as np

def symmetric_padding_signal(signal,length, mode):
    """
    Apply symmetric padding to a 1D signal to both sides.

    Parameters:
    signal (np.ndarray): Input 1D signal.
    length (int): Length of padding to apply.
    mode (str): Padding mode, either "zero", "mean", "edge" or "context" .

    Returns:
    np.ndarray: Padded signal.
    """
    if mode == "zero":
        pad_width = length // 2
        padded_signal = np.pad(signal, (pad_width, pad_width), mode='constant', constant_values=0)
    elif mode == "mean":
        mean_value = np.mean(signal)
        pad_width = length // 2
        padded_signal = np.pad(signal, (pad_width, pad_width), mode='constant', constant_values=mean_value)
    elif mode == "edge":
        pad_width = length // 2
        padded_signal = np.pad(signal, (pad_width, pad_width), mode='edge')
    else:
        raise ValueError("Unsupported padding mode. Use 'zero', 'mean', or 'edge'.")
    return padded_signal
