import librosa as lib
import os
import numpy as np
import pandas as pd


def read_signal(file_path) -> tuple:
    """Reads an audio file and returns the signal and sample rate."""

    signal, sr = lib.load(file_path, sr=None)
    signal -= np.mean(signal)  # centrar
    return signal, sr


def read_segment(file_path, start_time, end_time) -> tuple:
    """Reads a segment of an audio file from start_time to end_time (in seconds)."""

    signal, sr = lib.load(file_path, sr=None,
                          offset=start_time, duration=end_time - start_time)
    signal -= np.mean(signal)  # centrar
    return signal, sr


def read_metadata(csv_path, from_app) -> pd.DataFrame:
    """Reads metadata from a CSV file and returns it as a pandas DataFrame."""

    df = pd.read_csv(csv_path)
    if from_app:
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_csv(csv_path, header=0, index_col=None, engine="pyarrow")
        try:
            df["labels"] = [str(label).replace("['", "").replace("']","") for label in df["labels"]]
        except KeyError:
            df["label"] = [str(label).replace("['", "").replace("']","") for label in df["label"]]
        if "channel" in df.columns:
            df.drop(columns=["channel"], inplace=True)
    return df
