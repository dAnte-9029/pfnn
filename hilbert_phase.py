import numpy as np
from typing import Tuple

try:
    from scipy import signal as sig
except Exception as e:  # pragma: no cover
    sig = None


def compute_phase_hilbert(x: np.ndarray, smooth: bool = True,
                          window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """
    Compute a normalized phase in [0,1) from a 1D signal using Hilbert transform.

    - Optional Savitzky–Golay smoothing helps robustness on noisy traces.
    - No sampling-rate is required; bandpass is omitted for simplicity and generality.

    :param x: 1D numpy array
    :param smooth: whether to apply a light Savitzky–Golay smoothing
    :param window_length: SG window length (odd)
    :param polyorder: SG polynomial order
    :return: phase array in [0,1)
    """
    if sig is None:
        raise ImportError("scipy is required for Hilbert phase computation (scipy.signal)")

    x = np.asarray(x).astype(float)
    if smooth and len(x) >= window_length and window_length % 2 == 1:
        try:
            x = sig.savgol_filter(x, window_length, polyorder)
        except Exception:
            pass
    x = x - np.median(x)
    analytic = sig.hilbert(x)
    phi = np.unwrap(np.angle(analytic))
    phase = (np.mod(phi, 2 * np.pi)) / (2 * np.pi)
    return phase


def add_phase_column(df, source_col: str, out_col: str = 'phase_hilbert', **kwargs) -> Tuple:
    """
    Compute phase from df[source_col] and add as df[out_col]. Returns (df, phase).
    """
    if source_col not in df.columns:
        raise KeyError(f"Column '{source_col}' not found in dataframe")
    phase = compute_phase_hilbert(df[source_col].to_numpy(), **kwargs)
    df[out_col] = phase
    return df, phase

