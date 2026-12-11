"""Synthetic test signals."""

import numpy as np
from scipy.signal import butter, sosfilt


def speech_like(sr, dur, noise=0.01, seed=0):
    """Band-limited noise bursts modulated at 4 Hz with pauses, plus noise."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur)
    x = np.zeros(n)
    sos = butter(4, [200 / (sr / 2), min(3800 / (sr / 2), 0.99)], btype="band", output="sos")
    pos = 0.3
    while pos < dur - 0.5:
        length = rng.uniform(0.6, 1.5)
        s, e = int(pos * sr), min(n, int((pos + length) * sr))
        burst = sosfilt(sos, rng.standard_normal(e - s))
        x[s:e] = 0.3 * burst * 0.5 * (1 + np.sin(2 * np.pi * 4 * np.arange(e - s) / sr))
        pos += length + rng.uniform(0.3, 0.8)
    return x + noise * rng.standard_normal(n)
