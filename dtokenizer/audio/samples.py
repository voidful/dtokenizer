"""One physical clip per call, no implicit handling of batched data."""
import math


def read_file(path):
    import soundfile as sf

    return sf.read(path, dtype="float32", always_2d=False)


def mono(samples, rate, target):
    import numpy as np
    from scipy.signal import resample_poly

    if not isinstance(rate, (int, np.integer)) or isinstance(rate, bool) or rate <= 0:
        raise ValueError("Sampling rate must be a positive integer in Hz.")
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    data = np.asarray(samples)
    if data.dtype.kind == "i":
        data = data.astype("float32") / float(-np.iinfo(data.dtype).min)
    elif data.dtype.kind != "f":
        raise ValueError("Use floating-point or signed PCM samples.")
    data = data.astype("float32", copy=False)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Supply a non-empty clip with finite samples.")
    if data.ndim == 2 and min(data.shape) in (1, 2):
        data = data.mean(axis=0 if data.shape[0] <= 2 else 1)
    if data.ndim != 1:
        raise ValueError("Expected one mono or stereo clip.")
    if rate != target:
        common = math.gcd(rate, target)
        data = resample_poly(data, target // common, rate // common)
    if data.size < 400:
        raise ValueError(f"Clip too short. Supply at least 400 samples at {target} Hz.")
    return np.ascontiguousarray(data, dtype="float32")
