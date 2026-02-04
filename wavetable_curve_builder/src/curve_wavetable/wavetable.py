from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .geometry import Curves1D


def curves_to_table(curves: Curves1D, sample_count: int) -> np.ndarray:
    """Flatten the curve polyline and resample it into a single wavetable cycle."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    polyline = np.concatenate(curves.curve_points, axis=0)
    order = np.argsort(polyline[:, 0])
    polyline = polyline[order]

    x = polyline[:, 0]
    y = polyline[:, 1]
    span = np.ptp(x) or 1.0
    x_norm = (x - x.min()) / span
    y_centered = y - y.mean()
    y_norm = y_centered / (np.max(np.abs(y_centered)) or 1.0)

    target = np.linspace(0.0, 1.0, sample_count, endpoint=False)
    table = np.interp(target, x_norm, y_norm)
    return table.astype(np.float32)


def write_wavetable(path: Path | str, sample_rate: int, samples: Iterable[float]) -> Path:
    """Persist the wavetable as a mono 16-bit PCM WAV file."""
    from wave import open as wave_open

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = np.asarray(list(samples), dtype=np.float32)
    if data.size == 0:
        raise ValueError("No samples provided")
    normalized = np.clip(data, -1.0, 1.0)
    pcm = (normalized * 32767).astype(np.int16)

    with wave_open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return path
