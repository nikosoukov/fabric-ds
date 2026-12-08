"""Population stability index (PSI) against a stored reference, and the warn / fail mapping."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def psi_edges(reference, bins: int = 10) -> list[float]:
    """Inner quantile edges of the reference scores (bins - 1 values). Store these with the model version."""
    inner = np.linspace(0, 1, bins + 1)[1:-1]
    return [float(v) for v in np.unique(np.quantile(np.asarray(reference, dtype=float), inner))]


def psi_from_edges(edges: Sequence[float], actual) -> float:
    """PSI of `actual` against a reference described only by its quantile edges.

    Each reference bin holds an equal share of the reference by construction, so the expected share is
    1 / (number of bins). Empty bins get a small floor so the logarithm stays finite.
    """
    cuts = np.concatenate([[-np.inf], np.asarray(edges, dtype=float), [np.inf]])
    counts = np.histogram(np.asarray(actual, dtype=float), bins=cuts)[0]
    floor = 1e-6
    actual_share = np.clip(counts / counts.sum(), floor, None)
    expected_share = np.full(len(counts), 1.0 / len(counts))
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def drift_status(psi: float, warn: float = 0.10, fail: float = 0.25) -> str:
    """Map a PSI value to "ok", "warn" or "fail"."""
    if psi >= fail:
        return "fail"
    if psi >= warn:
        return "warn"
    return "ok"
