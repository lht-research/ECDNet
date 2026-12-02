from __future__ import annotations

import numpy as np
import torch


RSS_MIN = -95.0
RSS_MAX = -10.0
RSS_RANGE = RSS_MAX - RSS_MIN


def normalize_rss(values: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Linearly map RSS values from ``[-95, -10]`` dBm into ``[0, 1]``."""

    return (values - RSS_MIN) / RSS_RANGE


def denormalize_rss(values: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Inverse mapping of :func:`normalize_rss`."""

    return values * RSS_RANGE + RSS_MIN
