from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import torch

from cognitive_network.normalization import normalize_rss


@dataclass
class ObservationInput:
    position: Tuple[int, int]
    orientation: int
    step_count: int
    max_steps: int
    measurement_count: int
    coverage: float
    pred_map: np.ndarray       # shape (4, H, W) in dBm
    rss_cache: np.ndarray      # shape (4, H, W) in dBm (0 if unseen)
    obstacle_mask: np.ndarray  # shape (H, W)
    last_action: int
    collision_count: int


class LocalObservationBuilder:
    """Construct multi-scale observations centred on the agent."""

    def __init__(
        self,
        patch_sizes: Sequence[int] = (5, 9, 13),
        *,
        use_obstacle_input: bool = True,
    ) -> None:
        self.patch_sizes = tuple(sorted(patch_sizes))
        self.use_obstacle_input = bool(use_obstacle_input)
        if len(self.patch_sizes) < 1:
            raise ValueError("patch_sizes must contain at least one element")

    def build(self, data: ObservationInput) -> Dict[str, torch.Tensor]:
        obstacle = data.obstacle_mask.astype(np.float32, copy=False)
        if not self.use_obstacle_input:
            obstacle = np.zeros_like(obstacle)
        pred_norm = np.nan_to_num(
            normalize_rss(data.pred_map.astype(np.float32, copy=False)),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        rss_norm = np.nan_to_num(
            normalize_rss(data.rss_cache.astype(np.float32, copy=False)),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )

        patches: Dict[str, torch.Tensor] = {}
        for size in self.patch_sizes:
            obstacle_patch = self._extract_patch2d(obstacle, data.position, size, fill_value=1.0)
            obstacle_patch = obstacle_patch[None, ...]  # add channel dim

            pred_patch = self._extract_patch3d(pred_norm, data.position, size, fill_value=0.0)
            rss_patch = self._extract_patch3d(rss_norm, data.position, size, fill_value=0.0)

            stacked = np.concatenate((obstacle_patch, pred_patch, rss_patch), axis=0)
            key = f"patch_{size}"
            patches[key] = torch.from_numpy(stacked.astype(np.float32, copy=False))

        patches["aux"] = torch.from_numpy(self._build_aux(data)).float()
        return patches

    # ------------------------------------------------------------------
    def _extract_patch3d(
        self,
        array: np.ndarray,
        centre: Tuple[int, int],
        size: int,
        *,
        fill_value: float,
    ) -> np.ndarray:
        if array.ndim != 3:
            raise ValueError("array must have shape (C, H, W)")
        channels, height, width = array.shape
        result = np.full((channels, size, size), fill_value, dtype=np.float32)
        radius = size // 2
        cx, cy = centre

        x0 = cx - radius
        y0 = cy - radius
        x1 = cx + radius
        y1 = cy + radius

        src_x0 = max(x0, 0)
        src_y0 = max(y0, 0)
        src_x1 = min(x1, width - 1)
        src_y1 = min(y1, height - 1)

        if src_x0 > src_x1 or src_y0 > src_y1:
            return result

        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0) + 1
        dst_y1 = dst_y0 + (src_y1 - src_y0) + 1

        result[:, dst_y0:dst_y1, dst_x0:dst_x1] = array[:, src_y0 : src_y1 + 1, src_x0 : src_x1 + 1]
        return result

    def _extract_patch2d(
        self,
        array: np.ndarray,
        centre: Tuple[int, int],
        size: int,
        *,
        fill_value: float,
    ) -> np.ndarray:
        if array.ndim != 2:
            raise ValueError("array must have shape (H, W)")
        height, width = array.shape
        result = np.full((size, size), fill_value, dtype=np.float32)
        radius = size // 2
        cx, cy = centre

        x0 = cx - radius
        y0 = cy - radius
        x1 = cx + radius
        y1 = cy + radius

        src_x0 = max(x0, 0)
        src_y0 = max(y0, 0)
        src_x1 = min(x1, width - 1)
        src_y1 = min(y1, height - 1)

        if src_x0 > src_x1 or src_y0 > src_y1:
            return result

        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0) + 1
        dst_y1 = dst_y0 + (src_y1 - src_y0) + 1

        result[dst_y0:dst_y1, dst_x0:dst_x1] = array[src_y0 : src_y1 + 1, src_x0 : src_x1 + 1]
        return result

    def _build_aux(self, data: ObservationInput) -> np.ndarray:
        max_steps = max(data.max_steps, 1)
        step_ratio = np.clip(data.step_count / max_steps, 0.0, 1.0)

        theta = (data.orientation % 8) * (math.pi / 4.0)
        heading = (math.cos(theta), math.sin(theta))

        x, y = data.position
        _, height, width = data.pred_map.shape
        local = data.pred_map[:, max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        gradient_x = float((local[:, :, -1] - local[:, :, 0]).mean()) / 60.0
        gradient_y = float((local[:, -1, :] - local[:, 0, :]).mean()) / 60.0

        last_action_one_hot = np.zeros(4, dtype=np.float32)
        if 0 <= data.last_action < 4:
            last_action_one_hot[data.last_action] = 1.0

        aux = np.array(
            [
                step_ratio,
                np.clip(data.measurement_count / max_steps, 0.0, 1.0),
                data.coverage,
                heading[0],
                heading[1],
                x / max(width - 1, 1),
                y / max(height - 1, 1),
                gradient_x,
                gradient_y,
                float(data.collision_count),
            ],
            dtype=np.float32,
        )
        aux = np.concatenate((aux, last_action_one_hot), axis=0)
        return np.nan_to_num(aux, nan=0.0, posinf=100.0, neginf=-100.0)


OBSERVATION_SCHEMA = "ecdnet_observable_v2"
REPLACED_AUX_COLUMNS = (1, 2, 5, 6, 7, 8)
