from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from cognitive_network.model import EnhancedPhysicsRSSNet
from cognitive_network.normalization import denormalize_rss, normalize_rss

from .weights import load_tensors

try:  # Optional dependency; fall back to custom interpolation when unavailable.
    from scipy.interpolate import griddata  # type: ignore
    from scipy.spatial import QhullError
except Exception:  # pragma: no cover - SciPy not installed
    griddata = None


@dataclass
class QueuedRequest:
    env_id: int
    positions: np.ndarray
    rss_values: np.ndarray
    obstacle_mask: np.ndarray
    grid_shape: Tuple[int, int]


@dataclass
class PredictionResult:
    prediction: np.ndarray  # shape: (4, H, W) in dBm
    embedding: torch.Tensor


class CognitiveMapInferencer:
    """Wrapper around the trained cognitive network for batch inference.

    This module hides the details of preparing network inputs from sparse RSS
    measurements and merges multiple environment requests into a single forward
    pass to maximise utilisation of the cognitive model.
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cpu",
        fp16: bool = False,
        max_batch_size: int = 8,
        input_channels: Optional[int] = None,
        output_channels: Optional[int] = None,
        features: Optional[Tuple[int, ...]] = None,
        use_distance_aware: bool = True,
        use_obstacle_input: bool = True,
        use_sampling_mask_input: bool = True,
        use_interpolated_rssi_input: bool = True,
        interpolation: str = "idw",
    ) -> None:
        self.device = torch.device(device)
        if interpolation not in {"idw", "linear"}:
            raise ValueError(f"Unknown interpolation mode {interpolation!r}")
        if interpolation == "linear" and griddata is None:
            raise RuntimeError("SciPy is required for linear interpolation")
        self.interpolation = interpolation
        self.fp16 = fp16 and self.device.type == "cuda"
        self.max_batch_size = max_batch_size
        self.queue: List[QueuedRequest] = []
        self.use_distance_aware = bool(use_distance_aware)
        self.use_obstacle_input = bool(use_obstacle_input)
        self.use_sampling_mask_input = bool(use_sampling_mask_input)
        self.use_interpolated_rssi_input = bool(use_interpolated_rssi_input)

        self.normalize_fn = normalize_rss
        self.denormalize_fn = denormalize_rss

        model_kwargs: Dict[str, object] = {}
        if input_channels is not None:
            model_kwargs["in_channels"] = input_channels
        if output_channels is not None:
            model_kwargs["out_channels"] = output_channels
        if features is not None:
            model_kwargs["features"] = features

        self.model = EnhancedPhysicsRSSNet(**model_kwargs)
        for module in self.model.modules():
            if hasattr(module, "use_distance_aware"):
                module.use_distance_aware = self.use_distance_aware
        self.model.eval()
        self.model.load_state_dict(load_tensors(Path(model_path), self.device))
        self.model.to(self.device)
        for param in self.model.parameters():
            param.requires_grad_(False)

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def schedule_prediction(
        self,
        env_id: int,
        *,
        positions: np.ndarray,
        rss_values: np.ndarray,
        obstacle_mask: np.ndarray,
    ) -> None:
        """Append a prediction request to the internal queue."""

        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions must have shape (N, 2)")
        if rss_values.ndim != 2 or rss_values.shape[1] != 4:
            raise ValueError("rss_values must have shape (N, 4)")
        if obstacle_mask.ndim != 2:
            raise ValueError("obstacle_mask must be 2-D")

        grid_shape = (int(obstacle_mask.shape[0]), int(obstacle_mask.shape[1]))
        request = QueuedRequest(
            env_id=env_id,
            positions=positions.astype(np.int32, copy=False),
            rss_values=rss_values.astype(np.float32, copy=False),
            obstacle_mask=obstacle_mask.astype(np.float32, copy=False),
            grid_shape=grid_shape,
        )
        self.queue.append(request)

    def infer_queued(self) -> Dict[int, PredictionResult]:
        """Execute batched inference for all queued requests."""

        results: Dict[int, PredictionResult] = {}
        if not self.queue:
            return results

        with torch.no_grad():
            while self.queue:
                batch = self.queue[: self.max_batch_size]
                del self.queue[: self.max_batch_size]

                inputs = self._build_input_batch(batch)
                if inputs is None:
                    continue

                if self.fp16:
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        preds, embeddings = self.model(inputs, return_embedding=True)
                else:
                    preds, embeddings = self.model(inputs, return_embedding=True)

                preds = preds.cpu().float().numpy()

                for sample, pred, embedding in zip(batch, preds, embeddings.cpu().float(), strict=True):
                    results[sample.env_id] = PredictionResult(self.denormalize_fn(pred), embedding)
        return results

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def _build_input_batch(self, batch: Iterable[QueuedRequest]) -> Optional[torch.Tensor]:
        tensors: List[torch.Tensor] = []
        for request in batch:
            tensor = self._build_single_input(request)
            if tensor is not None:
                tensors.append(tensor)
        if not tensors:
            return None
        stacked = torch.stack(tensors, dim=0)
        return stacked.to(self.device, non_blocking=True)

    def _build_single_input(self, request: QueuedRequest) -> Optional[torch.Tensor]:
        height, width = request.grid_shape
        if height <= 0 or width <= 0:
            return None

        input_map = np.zeros((4, height, width), dtype=np.float32)
        mask_map = np.zeros((1, height, width), dtype=np.float32)

        norm_rss = self.normalize_fn(request.rss_values)
        for (x, y), rss in zip(request.positions, norm_rss):
            if 0 <= x < width and 0 <= y < height:
                input_map[:, y, x] = rss
                mask_map[:, y, x] = 1.0

        interpolated_map = self._simple_interpolation(input_map, mask_map)
        if not self.use_interpolated_rssi_input:
            interpolated_map = np.zeros_like(interpolated_map)
        obstacle_channel = np.expand_dims(request.obstacle_mask, axis=0)
        if not self.use_obstacle_input:
            obstacle_channel = np.zeros_like(obstacle_channel)
        if not self.use_sampling_mask_input:
            mask_map = np.zeros_like(mask_map)
        stacked = np.concatenate((input_map, interpolated_map, mask_map, obstacle_channel), axis=0)
        tensor = torch.from_numpy(stacked)
        return tensor

    def _simple_interpolation(self, input_map: np.ndarray, mask_map: np.ndarray) -> np.ndarray:
        """Interpolate sparse RSS samples to dense maps, mirroring dataset preprocessing."""

        known_indices = np.argwhere(mask_map[0] > 0.0)
        fill_value = float(self.normalize_fn(np.array([-85.0], dtype=np.float32))[0])
        if known_indices.size == 0:
            return np.full_like(input_map, fill_value, dtype=np.float32)

        positions = known_indices[:, [1, 0]].astype(np.float32)  # (x, y)
        channels = input_map.shape[0]
        samples = known_indices.shape[0]
        values = np.empty((samples, channels), dtype=np.float32)
        ys, xs = known_indices[:, 0], known_indices[:, 1]
        for channel in range(channels):
            values[:, channel] = input_map[channel, ys, xs]

        return self._interpolate_channels(positions, values, input_map.shape[1:], fill_value)

    def _interpolate_channels(
        self,
        positions: np.ndarray,
        values: np.ndarray,
        map_shape: Tuple[int, int],
        fill_value: float,
    ) -> np.ndarray:
        if self.interpolation == "idw" or len(positions) < 3:
            return self._idw_all_channels(positions, values, map_shape, fill_value)
        height, width = map_shape
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )

        try:
            linear = griddata(positions, values, (grid_x, grid_y), method="linear")
        except QhullError:
            linear = None
        if linear is None or np.isnan(linear).any():
            nearest = griddata(positions, values, (grid_x, grid_y), method="nearest", fill_value=fill_value)
            linear = nearest if linear is None else np.where(np.isnan(linear), nearest, linear)
        return linear.transpose(2, 0, 1).astype(np.float32)

    @staticmethod
    def _idw_all_channels(positions, values, shape, fill_value):
        if len(positions) == 0:
            return np.full((values.shape[1], *shape), fill_value, dtype=np.float32)
        if len(positions) == 1:
            return np.broadcast_to(values[0, :, None, None], (values.shape[1], *shape)).copy()
        grid_y, grid_x = np.indices(shape, dtype=np.float32)
        coords = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)
        diff = coords[:, None, :] - positions[None, :, :]
        distance = np.linalg.norm(diff, axis=2)
        close = distance < 1e-6
        exact = close.any(axis=1)
        inverse = 1.0 / np.maximum(distance, 1e-6)
        weights = inverse / inverse.sum(axis=1, keepdims=True)
        # Reuse distances but preserve the historical per-channel reduction.
        estimates = np.stack([weights @ channel for channel in values.T])
        estimates[:, exact] = values[close[exact].argmax(axis=1)].T
        return estimates.reshape(values.shape[1], *shape)
