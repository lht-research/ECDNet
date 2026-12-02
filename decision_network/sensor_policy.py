"""Sensor-only action selection for the paper's closed-loop policy."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from .actions import Cell, Move, legal_moves
from .cognitive_inference import CognitiveMapInferencer
from .local_observation import LocalObservationBuilder, ObservationInput
from .stage2_refiner import Stage2Refiner


@dataclass(frozen=True)
class SensorFrame:
    position: Cell
    heading: int
    obstacle_map: np.ndarray
    measured_cells: tuple[Cell, ...]
    measured_rssi: np.ndarray
    actions_taken: int
    last_action: int = -1


@dataclass(frozen=True)
class Decision:
    prediction: np.ndarray
    coverage: float
    action: int | None
    move: Move | None


class SensorPolicy:
    """Execute one step from measured RSSI, odometry and the available obstacle map."""

    def __init__(self, cognition: CognitiveMapInferencer, refiner: Stage2Refiner,
                 observation_builder: LocalObservationBuilder, *, budget: int,
                 window: int, threshold: float, coverage_target: float | None = None):
        if budget <= 0 or (coverage_target is not None and not 0 < coverage_target <= 1):
            raise ValueError("Invalid budget or coverage target")
        self.cognition = cognition
        self.refiner = refiner.eval()
        self.observation_builder = observation_builder
        self.budget = budget
        self.window = window
        self.threshold = threshold
        self.coverage_target = coverage_target

    def decide(self, frame: SensorFrame) -> Decision:
        obstacle = np.asarray(frame.obstacle_map, dtype=np.float32)
        coords = np.asarray(frame.measured_cells, dtype=np.int32)
        values = np.asarray(frame.measured_rssi, dtype=np.float32)
        if obstacle.ndim != 2 or not np.isfinite(obstacle).all():
            raise ValueError("Expected a finite 2-D obstacle map")
        if not 1 <= len(coords) <= self.budget or coords.shape != (len(coords), 2):
            raise ValueError("A valid, budgeted history including the initial measurement is required")
        if values.shape != (len(coords), 4) or not np.isfinite(values).all():
            raise ValueError("Expected four finite RSSI values per observed cell")
        if not 0 <= frame.actions_taken <= self.budget or len(coords) > frame.actions_taken + 1:
            raise ValueError("Measurement history and step count are inconsistent")

        h, w = obstacle.shape
        if ((coords < 0) | (coords >= np.array((w, h)))).any():
            raise ValueError("Measurement coordinates outside grid")
        if (obstacle[coords[:, 1], coords[:, 0]] >= 0.5).any():
            raise ValueError("Measurement history intersects obstacles")
        coverage = len(set(frame.measured_cells)) / max(1, int(np.count_nonzero(obstacle < 0.5)))
        self.cognition.schedule_prediction(0, positions=coords, rss_values=values, obstacle_mask=obstacle)
        result = self.cognition.infer_queued()[0]
        if frame.actions_taken >= self.budget or (
            self.coverage_target is not None and coverage >= self.coverage_target
        ):
            return Decision(result.prediction, coverage, None, None)

        moves = legal_moves(frame.position, frame.heading, obstacle, frame.measured_cells,
                            self.window, self.threshold)
        rss_cache = np.zeros_like(result.prediction)
        for (x, y), rss in zip(coords, values, strict=True):
            rss_cache[:, y, x] = rss
        observation = self.observation_builder.build(ObservationInput(
            position=frame.position, orientation=frame.heading,
            step_count=frame.actions_taken, max_steps=self.budget,
            measurement_count=len(coords), coverage=coverage, pred_map=result.prediction,
            rss_cache=rss_cache, obstacle_mask=obstacle, last_action=frame.last_action,
            collision_count=0,
        ))
        observation["action_mask"] = torch.tensor([m is not None for m in moves])
        device = self.refiner.device
        with torch.inference_mode():
            embedding = result.embedding.unsqueeze(0).to(device) if self.refiner.use_semantic_bridge else None
            logits, _, _ = self.refiner({k:v.unsqueeze(0).to(device) for k,v in observation.items()}, embedding)
        action = int(logits.argmax(dim=-1).item())
        move = moves[action]
        assert move is not None
        if frame.actions_taken + 1 == self.budget:
            move = replace(move, measure=False)
        return Decision(result.prediction, coverage, action, move)
