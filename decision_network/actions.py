"""Grid action constraints for sensor-only inference."""
from dataclasses import dataclass
from typing import Sequence

import numpy as np

Cell = tuple[int, int]
ORIENTATIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
RELATIVE_ACTIONS = (0, -1, 1)


@dataclass(frozen=True)
class Move:
    position: Cell
    heading: int
    measure: bool = True
    recovery: bool = False


def legal_moves(
    position: Cell,
    heading: int,
    obstacle_map: np.ndarray,
    measurements: Sequence[Cell],
    window: int,
    threshold: float,
) -> tuple[Move | None, ...]:
    """Mask blocked and overvisited destinations. Action 3 can reorient in place."""
    if obstacle_map.ndim != 2 or window < 0 or not 0 <= threshold <= 1:
        raise ValueError("invalid grid or revisit mask settings")
    height, width = obstacle_map.shape
    if not (0 <= position[0] < width and 0 <= position[1] < height):
        raise ValueError("pose outside grid")
    if not obstacle_map[position[1], position[0]] < 0.5:
        raise ValueError("pose occupies a blocked cell")
    heading %= len(ORIENTATIONS)
    # The admissibility check includes the proposed new read in the
    # post-action window, rather than allowing one visit past the limit.
    recent = measurements[-(window - 1):] if window > 1 and len(measurements) + 1 >= window else ()

    def allows_measurement(cell: Cell) -> bool:
        count = sum(p == cell for p in recent)
        return count == 0 or (count + 1) / window <= threshold

    def translating_move(direction: int) -> Move | None:
        direction %= len(ORIENTATIONS)
        dx, dy = ORIENTATIONS[direction]
        x, y = position[0] + dx, position[1] + dy
        if 0 <= x < width and 0 <= y < height:
            if obstacle_map[y, x] < 0.5 and allows_measurement((x, y)):
                return Move((x, y), direction)
        return None

    movement = tuple(translating_move(heading + turn) for turn in RELATIVE_ACTIONS)
    hold_allowed = allows_measurement(position)
    hold = Move(position, heading) if hold_allowed else None
    if not any(movement):
        # Left/right actions turn AND move. Rotate without translating when
        # the current forward cone contains no legal destination.
        for turn in (2, -2, 3, -3, 4):
            target = translating_move(heading + turn)
            if target is not None:
                hold = Move(position, target.heading, measure=hold_allowed, recovery=True)
                break
        if hold is None:
            hold = Move(position, heading, measure=False, recovery=True)
    return (*movement, hold)


def cyclic_action(legal: Sequence[bool], cursor: int) -> tuple[int, int]:
    """Cycle action IDs in order while skipping currently masked options."""
    for offset in range(len(legal)):
        action = (cursor + offset) % len(legal)
        if legal[action]:
            return action, (action + 1) % len(legal)
    raise ValueError("No legal action")
