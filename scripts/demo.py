"""Verify fixed-sampling and autonomous reconstruction on the release demo scenes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decision_network.cognitive_inference import CognitiveMapInferencer
from decision_network.local_observation import LocalObservationBuilder
from decision_network.model import ModelConfig
from decision_network.sensor_policy import SensorFrame, SensorPolicy
from decision_network.stage2_refiner import Stage2Refiner, Stage2RefinerConfig
from decision_network.weights import sha256_file, verify_weights

READINGS = (41,)
TOLERANCE_DB = 1e-2
CLOSED_LOOP_TOLERANCE_DB = 0.050
NAVIGATION_SEED = 271828


def spiral(height: int, width: int, max_points: int = 200) -> np.ndarray:
    """The non-revisiting Table II spiral in (x, y) order."""
    span = max(1, int(np.sqrt(height * width / max_points)))
    heading = turns = walked = 0
    run = span
    x, y = width // 2, height // 2
    points = [(x, y)]
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    while len(points) < max_points:
        dx, dy = directions[heading]
        x, y = x + dx, y + dy
        if 0 <= x < width and 0 <= y < height:
            points.append((x, y))
        walked += 1
        if walked >= run:
            walked = 0
            heading = (heading + 1) % 4
            turns += 1
            if turns % 2 == 0:
                run += span
        if x < -width or x > 2 * width or y < -height or y > 2 * height:
            raise ValueError("Cannot reach the requested number of unique points")
    if len(set(points)) != max_points:
        raise ValueError("Spiral revisits a cell")
    return np.asarray(points, dtype=np.int32)


def load_scenes(directory: Path) -> dict:
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    if len(manifest) != 12:
        raise ValueError("Expected 12 demo scenes")
    scenes = {}
    for name, digest in sorted(manifest.items()):
        path = directory / name
        if sha256_file(path) != digest:
            raise ValueError(f"Scene checksum mismatch for {name}")
        with np.load(path, allow_pickle=False) as data:
            truth = np.asarray(data["full_map"], dtype=np.float32)
            obstacle = np.asarray(data["obstacle_mask"], dtype=np.float32)
        if truth.shape != (4, 64, 64) or obstacle.shape != (64, 64):
            raise ValueError(f"Unexpected map dimensions for {name}")
        scenes[name] = truth, obstacle
    return scenes


def rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - truth) ** 2)))


def fixed_sampling(scenes, cognition):
    names = list(scenes)
    # Keep the fixed-sampling batch sizes used for the reference measurements.
    batch = names + names[:16 - len(names)]
    positions = spiral(64, 64)
    results = {name: {} for name in names}
    maps = {name: {} for name in names}
    for count in READINGS:
        xy = positions[:count]
        x, y = xy.T
        for index, name in enumerate(batch):
            truth, obstacle = scenes[name]
            values = truth[:, y, x].T
            cognition.schedule_prediction(index, positions=xy, rss_values=values, obstacle_mask=obstacle)
        cognition_maps = cognition.infer_queued()
        for index, name in enumerate(names):
            truth, _ = scenes[name]
            predictions = {"ecdnet": cognition_maps[index].prediction}
            results[name][str(count)] = {
                method: {
                    "aggregate_db": rmse(predicted, truth),
                    "by_band_db": np.sqrt(np.mean((predicted - truth) ** 2, axis=(1, 2))).tolist(),
                }
                for method, predicted in predictions.items()
            }
            maps[name][count] = predictions
    return results, maps


def start_pose(name, obstacle):
    case = Path(name).with_suffix("").as_posix()
    key = hashlib.sha256(f"{NAVIGATION_SEED}/{case}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
    free_cells = np.argwhere(obstacle < .5)
    if not len(free_cells):
        raise ValueError(f"No free cell in {name}")
    y, x = free_cells[int(rng.integers(len(free_cells)))]
    return (int(x), int(y)), int(rng.integers(8))


def closed_loop(policy, name, truth, obstacle, budget):
    position, heading = start_pose(name, obstacle)
    cells = [position]
    values = [truth[:, position[1], position[0]]]
    errors = []
    last_action = -1
    for step in range(budget + 1):
        frame = SensorFrame(position, heading, obstacle, tuple(cells), np.asarray(values), step, last_action)
        decision = policy.decide(frame)
        errors.append(rmse(decision.prediction, truth))
        if step == budget:
            if decision.move is not None:
                raise RuntimeError(f"Navigation continued past its budget in {name}")
            break
        if decision.move is None or decision.action is None:
            raise RuntimeError(f"Navigation stopped early in {name}, action {step}")
        move = decision.move
        position, heading, last_action = move.position, move.heading, decision.action
        if move.measure:
            cells.append(position)
            values.append(truth[:, position[1], position[0]])
    return {"minimum": min(errors), "final": errors[-1]}, decision.prediction


def save_maps(directory: Path, name, truth, fixed_maps, final_map):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = {"Ground truth": truth}
    for count, maps in fixed_maps.items():
        columns[f"ECDNet ({count})"] = maps["ecdnet"]
    columns["ECDNet (final)"] = final_map
    fig, axes = plt.subplots(4, len(columns), figsize=(6, 8), layout="constrained")
    for col, (title, field) in enumerate(columns.items()):
        axes[0, col].set_title(title)
        for band, label in enumerate(("2.4", "3.5", "5.2", "5.8")):
            axis = axes[band, col]
            image = axis.imshow(field[band], vmin=-85, vmax=-25, cmap="viridis")
            axis.set_xticks([])
            axis.set_yticks([])
            if col == 0:
                axis.set_ylabel(f"{label} GHz")
    fig.colorbar(image, ax=axes, label="RSSI (dBm)", shrink=0.8)
    path = directory / Path(name).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-maps", type=Path, nargs="?", const=Path("demo_maps"))
    args = parser.parse_args()
    weight_dir = ROOT / "weights"
    verify_weights(weight_dir)
    scenes = load_scenes(ROOT / "data/demo")
    reference = json.loads((ROOT / "reference/demo_reference.json").read_text())
    if reference.keys() != scenes.keys():
        raise ValueError("Reference scene names do not match the demo manifest")

    config = yaml.safe_load((ROOT / "configs/inference.yaml").read_text())
    interpolation = config["cognitive"]["interpolation"]
    environment = config["environment"]
    model = ModelConfig(**config["model"])
    device = torch.device(args.device)
    cognition = CognitiveMapInferencer(str(weight_dir / "cognition.pt"), device=str(device),
                                      interpolation=interpolation)
    refiner = Stage2Refiner(model, Stage2RefinerConfig(weight_dir / "stage1.pt", interpolation=interpolation),
                           device).to(device).eval()
    refiner.load_refinement(weight_dir / "stage2.pt")
    budget = environment["max_steps"]
    policy = SensorPolicy(cognition, refiner, LocalObservationBuilder(model.patch_sizes),
                          budget=budget, window=environment["mask_window"],
                          threshold=environment["mask_threshold"], coverage_target=environment["coverage_target"])
    fixed, maps = fixed_sampling(scenes, cognition)

    largest_difference = 0.0
    print("Bands in GHz: 2.4, 3.5, 5.2, 5.8", flush=True)
    for name, (truth, obstacle) in scenes.items():
        case_ref = reference[name]
        checks = {
            f"spiral/{count}/{method}": (score["aggregate_db"], case_ref["spiral_db"][count][method])
            for count, methods in fixed[name].items()
            for method, score in methods.items()
        }
        # Stop at the first scene with a failed reference comparison.
        if all(np.isfinite(actual) and abs(actual - expected) <= TOLERANCE_DB for actual, expected in checks.values()):
            closed, final_map = closed_loop(policy, name, truth, obstacle, budget)
            checks.update({f"closed_loop/{metric}": (value, case_ref["closed_loop_db"][metric])
                           for metric, value in closed.items()})
        else:
            closed = {}
        deltas = {metric: abs(actual - expected) for metric, (actual, expected) in checks.items()}
        failures = {
            metric: {"actual_db": checks[metric][0], "reference_db": checks[metric][1], "difference_db": delta}
            for metric, delta in deltas.items()
            if not np.isfinite(delta)
            or delta > (CLOSED_LOOP_TOLERANCE_DB if metric.startswith("closed_loop/") else TOLERANCE_DB)
        }
        largest_difference = max(largest_difference, *deltas.values())
        status = "FAIL" if failures else "PASS"
        print(f"{status} {name} " + json.dumps({"spiral": fixed[name], "closed_loop_db": closed,
                                                "max_difference_db": max(deltas.values())}), flush=True)
        if failures:
            print(json.dumps(failures, indent=2), flush=True)
            return 1
        if args.save_maps:
            save_maps(args.save_maps, name, truth, maps[name], final_map)
    print(f"PASS {len(scenes)}/{len(scenes)} scenes, maximum reference difference {largest_difference:.8g} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
