"""Load and check ECDNet release tensors."""
import hashlib
import json
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tensors(path: Path, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict) or not state or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise ValueError(f"Expected a tensor state dictionary in {path.name}")
    return state


def verify_weights(directory: Path) -> None:
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    for name, info in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != info["size_bytes"] or sha256_file(path) != info["sha256"]:
            raise ValueError(f"Weight checksum mismatch for {name}")
