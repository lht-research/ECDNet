from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduction = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduction),
            nn.ReLU(inplace=True),
            nn.Linear(reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ConvBranch(nn.Module):
    def __init__(self, in_channels: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=0)
        self.se1 = SEBlock(32)
        self.se2 = SEBlock(64)
        reduced_size = patch_size - 2
        self.fc = nn.Linear(64 * reduced_size * reduced_size, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = self.se1(x)
        x = F.relu(self.conv2(x))
        x = self.se2(x)
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc(x))
        return x


@dataclass
class ModelConfig:
    patch_sizes: Sequence[int] = (5, 9, 13)
    input_channels: int = 9
    aux_dim: int = 14  # budget, measurement count, coverage, heading, position, local gradient, collision, last action
    hidden_dim: int = 256
    use_gru: bool = True
    gru_hidden: int = 128
    action_dim: int = 4


class MultiScaleActorCritic(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.branches = nn.ModuleDict({
            f"patch_{size}": ConvBranch(cfg.input_channels, size) for size in cfg.patch_sizes
        })
        fusion_dim = 128 * len(cfg.patch_sizes) + cfg.aux_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
        )

        if cfg.use_gru:
            self.rnn = nn.GRU(cfg.hidden_dim, cfg.gru_hidden)
            core_dim = cfg.gru_hidden
        else:
            self.rnn = None
            core_dim = cfg.hidden_dim

        self.policy_head = nn.Linear(core_dim, cfg.action_dim)
        self.value_head = nn.Linear(core_dim, 1)

    def init_hidden(self, batch_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
        if not self.cfg.use_gru:
            raise RuntimeError("GRU is disabled; no hidden state available")
        device = device or next(self.parameters()).device
        return torch.zeros(1, batch_size, self.cfg.gru_hidden, device=device)

    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        hidden_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        branch_outputs = []
        for size in self.cfg.patch_sizes:
            key = f"patch_{size}"
            if key not in observations:
                raise KeyError(f"Missing observation key: {key}")
            branch_outputs.append(self.branches[key](observations[key]))

        aux = observations.get("aux")
        if aux is None:
            raise KeyError("Missing auxiliary feature vector 'aux'")
        if aux.dim() == 1:
            aux = aux.unsqueeze(0)
        fusion_input = torch.cat(branch_outputs + [aux], dim=-1)
        x = self.fusion(fusion_input)

        if self.cfg.use_gru:
            assert self.rnn is not None
            if x.dim() == 2:
                x = x.unsqueeze(0)
            gru_out, next_hidden = self.rnn(x, hidden_state)
            core = gru_out[-1]
        else:
            core = x
            next_hidden = None

        logits = self.policy_head(core)
        value = self.value_head(core).squeeze(-1)
        return logits, value, next_hidden
