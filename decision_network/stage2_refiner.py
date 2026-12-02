from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn

from .model import ModelConfig, MultiScaleActorCritic
from .weights import load_tensors


@dataclass(frozen=True)
class Stage2RefinerConfig:
    stage1_policy_path: Path
    embedding_dim: int = 1024
    interpolation: str = "idw"
    action_dim: int = 4
    stage_branch_dim: int = 64
    encoder_branch_dim: int = 64
    fusion_dim: int = 64
    delta_scale: float = 1.0
    use_semantic_bridge: bool = True
    use_stage2_delta: bool = True


class FrozenStage1Policy(nn.Module):
    """Wrapper for the trained stage-1 policy (frozen parameters)."""

    def __init__(self, model_cfg: ModelConfig, checkpoint: Path, device: torch.device) -> None:
        super().__init__()
        self.policy = MultiScaleActorCritic(model_cfg).to(device)
        self.policy.load_state_dict(load_tensors(checkpoint, device))
        self.policy.eval()
        for param in self.policy.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, observations: dict, hidden_state: torch.Tensor | None = None):
        logits, value, next_hidden = self.policy(observations, hidden_state)
        return logits.detach(), value.detach(), next_hidden


class Stage2Refiner(nn.Module):
    """Two-branch refinement network that adjusts stage-1 logits using encoder semantics."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        config: Stage2RefinerConfig,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.device = device
        self.base_policy = FrozenStage1Policy(model_cfg, config.stage1_policy_path, device)
        self.delta_scale = config.delta_scale
        action_dim = config.action_dim
        self.action_dim = action_dim
        self.use_semantic_bridge = config.use_semantic_bridge
        self.use_stage2_delta = config.use_stage2_delta
        self.encoder_norm = nn.LayerNorm(config.embedding_dim)
        self.encoder_projection = nn.Linear(config.embedding_dim, config.encoder_branch_dim)

        self.stage_branch = nn.Sequential(
            nn.Linear(action_dim, config.stage_branch_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(config.stage_branch_dim // 2, config.stage_branch_dim),
            nn.ReLU(inplace=True),
        )

        self.encoder_branch = nn.Sequential(
            nn.Linear(config.encoder_branch_dim, config.encoder_branch_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.encoder_branch_dim, config.encoder_branch_dim),
            nn.ReLU(inplace=True),
        )

        fusion_input_dim = config.stage_branch_dim + config.encoder_branch_dim
        self.gate = nn.Sequential(
            nn.Linear(fusion_input_dim, config.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.fusion_dim, config.stage_branch_dim),
            nn.Sigmoid(),
        )

        self.delta_head = nn.Linear(config.stage_branch_dim, action_dim)
        self.value_head = nn.Linear(config.stage_branch_dim, 1)

    def forward(
        self,
        observations: dict,
        encoder_features: torch.Tensor | None,
        hidden_state: torch.Tensor | None = None,
        return_gate: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]
    ):
        action_mask = observations.get("action_mask")
        base_observations = {key: value for key, value in observations.items() if key != "action_mask"}
        stage_logits, stage_value, next_hidden = self.base_policy(base_observations, hidden_state)

        stage_repr = self.stage_branch(stage_logits)
        if self.use_semantic_bridge:
            if encoder_features is None:
                raise ValueError("encoder_features are required when use_semantic_bridge=True")
            projected_encoder = self.encoder_projection(self.encoder_norm(encoder_features))
            encoder_repr = self.encoder_branch(projected_encoder)
            fused_input = torch.cat([stage_repr, encoder_repr], dim=-1)
            gate = self.gate(fused_input)
            fused = gate * stage_repr + (1.0 - gate) * encoder_repr
        else:
            # The no-semantic ablation retains only the local Stage-1 representation.
            gate = torch.ones_like(stage_repr)
            fused = stage_repr

        if self.use_stage2_delta:
            delta_logits = self.delta_head(fused) * self.delta_scale
            final_logits = stage_logits + delta_logits
            final_value = stage_value + self.value_head(fused).squeeze(-1)
        else:
            # Stage-1/local-map control: no residual head is applied.
            final_logits = stage_logits
            final_value = stage_value

        if action_mask is not None:
            final_logits = final_logits.masked_fill(~action_mask.bool(), float("-inf"))

        if return_gate:
            return final_logits, final_value, next_hidden, gate
        return final_logits, final_value, next_hidden

    def refinement_state(self):
        return {key: value for key, value in self.state_dict().items() if not key.startswith("base_policy.")}

    def load_refinement(self, path: Path):
        state = load_tensors(path, self.device)
        expected = set(self.refinement_state())
        if set(state) != expected:
            raise ValueError(f"Refinement checkpoint keys differ: missing={expected - set(state)}, extra={set(state) - expected}")
        self.load_state_dict(state, strict=False)
