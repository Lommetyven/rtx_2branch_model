from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from features import CLASS_NAMES, SPECTRAL_INDICES, TEMPORAL_INDICES


@dataclass(frozen=True)
class SmallGRUConfig:
    gru_hidden_dim: int = 48
    embed_dim: int = 32
    fusion_hidden_dim: int = 64


class BranchGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(x)
        return self.projection(hidden[-1])


class FusionGRUModel(nn.Module):
    def __init__(self, config: SmallGRUConfig | None = None) -> None:
        super().__init__()
        config = config or SmallGRUConfig()
        self.temporal_branch = BranchGRU(len(TEMPORAL_INDICES), config.gru_hidden_dim, config.embed_dim)
        self.spectral_branch = BranchGRU(len(SPECTRAL_INDICES), config.gru_hidden_dim, config.embed_dim)
        self.fusion = nn.Sequential(
            nn.Linear(config.embed_dim * 2, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_hidden_dim, len(CLASS_NAMES)),
        )

    def forward(self, x_temporal: torch.Tensor, x_spectral: torch.Tensor) -> torch.Tensor:
        temporal_embedding = self.temporal_branch(x_temporal)
        spectral_embedding = self.spectral_branch(x_spectral)
        return self.fusion(torch.cat([temporal_embedding, spectral_embedding], dim=1))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def load_state_dict(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(model_path: Path, device: torch.device, config: SmallGRUConfig | None = None) -> FusionGRUModel:
    model = FusionGRUModel(config)
    model.load_state_dict(load_state_dict(model_path, device))
    model.to(device)
    model.eval()
    return model
