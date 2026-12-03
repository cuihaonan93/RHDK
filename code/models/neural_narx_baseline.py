"""First-order controlled MLP, not a multi-lag NARX or Koopman model."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ControlledNeuralNARX(nn.Module):
    def __init__(self, state_dim=4, control_dim=3, hidden_dim=128, **_: object):
        super().__init__()
        width = hidden_dim * 2
        self.network = nn.Sequential(
            nn.Linear(state_dim + control_dim, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, state_dim),
        )

    def rollout(self, history: Tensor, controls: Tensor) -> tuple[Tensor, Tensor]:
        state = history[:, -1]
        reconstruction = state
        outputs = []
        for control in controls.unbind(1):
            state = self.network(torch.cat((state, control), dim=-1))
            outputs.append(state)
        return torch.stack(outputs, 1), reconstruction

    def stability_penalty(self) -> Tensor:
        return torch.zeros((), device=next(self.parameters()).device)
