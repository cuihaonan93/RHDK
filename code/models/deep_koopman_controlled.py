"""Controlled Deep Koopman comparison model; current-state input only."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ControlledDeepKoopman(nn.Module):
    def __init__(
        self, state_dim=4, control_dim=3, latent_dim=64, hidden_dim=128, **_: object
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.A = nn.Linear(latent_dim, latent_dim, bias=False)
        self.B = nn.Linear(control_dim, latent_dim, bias=False)
        nn.init.orthogonal_(self.A.weight)
        nn.init.xavier_uniform_(self.B.weight)

    def rollout(self, history: Tensor, controls: Tensor) -> tuple[Tensor, Tensor]:
        state = history[:, -1]
        latent = self.encoder(state)
        reconstruction = self.decoder(latent)
        outputs = []
        for control in controls.unbind(1):
            latent = self.A(latent) + self.B(control)
            state = self.decoder(latent)
            outputs.append(state)
        return torch.stack(outputs, 1), reconstruction

    def stability_penalty(self) -> Tensor:
        return torch.relu(torch.linalg.matrix_norm(self.A.weight, ord="fro") - 1)
