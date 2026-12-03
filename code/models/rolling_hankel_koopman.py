"""Frozen main model: state-history encoder, controlled latent step, rolling re-encoding."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RollingHankelKoopman(nn.Module):
    def __init__(
        self,
        state_dim=4,
        control_dim=3,
        history=100,
        latent_dim=64,
        hidden_dim=128,
        no_hankel=False,
        no_rolling=False,
    ):
        super().__init__()
        self.state_dim, self.control_dim, self.history = state_dim, control_dim, history
        self.no_hankel, self.no_rolling = no_hankel, no_rolling
        self.variant = (
            "no_hankel"
            if no_hankel
            else (
                "no_rolling"
                if no_rolling
                else "full"
            )
        )
        input_dim = state_dim if no_hankel else state_dim * history
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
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
        self.A = nn.Parameter(torch.empty(latent_dim, latent_dim))
        self.B = nn.Parameter(torch.empty(latent_dim, control_dim))
        nn.init.orthogonal_(self.A)
        nn.init.xavier_uniform_(self.B)

    def encode(self, history: Tensor) -> Tensor:
        if not self.no_hankel and history.shape[1] != self.history:
            raise ValueError("history length does not match model")
        return self.encoder(history[:, -1] if self.no_hankel else history.flatten(1))

    def step(self, latent: Tensor, control: Tensor) -> Tensor:
        return latent @ self.A.T + control @ self.B.T

    def rollout(self, history: Tensor, controls: Tensor) -> tuple[Tensor, Tensor]:
        window, latent = history, self.encode(history)
        reconstruction, predictions = self.decoder(latent), []
        for index, control in enumerate(controls.unbind(dim=1)):
            latent = self.step(latent, control)
            prediction = self.decoder(latent)
            predictions.append(prediction)
            window = torch.cat((window[:, 1:], prediction.unsqueeze(1)), dim=1)
            if not self.no_rolling and index + 1 < controls.shape[1]:
                latent = self.encode(window)
        return torch.stack(predictions, dim=1), reconstruction

    def stability_penalty(self) -> Tensor:
        return torch.relu(torch.linalg.matrix_norm(self.A, ord="fro") - 1.0)
