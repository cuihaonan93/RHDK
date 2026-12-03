"""Quadratic EDMDc snapshot regression; fixed state-inclusive dictionary."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ControlledEDMDc(nn.Module):
    def __init__(self, state_dim=4, control_dim=3, **_: object):
        super().__init__()
        self.state_dim = state_dim
        self.lift_dim = state_dim + state_dim * (state_dim + 1) // 2
        self.A = nn.Linear(self.lift_dim, self.lift_dim)
        self.B = nn.Linear(control_dim, self.lift_dim, bias=False)
        self.register_buffer(
            "quadratic_pairs", torch.triu_indices(state_dim, state_dim)
        )
        nn.init.eye_(self.A.weight)
        nn.init.zeros_(self.B.weight)

    def lift(self, state: Tensor) -> Tensor:
        pairs = self.quadratic_pairs
        return torch.cat((state, state[..., pairs[0]] * state[..., pairs[1]]), dim=-1)

    def set_regression(self, coefficients: Tensor) -> None:
        with torch.no_grad():
            self.A.weight.copy_(coefficients[: self.lift_dim].T)
            self.B.weight.copy_(coefficients[self.lift_dim : -1].T)
            self.A.bias.copy_(coefficients[-1])

    def rollout(self, history: Tensor, controls: Tensor) -> tuple[Tensor, Tensor]:
        latent = self.lift(history[:, -1])
        reconstruction = latent[..., : self.state_dim]
        outputs = []
        for control in controls.unbind(1):
            latent = self.A(latent) + self.B(control)
            outputs.append(latent[..., : self.state_dim])
        return torch.stack(outputs, 1), reconstruction

    def stability_penalty(self) -> Tensor:
        return torch.relu(torch.linalg.matrix_norm(self.A.weight, ord=2) - 1).square()
