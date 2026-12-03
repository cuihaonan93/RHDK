"""Affine DMDc-style snapshot regression: x[k+1] = A x[k] + B u[k] + b."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class LinearDMDc(nn.Module):
    def __init__(self, state_dim=4, control_dim=3, **_: object):
        super().__init__()
        self.state_dim = state_dim
        self.lift_dim = state_dim
        self.A = nn.Linear(state_dim, state_dim)
        self.B = nn.Linear(control_dim, state_dim, bias=False)
        nn.init.eye_(self.A.weight)
        nn.init.zeros_(self.A.bias)
        nn.init.zeros_(self.B.weight)

    def lift(self, state: Tensor) -> Tensor:
        return state

    def set_regression(self, coefficients: Tensor) -> None:
        with torch.no_grad():
            self.A.weight.copy_(coefficients[: self.lift_dim].T)
            self.B.weight.copy_(coefficients[self.lift_dim : -1].T)
            self.A.bias.copy_(coefficients[-1])

    def rollout(self, history: Tensor, controls: Tensor) -> tuple[Tensor, Tensor]:
        state = history[:, -1]
        outputs = []
        for control in controls.unbind(1):
            state = self.A(state) + self.B(control)
            outputs.append(state)
        return torch.stack(outputs, 1), history[:, -1]

    def stability_penalty(self) -> Tensor:
        return torch.relu(torch.linalg.matrix_norm(self.A.weight, ord=2) - 1).square()
