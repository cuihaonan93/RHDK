"""Single registry so every train/evaluate stage uses the same constructors."""

from __future__ import annotations

from .deep_koopman_controlled import ControlledDeepKoopman
from .linear_dmdc import LinearDMDc
from .neural_narx_baseline import ControlledNeuralNARX
from .pykoopman_edmdc import ControlledEDMDc
from .rolling_hankel_koopman import RollingHankelKoopman

MODEL_NAMES = ("rolling_hankel", "linear_dmdc", "edmdc", "deep_koopman", "neural_narx")
MODEL_TYPES = {
    "rolling_hankel": RollingHankelKoopman,
    "linear_dmdc": LinearDMDc,
    "edmdc": ControlledEDMDc,
    "deep_koopman": ControlledDeepKoopman,
    "neural_narx": ControlledNeuralNARX,
}


def build_model(name: str, config: dict, variant: str = "full"):
    if name not in MODEL_TYPES:
        raise ValueError(f"Unknown controlled model: {name}")
    kwargs = dict(config["model"])
    if name == "rolling_hankel":
        if variant not in {"full", "no_hankel", "no_rolling"}:
            raise ValueError(f"Unknown controlled ablation: {variant}")
        kwargs.update(
            {
                "no_hankel": variant == "no_hankel",
                "no_rolling": variant == "no_rolling",
            }
        )
    return MODEL_TYPES[name](**kwargs)
