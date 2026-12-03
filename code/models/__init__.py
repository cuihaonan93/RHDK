"""Approved controlled models and comparison baselines."""

from .rolling_hankel_koopman import RollingHankelKoopman
from .linear_dmdc import LinearDMDc
from .pykoopman_edmdc import ControlledEDMDc
from .deep_koopman_controlled import ControlledDeepKoopman
from .neural_narx_baseline import ControlledNeuralNARX
from .model_registry import build_model, MODEL_NAMES

__all__ = ["RollingHankelKoopman", "LinearDMDc", "ControlledEDMDc", "ControlledDeepKoopman", "ControlledNeuralNARX", "build_model", "MODEL_NAMES"]
