"""Shared configuration, path, reproducibility, and JSON helpers."""

from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from . import PACKAGE_ROOT


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = (
        Path(path) if path else PACKAGE_ROOT / "configs" / "experiment_config.json"
    )
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(config_path.resolve())
    config["_code_root"] = str(PACKAGE_ROOT)
    return config


def config_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve paths relative to ``experiment/code`` (the config root)."""
    path = Path(value)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for key in ("_config_path", "_code_root"):
        result.pop(key, None)
    return result


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
