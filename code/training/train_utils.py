"""Chronological windows and the frozen Adam/MSE training semantics."""

from __future__ import annotations

import hashlib
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ..common import config_path, public_config, seed_everything, write_json
from ..data.data_contract import CANONICAL_CONTROLS, CANONICAL_STATES


class ChronologicalWindows(Dataset):
    def __init__(self, csv_path: str | Path, history: int, horizon: int):
        frame = pd.read_csv(csv_path)
        self.states = torch.tensor(
            frame[list(CANONICAL_STATES)].to_numpy(), dtype=torch.float32
        )
        self.controls = torch.tensor(
            frame[list(CANONICAL_CONTROLS)].to_numpy(), dtype=torch.float32
        )
        self.history, self.horizon = history, horizon
        self.count = len(frame) - history - horizon + 1
        if self.count <= 0:
            raise ValueError(f"{csv_path} is too short for requested windows")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        pivot = index + self.history
        return (
            self.states[index:pivot],
            self.controls[pivot - 1 : pivot - 1 + self.horizon],
            self.states[pivot : pivot + self.horizon],
        )


def batch_loss(model, batch, config, device, return_components=False):
    history, controls, target = (item.to(device) for item in batch)
    prediction, reconstruction = model.rollout(history, controls)
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("non-finite model prediction")
    rollout = F.mse_loss(prediction, target)
    reconstruction_loss = F.mse_loss(reconstruction, history[:, -1])
    stability = model.stability_penalty()
    total = (
        rollout
        + config["training"]["reconstruction_weight"] * reconstruction_loss
        + config["training"]["stability_weight"] * stability
    )
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite training loss")
    return (
        (total, (rollout, reconstruction_loss, stability))
        if return_components
        else total
    )


def _mean_loss(model, loader, config, device, optimizer=None, return_components=False):
    training = optimizer is not None
    model.train(training)
    total = rows = 0
    context = torch.enable_grad() if training else torch.no_grad()
    components = [0.0, 0.0, 0.0]
    with context:
        for batch in loader:
            loss, parts = batch_loss(
                model, batch, config, device, return_components=True
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            size = len(batch[0])
            total += loss.detach().item() * size
            rows += size
            for index, part in enumerate(parts):
                components[index] += part.detach().item() * size
    if not rows:
        raise ValueError("Empty training or validation loader")
    return (
        (total / rows, [value / rows for value in components])
        if return_components
        else total / rows
    )


def train_model(
    model,
    model_name: str,
    config: dict[str, Any],
    seed: int,
    output_dir: str | Path | None = None,
    device_name: str = "cpu",
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device(device_name)
    model.to(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable")
    target = Path(output_dir) if output_dir is not None else None
    if target is not None:
        if any(target.glob("*.pt")) or (target / "run_report.json").exists():
            raise FileExistsError(
                f"Refusing to overwrite an existing training run: {target}"
            )
        target.mkdir(parents=True, exist_ok=True)
    prepared = config_path(config, config["paths"]["prepared_data"])
    settings = config["training"]
    history_length = config["model"]["history"]
    if (
        settings["optimizer"] != "Adam"
        or settings["loss"] != "MSE"
        or settings["gradient_clipping"]
        or settings["pitch_prior"]
    ):
        raise ValueError(
            "This experiment must retain frozen Adam/MSE semantics without new constraints"
        )
    train_set = ChronologicalWindows(
        prepared / "train.csv", history_length, settings["horizon"]
    )
    val_set = ChronologicalWindows(
        prepared / "val.csv", history_length, settings["horizon"]
    )
    train_loader = DataLoader(
        train_set, batch_size=settings["batch_size"], shuffle=settings["shuffle"]
    )
    val_loader = DataLoader(val_set, batch_size=settings["batch_size"], shuffle=False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    best, wait, records, best_state, best_epoch = float("inf"), 0, [], None, None
    started = time.perf_counter()
    code_root = Path(config["_code_root"])
    initial_hash = hashlib.sha256()
    for key, value in model.state_dict().items():
        initial_hash.update(key.encode())
        initial_hash.update(value.detach().cpu().numpy().tobytes())
    metadata = {
        "model": model_name,
        "seed": seed,
        "variant": getattr(model, "variant", "full"),
        "optimizer": "Adam",
        "loss": "MSE_rollout + reconstruction_weight*MSE_reconstruction + stability_weight*Frobenius_penalty",
        "reconstruction_weight": settings["reconstruction_weight"],
        "stability_weight": settings["stability_weight"],
        "shuffle": settings["shuffle"],
        "gradient_clipping": False,
        "pitch_prior": None,
        "horizon": settings["horizon"],
        "max_epochs": settings["max_epochs"],
        "patience": settings["patience"],
        "batch_size": settings["batch_size"],
        "history_length": history_length,
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "train_windows": len(train_set),
        "validation_windows": len(val_set),
        "seed_before_initialization": True,
        "initial_state_sha256": initial_hash.hexdigest(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "precision": "float32; no AMP; no torch.compile",
        "cpu_threads": torch.get_num_threads(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": "enabled with warn_only=True, matching original environment",
        "source_sha256": {
            str(path.relative_to(code_root)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in code_root.rglob("*.py")
        },
        "dataset_sha256": {
            name: hashlib.sha256((prepared / name).read_bytes()).hexdigest()
            for name in (
                "train.csv",
                "val.csv",
                "scaler_0101_train.json",
                "data_split_manifest.json",
            )
        },
        "free_rollout": "u[k] predicts x[k+1]; initial true history only, recorded controls and predicted-state feedback",
    }
    if target is not None:
        write_json(target / "config_snapshot.json", public_config(config))
    for epoch in range(1, settings["max_epochs"] + 1):
        epoch_started = time.perf_counter()
        train_loss, train_parts = _mean_loss(
            model, train_loader, config, device, optimizer, return_components=True
        )
        validation_loss, val_parts = _mean_loss(
            model, val_loader, config, device, return_components=True
        )
        records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                **{
                    f"{prefix}_{name}": value
                    for prefix, parts in (
                        ("train", train_parts),
                        ("validation", val_parts),
                    )
                    for name, value in zip(
                        ("rollout", "reconstruction", "stability"), parts
                    )
                },
                "epoch_seconds": time.perf_counter() - epoch_started,
            }
        )
        if validation_loss < best:
            best, wait, best_epoch = validation_loss, 0, epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            if target is not None:
                torch.save(
                    {
                        "model": model_name,
                        "seed": seed,
                        "state_dict": best_state,
                        "config": public_config(config),
                        "variant": getattr(model, "variant", "full"),
                        "best_validation_loss": best,
                        "best_epoch": best_epoch,
                    },
                    target / "best.pt",
                )
        else:
            wait += 1
        report = {
            **metadata,
            "status": "running",
            "best_validation_loss": best,
            "best_epoch": best_epoch,
            "epochs": len(records),
            "elapsed_seconds": time.perf_counter() - started,
        }
        if target is not None:
            write_json(target / "training_history.json", records)
            write_json(target / "run_report.json", report)
        print(
            f"seed={seed} epoch={epoch} train={train_loss:.8f} validation={validation_loss:.8f} best_epoch={best_epoch} seconds={records[-1]['epoch_seconds']:.1f}",
            flush=True,
        )
        if wait >= settings["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    report.update(
        {
            "status": "completed",
            "elapsed_seconds": time.perf_counter() - started,
            "stop_reason": (
                "early_stopping" if wait >= settings["patience"] else "max_epochs"
            ),
        }
    )
    if output_dir is not None:
        write_json(target / "run_report.json", report)
    return report
