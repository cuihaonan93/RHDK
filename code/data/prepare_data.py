"""Prepare chronological normalized partitions; this module is the only data writer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

from ..common import config_path, load_config
from .data_contract import (
    CANONICAL_CONTROLS,
    CANONICAL_STATES,
    RAW_CONTROL_FIELDS,
    RAW_STATE_FIELDS,
    TorqueMapping,
    assert_torque_mapping_verified,
    contract_metadata,
)
from .inspect_data import inspect_source


def canonicalize(raw: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    torque = TorqueMapping.from_config(config)
    output = pd.DataFrame({"Time": raw["Time"]})
    for name, source in RAW_STATE_FIELDS.items():
        output[name] = raw[source].astype(float)
    output["GeneratorTorque"] = (
        raw[torque.source].astype(float) * torque.scale + torque.offset
    )
    for name, source in RAW_CONTROL_FIELDS.items():
        output[name] = raw[source].astype(float)
    return output[["Time", *CANONICAL_STATES, *CANONICAL_CONTROLS]]


def fit_scaler(train: pd.DataFrame) -> dict[str, Any]:
    columns = [*CANONICAL_STATES, *CANONICAL_CONTROLS]
    std = train[columns].std(ddof=0)
    constant = std.index[std == 0.0].tolist()
    std = std.replace(0.0, 1.0)
    return {
        "fit_partition": "0101 train only",
        "columns": columns,
        "ddof": 0,
        "constant_columns": constant,
        "mean": {c: float(train[c].mean()) for c in columns},
        "std": {c: float(std[c]) for c in columns},
    }


def apply_scaler(frame: pd.DataFrame, scaler: dict[str, Any]) -> pd.DataFrame:
    output = frame.copy()
    if not np.isfinite(frame[scaler["columns"]].to_numpy()).all():
        raise ValueError("Cannot standardize non-finite data")
    for name in scaler["columns"]:
        output[name] = (output[name] - scaler["mean"][name]) / scaler["std"][name]
    return output


def prepare_datasets(
    config: dict[str, Any], output_dir: str | Path | None = None
) -> dict[str, Any]:
    assert_torque_mapping_verified(config)
    destination = (
        Path(output_dir)
        if output_dir
        else config_path(config, config["paths"]["prepared_data"])
    )
    sources = config["data"]["sources"]
    raw_0101, report_0101 = inspect_source(
        config_path(config, sources["0101"]["path"]), "0101", sources["0101"], config
    )
    raw_0104, report_0104 = inspect_source(
        config_path(config, sources["0104"]["path"]), "0104", sources["0104"], config
    )
    day_0101, day_0104 = canonicalize(raw_0101, config), canonicalize(raw_0104, config)
    ratios = config["split"]
    if any(value <= 0 for value in ratios.values()) or not math.isclose(
        sum(ratios.values()), 1.0
    ):
        raise ValueError("Chronological split ratios must be positive and sum to one")
    n = len(day_0101)
    train_end = int(n * config["split"]["train"])
    validation_end = train_end + int(n * config["split"]["validation"])
    splits = {
        "train": day_0101.iloc[:train_end],
        "validation": day_0101.iloc[train_end:validation_end],
        "test": day_0101.iloc[validation_end:],
    }
    minimum_rows = config["model"]["history"] + config["training"]["horizon"]
    if any(len(frame) < minimum_rows for frame in splits.values()):
        raise ValueError(
            "Every partition must contain a complete history and training horizon"
        )
    scaler = fit_scaler(splits["train"])
    normalized = {name: apply_scaler(frame, scaler) for name, frame in splits.items()}
    normalized_0104 = apply_scaler(day_0104, scaler)
    columns = scaler["columns"]
    if not all(
        np.isfinite(frame[columns].to_numpy()).all()
        for frame in [*normalized.values(), normalized_0104]
    ):
        raise ValueError("Standardized data contain non-finite values")
    train_mean = normalized["train"][columns].mean()
    train_std = normalized["train"][columns].std(ddof=0)
    if not np.allclose(train_mean, 0.0, atol=1e-10):
        raise ValueError("Training standardization is not centered")
    nonconstant = [name for name in columns if name not in scaler["constant_columns"]]
    if not np.allclose(train_std[nonconstant], 1.0, atol=1e-10):
        raise ValueError(
            "Training standardization does not have unit population variance"
        )
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in normalized.items():
        frame.to_csv(
            destination
            / {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}[name],
            index=False,
        )
    normalized_0104.to_csv(destination / "processed_0104.csv", index=False)
    manifest = {
        "sources": {"0101": report_0101, "0104": report_0104},
        "split_rows": {key: len(value) for key, value in splits.items()},
        "split_ranges": {
            key: {
                "start_index": int(value.index[0]),
                "end_index": int(value.index[-1]),
                "start": value["Time"].iloc[0].isoformat(),
                "end": value["Time"].iloc[-1].isoformat(),
            }
            for key, value in splits.items()
        },
        "split_order": ["0101 train", "0101 validation", "0101 test"],
        "no_boundary_crossing_windows": True,
        "window_protocol": {
            "history": config["model"]["history"],
            "training_horizon": config["training"]["horizon"],
            "window_count": {
                key: max(
                    0,
                    len(value)
                    - config["model"]["history"]
                    - config["training"]["horizon"]
                    + 1,
                )
                for key, value in splits.items()
            },
        },
        "scaler": scaler,
        **contract_metadata(config),
        "standardization_checks": {
            "train_mean": train_mean.to_dict(),
            "train_population_std": train_std.to_dict(),
            "all_partitions_finite": True,
            "0104_scaler_refit": False,
        },
    }
    (destination / "data_split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (destination / "scaler_0101_train.json").write_text(
        json.dumps(scaler, indent=2), encoding="utf-8"
    )
    (destination / "data_contract.json").write_text(
        json.dumps(contract_metadata(config), indent=2), encoding="utf-8"
    )
    diagnostic = {
        "scope": "Distribution diagnostics only; these statistics are NOT used to normalize model inputs.",
        "0104_recorded_mean": day_0104[columns].mean().to_dict(),
        "0104_recorded_std": day_0104[columns].std(ddof=0).to_dict(),
        "0104_mean_in_frozen_train_coordinates": normalized_0104[columns]
        .mean()
        .to_dict(),
        "0104_std_in_frozen_train_coordinates": normalized_0104[columns]
        .std(ddof=0)
        .to_dict(),
    }
    (destination / "0104_distribution_diagnostic.json").write_text(
        json.dumps(diagnostic, indent=2), encoding="utf-8"
    )
    for name, report in (("0101", report_0101), ("0104", report_0104)):
        (destination / f"data_inspection_{name}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare chronological normalized partitions"
    )
    parser.add_argument("--config")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_datasets(load_config(args.config), args.output_dir),
            ensure_ascii=False,
            indent=2,
        )
    )
