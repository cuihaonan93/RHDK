"""Strict, read-only audit of the two configured raw CSV files."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common import config_path, load_config
from .data_contract import required_raw_fields


def _time_column(columns: list[str], spec: dict[str, Any]) -> str:
    for candidate in (spec.get("time_column"), *spec.get("time_candidates", [])):
        if candidate and candidate in columns:
            return candidate
    index = spec.get("time_column_index")
    if index is not None and 0 <= int(index) < len(columns):
        return columns[int(index)]
    normalized = {str(c).strip().lower().replace(" ", ""): c for c in columns}
    for candidate in ("time", "timestamp", "时间", "采集时间"):
        if candidate in normalized:
            return normalized[candidate]
    raise ValueError("Unable to identify the configured timestamp column")


def inspect_source(
    path: str | Path, dataset: str, spec: dict[str, Any], config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = Path(path)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if spec.get("expected_sha256") and digest != spec["expected_sha256"]:
        raise ValueError(f"{dataset}: source hash differs from the approved reference")
    header = pd.read_csv(source, encoding=spec["encoding"], nrows=0).columns.tolist()
    time_column = _time_column(header, spec)
    required = list(required_raw_fields(config))
    missing = sorted(set(required) - set(header))
    if missing:
        raise ValueError(f"{dataset}: missing fields {missing}")
    raw = pd.read_csv(
        source,
        encoding=spec["encoding"],
        usecols=[time_column, *required],
        low_memory=False,
    )
    timestamps = pd.to_datetime(raw[time_column], errors="coerce")
    if (
        timestamps.isna().any()
        or timestamps.duplicated().any()
        or not timestamps.is_monotonic_increasing
    ):
        raise ValueError(
            f"{dataset}: timestamps must be valid, unique, and strictly increasing"
        )
    deltas = timestamps.diff().dropna().dt.total_seconds()
    if not deltas.empty and not deltas.eq(1.0).all():
        raise ValueError(f"{dataset}: timestamps must form a strict one-second grid")
    numeric = raw[required].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if numeric.isna().any().any() or not np.isfinite(values).all():
        raise ValueError(
            f"{dataset}: required values contain missing or non-finite values"
        )
    if spec.get("expected_rows") and len(raw) != spec["expected_rows"]:
        raise ValueError(f"{dataset}: unexpected source row count")
    frame = numeric.copy()
    frame.insert(0, "Time", timestamps)
    report = {
        "dataset": dataset,
        "path": str(source.resolve()),
        "sha256": digest,
        "rows": len(frame),
        "time_column": time_column,
        "start": timestamps.iloc[0].isoformat(),
        "end": timestamps.iloc[-1].isoformat(),
        "sampling_seconds": 1,
        "required_raw_fields": required,
        "duplicate_timestamps": int(timestamps.duplicated().sum()),
        "nonfinite_values": int((~np.isfinite(values)).sum()),
        "missing_values": {name: int(numeric[name].isna().sum()) for name in required},
        "encoding": spec["encoding"],
        "raw_ranges": {
            name: {"min": float(numeric[name].min()), "max": float(numeric[name].max())}
            for name in required
        },
        "unit_status": "Raw headers do not supply units; recorded scales are retained, not independently calibrated.",
    }
    mapping = config["data"]["torque_mapping"]
    mapped = numeric[mapping["source"]] * mapping["scale"] + mapping["offset"]
    command = numeric["grTorqueSetpoint"]
    report["torque_mapping_diagnostic"] = {
        "scale": mapping["scale"],
        "mapped_state_minus_setpoint_mae": float((mapped - command).abs().mean()),
        "mapped_state_setpoint_correlation": float(mapped.corr(command)),
        "scope": "Recorded-channel agreement only; not a physical-unit or actuator calibration.",
    }
    return frame, report


def inspect_configured_sources(config: dict[str, Any]) -> dict[str, Any]:
    return {
        name: inspect_source(config_path(config, spec["path"]), name, spec, config)[1]
        for name, spec in config["data"]["sources"].items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read-only source data inspection")
    parser.add_argument("--config")
    args = parser.parse_args()
    import json

    print(
        json.dumps(
            inspect_configured_sources(load_config(args.config)),
            ensure_ascii=False,
            indent=2,
        )
    )
