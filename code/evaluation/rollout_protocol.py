"""Pre-register safe 20/50/80 percent starts independently of model results."""

from __future__ import annotations

from typing import Any


def safe_starts(row_count: int, history: int, horizon: int) -> list[int]:
    """Return forecast-start indices in the approved [L, N-H-1] safe interval."""
    first, last = history, row_count - horizon - 1
    if last < first:
        raise ValueError(
            f"not enough contiguous rows for history={history}, horizon={horizon}"
        )
    starts = [
        int(round(first + fraction * (last - first))) for fraction in (0.2, 0.5, 0.8)
    ]
    if len(set(starts)) != 3:
        raise ValueError("Three distinct forecast starts are required")
    return starts


def build_protocol(
    dataset: str,
    row_count: int,
    history: int,
    horizons: list[int],
    scaler_source: str,
    **metadata: Any,
) -> dict[str, Any]:
    starts = {
        str(horizon): safe_starts(row_count, history, horizon) for horizon in horizons
    }
    return {
        "dataset": dataset,
        "row_count": row_count,
        "history": history,
        "horizons": horizons,
        "starts_by_horizon": starts,
        "start_rule": "20/50/80 percent quantiles of safe forecast-start interval [L, N-H-1]",
        "controls": "recorded controls",
        "future_state_feedback": False,
        "scaler": scaler_source,
        **metadata,
    }
