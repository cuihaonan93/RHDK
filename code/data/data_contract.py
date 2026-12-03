"""The explicit seven-channel data contract used by every stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CANONICAL_STATES = ("RotorSpeed", "GeneratorSpeed", "GeneratorTorque", "PitchAngle")
CANONICAL_CONTROLS = ("WindSpeed", "PitchAngleSetpoint", "TorqueSetpoint")
RAW_STATE_FIELDS = {
    "RotorSpeed": "grRotorSpeed1",
    "GeneratorSpeed": "grGeneratorSpeed",
    "PitchAngle": "grPitchAngle1A",
}
RAW_CONTROL_FIELDS = {
    "WindSpeed": "grWindSpeed10s",
    "PitchAngleSetpoint": "grPitchAngleSetPoint1",
    "TorqueSetpoint": "grTorqueSetpoint",
}


@dataclass(frozen=True)
class TorqueMapping:
    source: str
    scale: float = 1.0
    offset: float = 0.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TorqueMapping":
        item = config["data"]["torque_mapping"]
        return cls(
            item["source"],
            float(item.get("scale", 1.0)),
            float(item.get("offset", 0.0)),
        )

    def description(self) -> str:
        return f"GeneratorTorque = {self.scale:g} * {self.source} + {self.offset:g}"


def assert_torque_mapping_verified(config: dict[str, Any]) -> None:
    if not config["data"]["torque_mapping"].get("verified", False):
        raise ValueError("The configured torque mapping must be explicitly verified")


def required_raw_fields(config: dict[str, Any]) -> tuple[str, ...]:
    torque = TorqueMapping.from_config(config)
    return tuple(
        dict.fromkeys(
            [*RAW_STATE_FIELDS.values(), torque.source, *RAW_CONTROL_FIELDS.values()]
        )
    )


def contract_metadata(config: dict[str, Any]) -> dict[str, Any]:
    torque = TorqueMapping.from_config(config)
    return {
        "states": list(CANONICAL_STATES),
        "controls": list(CANONICAL_CONTROLS),
        "raw_state_fields": {**RAW_STATE_FIELDS, "GeneratorTorque": torque.source},
        "raw_control_fields": RAW_CONTROL_FIELDS,
        "torque_mapping": torque.description(),
        "torque_scale": torque.scale,
        "torque_mapping_verified": bool(
            config["data"]["torque_mapping"].get("verified", False)
        ),
        "torque_mapping_verification_scope": config["data"]["torque_mapping"][
            "verification_note"
        ],
        "unit_status": "Recorded engineering scales retained; absolute units not independently verified.",
        "time_alignment": "State history ends at x[k]; control u[k] predicts target x[k+1].",
        "wind_input": "grWindSpeed10s as recorded; no future wind or reinterpretation as instantaneous wind.",
    }
