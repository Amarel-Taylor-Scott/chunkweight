"""Grid-governed 0-100 continuous analog confidence calibrator (70.0 default usable floor)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


def _default_grid_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "analog_calibration_grid.json"


def load_analog_calibration_grid(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load the declarative 0-100 analog calibration grid JSON."""
    target = _default_grid_path() if path is None else Path(path)
    return json.loads(target.read_text(encoding="utf-8"))


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def calibrate_held_out_confidence(
    result: Mapping[str, Any],
    *,
    grid: Optional[Mapping[str, Any]] = None,
    usable_floor_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Map a held_out() validation dictionary onto continuous 0-100 analog confidence.

    Uses the grid-configured usable floor (default 70.0 / 100). Signals failing the
    permutation null test are capped below the usable floor and preserved in
    ``retained_low_confidence_manifold`` rather than misrepresented as verified wins.
    """
    cfg = load_analog_calibration_grid() if grid is None else grid
    scale_max = float(cfg["scale_max"])
    round_digits = int(cfg["round_digits"])
    floor_bounds = cfg["bounds"]["usable_confidence_floor_0_100"]
    raw_floor = (
        float(cfg["default_usable_confidence_0_100"])
        if usable_floor_override is None
        else float(usable_floor_override)
    )
    usable_floor = round(
        _clamp(raw_floor, float(floor_bounds[0]), float(floor_bounds[1])),
        round_digits,
    )

    weights = cfg["weights"]
    w_skill = float(weights["transfer_skill"])
    w_null = float(weights["null_certainty"])
    w_lift = float(weights["lift_or_efficiency"])
    w_sum = w_skill + w_null + w_lift

    learned = _clamp(float(result.get("learned", 0.0)), 0.0, 1.0)
    null_p = _clamp(float(result.get("null_p", 1.0)), 0.0, 1.0)
    lift = max(0.0, float(result.get("lift", 0.0)))
    beats_null = bool(result.get("beats_null", False))

    lift_sat = float(cfg["lift_saturation"])
    lift_norm = _clamp(lift / lift_sat, 0.0, 1.0) if lift_sat > 0.0 else 0.0
    null_certainty = 1.0 - null_p

    blended = ((w_skill * learned) + (w_null * null_certainty) + (w_lift * lift_norm)) / w_sum
    raw_confidence = _clamp(blended * scale_max, 0.0, scale_max)
    failed_null_cap = float(cfg["failed_null_cap_0_100"])
    if not beats_null and raw_confidence > failed_null_cap:
        raw_confidence = failed_null_cap

    confidence = round(raw_confidence, round_digits)
    margin = round(confidence - usable_floor, round_digits)
    meets_floor = beats_null and (confidence >= usable_floor)
    routing_band = "usable_primary" if meets_floor else "retained_low_confidence_manifold"

    return {
        "schema_id": str(cfg["schema_id"]),
        "analog_confidence_0_100": confidence,
        "usable_confidence_floor_0_100": usable_floor,
        "confidence_margin_vs_floor": margin,
        "meets_usable_confidence_floor": meets_floor,
        "beats_null": beats_null,
        "routing_band": routing_band,
    }
