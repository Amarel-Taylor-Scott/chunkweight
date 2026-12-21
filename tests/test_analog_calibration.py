"""Tests for 0-100 analog held-out confidence calibration and AST zero-magic-literal gate."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunkweight import calibrate_held_out_confidence, load_analog_calibration_grid


def test_analog_held_out_confidence_partitions_around_70_floor() -> None:
    win = calibrate_held_out_confidence({
        "learned": 0.94,
        "uniform": 0.72,
        "lift": 0.22,
        "null_p": 0.0,
        "beats_null": True,
    })
    assert win["usable_confidence_floor_0_100"] == 70.0
    assert win["analog_confidence_0_100"] >= 70.0
    assert win["meets_usable_confidence_floor"] is True
    assert win["routing_band"] == "usable_primary"

    null_fail = calibrate_held_out_confidence({
        "learned": 0.94,
        "uniform": 0.94,
        "lift": 0.0,
        "null_p": 0.85,
        "beats_null": False,
    })
    assert null_fail["analog_confidence_0_100"] < 70.0
    assert null_fail["meets_usable_confidence_floor"] is False
    assert null_fail["routing_band"] == "retained_low_confidence_manifold"

    strict = calibrate_held_out_confidence(
        {"learned": 0.82, "uniform": 0.76, "lift": 0.06, "null_p": 0.04, "beats_null": True},
        usable_floor_override=90.0,
    )
    assert strict["usable_confidence_floor_0_100"] == 90.0
    assert strict["meets_usable_confidence_floor"] is False


def test_zero_hardcoded_magic_literals_ast_gate() -> None:
    grid = load_analog_calibration_grid()
    allowed = set(grid["allowed_numeric_literals"])
    target = Path(__file__).resolve().parent.parent / "chunkweight" / "analog_calibration.py"
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if node.value not in allowed:
                violations.append(f"{target.name}:{node.lineno}: {node.value!r}")
    assert violations == [], f"Hardcoded numeric literals found: {violations}"
