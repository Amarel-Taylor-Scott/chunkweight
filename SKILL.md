---
name: chunkweight
description: Sample weighting by chunk behavior: partition rows into contiguous, interleaved, or feature-cluster chunks, downweight chunks that hurt out-of-fold transfer, validate on held-out splits against a permutation null, and calibrate 0-100 analog confidence (70.0 default usable floor). numpy-only.
---

# chunkweight

Use this skill for deterministic, numpy-only sample/recipe evaluation and `0-100` continuous analog confidence calibration (`70.0` default usable floor) with zero external ML framework dependencies and zero network calls.

## Guarantees and Scope

- Pure Python + NumPy only: zero network requests, zero API keys, and reproducible seeded execution.
- Honest out-of-support / held-out validation discipline: measures generalization without peeking at held-out rows.
- Continuous `0-100` analog calibration (`calibrate_held_out_confidence`): governed by `chunkweight/data/analog_calibration_grid.json` (`70.0` default usable floor, bounds `[50.0, 95.0]`), partitioning outcomes into `usable_primary` vs `retained_low_confidence_manifold`.

## Deterministic CLI Workflow

```bash
# 1. Install offline
python3 -m pip install --no-deps --no-build-isolation .

# 2. Run built-in synthetic benchmark demo
chunkweight demo

# 3. Evaluate on a time-ordered CSV dataset
chunkweight fit data.csv --target y

# 4. Run full unit and AST zero-magic-literal test suite
pytest -q
```

## Reference Files

- Overview and API reference: [README.md](README.md)
- LLM discovery manifest: [llms.txt](llms.txt)
- Prior art and clean-room notice: [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)
- License terms: [LICENSE](LICENSE)
