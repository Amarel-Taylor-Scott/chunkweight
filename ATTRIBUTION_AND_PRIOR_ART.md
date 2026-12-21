# Attribution, Prior Art, and Originality Notice

This repository contains **original, clean-room Python + NumPy implementations** released under the MIT License ([LICENSE](LICENSE)). No third-party source code or external ML framework internals are copied or vendored into `chunkweight/` or `tests/`.

| Concept Used | Foundational Author(s) / Standard | Reference | Our Implementation |
| --- | --- | --- | --- |
| Leave-One-Group-Out Influence & Jackknife Diagnostics | R. D. Cook (1977); B. Efron (1982) | Cook's Distance; The Jackknife, the Bootstrap and Other Resampling Plans | Leave-chunk-out influence scoring and noise-floor guarded chunk weights in `chunkweight/influence.py`. |
| Sample-Weighted Ridge Regression | A. E. Hoerl & R. W. Kennard (1970) | Ridge Regression: Biased Estimation for Nonorthogonal Problems | Mean-1 normalized weighted ridge solver in `chunkweight/core.py`. |
| Selection-Bias Guard via Held-Out Permutation Null | P. Good (2005) | Permutation, Parametric, and Bootstrap Tests of Hypotheses | Explicit separation of selection-split `sel_lift` vs untouched held-out `beats_null` in `chunkweight/validate.py`. |
| Continuous 0-100 Analog Confidence Calibration | Teleion Labs Analog Epistemic Architecture | 70.0 default usable floor + sub-floor manifold retention | Grid-governed `calibrate_held_out_confidence()` in `chunkweight/analog_calibration.py`. |

Please report any missing attribution or license notice issue via the repository issue tracker.
