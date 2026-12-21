"""chunkweight  -  weight samples by the behavior of the CHUNK they belong to.

Partition the rows into chunks (contiguous time blocks, interleaved, or feature
clusters), measure each chunk's leave-chunk-out contribution to out-of-fold
transfer, and downweight the chunks that hurt  -  a coarse, explainable form of
sample weighting aimed at regime breaks and bad batches.

The honest catch, baked into this tool: chunk reweighting OVERFITS the split it is
tuned on. Sweeping chunk sizes and partition kinds will usually find some chunking
that looks great on the selection rows yet buys nothing on rows it never saw. So
the only output that matters is the held-out + magnitude-matched-null verdict  - 
it tells you which case you are in.

    from chunkweight import held_out
    from chunkweight.synth import make_bad_chunks
    X, y, info = make_bad_chunks()
    r = held_out(X, y)
    print(r["learned"], r["uniform"], r["beats_null"])   # real win?

numpy-only. No network, no sklearn.
"""

from __future__ import annotations

from . import synth
from .chunks import assign, contiguous, feature_clusters, interleaved
from .core import pearson, weighted_ridge
from .influence import (chunk_influence, chunk_weights_from_influence,
                        oof_transfer)
from .validate import held_out

from .analog_calibration import calibrate_held_out_confidence, load_analog_calibration_grid

__all__ = [
    "synth", "pearson", "weighted_ridge",
    "assign", "contiguous", "interleaved", "feature_clusters",
    "chunk_influence", "chunk_weights_from_influence", "oof_transfer",
    "held_out",
    "calibrate_held_out_confidence", "load_analog_calibration_grid",
]
__version__ = "0.2.0"
