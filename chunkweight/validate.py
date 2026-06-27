"""Held-out + null validation for chunk reweighting — the whole point of the tool.

Chunk reweighting is unusually prone to overfitting the split it is tuned on: a
sweep over chunk sizes and partition kinds will almost always find *some* chunking
whose down-weighting looks good on the rows it was selected on. Whether that
bought any generalization can only be judged on rows the selection never touched.

So ``held_out``:

1. splits the data into an early LOW part and a late HIGH (held-out) part;
2. on LOW only, sweeps ``k`` and partition kind; for each, computes per-chunk
   leave-chunk-out influence (an internal LOW cross-validation — HIGH is never
   used) and the row weights it implies, and keeps the chunking whose influence
   signal is strongest;
3. refits on LOW with the chosen weights and reports transfer to HIGH, versus
   (a) uniform weighting and (b) a magnitude-matched null — the SAME weights
   permuted across the LOW rows, refit, scored on HIGH, ``n_null`` times.

A win counts only if HIGH transfer beats both uniform AND the null's 95th
percentile. ``sel_lift`` is what the reweighting looked like back on the tuned
(LOW) split — when it is positive but ``beats_null`` is False, you are looking at
the overfitting trap, not a real gain.
"""

from __future__ import annotations

import numpy as np

from .chunks import assign
from .core import pearson, weighted_ridge
from .influence import (chunk_influence, chunk_weights_from_influence,
                        oof_transfer)

_KINDS = ("contiguous", "interleaved", "feature_clusters")


def held_out(X, y, *, low_frac=0.6, k=10, kind="contiguous", n_null=200,
             lam=1.0, seed=0, floor=0.1, min_gap=0.005) -> dict:
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    cut = max(2, int(n * low_frac))
    low, high = np.arange(cut), np.arange(cut, n)
    Xl, yl, Xh, yh = X[low], y[low], X[high], y[high]
    nlow = len(low)

    ks = sorted({5, 10, 20, int(k)})
    kinds = list(dict.fromkeys((kind,) + _KINDS))   # caller's kind first, then the rest

    base_oof = oof_transfer(Xl, yl, assign(nlow, max(ks), "contiguous"), lam=lam)
    best = None
    for kk in ks:
        for kd in kinds:
            arg = Xl if kd == "feature_clusters" else nlow
            try:
                chunks = assign(arg, kk, kd)
            except Exception:
                continue
            if len(chunks) < 2:
                continue
            infl = chunk_influence(Xl, yl, chunks, lam=lam)
            w = chunk_weights_from_influence(infl, chunks, nlow, floor=floor,
                                             min_gap=min_gap)
            # selection score: how much the reweighting lifts LOW out-of-fold
            # transfer (a pure LOW cross-validation; HIGH never enters).
            uni = oof_transfer(Xl, yl, chunks, sw=None, lam=lam)
            wgt = oof_transfer(Xl, yl, chunks, sw=w, lam=lam)
            sel = wgt - uni
            cand = {"k": kk, "kind": kd, "sel": sel, "sel_lift": sel,
                    "chunks": chunks, "influence": infl, "weights": w}
            # tie-break toward stronger, clearer chunk separation
            cand["sep"] = float(infl.std())
            if best is None or (cand["sel"], cand["sep"]) > (best["sel"], best["sep"]):
                best = cand

    w = best["weights"]
    learned = pearson(weighted_ridge(Xl, yl, Xh, sw=w, lam=lam), yh)
    base = pearson(weighted_ridge(Xl, yl, Xh, lam=lam), yh)

    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null)
    for i in range(n_null):
        wn = w[rng.permutation(nlow)]
        nulls[i] = pearson(weighted_ridge(Xl, yl, Xh, sw=wn, lam=lam), yh)
    p95 = float(np.quantile(nulls, 0.95))

    return {
        "learned": learned, "uniform": base, "lift": learned - base,
        "null_p95": p95, "null_mean": float(nulls.mean()),
        "null_p": float((nulls >= learned).mean()),
        "beats_null": bool(learned > p95 and (learned - base) > 0.005),
        "best_k": best["k"], "best_kind": best["kind"],
        "sel_lift": best["sel_lift"], "base_oof": base_oof,
        "weights": w, "influence": best["influence"], "chunks": best["chunks"],
    }
