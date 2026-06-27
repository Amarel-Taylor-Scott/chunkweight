"""Per-chunk influence on out-of-fold transfer, and the row weights derived from
it.

``chunk_influence`` asks, for every chunk, a leave-chunk-out question entirely
*inside* the given rows (no peeking at any held-out split): how much does having
this chunk in the training set help predict the OTHER chunks?

For each evaluation chunk ``e`` we fit on the rest and score the prediction of
``e`` (a clean out-of-fold score). Then, for every other chunk ``c``, we drop
``c`` as well and re-score ``e``. The *paired* difference
``score(with c) - score(without c)`` isolates ``c``'s contribution to predicting
``e``; averaging over all ``e != c`` gives the chunk's influence.

* influence high  → removing the chunk *hurts* prediction of the rest → it carries
  the consensus signal → keep it.
* influence low/negative → removing the chunk *helps* (or barely matters) → it is
  pulling the fit toward a different rule (a regime break / corrupted rows) → it
  is a candidate to downweight.

``chunk_weights_from_influence`` turns those scores into per-row weights in
``[floor, 1]`` (rows in low-influence chunks pushed toward ``floor``), normalized
to mean 1 so the downstream fit stays comparable to uniform.
"""

from __future__ import annotations

import numpy as np

from .core import pearson, weighted_ridge


def chunk_influence(X, y, chunks, lam=1.0) -> np.ndarray:
    """Per-chunk leave-chunk-out influence on transfer to the other chunks.

    Returns an array of length ``len(chunks)``; entry ``c`` is the mean drop in
    out-of-fold correlation on the other chunks caused by removing chunk ``c``
    from the training set. Higher = more useful; low/negative = harmful.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    k = len(chunks)
    full = np.arange(n)
    infl = np.zeros(k)
    counts = np.zeros(k)
    for e in range(k):
        ev = chunks[e]
        if len(ev) < 2:
            continue
        rest_mask = np.ones(n, bool)
        rest_mask[ev] = False
        rest = full[rest_mask]
        if len(rest) < 2:
            continue
        base = pearson(weighted_ridge(X[rest], y[rest], X[ev], lam=lam), y[ev])
        for c in range(k):
            if c == e or len(chunks[c]) == 0:
                continue
            sub_mask = rest_mask.copy()
            sub_mask[chunks[c]] = False
            sub = full[sub_mask]
            if len(sub) < 2:
                continue
            without = pearson(weighted_ridge(X[sub], y[sub], X[ev], lam=lam), y[ev])
            infl[c] += base - without          # removing c cost this much on fold e
            counts[c] += 1
    return np.where(counts > 0, infl / np.maximum(counts, 1.0), 0.0)


def chunk_weights_from_influence(influence, chunks, n, floor=0.1, min_gap=0.005) -> np.ndarray:
    """Map per-chunk influence to per-row weights in ``[floor, 1]`` (min-max over
    chunks: least-useful chunk -> ``floor``, most-useful -> 1), then normalize the
    whole vector to mean 1. Rows not covered by any chunk keep weight 1.

    Noise-floor gate: if the spread of chunk influences is below ``min_gap`` (in
    correlation units), there is no chunk that meaningfully stands out, so we
    return *exactly uniform* weights instead of amplifying numerical noise into
    structured weights. This is what keeps a homogeneous dataset from manufacturing
    a fake "best chunking" that squeaks past a (very tight) null — the honesty
    control depends on it. Real regime breaks produce spreads 1-2 orders of
    magnitude above ``min_gap``, so they are unaffected.
    """
    influence = np.asarray(influence, float)
    n = int(n)
    lo, hi = float(influence.min()), float(influence.max())
    if hi - lo < min_gap:
        return np.ones(n)
    s = (influence - lo) / (hi - lo)
    chunk_w = floor + (1.0 - floor) * s
    w = np.ones(n)
    for c, cw in zip(chunks, chunk_w):
        w[c] = cw
    m = w.mean()
    return w / m if m > 0 else np.ones(n)


def oof_transfer(X, y, chunks, sw=None, lam=1.0) -> float:
    """Leave-chunk-out OOF correlation on these rows (each chunk predicted from a
    fit on the others, with optional sample weights ``sw``). Used to show what the
    reweighting *looked* like on the split it was tuned on."""
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    full = np.arange(n)
    w = None if sw is None else np.asarray(sw, float)
    pred = np.full(n, np.nan)
    for c in chunks:
        if len(c) == 0:
            continue
        mask = np.ones(n, bool)
        mask[c] = False
        tr = full[mask]
        if len(tr) < 2:
            continue
        swt = None if w is None else w[tr]
        pred[c] = weighted_ridge(X[tr], y[tr], X[c], sw=swt, lam=lam)
    ok = ~np.isnan(pred)
    return pearson(pred[ok], y[ok]) if ok.sum() >= 2 else 0.0
