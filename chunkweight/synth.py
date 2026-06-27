"""Synthetic datasets that isolate exactly what chunk-reweighting can and cannot
do — and, just as importantly, the honest negative control.

* ``make_bad_chunks`` — a clean linear regime, except a few CONTIGUOUS training
  chunks were generated from a DIFFERENT coefficient vector (a regime break).
  With ``clean_high`` the held-out tail is all good-regime, so downweighting the
  bad chunks measurably improves held-out transfer and should beat a
  magnitude-matched null. This is the niche win.
* ``make_homogeneous`` — one clean regime, no bad chunks, nothing to gain. Chunk
  reweighting must NOT beat the null here. It will usually still look like a small
  gain on the split it was tuned on — that is the overfitting trap this tool
  exists to expose, so the demo prints it.
"""

from __future__ import annotations

import numpy as np


def make_bad_chunks(n=1800, p=8, n_chunks=12, n_bad=3, noise=0.3, seed=0,
                    clean_high=True, low_frac=0.6):
    """Contiguous chunks; ``n_bad`` of them (placed within the training region so
    the held-out tail stays clean when ``clean_high``) follow a wrong coefficient
    vector. Returns ``(X, y, info)`` with the planted ``bad_chunks`` / ``bad_rows``.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta_good = rng.standard_normal(p)
    # A clearly different regime: orthogonalize a second draw against beta_good so
    # the bad chunks genuinely pull the fit elsewhere (not just a rescaling).
    b2 = rng.standard_normal(p)
    b2 = b2 - (b2 @ beta_good) / (beta_good @ beta_good) * beta_good
    beta_bad = b2 / np.linalg.norm(b2) * np.linalg.norm(beta_good)

    y = X @ beta_good + noise * rng.standard_normal(n)

    bounds = np.array_split(np.arange(n), n_chunks)
    cut = int(n * low_frac) if clean_high else n
    # chunks lying entirely inside the training region are eligible to be "bad"
    low_ids = [i for i, c in enumerate(bounds) if c[-1] < cut]
    if not low_ids:
        low_ids = [0]
    n_bad = min(n_bad, len(low_ids))
    # A regime break is a CONTIGUOUS stretch, so the bad chunks are adjacent
    # (offset by one chunk to leave an early good-regime anchor). Keeping the
    # break contiguous is also what makes it stay a clear minority within any
    # coarse re-chunking of the training rows, rather than tipping a fold to
    # bad-majority and inverting the consensus.
    start = min(1 if len(low_ids) > n_bad else 0, len(low_ids) - n_bad)
    bad_ids = [int(low_ids[start + j]) for j in range(n_bad)]

    bad_rows = []
    for i in bad_ids:
        c = bounds[i]
        y[c] = X[c] @ beta_bad + noise * rng.standard_normal(len(c))
        bad_rows.extend(c.tolist())

    info = {
        "bad_chunks": bad_ids,
        "bad_rows": np.array(sorted(bad_rows)),
        "chunk_size": int(np.ceil(n / n_chunks)),
        "n_chunks": n_chunks,
    }
    return X, y, info


def make_homogeneous(n=1500, p=8, noise=1.0, seed=0):
    """One clean linear regime, no bad chunks. Chunk reweighting must NOT beat the
    null here (the honest negative)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = rng.standard_normal(p)
    y = X @ beta + noise * rng.standard_normal(n)
    return X, y, {"bad_chunks": [], "bad_rows": np.array([], dtype=int)}
