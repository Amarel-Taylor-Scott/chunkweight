"""Row partitioners. Each returns a list of ``k`` index arrays that together
*partition* the rows (disjoint, covering, in-range).

"Chunk" is not one thing, so the tool sweeps several partition kinds:

* ``contiguous`` — ``k`` time-ordered blocks. Catches *regime breaks*: a stretch
  of rows that followed a different rule (a bad sensor month, a policy change).
* ``interleaved`` — ``row i -> chunk i % k``. Catches *periodic* structure and is
  the natural negative control for contiguous (it scatters any contiguous
  regime evenly across every chunk, so no chunk looks distinct).
* ``feature_clusters`` — rows grouped by where they sit in feature space
  (quantile bins of the first principal component). Catches a sub-population
  that lives in one corner of X. Fully deterministic; no sklearn, no RNG state.

``assign(n_or_X, k, kind)`` dispatches. The point of having several is that the
right chunking is data-dependent, and the validator sweeps them to find it (then
checks the winner against a held-out null, because the sweep itself can overfit).
"""

from __future__ import annotations

import numpy as np


def contiguous(n, k):
    """``k`` contiguous blocks, original (time) order preserved."""
    return [c for c in np.array_split(np.arange(int(n)), k) if len(c)]


def interleaved(n, k):
    """Round-robin: row ``i`` goes to chunk ``i % k``."""
    n = int(n)
    idx = np.arange(n)
    return [idx[idx % k == j] for j in range(k) if np.any(idx % k == j)]


def _first_pc(Xc, iters=64):
    """Leading right-singular vector of centered ``Xc`` via power iteration on the
    covariance. Deterministic (fixed start), no RNG dependence."""
    p = Xc.shape[1]
    C = Xc.T @ Xc
    v = np.ones(p) / np.sqrt(p)
    for _ in range(iters):
        v2 = C @ v
        nv = np.linalg.norm(v2)
        if nv == 0:
            break
        v2 = v2 / nv
        if np.allclose(v2, v) or np.allclose(v2, -v):
            v = v2
            break
        v = v2
    return v


def feature_clusters(X, k):
    """Group rows by feature space: quantile bins of the projection onto the first
    principal component. Equal-sized, deterministic bins (rank-split), each
    returned in original row order."""
    X = np.asarray(X, float)
    n = len(X)
    Xc = X - X.mean(axis=0)
    v = _first_pc(Xc)
    scores = Xc @ v
    order = np.argsort(scores, kind="stable")
    return [np.sort(c) for c in np.array_split(order, k) if len(c)]


def assign(n_or_X, k, kind="contiguous"):
    """Dispatch to a partitioner. ``contiguous``/``interleaved`` take a row count
    (an int) or anything with ``len``; ``feature_clusters`` needs the 2-D ``X``."""
    if kind in ("feature_clusters", "feature", "clusters", "pc"):
        X = np.asarray(n_or_X, float)
        if X.ndim != 2:
            raise ValueError("feature_clusters needs X (2-D array), got a scalar/1-D")
        return feature_clusters(X, k)
    n = int(n_or_X) if np.ndim(n_or_X) == 0 else len(n_or_X)
    if kind == "contiguous":
        return contiguous(n, k)
    if kind == "interleaved":
        return interleaved(n, k)
    raise ValueError("unknown chunk kind %r" % (kind,))
