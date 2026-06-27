"""Numeric core: ``pearson`` plus a weighted ridge whose Gram solve makes every
refit cheap.

The leave-chunk-out influence loop and the permutation null both refit the same
small problem many times, so the per-fit cost has to be tiny. Per-sample weights
are normalized to mean 1 before solving, so a reweighting only *redistributes*
emphasis across rows — it never changes the effective amount of data the fit
thinks it has (which keeps the regularization ``lam`` comparable across weightings
and makes the null magnitude-matched by construction)."""

from __future__ import annotations

import numpy as np


def pearson(a, b) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / d) if d > 0 else 0.0


def weighted_ridge(X_tr, y_tr, X_ev, sw=None, lam=1.0):
    """Weighted ridge via the Gram trick; returns predictions on ``X_ev``.

    ``sw`` is a per-sample weight vector (normalized to mean 1). The normal
    equations are formed on the weighted, centered design — ``A = Xc.T @ (Xc*w)``,
    ``b = Xc.T @ (w*(y-ybar))`` — and solved with an explicit ``lam*I`` ridge, so
    the solve is ``p x p`` regardless of the number of rows.
    """
    X_tr = np.asarray(X_tr, float)
    y_tr = np.asarray(y_tr, float).ravel()
    X_ev = np.asarray(X_ev, float)
    n, p = X_tr.shape
    w = np.ones(n) if sw is None else np.asarray(sw, float)
    w = w / w.mean() if w.mean() > 0 else np.ones(n)
    sw_sum = w.sum()
    mu = (X_tr * w[:, None]).sum(axis=0) / sw_sum
    ybar = float((y_tr * w).sum() / sw_sum)
    Xc = X_tr - mu
    A = Xc.T @ (Xc * w[:, None])
    b = Xc.T @ (w * (y_tr - ybar))
    beta = np.linalg.solve(A + lam * np.eye(p), b)
    return (X_ev - mu) @ beta + ybar
