"""Offline tests for chunkweight — the mechanism (weighted ridge, bad chunks get
lower influence, a real regime break beats the held-out null) AND the honesty
control (a homogeneous dataset must NOT beat the null). numpy only, no network."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunkweight import (  # noqa: E402
    pearson, weighted_ridge, assign, contiguous, interleaved, feature_clusters,
    chunk_influence, chunk_weights_from_influence, held_out,
)
from chunkweight.synth import make_bad_chunks, make_homogeneous  # noqa: E402


def test_weighted_ridge_recovers_ols():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 4))
    beta = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ beta
    pred = weighted_ridge(X[:90], y[:90], X[90:], lam=1e-6)
    assert pearson(pred, y[90:]) > 0.999


def test_weighted_ridge_weights_are_mean_normalized():
    # scaling all sample weights by a constant must not change the prediction
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 3))
    y = X @ rng.standard_normal(3) + 0.1 * rng.standard_normal(80)
    sw = rng.random(60) + 0.2
    a = weighted_ridge(X[:60], y[:60], X[60:], sw=sw, lam=0.5)
    b = weighted_ridge(X[:60], y[:60], X[60:], sw=sw * 7.3, lam=0.5)
    assert np.allclose(a, b)


def test_partitioners_are_valid_partitions():
    rng = np.random.default_rng(2)
    n, k = 200, 7
    X = rng.standard_normal((n, 5))
    for chunks in (contiguous(n, k), interleaved(n, k), feature_clusters(X, k),
                   assign(n, k, "contiguous"), assign(X, k, "feature_clusters")):
        flat = np.concatenate(chunks)
        # disjoint + covering + in-range  <=>  the union is exactly {0..n-1}
        assert np.array_equal(np.sort(flat), np.arange(n))
        assert len(flat) == n                       # no duplicates / no drops
        assert all(len(c) > 0 for c in chunks)


def test_chunk_weights_downweight_low_influence():
    chunks = [np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([6, 7, 8])]
    influence = np.array([-1.0, 0.0, 1.0])          # first chunk is the harmful one
    w = chunk_weights_from_influence(influence, chunks, 9, floor=0.1)
    assert w[:3].mean() < w[6:].mean()              # low-influence chunk suppressed
    assert abs(w.mean() - 1.0) < 1e-9               # normalized to mean 1


def test_chunk_influence_lower_for_bad_chunks():
    X, y, info = make_bad_chunks(seed=0)
    chunks = contiguous(len(y), info["n_chunks"])   # partition aligned with the plant
    infl = chunk_influence(X, y, chunks, lam=1.0)
    bad = info["bad_chunks"]
    good = [i for i in range(len(chunks)) if i not in bad]
    assert np.mean(infl[bad]) < np.mean(infl[good]), (infl[bad], infl[good])


def test_held_out_bad_chunks_beats_null():
    # the niche win: a genuine contiguous regime break is found and downweighted,
    # and the held-out transfer beats a magnitude-matched permutation null
    X, y, _ = make_bad_chunks(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["lift"] > 0.01, r["lift"]
    assert r["beats_null"], r
    assert r["best_kind"] == "contiguous", r["best_kind"]


def test_held_out_homogeneous_does_not_beat_null():
    # the honest control: no bad chunks => chunk reweighting must NOT beat null
    X, y, _ = make_homogeneous(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert abs(r["lift"]) < 0.03, r["lift"]
    assert not r["beats_null"], r


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
