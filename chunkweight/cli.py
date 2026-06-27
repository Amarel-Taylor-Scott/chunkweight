"""``chunkweight`` CLI — a transparent demo and a fit-your-own-CSV command.

    chunkweight demo                       # a regime-break win, and the honest no-gain control
    chunkweight fit data.csv --target y    # chunk-reweight your rows, held-out + null verdict

Rows are assumed time-ordered (the held-out split is the late tail). Every result
is judged on a held-out split against a magnitude-matched permutation null — the
only honest test, because the chunk-size/partition sweep overfits the split it is
selected on.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from .synth import make_bad_chunks, make_homogeneous
from .validate import held_out


def _chunk_weight_summary(r):
    w = r["weights"]
    chunks = r["chunks"]
    cw = np.array([float(w[c].mean()) for c in chunks])
    down = int((cw < 0.9).sum())
    order = np.argsort(cw)
    return cw, down, order


def _show(r):
    print("  best chunking    : k=%d, %s  (picked by the low-split CV sweep)"
          % (r["best_k"], r["best_kind"]))
    cw, down, order = _chunk_weight_summary(r)
    print("  chunks downweighted: %d of %d  (lowest chunk weight %.2f)"
          % (down, len(cw), cw.min()))
    print("  held-out transfer: %.4f   (uniform %.4f, lift %+.4f)"
          % (r["learned"], r["uniform"], r["lift"]))
    print("  null p95 / p     : %.4f / %.3f" % (r["null_p95"], r["null_p"]))
    print("  tuned-split lift : %+.4f   (what the selection rows showed)" % r["sel_lift"])
    print("  VERDICT          : %s" %
          ("REAL — beats held-out null" if r["beats_null"]
           else "no gain over null (the honest answer)"))


def cmd_demo(_a) -> int:
    print("Rows are split early/late. On the EARLY rows we sweep chunk sizes and")
    print("partition kinds, score each chunk's leave-chunk-out influence, and")
    print("downweight the chunks that hurt. The reweighting is then judged ONLY on")
    print("the late held-out rows, against a null that permutes the same weights.\n")

    print("## 1. Regime break: 3 contiguous training chunks follow a wrong rule")
    print("##    (held-out tail is all good-regime — downweighting should pay off)")
    X, y, info = make_bad_chunks(seed=0)
    r = held_out(X, y, seed=0)
    _show(r)
    w = r["weights"]
    bad = info["bad_rows"]
    bad = bad[bad < len(w)]
    good = np.ones(len(w), bool)
    good[bad] = False
    print("  -> mean weight on planted-bad rows %.2f vs good rows %.2f (bad suppressed)\n"
          % (float(w[bad].mean()), float(w[good].mean())))

    print("## 2. Homogeneous control: one clean regime, nothing to gain")
    print("##    (chunk reweighting must NOT beat the null)")
    X, y, _ = make_homogeneous(seed=0)
    r = held_out(X, y, seed=0)
    _show(r)
    print("  -> with the noise-floor guard on (default), no chunk's influence stands")
    print("     out past numerical noise, the weights stay uniform, and the verdict")
    print("     is a clean no-gain.\n")

    print("## 2b. The overfitting trap, made visible (same data, noise-floor guard OFF)")
    rt = held_out(X, y, seed=0, min_gap=0.0)
    cw, down, _ = _chunk_weight_summary(rt)
    print("  best chunking    : k=%d, %s" % (rt["best_k"], rt["best_kind"]))
    print("  chunks downweighted: %d of %d  (tuned-split lift %+.4f -> looks like a finding)"
          % (down, len(cw), rt["sel_lift"]))
    print("  held-out transfer: %.4f   (uniform %.4f, lift %+.4f)"
          % (rt["learned"], rt["uniform"], rt["lift"]))
    print("  null p95 / p     : %.4f / %.3f" % (rt["null_p95"], rt["null_p"]))
    print("  VERDICT          : %s" %
          ("REAL — beats held-out null" if rt["beats_null"]
           else "no gain over null (the honest answer)"))
    print("  -> let the sweep act on within-noise differences and it DOES downweight")
    print("     chunks and post a positive tuned-split lift: chunk reweighting overfits")
    print("     the split it is tuned on. The held-out null is not fooled — no gain.")
    print("     (On real data — more features, fewer rows, more chunkings tried — that")
    print("     tuned-split number can look far bigger while still failing here. That")
    print("     gap, and catching it, is the whole reason this tool exists.)")
    return 0


def _load_csv(path, target):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [row for row in rd if row]
    if target not in header:
        raise SystemExit("chunkweight: target %r not in header" % target)
    ti = header.index(target)
    fi = [i for i in range(len(header)) if i != ti]
    X = np.array([[float(row[i]) for i in fi] for row in rows], float)
    y = np.array([float(row[ti]) for row in rows], float)
    return X, y, [header[i] for i in fi]


def cmd_fit(a) -> int:
    X, y, _names = _load_csv(a.file, a.target)
    print("# %s: %d rows x %d feats (rows assumed time-ordered)\n" % (a.file, *X.shape))
    r = held_out(X, y, low_frac=a.low_frac, n_null=a.n_null, lam=a.lam, seed=0)
    _show(r)
    if not r["beats_null"]:
        print("\n  Chunk reweighting did not beat the held-out null here — the honest")
        print("  read is that the apparent chunk structure is tuned-split overfitting.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="chunkweight", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="regime-break win + honest no-gain control").set_defaults(fn=cmd_demo)
    p = sub.add_parser("fit", help="chunk-reweight your CSV, held-out + null verdict")
    p.add_argument("file")
    p.add_argument("--target", required=True)
    p.add_argument("--low-frac", dest="low_frac", type=float, default=0.6)
    p.add_argument("--n-null", dest="n_null", type=int, default=200)
    p.add_argument("--lam", type=float, default=1.0)
    p.set_defaults(fn=cmd_fit)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
