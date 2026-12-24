# chunkweight

> Weight samples by the behavior of the **chunk** they belong to. Partition rows
> into chunks (contiguous time blocks, interleaved, or feature clusters), measure
> each chunk's leave-chunk-out contribution to out-of-fold transfer, and
> **downweight the chunks that hurt**  -  a coarse, explainable form of sample
> weighting aimed at regime breaks and bad batches.
>
> **The honest catch, baked in:** chunk reweighting *overfits the split it is
> tuned on.* Sweeping chunk sizes and partition kinds will almost always find some
> chunking that looks great on the selection rows yet buys nothing on rows it never
> saw. So the only output that counts is the **held-out + magnitude-matched-null**
> verdict  -  it tells you which case you're in.

```python
from chunkweight import held_out
from chunkweight.synth import make_bad_chunks

X, y, info = make_bad_chunks()        # 3 contiguous training chunks follow a wrong rule
r = held_out(X, y)
print(r["lift"], r["beats_null"], r["best_kind"])
# 0.0928  True  contiguous     -> a real, held-out-verified win
```

numpy-only. No sklearn, no network, no API keys.

## Why chunks (and why be paranoid about them)

Real tabular data is rarely i.i.d. A sensor drifts for a month, a logging bug
corrupts a batch, a policy change flips a relationship  -  a contiguous *stretch* of
rows follows a different rule than the rest. Reweighting individual rows is noisy;
reweighting whole **chunks** is coarse, robust, and explainable ("we trusted weeks
1–8, suppressed weeks 9–11").

But chunk reweighting is also a near-perfect machine for fooling yourself. You try
a few chunk sizes and a couple of partition schemes, keep the one that scores best,
and  -  because you *selected* it on those rows  -  it looks like a win. On fresh data
it's often nothing. This tool is built around that failure mode rather than against
it: it does the sweep, then **refuses to call it a win unless it survives a held-out
split and a magnitude-matched null.**

## What it does

1. **Partition** the rows into chunks (`chunks.py`).
2. **Score** each chunk's *leave-chunk-out influence*  -  how much having it in the
   training set helps predict the other chunks (`influence.py`). High = carries the
   consensus signal; low/negative = pulls the fit toward a different rule.
3. **Weight** rows: chunks with low influence get pushed toward a floor; the vector
   is normalized to mean 1 so the fit stays comparable to uniform. A **noise-floor
   guard** (`min_gap`) keeps the weights *exactly uniform* when no chunk's influence
   stands out beyond numerical noise, so the tool won't manufacture structure from
   nothing.
4. **Validate** on a held-out split against a null (`validate.py`)  -  the only step
   whose verdict you should trust.

## The verdict (`held_out`)

```python
r = held_out(X, y, low_frac=0.6, n_null=200, lam=1.0, seed=0)
```

* splits rows into an early **LOW** part and a late **HIGH** (held-out) part;
* on **LOW only**, sweeps `k ∈ {5, 10, 20}` × `{contiguous, interleaved,
  feature_clusters}`, computes each chunking's per-chunk influence via an internal
  LOW cross-validation (HIGH is never touched), and keeps the best by low-CV lift;
* refits on LOW with the chosen weights and reports transfer to **HIGH**, versus
  (a) uniform and (b) a **magnitude-matched null**  -  the *same* weights permuted
  across the LOW rows, refit, scored on HIGH, `n_null` times.

```python
{
  "learned": 0.8788, "uniform": 0.7860, "lift": 0.0928,   # held-out transfer
  "null_p95": 0.8109, "null_p": 0.0,                       # vs the permutation null
  "beats_null": True,                                      # learned > null p95 AND > uniform
  "best_k": 5, "best_kind": "contiguous",
  "sel_lift": 0.0339,                                      # what the TUNED split showed
  "weights": ..., "influence": ..., "chunks": ...,
}
```

`beats_null` is the answer. `sel_lift` is what the reweighting looked like back on
the split it was *selected* on  -  **when `sel_lift` is positive but `beats_null` is
False, you are looking at the trap, not a gain.**

## The trap, shown honestly (`chunkweight demo`)

```
## 1. Regime break: 3 contiguous training chunks follow a wrong rule
  best chunking    : k=5, contiguous  (picked by the low-split CV sweep)
  chunks downweighted: 2 of 5  (lowest chunk weight 0.18)
  held-out transfer: 0.8788   (uniform 0.7860, lift +0.0928)
  null p95 / p     : 0.8109 / 0.000
  VERDICT          : REAL  -  beats held-out null
  -> mean weight on planted-bad rows 0.74 vs good rows 1.19 (bad suppressed)

## 2. Homogeneous control: one clean regime, nothing to gain
  chunks downweighted: 0 of 5     # noise-floor guard -> weights stay uniform
  held-out transfer: 0.9451   (uniform 0.9451, lift +0.0000)
  VERDICT          : no gain over null (the honest answer)

## 2b. The overfitting trap, made visible (same data, guard OFF)
  chunks downweighted: 3 of 10  (tuned-split lift +0.0002 -> looks like a finding)
  held-out transfer: 0.9449   (uniform 0.9451, lift -0.0002)
  VERDICT          : no gain over null (the honest answer)
```

On a real regime break the bad chunks are found, suppressed, and the held-out
transfer clears the null. On homogeneous data the noise-floor guard keeps the
weights uniform  -  but turn it off and the sweep *will* downweight chunks and post
a positive tuned-split lift (you always find something on the rows you tuned on).
The held-out null is not fooled: no gain. On real data  -  more features, fewer rows,
more chunkings tried  -  that tuned-split number can look far bigger while still
failing the held-out null. **Catching that is the whole point.**

## CLI

```bash
chunkweight demo                       # the regime-break win + the honest control
chunkweight fit data.csv --target y    # chunk-reweight your rows, held-out + null verdict
chunkweight fit data.csv --target y --low-frac 0.7 --n-null 500
```

Rows are assumed **time-ordered** (the held-out split is the late tail).

## API

```python
from chunkweight import (
    held_out,                       # the verdict (use this)
    chunk_influence,                # per-chunk leave-chunk-out influence
    chunk_weights_from_influence,   # influence -> per-row weights (mean 1)
    assign, contiguous, interleaved, feature_clusters,   # partitioners
    weighted_ridge, pearson,        # the cheap weighted ridge + metric
)
```

## Layout

```
chunkweight/
  core.py        pearson + weighted ridge (Gram solve; weights normalized to mean 1)
  chunks.py      partitioners: contiguous / interleaved / feature_clusters + assign
  influence.py   per-chunk leave-chunk-out influence -> per-row weights
  validate.py    held_out: sweep on LOW, judge on HIGH vs a magnitude-matched null
  synth.py       make_bad_chunks (the niche win) / make_homogeneous (the control)
  cli.py         the `chunkweight` command
```

MIT. numpy-only  -  no dependencies beyond numpy, no network, no API keys.

## Continuous `0-100` Analog Confidence Calibration (`v0.2.0`)

Map `held_out()` results onto a continuous `0-100` analog confidence scale governed by `chunkweight/data/analog_calibration_grid.json` (`70.0` default usable floor). Candidate weightings that fail the held-out permutation null are capped below the usable floor and retained in `retained_low_confidence_manifold`:

```python
from chunkweight import held_out, calibrate_held_out_confidence

cal = calibrate_held_out_confidence({"learned": 0.94, "uniform": 0.72, "lift": 0.22, "null_p": 0.0, "beats_null": True})
assert cal["usable_confidence_floor_0_100"] == 70.0
assert cal["meets_usable_confidence_floor"] is True
assert cal["routing_band"] == "usable_primary"
```

## Reference Artifacts & Analog Org Brain Ecosystem

- Agent Skill specification: [SKILL.md](SKILL.md)
- LLM context index: [llms.txt](llms.txt)
- Prior art & clean-room attribution: [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)
- **Open-Core Analog Org Brain Generator:** [Amarel-Taylor-Scott/org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)
- **Computer-Use Org Brain Overview:** [teleionlabs.com/computer-use](https://teleionlabs.com/computer-use)
- **Zero-Login 0-100 Analog Contradiction Grader:** [teleionlabs.com/grader](https://teleionlabs.com/grader)
- **Interactive Pre-Click Confidence Co-Pilot Playground:** [amarel-taylor-scott.github.io/playgrounds/pre-click-confidence-copilot](https://amarel-taylor-scott.github.io/playgrounds/pre-click-confidence-copilot/)
- [Teleion Labs](https://teleionlabs.com/): Your Org Brain is a combined graph and vector database that supercharges your bots and agents.
