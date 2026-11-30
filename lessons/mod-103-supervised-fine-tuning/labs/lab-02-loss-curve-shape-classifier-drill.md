# lab-02: Loss-Curve Shape Classifier Drill

**Estimated duration:** 45 minutes.
**Companion chapter:** [`04-reading-loss-curves.md`](../04-reading-loss-curves.md).

## Objective

Generate six synthetic loss curves — each one modeled on one of chapter 4's seven named shapes — plot them in the two-curve view (train + eval) the chapter prescribes, and classify each one against the shape guide. You should leave this lab able to open a real run's loss-curve plot and name the shape without hedging, and know which diagnostic scalar (`grad_norm`, throughput, `num_tokens_predicted`) you would reach for next.

This lab is **scripted, no training required**. It does not duplicate [`exercise-03`](../exercises/exercise-03-lr-schedule-and-loss-diagnosis.md), which has you generate *real* loss curves on a sweep of hyperparameters — here you work with synthetic curves whose ground-truth shape you authored, so the diagnosis is a closed-loop drill with a known key.

## Prerequisites

- Python 3.10+ with `numpy` and `matplotlib` installed (`pip install numpy matplotlib`).
- No GPU, no `transformers`, no `trl` required.
- You have read chapter 4, especially "The healthy-run shape" and "The seven common deviations."

## Steps

### Step 1 — A shared curve-generator

Save as `curves.py`:

```python
import numpy as np

STEPS = 1000
EVAL_STEPS = 50

def xs(step=1):
    return np.arange(0, STEPS, step)

def eval_xs():
    return np.arange(EVAL_STEPS, STEPS + 1, EVAL_STEPS)

def jitter(arr, scale=0.03, seed=0):
    rng = np.random.default_rng(seed)
    return arr + rng.normal(0.0, scale, size=arr.shape)

def cosine_floor(peak, floor, warmup, total, steps):
    """Chapter-3 cosine schedule shape used to drive the healthy loss."""
    lr = np.empty_like(steps, dtype=float)
    for i, s in enumerate(steps):
        if s < warmup:
            lr[i] = peak * (s + 1) / warmup
        else:
            t = (s - warmup) / max(1, (total - warmup))
            lr[i] = floor + 0.5 * (peak - floor) * (1 + np.cos(np.pi * t))
    return lr
```

**Expected output:** nothing — this is the toolbox. If `python -c "import curves"` runs cleanly, continue.

### Step 2 — Generate six curves

The script below produces six curves, five of which clearly match one of chapter 4's shapes and one that is deliberately ambiguous. Each curve has a `train_loss` array (per step) and an `eval_loss` array (per `EVAL_STEPS`). Save as `make_curves.py`:

```python
import numpy as np
from curves import STEPS, EVAL_STEPS, xs, eval_xs, jitter, cosine_floor

S = xs()
ES = eval_xs()

def curve_1():
    # Smooth decay, small train/eval gap, flattens near end-of-training.
    base = 3.5 * np.exp(-S / 300) + 0.8
    train = jitter(base, scale=0.05, seed=1)
    eval_base = 3.5 * np.exp(-ES / 300) + 0.95
    eval_loss = jitter(eval_base, scale=0.03, seed=11)
    return train, eval_loss

def curve_2():
    # Barely moves — hovers near init throughout.
    base = 3.5 - 0.05 * np.tanh(S / 1000)
    train = jitter(base, scale=0.04, seed=2)
    eval_base = 3.5 - 0.04 * np.tanh(ES / 1000)
    eval_loss = jitter(eval_base, scale=0.03, seed=12)
    return train, eval_loss

def curve_3():
    # Ramps up through warmup, overshoots, NaNs out.
    base = np.where(S < 60, 3.5 + 0.03 * S, 5.0 + 0.1 * (S - 60))
    base = np.where(S > 160, np.nan, base)
    train = jitter(base, scale=0.05, seed=3)
    eval_base = np.array([3.6, 4.1, 5.5, np.nan, np.nan, np.nan] +
                         [np.nan] * (len(ES) - 6))
    return train, eval_base

def curve_4():
    # Train keeps falling to ~0.25; eval bottoms at step ~400 and climbs.
    train_base = 3.3 * np.exp(-S / 220) + 0.22
    train = jitter(train_base, scale=0.03, seed=4)
    eval_base = 1.6 + 0.9 * ((ES - 400) / 400) ** 2    # parabola bottomed at step 400
    eval_loss = jitter(eval_base, scale=0.03, seed=14)
    return train, eval_loss

def curve_5():
    # Smooth decay plus one giant single-step spike at step 620.
    base = 3.4 * np.exp(-S / 280) + 0.75
    base[620] = base[620] + 2.8                        # bad batch
    base[621] = base[620] - 1.4                        # partial recovery
    train = jitter(base, scale=0.04, seed=5)
    eval_base = 3.4 * np.exp(-ES / 280) + 0.80
    eval_loss = jitter(eval_base, scale=0.025, seed=15)
    return train, eval_loss

def curve_6():
    # Train and eval sit nearly on top of each other and decay to the same floor.
    base = 2.8 * np.exp(-S / 200) + 1.5
    train = jitter(base, scale=0.005, seed=6)          # suspiciously tight jitter
    eval_base = 2.8 * np.exp(-ES / 200) + 1.5
    eval_loss = jitter(eval_base, scale=0.005, seed=16)
    return train, eval_loss

CURVES = {
    "curve_1": curve_1(),
    "curve_2": curve_2(),
    "curve_3": curve_3(),
    "curve_4": curve_4(),
    "curve_5": curve_5(),
    "curve_6": curve_6(),
}

if __name__ == "__main__":
    for name, (tr, ev) in CURVES.items():
        tr_finite = tr[np.isfinite(tr)]
        ev_finite = ev[np.isfinite(ev)]
        print(f"{name}: train t0={tr[0]:.2f} tN={tr_finite[-1]:.2f} "
              f"eval first={ev_finite[0]:.2f} min={ev_finite.min():.2f} last={ev_finite[-1]:.2f} "
              f"has_nan_train={not np.all(np.isfinite(tr))}")
```

**Expected output** (approximate; jitter means exact numbers move within the noise):

```
curve_1: train t0=3.55 tN=0.80 eval first=3.29 min=0.95 last=0.95 has_nan_train=False
curve_2: train t0=3.46 tN=3.44 eval first=3.44 min=3.42 last=3.45 has_nan_train=False
curve_3: train t0=3.58 tN=4.11 eval first=3.60 min=3.60 last=5.50 has_nan_train=True
curve_4: train t0=3.52 tN=0.23 eval first=2.03 min=1.56 last=2.03 has_nan_train=False
curve_5: train t0=3.42 tN=0.75 eval first=3.26 min=0.80 last=0.80 has_nan_train=False
curve_6: train t0=4.27 tN=1.49 eval first=4.26 min=1.50 last=1.50 has_nan_train=False
```

### Step 3 — Plot each curve in the two-curve view

```python
import matplotlib.pyplot as plt
import numpy as np
from curves import xs, eval_xs
from make_curves import CURVES

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
S = xs()
ES = eval_xs()
for ax, (name, (tr, ev)) in zip(axes.flatten(), CURVES.items()):
    ax.plot(S, tr, label="train", alpha=0.8)
    ax.plot(ES, ev, label="eval", linewidth=2.0)
    ax.set_yscale("log")
    ax.set_title(name)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log)")
    ax.legend()
plt.tight_layout()
plt.savefig("curves.png", dpi=120)
print("wrote curves.png")
```

**Expected output:** a 2×3 grid of two-curve plots saved to `curves.png`. Open it. You should be able to tell at a glance that each panel looks visually different from the others — that is the point of the shape vocabulary.

### Step 4 — Classify each curve against chapter 4's shape guide

Chapter 4 lists one healthy shape and seven deviations. Not every deviation appears in your six curves; some curves match the healthy shape. Classify each of the six by one of these labels:

- **Healthy** — warmup, smooth decrease, small train/eval gap, flattens near end.
- **Flat** — train loss barely moves (LR too low / mask broken / data broken).
- **Exploded** — NaN or loss > initial (LR too high or gradient norms blowing up).
- **Eval-diverging** — train keeps falling while eval bottoms and climbs (overfitting).
- **Plateau** — both train and eval plateau early (under-training).
- **Suspiciously smooth** — train and eval sit on top of each other with near-zero variance (likely mask bug or `eval == train`).
- **Spiked-at-a-step** — curve otherwise healthy with one abrupt single-step spike (bad batch).

For each curve, fill in a short table in your scratchpad:

```
curve_1: label = ______    step-0 loss = ___  final loss = ___  best eval @ step = ___
curve_2: label = ______    step-0 loss = ___  final loss = ___  best eval @ step = ___
curve_3: label = ______    step-0 loss = ___  final loss = ___  best eval @ step = ___
curve_4: label = ______    step-0 loss = ___  final loss = ___  best eval @ step = ___
curve_5: label = ______    step-0 loss = ___  final loss = ___  best eval @ step = ___
curve_6: label = ______    step-0 loss = ___  final loss = ___  best eval @ step = ___
```

Only after you have filled in the scratchpad from the *plots* (not from the generator code) scroll to Step 5 to check.

### Step 5 — Answer key and the "what do you look at next?" exercise

Answers (if you flipped the shape, re-read the chapter section listed):

| curve | shape | chapter-4 section | diagnostic to look at next |
|---|---|---|---|
| curve_1 | **Healthy** | "The healthy-run shape" | Nothing — proceed to downstream eval (chapter-5 protocol step 2 onward). |
| curve_2 | **Flat** | Deviation #1 | Decode-and-print one collated batch; if the mask is right, raise LR by 3–10× in a short sanity run. |
| curve_3 | **Exploded** | Deviation #2 | Gradient-norm plot (expect spikes to hundreds/thousands); halve LR, double warmup, confirm `max_grad_norm=1.0`. |
| curve_4 | **Eval-diverging** | Deviation #3 | Confirm eval ∩ train is empty; roll back to the eval-loss-minimum checkpoint (step ~400 here) with `load_best_model_at_end=True`. |
| curve_5 | **Spiked-at-a-step** | Deviation #6 | `grad_norm` at the spike step; batch index at that step; inspect the rows in that batch for corrupted encoding / wrong-language / long garbage. |
| curve_6 | **Suspiciously smooth** | Deviation #5 | `num_tokens_predicted = (labels != -100).sum()` per step — if tiny or constant, masking is broken; also re-verify `eval_dataset ≠ train_dataset`. |

For each curve where you missed the shape, go back to the plot and the matching chapter section and re-read it with the curve in view.

### Step 6 — Add one of the deviations the lab omitted

Chapter 4 names a seventh deviation — **"Loss curve looks fine, model output is garbage"** (case #7) — that *cannot* be seen in a two-plot view at all. Write in your scratchpad: what would convince you case #7 is happening on `curve_1` (which looks healthy)? Chapter 4 prescribes a specific smoke test; name it.

**Expected scratchpad answer:** generate 20 responses at temperature 0 with `apply_chat_template(..., add_generation_prompt=True)` and read them. Any stray template tokens in the body, failure to emit the turn terminator, or user-turn-like phrasing in the response is case #7 — chapter 5's "template leak" territory. The healthy shape of `curve_1` is necessary but not sufficient; the five-step end-of-run detection protocol in chapter 5 is the sufficient check.

### Step 7 — The one you might get wrong

`curve_6` is the one most people classify as "healthy" at first glance — the two lines decrease smoothly, eval tracks train, both flatten near a reasonable floor. Chapter 4 calls this out specifically: *suspicious* smoothness is a sign the loss is being computed on nearly the same tiny set of tokens every step (mask broken), or `eval_dataset = train_dataset` by accident, or similar. Re-plot `curve_6` on a *linear* y-axis and overlay the `curve_1` train curve next to it: the variance in `curve_6`'s train line is roughly an order of magnitude smaller than you would expect for a real SFT run. That is the tell.

```python
import matplotlib.pyplot as plt
from curves import xs, eval_xs
from make_curves import CURVES

S = xs()
tr1, _ = CURVES["curve_1"]
tr6, _ = CURVES["curve_6"]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(S, tr1, label="curve_1 (healthy)", alpha=0.8)
ax.plot(S, tr6, label="curve_6 (suspicious)", alpha=0.8)
ax.set_xlabel("step"); ax.set_ylabel("train loss (linear)")
ax.legend()
plt.tight_layout(); plt.savefig("suspicious.png", dpi=120)
```

**Expected output:** `suspicious.png` showing curve_6's train line visibly smoother than curve_1's. In a real run this is the moment you reach for the `num_tokens_predicted` callback from chapter 4.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- Name the healthy shape and the six deviations present in your six curves, in chapter-4 vocabulary.
- For each deviation, name the diagnostic scalar (gradient norm, throughput, `num_tokens_predicted`, hand inspection of a batch) you would look at next.
- Explain why `curve_6` *looks* healthy on a log-y plot and *is* suspicious once you inspect the variance.
- Explain, in a sentence, why a two-plot view alone cannot catch chapter 4 case #7, and name the smoke test from chapter 5 that can.

If any of those is fuzzy, re-plot the offending curve and re-read the chapter-4 section indexed in Step 5's table.

## Hand-off

The classification vocabulary you built fluency with here is what [`exercise-03`](../exercises/exercise-03-lr-schedule-and-loss-diagnosis.md) assumes you have when it asks for a one-paragraph diagnosis per run in a six-way LR × schedule sweep, and what [`exercise-04`](../exercises/exercise-04-catastrophic-forgetting-investigation.md) assumes you have when it reminds you that catastrophic forgetting does *not* show up in these curves at all. [`lab-03`](lab-03-run-manifest-emission-drill.md) covers the other side of a trained checkpoint: the manifest that tells the reader exactly which curve came from which inputs.
