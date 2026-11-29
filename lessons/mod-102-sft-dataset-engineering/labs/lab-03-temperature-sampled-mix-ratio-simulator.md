# lab-03: Temperature-Sampled Mix Ratios on Sources of Very Different Sizes

**Estimated duration:** 40 minutes.
**Companion chapter:** [`06-dataset-mixing.md`](../06-dataset-mixing.md).

## Objective

Simulate, on three fake sources with sizes spanning two orders of magnitude, how the three mixing approaches from chapter 6 — proportional-to-size, temperature-adjusted (`p_i ∝ n_i^α`), and explicit per-source weights — reshape the per-category distribution the model actually sees during training. You should leave this lab able to pick an `α` or a set of explicit weights by *looking at a draw tally* rather than by guessing.

This lab is **scripted, pure-Python, no training**. It does not duplicate [`exercise-05`](../exercises/exercise-05-dataset-mix-card-and-licensing-trace.md), which has you design and document a real 100k mix across at least four categories with a licensing trace and a model-card data section — here you build the numerical intuition for one lever (temperature) that the exercise asks you to justify in prose.

## Prerequisites

- Python 3.10+.
- `numpy` installed (`pip install numpy`).
- You have read chapter 6, especially "Setting proportions: three approaches."

## Steps

### Step 1 — Define the three sources

Three categories with realistic size disparities (large general-chat pool, medium reasoning pile, small safety pile).

```python
import numpy as np

sources = {
    "general_chat": 500_000,
    "reasoning":     50_000,
    "safety":        10_000,
}
sizes = np.array(list(sources.values()), dtype=float)
names = list(sources.keys())
total = sizes.sum()
print(f"total rows: {int(total):,}")
print({n: f"{int(s):>7,} ({100*s/total:5.2f}%)" for n, s in zip(names, sizes)})
```

**Expected output:** the general-chat source is 89.3%, reasoning is 8.9%, safety is 1.8% of the pool. This is the "proportional-to-size" baseline (`α = 1`) — the large source drowns out the small one. The chapter's exact warning: "large sources drown out small ones regardless of their per-example value."

### Step 2 — Compute `p_i ∝ n_i^α` for three temperatures

The mT5-style recipe from the chapter: given source sizes `n_i`, sample each with probability proportional to `n_i^α`.

```python
def mix_probs(sizes: np.ndarray, alpha: float) -> np.ndarray:
    w = sizes ** alpha
    return w / w.sum()

for alpha in (1.0, 0.5, 0.3, 0.0):
    p = mix_probs(sizes, alpha)
    row = "  ".join(f"{n}={100*pi:5.2f}%" for n, pi in zip(names, p))
    print(f"α = {alpha}:  {row}")
```

**Expected output:**

- `α = 1.0`: approximately `general_chat=89.29%, reasoning=8.93%, safety=1.79%` — proportional to size, the baseline.
- `α = 0.5`: roughly `general_chat=72.9%, reasoning=23.1%, safety=10.3%` (concrete values depend on the exact exponentiation, but the small source has climbed meaningfully).
- `α = 0.3`: safety has climbed further; this is the regime "softens source-size disparities without abandoning them entirely."
- `α = 0.0`: uniform across sources — `general_chat=33.3%, reasoning=33.3%, safety=33.3%` — size is ignored entirely.

Write down approximately where safety crosses 5% as you sweep `α` down from 1.0 — that is the point at which mT5-style tempering has done the same job a small explicit upsample would do.

### Step 3 — Run an actual sampling simulation

Probabilities are necessary but not sufficient; the actual training data stream is a sequence of draws. Simulate 100,000 draws at each `α` and count how often each category was sampled.

```python
rng = np.random.default_rng(seed=0xC0FFEE)
N_DRAWS = 100_000

for alpha in (1.0, 0.5, 0.3, 0.0):
    p = mix_probs(sizes, alpha)
    draws = rng.choice(len(names), size=N_DRAWS, p=p)
    counts = np.bincount(draws, minlength=len(names))
    row = "  ".join(f"{n}={c:>6,} ({100*c/N_DRAWS:5.2f}%)"
                    for n, c in zip(names, counts))
    print(f"α = {alpha}:  {row}")
```

**Expected output:** the per-draw percentages at each `α` match the probability table from step 2 to within the ~0.1% noise of 100k draws. This is the number of times the trainer would show the model each category under the given temperature.

(Note: the lab uses a fixed-seed `default_rng` instead of `Math.random()`-style randomness so the numbers you see are reproducible from one run to the next.)

### Step 4 — Compute the upsampling / downsampling factor per source

Chapter 6 also says: when a source is smaller than its target proportion of the mix demands, it will be upsampled; when it is larger, downsampled. Compute both factors for a 100k mix at each `α`.

```python
MIX_SIZE = 100_000

for alpha in (1.0, 0.5, 0.3, 0.0):
    p = mix_probs(sizes, alpha)
    target_rows = p * MIX_SIZE
    factor = target_rows / sizes
    print(f"α = {alpha}:")
    for n, s, tgt, f in zip(names, sizes, target_rows, factor):
        kind = "upsample" if f > 1 else "downsample"
        print(f"  {n:>13}: have {int(s):>7,}, "
              f"target {int(tgt):>6,} rows -> {kind} ×{f:5.3f}")
```

**Expected output:** at `α = 0.0`, `safety` is up-sampled by a factor of ~3.3 (33,333 rows targeted against 10,000 available, so each example is seen ~3.3× within the epoch) while `general_chat` is down-sampled by ~15× (33,333 target against 500,000 available). The chapter's rule: upsampling inside a single epoch means rows *repeat*, which trades diversity for emphasis. Write down what you would do if the safety pile were only 2,000 rows and you targeted 33% of the mix — an 16× upsample is usually when you would reach for either synthetic data generation (chapter 5) or explicit per-source weights capped at a sane upsample factor.

### Step 5 — Compare against explicit per-source weights

The chapter's recommendation is that *most published mixes use explicit per-source weights*, with temperature-adjusted sampling as a middle-ground starting point when you have not yet measured what each source contributes. Compute the explicit weights that would hit a target distribution of `general_chat 40%, reasoning 20%, safety 10%` (the remaining 30% comes from other categories you would add in a real mix).

```python
targets = {"general_chat": 0.40, "reasoning": 0.20, "safety": 0.10}
sub_total = sum(targets.values())
sub_mix   = MIX_SIZE * sub_total      # 70,000 rows go to these three
per_source_rows = {n: MIX_SIZE * targets[n] for n in names}

print(f"explicit per-source target rows (of a {MIX_SIZE:,}-row mix):")
for n, s in zip(names, sizes):
    tgt = per_source_rows[n]
    f = tgt / s
    kind = "upsample" if f > 1 else "downsample"
    print(f"  {n:>13}: have {int(s):>7,}, "
          f"target {int(tgt):>5,} rows -> {kind} ×{f:5.3f}")
```

**Expected output:** `safety` needs an upsample of 1.0× (10,000 rows exactly) at a target of 10%, which is comfortably achievable; `general_chat` is down-sampled by 12.5×; `reasoning` is down-sampled by 2.5×. The chapter's point: explicit weights let you hit any target shape independent of source size, but the upsample factor you demand is a direct cost signal — a 20× upsample on a 500-row pile is almost always worse than generating more data or finding another source.

### Step 6 — Observe the task-clustering anti-pattern

The chapter warns against task-clustered training (training an epoch of code, then an epoch of reasoning, then general chat) as "a known way to induce catastrophic forgetting of the earlier categories." Visualize the difference between shuffled and clustered draws with a small, legible sample.

```python
# 30 shuffled draws at α = 0.3 (chapter-recommended default)
p = mix_probs(sizes, 0.3)
shuffled = [names[i] for i in rng.choice(len(names), size=30, p=p)]

# 30 clustered draws — all general_chat, then reasoning, then safety.
clustered = (["general_chat"] * 20 + ["reasoning"] * 7 + ["safety"] * 3)

print("shuffled sequence:")
print("  " + " ".join(f"{n[:4]}" for n in shuffled))
print("clustered sequence:")
print("  " + " ".join(f"{n[:4]}" for n in clustered))
```

**Expected output:** the shuffled sequence is a visibly interleaved stream of `gene`, `reas`, `safe` tokens; the clustered sequence is a `gene × 20` run followed by `reas × 7` and `safe × 3`. The chapter's rule — "default to shuffled unless you have a specific hypothesis to test" — is what the shuffled sequence buys: every batch is a stratified sample of the mix, not a time-segregated pass over one category.

## Checkpoint

You are done with this lab when you can state, without rerunning the scripts:

- The per-source probability at `α = 1` (proportional-to-size) versus `α = 0.3` (mT5-style tempering) versus `α = 0` (uniform across sources), and which regime a published mix is likely sitting in.
- Why temperature-adjusted sampling is a "middle ground" the chapter recommends as a starting point when you have not yet measured per-source contribution.
- What an upsample factor of 16× implies about repeated-rows-per-epoch, and when the chapter would push you toward chapter-5 synthetic generation or finding another source instead.
- The specific failure mode of task-clustered training that the chapter warns against (catastrophic forgetting of earlier categories).

If any of those is fuzzy, repeat step 2 with a fourth tiny source (e.g., `persona = 2_000`) and watch how aggressively `α` has to drop before `persona` reaches any sane share of the mix.

## Hand-off

The sampling intuition you built here is the raw input to [`exercise-05`](../exercises/exercise-05-dataset-mix-card-and-licensing-trace.md), which has you design a 100k mix across at least four categories, set explicit per-source proportions, and justify each ratio in prose. Keep the printouts from steps 3–5: they are exactly the shape of table the exercise's `mix_card.md` is asking you to produce.
