# lab-03: Preference-Pair Length-Bias Audit Drill

**Estimated duration:** 40 minutes.
**Companion chapters:** [`02-preference-pair-datasets.md`](../02-preference-pair-datasets.md) ("Length bias — the specific failure worth naming"), [`03-reward-modeling.md`](../03-reward-modeling.md) ("Evaluating a reward model / Length-conditional accuracy"), [`07-failure-modes.md`](../07-failure-modes.md) ("Length bias").

## Objective

Chapter 2 claims that "Singhal et al., 2023 measured length correlations across HH-RLHF and other sets and showed that a reward model trained on the raw pairs can be beaten by a *trivial* length-based scorer on a nontrivial fraction of the eval set." That claim has a specific empirical shape: you can take a preference set, compute pairwise accuracy of a scorer that *only looks at response length*, and if it beats random guessing, you have a length bias. This lab walks you through that measurement on a synthetic preference set and through the three chapter-2 mitigations — length-delta filter, length-balancing, and a length-normalized objective — and asks you to confirm each one in numbers.

You should leave this lab able to open a `(prompt, chosen, rejected)` set and, in under five minutes, produce the three numbers chapter 2's dataset card requires (median chosen/rejected length delta; fraction of pairs where chosen is longer than rejected; trivial-length-scorer pairwise accuracy) and know which mitigation to reach for.

This is **scripted, pure arithmetic, no GPU and no training**. It does not duplicate [`exercise-01`](../exercises/exercise-01-preference-pair-dataset-construction.md), which commits to a full real-corpus dataset card against UltraFeedback or HH-RLHF; here you work with a small synthetic set so the diagnosis is a closed-loop drill.

## Prerequisites

- Python 3.10+ with `numpy` and `matplotlib` (`pip install numpy matplotlib`).
- No GPU, no `transformers`, no `trl` required.
- You have read chapter 2 ("Length bias"), chapter 3 ("Length-conditional accuracy"), and chapter 7 ("Length bias").

## Steps

### Step 1 — Generate a synthetic length-biased preference set

Save as `make_pairs.py`:

```python
import numpy as np

def make_pairs(n=2000, bias_strength=0.70, seed=0):
    """
    Generate n preference pairs with controllable length bias.

    bias_strength = P(chosen longer than rejected). Chapter 2 cites 0.60–0.75
    as the bias range documented on HH-RLHF / UltraFeedback.

    Length distribution is log-normal (chosen heavier tail = chosen is
    systematically longer on average when the bias fires).
    """
    rng = np.random.default_rng(seed)
    base_len = rng.lognormal(mean=5.0, sigma=0.5, size=n).astype(int)   # ~150 median, long tail
    base_len = np.clip(base_len, 20, 2000)

    chosen_longer = rng.random(n) < bias_strength

    # When chosen is "longer," chosen length is drawn above base; else below.
    delta = rng.lognormal(mean=3.5, sigma=0.8, size=n).astype(int)
    chosen = np.where(chosen_longer, base_len + delta, base_len - delta)
    rejected = np.where(chosen_longer, base_len - delta // 3, base_len + delta // 3)

    # No lengths below 10 tokens — those are chapter-2 "empty / near-empty" degeneracies.
    chosen = np.clip(chosen, 10, None)
    rejected = np.clip(rejected, 10, None)

    # Also pretend the pairs come with a true quality signal that is only
    # WEAKLY correlated with length — so a quality-insensitive length scorer
    # does NOT perfectly predict the label, but beats random.
    true_quality_gap = rng.normal(loc=0.4, scale=1.0, size=n)      # usually chosen is better
    labels = (true_quality_gap > 0).astype(int)                    # 1 = chosen is actually better

    return {
        "chosen_len":   chosen,
        "rejected_len": rejected,
        "label":        labels,
    }
```

**Expected output:** nothing yet — this is the toolbox. `python -c "import make_pairs"` should load cleanly.

### Step 2 — Compute the chapter-2 dataset-card numbers

Chapter 2's dataset-card checklist requires *length statistics*: median and 90th-percentile `chosen` and `rejected` lengths, the chosen-vs-rejected delta distribution, and the fraction of pairs where chosen is longer. Compute all four.

Save as `audit.py`:

```python
import numpy as np
from make_pairs import make_pairs

pairs = make_pairs(n=2000, bias_strength=0.70, seed=42)

chosen = pairs["chosen_len"]
rejected = pairs["rejected_len"]
delta = chosen - rejected

print("Chapter-2 dataset-card length statistics")
print(f"  median(chosen)         = {np.median(chosen):.0f} tokens")
print(f"  median(rejected)       = {np.median(rejected):.0f} tokens")
print(f"  p90(chosen)            = {np.percentile(chosen, 90):.0f} tokens")
print(f"  p90(rejected)          = {np.percentile(rejected, 90):.0f} tokens")
print(f"  median(chosen-rejected)= {np.median(delta):+.0f} tokens")
print(f"  p25(chosen-rejected)   = {np.percentile(delta, 25):+.0f} tokens")
print(f"  p75(chosen-rejected)   = {np.percentile(delta, 75):+.0f} tokens")
print(f"  frac(chosen > rejected)= {(chosen > rejected).mean():.3f}")
print(f"  frac(chosen == rejected)= {(chosen == rejected).mean():.3f}")
```

**Expected output (exact values depend on your `numpy` version's RNG; the shape should match):**

```
Chapter-2 dataset-card length statistics
  median(chosen)         ≈ 158 tokens
  median(rejected)       ≈ 135 tokens
  p90(chosen)            ≈ 300 tokens
  p90(rejected)          ≈ 240 tokens
  median(chosen-rejected)= positive (chosen typically longer)
  p25(chosen-rejected)   = negative (lower quartile favors rejected)
  p75(chosen-rejected)   = large positive
  frac(chosen > rejected)≈ 0.70       <-- this is the bias knob you set
  frac(chosen == rejected)≈ 0.00
```

Write in your scratchpad: chapter 2's dataset card says to report *all four*: medians, 90th-percentile, the delta-distribution quartiles, and the fraction-chosen-longer. The last one is the single number that matters most for your downstream run — if it is much above 0.50, you have a length-biased set.

### Step 3 — The trivial length scorer

Chapter 2 cites Singhal et al.'s central move: see how well a *scorer that only looks at response length* can predict "chosen." Build it and measure its pairwise accuracy on your set.

```python
from make_pairs import make_pairs
import numpy as np

pairs = make_pairs(n=2000, bias_strength=0.70, seed=42)
chosen = pairs["chosen_len"]; rejected = pairs["rejected_len"]
label = pairs["label"]                # 1 = chosen is actually better (quality signal)

# Trivial length scorer: "the longer response is chosen."
length_predicts_chosen = (chosen > rejected).astype(int)

# Pairwise accuracy of the length scorer = fraction of pairs where it predicted
# "the actually-chosen" response. Since in the dataset shape, "chosen" is
# column 0 by definition, the scorer is "right" when it says chosen>rejected,
# which is the same as "chosen is longer." No ties here.
length_scorer_acc = (length_predicts_chosen == 1).mean()

print(f"trivial-length-scorer pairwise accuracy = {length_scorer_acc:.3f}")
print(f"(equal to frac(chosen > rejected) by construction)")
print(f"random-guess baseline                   = 0.500")
print(f"delta above random                      = {length_scorer_acc - 0.5:+.3f}")
```

**Expected output:**

```
trivial-length-scorer pairwise accuracy ≈ 0.700
(equal to frac(chosen > rejected) by construction)
random-guess baseline                   = 0.500
delta above random                      ≈ +0.200
```

Chapter 2: *"Singhal et al., 2023 measured length correlations across HH-RLHF and other sets and showed that a reward model trained on the raw pairs can be beaten by a trivial length-based scorer on a nontrivial fraction of the eval set. ... Their conclusion: much of RLHF's apparent 'helpfulness' gain is length gain in disguise."*

A length scorer that lands at 50% says length is uninformative. A length scorer that lands at 70% says 70% of your "preference" signal is actually length. Anything above ~55% is a signal to investigate; above 65% is a signal to filter before training.

### Step 4 — Chapter-2 mitigation 1: length-delta filter

Chapter 2's first mitigation: drop pairs where `len(y_w) > 2 · len(y_l)` or `len(y_w) < 0.5 · len(y_l)`. Apply it and remeasure.

```python
from make_pairs import make_pairs
import numpy as np

pairs = make_pairs(n=2000, bias_strength=0.70, seed=42)
chosen = pairs["chosen_len"]; rejected = pairs["rejected_len"]

keep = (chosen <= 2 * rejected) & (chosen >= 0.5 * rejected)
f_chosen = chosen[keep]; f_rejected = rejected[keep]

print(f"before filter: n={len(chosen)}, frac(chosen > rejected) = {(chosen > rejected).mean():.3f}")
print(f"after filter:  n={keep.sum()}, frac(chosen > rejected) = {(f_chosen > f_rejected).mean():.3f}")
print(f"rows dropped:  {(~keep).sum()}  ({(~keep).mean()*100:.1f}%)")
```

**Expected output (shape; exact values RNG-dependent):**

```
before filter: n=2000, frac(chosen > rejected) ≈ 0.700
after filter:  n≈1500, frac(chosen > rejected) ≈ 0.63
rows dropped:  ≈500  (≈25%)
```

Write in your scratchpad: the filter drops a substantial fraction (~25%) of the dataset and moves the trivial-length-scorer accuracy *down* (toward the random-guess baseline), but not to 0.5. Chapter 2: *"This throws away real signal (some longer responses are genuinely better), but the pairs that remain give a cleaner training signal."* The filter is cheap, but it is *not sufficient* — some length bias remains after the extreme-delta pairs are gone.

### Step 5 — Chapter-2 mitigation 2: length-balance the training set

Chapter 2's second mitigation: downsample so the "chosen longer" and "chosen shorter" subsets are *equal* in count. The model cannot learn "longer = better" if the training signal does not carry it.

```python
from make_pairs import make_pairs
import numpy as np

pairs = make_pairs(n=2000, bias_strength=0.70, seed=42)
chosen = pairs["chosen_len"]; rejected = pairs["rejected_len"]

chosen_longer_idx  = np.where(chosen >  rejected)[0]
chosen_shorter_idx = np.where(chosen <  rejected)[0]

# Downsample the majority class to match the minority class size.
rng = np.random.default_rng(seed=0)
n_min = min(len(chosen_longer_idx), len(chosen_shorter_idx))
cl_sub = rng.choice(chosen_longer_idx,  size=n_min, replace=False)
cs_sub = rng.choice(chosen_shorter_idx, size=n_min, replace=False)
balanced_idx = np.sort(np.concatenate([cl_sub, cs_sub]))

b_chosen = chosen[balanced_idx]; b_rejected = rejected[balanced_idx]
print(f"before balancing: n={len(chosen)}, frac(chosen > rejected) = {(chosen > rejected).mean():.3f}")
print(f"after balancing:  n={len(balanced_idx)}, frac(chosen > rejected) = {(b_chosen > b_rejected).mean():.3f}")
print(f"trivial-length-scorer accuracy on balanced set = {(b_chosen > b_rejected).mean():.3f}")
```

**Expected output:**

```
before balancing: n=2000, frac(chosen > rejected) ≈ 0.700
after balancing:  n≈1200, frac(chosen > rejected) = 0.500
trivial-length-scorer accuracy on balanced set = 0.500
```

By construction, the length scorer is now *exactly* at the random-guess baseline — it cannot do better than coin-flip because there are exactly as many "chosen longer" pairs as "chosen shorter" pairs. Chapter 2: *"The model cannot learn 'longer = better' if the training signal does not carry it."*

The cost: you throw out all the "unbalanced" pairs, so the set shrinks (here by ~40%). Chapter 2's three mitigations trade different amounts of signal for different amounts of bias removal. On most 2024-vintage preference sets, the filter+balance combination gets the trivial-length-scorer below 55% while keeping ~50% of the rows.

### Step 6 — Chapter-3 diagnostic: length-conditional accuracy

Chapter 3 introduces the diagnostic for whether a *trained* reward model has learned the length shortcut: split eval pairs into "chosen longer" vs "chosen shorter," compute pairwise accuracy on each slice, and compare.

Simulate a reward model that has learned a mix of quality and length. The simulation: the RM's margin is `α · true_quality_gap + λ · length_delta + noise`. Vary `λ` to simulate different degrees of length bias.

```python
from make_pairs import make_pairs
import numpy as np

pairs = make_pairs(n=2000, bias_strength=0.70, seed=42)
chosen = pairs["chosen_len"]; rejected = pairs["rejected_len"]

rng = np.random.default_rng(1)
# A "true quality gap": positive means chosen is actually better. The
# make_pairs function only weakly correlates quality with length (quality
# gap is independent gaussian; length is bias-controlled).
true_q = rng.normal(loc=0.4, scale=1.0, size=len(chosen))

def simulate_rm(alpha_quality, lambda_length, noise_sigma=0.3):
    """Return per-pair reward-margin: alpha·quality + lambda·length_delta + noise."""
    noise = rng.normal(0.0, noise_sigma, size=len(chosen))
    margin = alpha_quality * true_q + lambda_length * (chosen - rejected) / 100.0 + noise
    return margin

for label, alpha, lam in [("A: quality-only RM",  1.0, 0.0),
                          ("B: length-only RM",   0.0, 1.0),
                          ("C: mixed RM",         1.0, 1.0),
                          ("D: strongly length-biased", 0.3, 2.0)]:
    margin = simulate_rm(alpha, lam)
    overall_acc    = (margin > 0).mean()
    longer_mask    = chosen > rejected
    shorter_mask   = chosen < rejected
    longer_acc     = (margin[longer_mask]  > 0).mean()
    shorter_acc    = (margin[shorter_mask] > 0).mean()
    gap            = longer_acc - shorter_acc

    print(f"{label}")
    print(f"  overall pairwise acc    = {overall_acc:.3f}")
    print(f"  acc on 'chosen longer'  = {longer_acc:.3f}")
    print(f"  acc on 'chosen shorter' = {shorter_acc:.3f}")
    print(f"  gap (longer - shorter)  = {gap:+.3f}  <-- chapter-3's length-bias diagnostic")
    print()
```

**Expected output (shape; exact values RNG-dependent):**

```
A: quality-only RM
  overall pairwise acc    ≈ 0.66
  acc on 'chosen longer'  ≈ 0.67
  acc on 'chosen shorter' ≈ 0.63
  gap (longer - shorter)  ≈ +0.04   <-- small gap: RM uses quality, not length

B: length-only RM
  overall pairwise acc    ≈ 0.70     (roughly the trivial-length-scorer number)
  acc on 'chosen longer'  ≈ 1.00
  acc on 'chosen shorter' ≈ 0.00
  gap (longer - shorter)  ≈ +1.00   <-- extreme gap: RM is pure length

C: mixed RM
  overall pairwise acc    ≈ 0.82
  acc on 'chosen longer'  ≈ 0.93
  acc on 'chosen shorter' ≈ 0.52
  gap (longer - shorter)  ≈ +0.41   <-- RM has learned length AND quality

D: strongly length-biased
  overall pairwise acc    ≈ 0.75
  acc on 'chosen longer'  ≈ 0.95
  acc on 'chosen shorter' ≈ 0.15
  gap (longer - shorter)  ≈ +0.80   <-- RM is mostly length
```

Chapter 3: *"If overall accuracy is 75% but 'chosen longer' is 85% and 'chosen shorter' is 55%, the RM has learned length. This is the diagnostic Singhal et al., 2023 popularized; it is the single most useful check to run before you take an RM into PPO."*

Write in your scratchpad: **the aggregate pairwise-accuracy number alone is misleading.** Case C (mixed) and case D (strongly length-biased) both look reasonable on the overall accuracy, but D is a trap — the RM's accuracy on "chosen shorter" is barely above random, so its PPO loop will chase length. Case A (quality-only) is the goal; its gap is small.

### Step 7 — Chapter-2 mitigation 3: use a length-normalized objective (SimPO)

Chapter 2 names SimPO (chapter 6) as the "length-normalized method" mitigation. It does *not* fix the training data's bias; it normalizes the implicit reward so the loss cannot be dominated by the raw log-prob magnitude.

In a scratchpad, write the SimPO implicit-reward formula from chapter 6 and explain in one sentence why it mitigates length bias even on a biased training set:

**Expected scratchpad answer:**

SimPO's implicit reward is `r(x, y) = (β / |y|) · Σ_t log π_θ(y_t | x, y_{<t})` — the *average* per-token log-probability scaled by β. Because longer responses accumulate more log-prob mass under the base `Σ log π_θ` (chapter 1's `|y|` factor on raw log-probs), dividing by `|y|` neutralizes the "longer response automatically has a larger magnitude reward" effect that DPO's raw-log-ratio reward inherits. Chapter 6: *"Longer responses no longer automatically have larger magnitude log-probs."*

Caveat chapter 6 flags: SimPO can *over*-correct on tasks where longer responses are genuinely better. The length-normalization is a blunt tool — the right mitigation is still to fix the dataset first (steps 4 and 5) and use SimPO as belt-and-suspenders, not as an alternative to a clean dataset.

### Step 8 — Produce the dataset-card length section

Chapter 2's dataset-card checklist requires a specific length-statistics section. Draft it for your synthetic dataset (as if it were a real one you were shipping). Write to `card_length_section.md`:

```markdown
## Length statistics

- Rows: 2,000
- median(chosen) / median(rejected): [fill in]
- p90(chosen) / p90(rejected): [fill in]
- Chosen-vs-rejected delta distribution:
  - p25: [fill in]
  - p50: [fill in]
  - p75: [fill in]
- Fraction of pairs where chosen is longer than rejected: [fill in]  <-- target: closer to 0.50 than 0.70
- Trivial-length-scorer pairwise accuracy on this set: [fill in]  <-- target: closer to 0.50 than 0.65
- Filters applied (ordered): [fill in]
- Post-filter trivial-length-scorer accuracy: [fill in]
```

The last two lines are the ones chapter 2 flags as the *evidence* that length bias is under control. A card that reports 0.70 trivial-length accuracy with "no filters applied" documents a problem; a card that reports 0.52 with "length-delta filter dropped 25% of rows; length-balancing dropped another 20%" documents a solution.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- Compute the "trivial-length-scorer pairwise accuracy" for any preference set in one line: `(chosen_len > rejected_len).mean()`. State why that is the Singhal-et-al. test.
- Explain what the "length-conditional pairwise accuracy gap" (chapter 3) measures and why a 0.80-overall-accuracy RM with a 0.40 gap is a *worse* candidate for PPO than a 0.68-overall-accuracy RM with a 0.05 gap.
- Name chapter 2's three ordered mitigations (length-delta filter; length-balance; length-normalized objective) and state what each costs (signal loss; row loss; over-correction risk).
- Name why SimPO normalizes log-probabilities by `|y|` and what its length-normalization *does not* fix (the training data's bias; it only stops the loss from amplifying it).

If any of those is fuzzy, pick one more `bias_strength` value (say 0.60 or 0.85) and rerun steps 2–5 — the point is for the audit to be reflexive, not scripted.

## Hand-off

The three numbers you produced here — `frac(chosen > rejected)`, trivial-length-scorer accuracy, and the length-conditional gap — are what [`exercise-01`](../exercises/exercise-01-preference-pair-dataset-construction.md) requires in its dataset card ("Chosen-vs-rejected length delta distribution ... Fraction of pairs where chosen is longer than rejected (target: closer to 50% than 70%)") and what [`exercise-02`](../exercises/exercise-02-reward-model-training.md) reports as part of its length-conditional accuracy section ("acceptance criteria: Length-conditional accuracy is reported *separately* for chosen-longer and chosen-shorter pairs"). The chapter-7 length-bias mitigations you need to pick between in [`exercise-03`](../exercises/exercise-03-ppo-rlhf-run.md) (length penalty in reward) and [`exercise-05`](../exercises/exercise-05-orpo-kto-simpo-grpo-survey-experiment.md) (SimPO's length-normalized objective) both land in this lab's step 7 discussion.
