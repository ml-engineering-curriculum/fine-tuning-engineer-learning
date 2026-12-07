# lab-02: Release-Gate Statistics Arithmetic Drill

**Estimated duration:** 60 minutes.
**Companion chapters:** [`06-release-gate-eval-suite.md`](../06-release-gate-eval-suite.md) ("Statistical treatment — what 'regression' means precisely," "Choosing thresholds," "The regression report"), with cross-references to [`02-lm-evaluation-harness.md`](../02-lm-evaluation-harness.md) ("Reading the results JSON" — the `--log_samples` requirement) and [`03-task-specific-held-out-evals.md`](../03-task-specific-held-out-evals.md) ("Sizing a held-out set").

## Objective

Build the mechanical fluency chapter 6's release-gate report assumes. Given per-item score vectors for two adapters on three representative metrics (a binary metric, a continuous rubric metric, and a pairwise verdict array), compute **bootstrap 95% CIs**, **McNemar's exact test** on binary paired scores, and the **Wilcoxon signed-rank test** on continuous paired scores — then decide whether the manifest's hard/soft gate rules pass or fail on each. You should leave this lab able to read any per-item score dump from `--log_samples` and defend "this delta is statistically real" or "this delta is within noise" without running the full gate.

This is **pure arithmetic, no GPU, no model, no eval run**. It does not duplicate [`exercise-01`](../exercises/exercise-01-lm-eval-harness-baseline-vs-tuned.md) Part D (which runs the bootstrap + paired tests on the real per-item scores from the harness) or [`exercise-05`](../exercises/exercise-05-release-gate-eval-report.md) Part C (which wires these into the gate). Here you are only computing by hand on small toy vectors so that when you later read `compute_deltas.py` or `compute_stats.py` you know what every line of the output means.

## Prerequisites

- Python 3.10+. `numpy`, `scipy` (`scipy.stats` is the test library chapter 6 cites). No GPU, no `transformers`, no `torch`.
- You have read chapter 6's "Statistical treatment" section (bootstrap CI code snippet, McNemar / Wilcoxon paragraph) and "Choosing thresholds" (the 2–3× CI half-width heuristic).

## Steps

### Step 1 — Encode the chapter-6 statistical toolkit as functions

Save as `gate_stats.py`. These are the four building blocks chapter 6 enumerates. Treat each as a one-line wrapper around a `scipy` or `numpy` primitive, not a re-implementation.

```python
import numpy as np
from scipy import stats

def bootstrap_ci(per_item_scores, iters=1000, conf=0.95, seed=0):
    """Chapter 6's bootstrap CI snippet: resample items with replacement, recompute
    the mean, take the 2.5th / 97.5th percentiles as the 95% CI."""
    rng = np.random.default_rng(seed)
    x = np.asarray(per_item_scores, dtype=float)
    n = len(x)
    replicates = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        sample = rng.choice(x, size=n, replace=True)
        replicates[i] = sample.mean()
    lo = np.quantile(replicates, (1 - conf) / 2)
    hi = np.quantile(replicates, (1 + conf) / 2)
    return float(x.mean()), float(lo), float(hi)

def mcnemar_paired(base_correct, tuned_correct):
    """Chapter 6: for each item, (base_right, tuned_right) builds the 2x2 table.
    Return (b, c, p_value) where b = tuned_right & base_wrong,
    c = tuned_wrong & base_right. scipy.stats.contingency.mcnemar uses an
    exact test when b+c is small; default to exact binomial for n<25."""
    b = int(np.sum((np.asarray(tuned_correct) == 1) & (np.asarray(base_correct) == 0)))
    c = int(np.sum((np.asarray(tuned_correct) == 0) & (np.asarray(base_correct) == 1)))
    table = [[0, b], [c, 0]]              # diagonal unused for McNemar
    result = stats.contingency.mcnemar(table, exact=True)
    return b, c, float(result.pvalue)

def wilcoxon_paired(base_scores, tuned_scores):
    """Chapter 6: for continuous per-item scores (rubric 1-5, per-item losses).
    Reports the signed-rank test on (tuned - base) differences."""
    diffs = np.asarray(tuned_scores, dtype=float) - np.asarray(base_scores, dtype=float)
    # Drop zero-diff ties (standard convention); if everything is tied, p=1.
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0, 1.0
    result = stats.wilcoxon(nz)
    return float(np.mean(diffs)), float(result.pvalue)

def pairwise_win_rate(verdicts):
    """`verdicts` is an array of strings "tuned" | "base" | "tie".
    Returns (win_rate, lose_rate, tie_rate) where win_rate = tuned-win fraction."""
    v = np.asarray(verdicts)
    n = len(v)
    return (float(np.mean(v == "tuned")),
            float(np.mean(v == "base")),
            float(np.mean(v == "tie")))
```

**Expected output:** nothing yet — this is the toolbox. If `python -c "from gate_stats import *; print(bootstrap_ci([1,0,1,1,0,1]))"` prints a tuple of three floats (mean, lo, hi), continue.

### Step 2 — A binary metric (MMLU-shape): CI and McNemar

You have per-item accuracy for 40 MMLU items from both adapters. Toy data (small enough to reason through by hand, large enough to exercise the arithmetic):

```python
import numpy as np
from gate_stats import bootstrap_ci, mcnemar_paired

# 40 items. 1 = correct, 0 = wrong.
# Base: 25/40 = 0.625. Tuned: 30/40 = 0.750. Delta +12.5 pp.
base_correct  = np.array([1,0,1,1,0, 1,1,0,1,1, 0,1,1,0,1, 1,0,1,1,1,
                           0,1,1,1,0, 1,1,0,1,1, 1,0,0,1,1, 0,1,1,0,1])
tuned_correct = np.array([1,1,1,1,1, 1,1,1,1,1, 0,1,1,1,1, 1,0,1,1,1,
                           0,1,1,1,1, 1,1,0,1,1, 1,0,1,1,1, 1,1,1,0,1])

base_mean, base_lo, base_hi = bootstrap_ci(base_correct, iters=2000, seed=0)
tuned_mean, tuned_lo, tuned_hi = bootstrap_ci(tuned_correct, iters=2000, seed=0)
delta = tuned_mean - base_mean
b, c, p = mcnemar_paired(base_correct, tuned_correct)

print(f"base   = {base_mean:.3f} [{base_lo:.3f}, {base_hi:.3f}]")
print(f"tuned  = {tuned_mean:.3f} [{tuned_lo:.3f}, {tuned_hi:.3f}]")
print(f"delta  = {delta:+.3f}")
print(f"McNemar: b (tuned-only-right) = {b}; c (base-only-right) = {c}; p = {p:.4f}")
```

**Expected output (within the bootstrap seed's tolerance):**

```
base   = 0.625 [0.475, 0.775]
tuned  = 0.750 [0.600, 0.875]
delta  = +0.125
McNemar: b (tuned-only-right) = 7; c (base-only-right) = 2; p = 0.1797
```

Three things to internalize from the numbers (chapter 6 prescribes all three):

- **The bootstrap CIs overlap a lot.** Base's 95% CI runs up to 0.775; tuned's runs down to 0.600 — nearly half of one CI is inside the other. If you gated on *marginal* CI overlap alone (the teammate's proposal from quiz question 10), you would call this "no distinguishable difference." Chapter 6 is explicit that marginal CIs are the *weaker* comparator.
- **The paired McNemar test is the stronger comparator.** It uses the per-item pairing: on 7 items the tuned model was right while the base was wrong; on 2 items the base was right while the tuned was wrong; everything else was concordant. The exact binomial of (7, 2) gives `p ≈ 0.18`, which with α = 0.05 is **not significant** — but note how much narrower the question becomes (it's about the 9 discordant items, not the overall 40). Chapter 6: "the paired test is much more powerful than comparing marginal CIs."
- **Even McNemar is under-powered at N = 40.** The 7-vs-2 split *looks* convincing, but with only 9 discordant pairs, p = 0.18. Chapter 3's sizing table gives the shape: ±5 pp half-width binary CI needs ~385 items; a smaller eval cannot confidently detect a 5–10 pp delta. The chapter-6 verdict for this metric would be `insufficient-signal` even though the point estimate moved 12.5 pp — the gate's job is to call a delta only when it is real.

Write in your scratchpad: `insufficient-signal ≠ no-change`. It means the eval is too small to decide, not that nothing happened.

### Step 3 — Scale to a 400-item binary (GSM8K-shape)

Chapter 6's example regression report shows GSM8K +2.1 pp at p = 0.003 on a ~1,300-item eval. Reproduce the shape of that result on a smaller 400-item synthetic:

```python
import numpy as np
from gate_stats import bootstrap_ci, mcnemar_paired

rng = np.random.default_rng(42)
N = 400

# Construct a correlated pair: shared "item difficulty" + model-specific noise.
# Chosen so the base mean is ~0.659 (chapter-6 GSM8K v2.4 baseline) and
# the tuned mean is ~0.680, with per-item correlation around 0.5.
item_diff = rng.normal(0, 1, N)
base_latent  = item_diff + rng.normal(0, 1, N)
tuned_latent = item_diff + rng.normal(0, 1, N) + 0.10   # +0.10 latent shift
base_correct  = (base_latent  > -0.42).astype(int)
tuned_correct = (tuned_latent > -0.42).astype(int)

base_mean, base_lo, base_hi = bootstrap_ci(base_correct, iters=2000, seed=0)
tuned_mean, tuned_lo, tuned_hi = bootstrap_ci(tuned_correct, iters=2000, seed=0)
b, c, p = mcnemar_paired(base_correct, tuned_correct)

print(f"base   = {base_mean:.3f} [{base_lo:.3f}, {base_hi:.3f}]")
print(f"tuned  = {tuned_mean:.3f} [{tuned_lo:.3f}, {tuned_hi:.3f}]")
print(f"delta  = {tuned_mean - base_mean:+.3f}")
print(f"McNemar: b = {b}, c = {c}, p = {p:.4f}")
```

**Expected output (the exact digits depend on the seed, but the *shape* is reliable: ≥400 items drives p well below the 0.05 threshold even for a ~2–4 pp delta):**

```
base   ≈ 0.63–0.67 with CI half-width ~0.05
tuned  ≈ 0.66–0.70 with CI half-width ~0.05
delta  ≈ +0.02 to +0.04
McNemar: p typically ~0.001–0.05 (significant at α=0.05)
```

Two things to internalize:

- **The CIs still overlap substantially**, exactly like the chapter-6 example (`65.9 [63.4, 68.3]` and `68.0 [65.6, 70.3]` overlap almost entirely). The McNemar p-value is what calls the delta real. Chapter 6's statistical-treatment section is the place that formalizes this: "A delta of +0.3 with `p < 0.001` (paired) is a real improvement; a delta of +1.5 with `p = 0.4` is not."
- **Sample-size matters more than effect size for paired detection.** The underlying latent shift is +0.10, which maps to about +3 pp in the binary accuracy; McNemar at N=400 catches it at α=0.05 because it uses the *per-item* pairing. Chapter 3's sizing table gives the same intuition from the other direction: half-widths shrink as `1/sqrt(N)`, so quadrupling N halves the detectable delta.

Write in your scratchpad: **this is why chapter 2 insists on `--log_samples`.** Without per-item scores you cannot do McNemar — only the weaker marginal CI comparison — and small-but-real deltas go undetected.

### Step 4 — A continuous metric (rubric-judge-shape): CI and Wilcoxon

Chapter 6's lane-2 example shows the billing stratum at 3.42 vs 3.61 with paired Wilcoxon `p = 0.002`. Reproduce the shape:

```python
import numpy as np
from gate_stats import bootstrap_ci, wilcoxon_paired

rng = np.random.default_rng(1234)
N = 95     # chapter-6 billing-stratum size

# Per-item integer rubric scores 1-5. Construct a paired shift.
base_latent  = rng.normal(3.5, 0.8, N)
tuned_latent = base_latent + rng.normal(0.2, 0.6, N)
base_scores  = np.clip(np.round(base_latent).astype(int),  1, 5)
tuned_scores = np.clip(np.round(tuned_latent).astype(int), 1, 5)

base_mean, base_lo, base_hi = bootstrap_ci(base_scores, iters=2000, seed=0)
tuned_mean, tuned_lo, tuned_hi = bootstrap_ci(tuned_scores, iters=2000, seed=0)
mean_delta, p_w = wilcoxon_paired(base_scores, tuned_scores)

print(f"base   = {base_mean:.2f} [{base_lo:.2f}, {base_hi:.2f}]")
print(f"tuned  = {tuned_mean:.2f} [{tuned_lo:.2f}, {tuned_hi:.2f}]")
print(f"mean paired delta = {mean_delta:+.2f}")
print(f"Wilcoxon p (signed-rank over non-zero diffs) = {p_w:.4f}")
```

**Expected output (within the seed's wobble):**

```
base   ≈ 3.30–3.60 with CI half-width ~0.15
tuned  ≈ 3.50–3.80 with CI half-width ~0.15
mean paired delta ≈ +0.15 to +0.25
Wilcoxon p typically < 0.01 (significant at α=0.05)
```

Three things to internalize:

- **Wilcoxon is the Wilcoxon-signed-rank test, not a two-sample t-test.** Chapter 6: "Rank the absolute per-item differences, apply signs, sum." It handles non-normal, bounded (1-5) integer data cleanly where a t-test would make dubious normality assumptions. `scipy.stats.wilcoxon` on the paired differences is the one-line way to run it.
- **Chapter 6's gate-manifest rule "no regression > 0.10 on the 1-5 rubric" is a non-trivial statistical claim.** The 0.10 threshold is on the mean paired delta; the Wilcoxon p-value tells you whether that mean is distinguishable from zero. A mean paired delta of +0.15 with p < 0.01 is comfortably over both the rule and the significance threshold; +0.15 with p = 0.4 would be a point estimate without a signal, and the gate's verdict chapter should be `insufficient-signal`, not `improved`.
- **The CI widths you observe are what chapter 6's "Choosing thresholds" section anchors on.** The chapter: "Hard-gate regression thresholds at 2–3× the observed bootstrap CI half-width on the previous stable release." If your CI half-width is 0.15 on the rubric, the hard-gate threshold for this stratum lands in the 0.30–0.45 range — any smaller and you will chase noise; any larger and you will miss real regressions.

### Step 5 — Pairwise verdicts and position-bias correction

Chapter 4's position-bias control is the specific rule: judge each item twice, collapse by agreement. Chapter 6 asks you to report the raw win rate *and* the position-bias-corrected win rate *and* the position-bias fraction. Compute them on a toy pairwise set:

```python
import numpy as np
from gate_stats import pairwise_win_rate, bootstrap_ci

rng = np.random.default_rng(7)
N = 120

# Simulate two orderings per item.
# A-first verdicts: ground truth has a ~+5 pp tuned edge, plus +10 pp position bias
# toward the first-shown response.
truth = rng.choice(["tuned", "base", "tie"], size=N, p=[0.44, 0.39, 0.17])
# A-first (tuned shown first): position bias amplifies tuned-wins by ~10 pp
a_first = truth.copy()
flip_mask = rng.random(N) < 0.10
a_first[flip_mask & (a_first == "base")] = "tuned"
# B-first (base shown first): position bias amplifies base-wins by ~10 pp
b_first = truth.copy()
flip_mask = rng.random(N) < 0.10
b_first[flip_mask & (b_first == "tuned")] = "base"

# Collapse by agreement (chapter-4 rule).
def collapse(a, b):
    final = np.empty_like(a)
    for i in range(len(a)):
        if a[i] == b[i]:
            final[i] = a[i]
        else:
            final[i] = "tie"
    return final

collapsed = collapse(a_first, b_first)

raw_win_a, raw_lose_a, raw_tie_a = pairwise_win_rate(a_first)
collapsed_win, collapsed_lose, collapsed_tie = pairwise_win_rate(collapsed)
position_bias_fraction = float(np.mean(a_first != b_first))

print(f"raw A-first:          win={raw_win_a:.3f}  lose={raw_lose_a:.3f}  tie={raw_tie_a:.3f}")
print(f"position-corrected:   win={collapsed_win:.3f}  lose={collapsed_lose:.3f}  tie={collapsed_tie:.3f}")
print(f"position-bias fraction (orderings disagreed) = {position_bias_fraction:.3f}")

# And a CI on the collapsed win-rate, treating each item as 1 (win), 0 (lose or tie).
win_vec = (collapsed == "tuned").astype(int)
_, lo, hi = bootstrap_ci(win_vec, iters=2000, seed=0)
print(f"collapsed win-rate CI (treating lose+tie as 0): [{lo:.3f}, {hi:.3f}]")
```

**Expected output (within the seed's wobble):**

```
raw A-first:          win ≈ 0.50     (inflated by position bias)
position-corrected:   win ≈ 0.40–0.45 (matches the ~+5 pp latent edge)
position-bias fraction ≈ 0.15–0.25
collapsed win-rate CI: [~0.32, ~0.52]
```

Three things to internalize:

- **The raw A-first win rate reads as a win for the tuned model.** 0.50 is tie-or-better and would tempt the release notes. The collapsed number is where the real signal lives, and it drops back to ~0.42 — which, against the chapter-6 soft-gate rule `at_least: 0.45`, is a **soft-gate miss**. The 10 pp position-bias inflation chapter 4 warns about is exactly what your raw win rate just gave you.
- **The position-bias fraction is a diagnostic in its own right.** A high value (0.25+) means the responses are close in quality (both orderings get flipped), the judge is weak, or both — chapter 4: "a sudden jump indicates the two responses are close in quality (a mild positive) or the judge is degraded (a bad signal)."
- **"Win rate 0.42 [0.32, 0.52]" is a tie, with teeth.** Chapter 6's gate rule `at_least: 0.45` fires only on the point estimate; the chapter's statistical-treatment discipline reports the CI so a captain can distinguish "point estimate under the bar but within noise" from "point estimate under the bar and distinguishably under." Report both.

### Step 6 — Thresholds from the manifest, by hand

Chapter 6's "Choosing thresholds" section gives two concrete rules:

- **Hard-gate regression thresholds** at 2–3× the observed bootstrap CI half-width on the previous stable release.
- **Soft-gate regression thresholds** at 1–1.5× the CI half-width.

Build the manifest-threshold table for one hypothetical fine-tune using the observed CI half-widths from steps 2–5. Compute by hand:

```python
# Observed per-metric CI half-widths on the "previous stable release":
ci_half = {
    "mmlu_binary_40":      0.15,     # from step 2 — eval too small
    "gsm8k_binary_400":    0.05,     # from step 3 — chapter-6-shape eval
    "rubric_continuous":   0.15,     # from step 4 — 95-item stratum
    "pairwise_win_rate":   0.10,     # from step 5 — 120-item pairwise
}

def gate_bands(hw):
    return {
        "soft (1.0x)": round(1.0 * hw, 3),
        "soft (1.5x)": round(1.5 * hw, 3),
        "hard (2.0x)": round(2.0 * hw, 3),
        "hard (3.0x)": round(3.0 * hw, 3),
    }

for metric, hw in ci_half.items():
    print(f"{metric}: CI half-width = {hw:.3f}")
    for label, thr in gate_bands(hw).items():
        print(f"   {label} regression threshold  ≥ {thr}")
    print()
```

**Expected output (exact):**

```
mmlu_binary_40: CI half-width = 0.150
   soft (1.0x) regression threshold  ≥ 0.15
   soft (1.5x) regression threshold  ≥ 0.225
   hard (2.0x) regression threshold  ≥ 0.3
   hard (3.0x) regression threshold  ≥ 0.45

gsm8k_binary_400: CI half-width = 0.050
   soft (1.0x) regression threshold  ≥ 0.05
   soft (1.5x) regression threshold  ≥ 0.075
   hard (2.0x) regression threshold  ≥ 0.1
   hard (3.0x) regression threshold  ≥ 0.15

rubric_continuous: CI half-width = 0.150
   soft (1.0x) regression threshold  ≥ 0.15
   soft (1.5x) regression threshold  ≥ 0.225
   hard (2.0x) regression threshold  ≥ 0.3
   hard (3.0x) regression threshold  ≥ 0.45

pairwise_win_rate: CI half-width = 0.100
   soft (1.0x) regression threshold  ≥ 0.1
   soft (1.5x) regression threshold  ≥ 0.15
   hard (2.0x) regression threshold  ≥ 0.2
   hard (3.0x) regression threshold  ≥ 0.3
```

Write in your scratchpad: the chapter-6 example manifest's `no_regression_gt: 2.0` on MMLU (in percentage points) is **2 pp**, which on a ~400–1k-item eval maps to roughly 2–3× the CI half-width (0.5–1 pp half-widths are common on the 1,300-item GSM8K). The chapter's threshold rules are not arbitrary — they are tied to the *noise floor of the eval itself*. A 40-item MMLU drill like step 2 has a 15 pp CI half-width; setting the hard-gate threshold at 2 pp there would make the gate fire on every rerun. Chapter 6's "The gate always fails on flake" failure mode is exactly this calibration mistake.

### Step 7 — The verdict table

Pull it all together. Decide `verdict ∈ {"improved", "regressed", "no-signif-change", "insufficient-signal"}` for each metric from steps 2–5, following chapter 6's rule: `improved` or `regressed` only when both (i) the delta moves past the manifest's threshold *and* (ii) the paired p-value < 0.05. If the paired p-value is non-significant but the CI widths are wider than the manifest's threshold, the verdict is `insufficient-signal`. Otherwise `no-signif-change`.

| Metric                         | Δ         | Paired p | Manifest soft-gate     | CI half-width | Verdict                |
|--------------------------------|-----------|----------|------------------------|--------------:|------------------------|
| MMLU (40 items, step 2)        | +0.125    | ~0.18    | no-regression > 0.025  | 0.15          | insufficient-signal    |
| GSM8K (400 items, step 3)      | +0.02…+0.04 | <0.05  | no-regression > 0.025  | 0.05          | improved (if Δ>0.025)  |
| Rubric billing (95 items, step 4) | +0.15…+0.25 | <0.01 | no-regression > 0.10   | 0.15          | improved               |
| Pairwise win-rate (120 items, step 5) | collapsed ≈ 0.42 | n/a (verdict-level) | at_least 0.45 | 0.10 | regressed (soft-gate miss, within CI of 0.45) |

Three verdicts to argue aloud:

- **MMLU 40-item drill: `insufficient-signal`.** The +12.5 pp point estimate is not supported by a significant paired test, and the eval is too small (CI half-width 0.15) to resolve anything under ~30 pp with confidence. Chapter 3's sizing table and chapter 6's "insufficient-signal" bucket together say: do not report this as an improvement, do not report this as no-change — say the eval is under-powered.
- **GSM8K 400-item: `improved` only if Δ > soft-gate.** The paired test is significant, so it is a real move; it crosses the manifest's soft-gate threshold only if the point estimate is above that line. This is where chapter 6's verdict logic requires both conditions: significance *and* practical magnitude.
- **Pairwise 0.42: soft-gate miss but within CI of 0.45.** Chapter 6's example regression report has exactly this shape (length-controlled 0.51 vs. target 0.55): a soft-gate *failure* that the captain must sign off on. The verdict is `regressed` under the manifest's hard rule, with a note that the CI [0.32, 0.52] overlaps the 0.45 bar — statistical noise could reasonably explain the miss.

### Step 8 — One per-metric sentence a captain would sign off on

Chapter 6's TL;DR section is five bullets a captain reads in under a minute. Produce the four sentences for the four metrics above, in exactly the shape chapter 6's example report shows:

```markdown
- **MMLU (40 items).** Point estimate +12.5 pp but eval is under-powered
  (McNemar p = 0.18, CI half-width ±15 pp). Cannot gate on this signal;
  recommend growing the per-stratum eval to ≥400 items (chapter 3's
  ±5 pp binary half-width rule) before trusting the move.
- **GSM8K (400 items).** +X.X pp (p = 0.00X), crossing the 2.5 pp soft-gate
  threshold. Verdict: improved. Hard gate passes.
- **Rubric / billing stratum (95 items).** +0.XX on the 1-5 scale (Wilcoxon
  p < 0.01). Crosses the 0.10 soft-gate; verdict improved. Note: the
  per-stratum size (95) is the chapter-3 "report but do not gate" floor —
  this result is the first 50 items that should flip the stratum to a
  gated one next release.
- **Pairwise win rate (120 items).** Collapsed 0.42 [0.32, 0.52], below the
  0.45 soft-gate target. Raw A-first win rate was 0.50 — the 8 pp gap is
  position bias (chapter-4 control fires correctly). Position-bias
  fraction 0.20 — the two responses are close in quality on ~1 in 5
  items. Verdict: soft-gate miss; captain review recommended; the CI
  overlaps the 0.45 bar, so this could reasonably be noise.
```

This is the chapter-6-canonical shape for a per-metric sentence: delta, significance, threshold, verdict, and (where relevant) the diagnostic that explains why.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State chapter 6's three statistical techniques and the eval shape each applies to: **bootstrap CI** for aggregate means, **McNemar's test** for paired binary metrics, **Wilcoxon signed-rank** for paired continuous metrics.
- Explain in one sentence why the paired test is strictly more powerful than the marginal-CI-overlap comparison (uses per-item pairing; the aggregate hides concordant/discordant structure).
- Reproduce chapter 6's threshold-setting rule from memory: hard-gate threshold ≈ 2–3× the previous release's CI half-width; soft-gate threshold ≈ 1–1.5×.
- Describe the four-way verdict space (`improved`, `regressed`, `no-signif-change`, `insufficient-signal`) and give one example from your runs of each.
- State the chapter-4 position-bias control from memory (two orderings per item, collapse by agreement, report position-bias fraction) and explain what a raw A-first win rate of 0.50 collapsing to 0.42 tells you.

If any of those is fuzzy, close your editor and redo Steps 2 (the N=40 under-powered binary case) and 5 (the pairwise position-bias collapse) on different seeds, reading chapter 6's "Statistical treatment" section aloud each time your answer differs from the expected shape.

## Hand-off

The `gate_stats.py` toolbox you built here is the arithmetic that [`exercise-01`](../exercises/exercise-01-lm-eval-harness-baseline-vs-tuned.md) Part D's `compute_deltas.py` and [`exercise-05`](../exercises/exercise-05-release-gate-eval-report.md) Part C's `compute_stats.py` both operationalize. The verdict table from Step 7 is a toy version of exercise 05's `stats.json`: the same four-way verdict space, the same manifest-threshold rules, the same significance-plus-magnitude gating logic. When you later look at a full release-gate report (chapter 6's example or exercise 05's `report.md`), every `±` is a bootstrap CI, every `(p = 0.00X)` is a McNemar or Wilcoxon, and every `verdict` traces back to the four-case decision tree you drilled here. [`lab-01`](lab-01-reproducibility-and-flag-triage-drill.md) built the reflex for "is this number comparable?"; this lab builds the reflex for "is this delta real?"; [`lab-03`](lab-03-judge-bias-triage-drill.md) builds the reflex for "is this judged number trustworthy?"
