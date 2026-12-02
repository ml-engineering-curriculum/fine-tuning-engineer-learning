# lab-01: DPO Loss and Implicit-Reward Arithmetic Drill

**Estimated duration:** 45 minutes.
**Companion chapters:** [`05-dpo.md`](../05-dpo.md), [`06-modern-preference-family.md`](../06-modern-preference-family.md) (IPO, SimPO sections), [`07-failure-modes.md`](../07-failure-modes.md) ("Log-prob deflation" and the DPO-family fingerprints).

## Objective

Build the mechanical fluency chapter 5 assumes: given a batch of `(logπ_θ(y_w|x), logπ_ref(y_w|x), logπ_θ(y_l|x), logπ_ref(y_l|x))` tuples, compute the DPO loss, the implicit rewards `rewards/chosen` and `rewards/rejected`, the margin, and the `rewards/accuracy` — and then do the same for IPO and SimPO so the family-wide `loss_type` argument in `DPOConfig` stops being magic. You should leave this lab able to open a TRL `DPOTrainer` log line (`train/loss=0.41 rewards/chosen=0.12 rewards/rejected=-0.08 rewards/margins=0.20 rewards/accuracies=0.72`) and confirm by hand that those four numbers are mutually consistent.

This is **scripted, pure arithmetic, no GPU and no training required**. It does not duplicate [`exercise-04`](../exercises/exercise-04-dpo-run-and-comparison-to-ppo.md), which commits to a full DPO run and a PPO comparison; here you are only computing the numbers you would commit to.

## Prerequisites

- Python 3.10+ with `numpy` (`pip install numpy`).
- No `torch`, `transformers`, `peft`, or `trl` required — this is a drill in chapter 5's and chapter 6's formulas.
- You have read chapter 5, especially "The derivation," "What the loss actually does per pair," and "Reading a DPO run," and chapter 6's IPO and SimPO sections.

## Steps

### Step 1 — Encode chapter 5's loss as a function

Save as `dpo_math.py`:

```python
import numpy as np

def log_sigmoid(x):
    # Numerically stable log(σ(x)) = -softplus(-x).
    return -np.logaddexp(0.0, -x)

def dpo_components(logp_w, logp_w_ref, logp_l, logp_l_ref, beta):
    """
    Chapter 5 implicit-reward decomposition of the DPO loss.

    logp_*     : per-pair log-probability of the chosen/rejected response
                 under the current policy (sum over tokens, not average).
    logp_*_ref : same, under the frozen reference policy.
    beta       : the KL-constraint strength (DPO's β).

    Returns a dict matching TRL's DPOTrainer logs — rewards/chosen,
    rewards/rejected, rewards/margins, rewards/accuracies, loss.
    """
    # The implicit reward is β · log(π_θ / π_ref). Chapter 5, "As an implicit reward."
    r_w = beta * (logp_w - logp_w_ref)
    r_l = beta * (logp_l - logp_l_ref)
    margin = r_w - r_l                          # rewards/margins
    acc = (r_w > r_l).astype(float).mean()       # rewards/accuracies
    loss = -log_sigmoid(margin).mean()           # DPO loss
    return {
        "rewards/chosen":     r_w.mean(),
        "rewards/rejected":   r_l.mean(),
        "rewards/margins":    margin.mean(),
        "rewards/accuracies": acc,
        "loss":               loss,
    }
```

**Expected output:** nothing yet — this is the toolbox. If `python -c "import dpo_math"` runs cleanly, continue.

### Step 2 — Reproduce a TRL log line by hand

TRL's `DPOTrainer` emits lines that look like this once per `logging_steps`:

```
train/loss=0.4546 rewards/chosen=0.15 rewards/rejected=-0.25 rewards/margins=0.40 rewards/accuracies=0.75
```

Reproduce those four numbers from a tiny synthetic batch.

```python
import numpy as np
from dpo_math import dpo_components

# A batch of 4 preference pairs. Values are plausible log-probs for ~200-token
# responses under a 7B-scale LM (negative, order of −400 to −500).
logp_w     = np.array([-400.0, -400.0, -400.0, -400.0])
logp_w_ref = np.array([-403.0, -402.0, -401.0, -400.0])

logp_l     = np.array([-420.0, -420.0, -420.0, -420.0])
logp_l_ref = np.array([-415.0, -417.0, -416.0, -422.0])

BETA = 0.1

out = dpo_components(logp_w, logp_w_ref, logp_l, logp_l_ref, beta=BETA)
for k, v in out.items():
    print(f"{k:22s} = {v:+.4f}")
```

**Expected output (to 4 decimal places; your `numpy` may differ in the last digit):**

```
rewards/chosen         = +0.1500
rewards/rejected       = -0.2500
rewards/margins        = +0.4000
rewards/accuracies     = +0.7500
loss                   = +0.5294
```

Confirm in a scratchpad: `rewards/chosen − rewards/rejected == rewards/margins` (0.15 − (−0.25) = 0.40); `rewards/accuracies` counts how many pairs have `r_w > r_l` out of the batch (3 of 4 = 0.75 — pair 4 has `delta_w = 0` and `delta_l = +2`, so its per-pair margin is negative and it is a "wrong" pair); the sign of the loss is always positive because `-log σ(·)` is non-negative. Chapter 5's "Reading a DPO run" names these four as the metrics you watch.

The loss value is a per-pair mean of `-log σ(per-pair margin)`, NOT `-log σ(mean margin)` — they are different numbers. Chapter 5's formula is an expectation over pairs; TRL's logger reports the mean over the current batch.

### Step 3 — The β knob, scripted

Chapter 5's "The `β` hyperparameter, in detail" claims that higher β means a tighter KL constraint but a *faster-saturating* loss (large β quickly hits `log σ(large positive) ≈ 0`). Watch it happen.

```python
import numpy as np
from dpo_math import dpo_components

# Hold the log-ratios fixed; sweep β. Uniform deltas keep the arithmetic easy
# to verify in your head: delta_w = +2 on every pair, delta_l = -2 on every
# pair, so the per-pair margin is simply 4 β.
logp_w     = np.array([-400.0, -410.0, -420.0, -430.0])
logp_w_ref = np.array([-402.0, -412.0, -422.0, -432.0])    # chosen beats reference by 2
logp_l     = np.array([-420.0, -430.0, -440.0, -450.0])
logp_l_ref = np.array([-418.0, -428.0, -438.0, -448.0])    # rejected worse than reference by 2

print(f"{'β':>6s}  {'margin':>10s}  {'loss':>10s}  {'accuracies':>10s}")
for beta in [0.01, 0.03, 0.1, 0.3, 1.0]:
    out = dpo_components(logp_w, logp_w_ref, logp_l, logp_l_ref, beta=beta)
    print(f"{beta:6.2f}  {out['rewards/margins']:+10.4f}  "
          f"{out['loss']:+10.4f}  {out['rewards/accuracies']:+10.4f}")
```

**Expected output (per-pair margin is exactly `4β`; loss is `log(1 + e⁻⁴ᵝ)`):**

```
     β      margin        loss  accuracies
  0.01     +0.0400     +0.6734     +1.0000
  0.03     +0.1200     +0.6349     +1.0000
  0.10     +0.4000     +0.5130     +1.0000
  0.30     +1.2000     +0.2633     +1.0000
  1.00     +4.0000     +0.0181     +1.0000
```

Write in your scratchpad: `rewards/accuracies` is 1.00 for every β — β does not change *which* side has the larger implicit reward, only the *magnitude* of the margin inside the sigmoid. At β=0.01 the loss is near `log 2 ≈ 0.693` (random-guess loss); at β=1.0 the loss is ~0.02, essentially saturated. Chapter 5: "Higher β means larger effective magnitude on `(Δ_w − Δ_l)` inside the sigmoid — the gradient saturates faster, so the loss becomes small (near-zero-loss) as soon as the margin is meaningful."

The practical consequence worth keeping: at large β, the loss is small even when the preference signal is weak — a small positive margin suffices. At small β, the gradient keeps pulling even when the margin is already large. Chapter 5 maps this directly to KL-constraint strength: large β = tight KL = conservative updates.

### Step 4 — The partition function cancels (verify numerically)

Chapter 5's derivation asserts that the `β · log Z(x)` term in `r*(x, y)` cancels between chosen and rejected because both sides share the same prompt. Confirm with a numerical experiment.

```python
import numpy as np
from dpo_math import dpo_components

# Reuse the step 3 clean setup, first two pairs. Per-pair margin at β=0.1 is 0.4.
logp_w     = np.array([-400.0, -410.0])
logp_w_ref = np.array([-402.0, -412.0])
logp_l     = np.array([-420.0, -430.0])
logp_l_ref = np.array([-418.0, -428.0])
BETA = 0.1

# Baseline: no extra per-prompt constant.
base = dpo_components(logp_w, logp_w_ref, logp_l, logp_l_ref, beta=BETA)

# Shift BOTH chosen and rejected policy log-probs by the same per-prompt
# constant. If the partition function cancels within a pair, the loss should
# be exactly unchanged.
Z_SHIFT = np.array([+17.3, -42.1])         # arbitrary per-prompt constants
shifted = dpo_components(
    logp_w + Z_SHIFT, logp_w_ref,
    logp_l + Z_SHIFT, logp_l_ref,
    beta=BETA,
)
print(f"baseline loss = {base['loss']:+.6f}")
print(f"shifted  loss = {shifted['loss']:+.6f}")
print(f"delta         = {shifted['loss'] - base['loss']:+.6e}")

# Now shift chosen only — this is NOT a partition-function shift; it is a
# real change in the policy's relative preference. Expect it to move the loss.
asym_shift = np.array([+0.5, +0.5])
asym = dpo_components(
    logp_w + asym_shift, logp_w_ref,
    logp_l,              logp_l_ref,
    beta=BETA,
)
print(f"asym     loss = {asym['loss']:+.6f}   (chosen-only +0.5 ⇒ loss should drop)")
```

**Expected output (baseline matches `log(1 + e⁻⁰·⁴) ≈ 0.5130` since both pairs have margin 0.4; asym matches `log(1 + e⁻⁰·⁴⁵) ≈ 0.4932`):**

```
baseline loss = +0.5130
shifted  loss = +0.5130
delta         = +0.000000e+00
asym     loss = +0.4932   (chosen-only +0.5 ⇒ loss should drop)
```

The symmetric per-prompt shift leaves the loss *bit-identical* — that is the `β · log Z(x)` cancellation from chapter 5's derivation, measured. Shifting only the chosen side changes the margin and does move the loss. Chapter 5: "The `β · log Z(x)` term appears on both sides of the subtraction and cancels — the same prompt gives the same partition."

### Step 5 — Log-prob deflation, numerically

Chapter 5's DPO-specific failure: `rewards/margins` grows while *both* `logps/chosen` and `logps/rejected` *drop*. Simulate it.

```python
import numpy as np
from dpo_math import dpo_components

# A "healthy" step: chosen log-prob rises, rejected log-prob falls.
healthy_w     = np.array([-395.0, -405.0, -415.0, -425.0])    # chosen rose 5 from ref
healthy_w_ref = np.array([-400.0, -410.0, -420.0, -430.0])
healthy_l     = np.array([-425.0, -435.0, -445.0, -455.0])    # rejected fell 5 from ref
healthy_l_ref = np.array([-420.0, -430.0, -440.0, -450.0])

# A "deflation" step: chosen fell 20 from ref, rejected fell 40 from ref.
# Margin is preserved (rejected fell faster) but chosen dropped too.
deflat_w     = np.array([-420.0, -430.0, -440.0, -450.0])    # chosen DOWN 20
deflat_w_ref = np.array([-400.0, -410.0, -420.0, -430.0])
deflat_l     = np.array([-460.0, -470.0, -480.0, -490.0])    # rejected DOWN 40
deflat_l_ref = np.array([-420.0, -430.0, -440.0, -450.0])

BETA = 0.1
h = dpo_components(healthy_w, healthy_w_ref, healthy_l, healthy_l_ref, beta=BETA)
d = dpo_components(deflat_w,  deflat_w_ref,  deflat_l,  deflat_l_ref,  beta=BETA)

print("                       healthy        deflation")
print(f"rewards/chosen        {h['rewards/chosen']:+8.4f}       {d['rewards/chosen']:+8.4f}")
print(f"rewards/rejected      {h['rewards/rejected']:+8.4f}       {d['rewards/rejected']:+8.4f}")
print(f"rewards/margins       {h['rewards/margins']:+8.4f}       {d['rewards/margins']:+8.4f}")
print(f"rewards/accuracies    {h['rewards/accuracies']:+8.4f}       {d['rewards/accuracies']:+8.4f}")
print(f"logps/chosen (avg)    {healthy_w.mean():+8.2f}     {deflat_w.mean():+8.2f}")
print(f"logps/rejected (avg)  {healthy_l.mean():+8.2f}     {deflat_l.mean():+8.2f}")
```

**Expected output:**

```
                       healthy        deflation
rewards/chosen         +0.5000        -2.0000
rewards/rejected       -0.5000        -4.0000
rewards/margins        +1.0000        +2.0000
rewards/accuracies     +1.0000        +1.0000
logps/chosen (avg)     -410.00        -435.00
logps/rejected (avg)   -440.00        -475.00
```

Read the columns. In the deflation case, `rewards/margins` is *higher* (2.0 vs 1.0) — if you only watched the margin curve, this looks better than healthy. But both raw `logps/*` are 25–35 nats lower than their references — the model has become radically less confident about everything. Chapter 5: "the model is becoming less confident about everything and the DPO margin is a distraction."

Chapter 7's fingerprint table maps this exactly: "Both log-probs drop; margin preserved; empty outputs → Log-prob deflation → Raise β; add SFT-aux term (CPO); lower LR." Note that `rewards/chosen` has gone from +0.5 to −2.0 — the implicit reward on chosen is now negative, meaning the policy assigns chosen *lower* probability than the reference does. Chapter 5: "the gradient can also legally push both downward (as long as `y_l` drops faster) ... the training dynamics get pathological."

### Step 6 — IPO: the squared-loss cousin

Chapter 6's IPO section replaces DPO's `−log σ(β · margin)` with `(β · margin − 1/(2β))²`. The target margin is fixed; the loss stops pulling once the margin hits it.

```python
import numpy as np
from dpo_math import dpo_components

def ipo_loss(logp_w, logp_w_ref, logp_l, logp_l_ref, beta):
    margin = beta * ((logp_w - logp_w_ref) - (logp_l - logp_l_ref))
    target = 1.0 / (2.0 * beta)
    return ((margin - target) ** 2).mean()

# Same batch as step 3: uniform delta_w = +2, delta_l = -2, so margin = 4β.
logp_w     = np.array([-400.0, -410.0, -420.0, -430.0])
logp_w_ref = np.array([-402.0, -412.0, -422.0, -432.0])
logp_l     = np.array([-420.0, -430.0, -440.0, -450.0])
logp_l_ref = np.array([-418.0, -428.0, -438.0, -448.0])

print(f"{'β':>6s}  {'DPO loss':>10s}  {'IPO loss':>12s}  "
      f"{'margin':>10s}  {'IPO target':>10s}")
for beta in [0.01, 0.03, 0.1, 0.3, 1.0]:
    dpo = dpo_components(logp_w, logp_w_ref, logp_l, logp_l_ref, beta=beta)
    ipo = ipo_loss(logp_w, logp_w_ref, logp_l, logp_l_ref, beta=beta)
    print(f"{beta:6.2f}  {dpo['loss']:+10.4f}  {ipo:+12.4f}  "
          f"{dpo['rewards/margins']:+10.4f}  {1.0/(2.0*beta):+10.4f}")
```

**Expected output (per-pair margin is uniformly `4β`; IPO per-pair loss is `(4β − 1/(2β))²`):**

```
     β    DPO loss      IPO loss      margin  IPO target
  0.01     +0.6734   +2496.0016     +0.0400    +50.0000
  0.03     +0.6349    +273.7923     +0.1200    +16.6667
  0.10     +0.5130     +21.1600     +0.4000     +5.0000
  0.30     +0.2633      +0.2178     +1.2000     +1.6667
  1.00     +0.0181     +12.2500     +4.0000     +0.5000
```

Three observations you want to verbalize:

1. **IPO's target is `1/(2β)`.** Smaller β ⇒ *larger* target margin. This is why chapter 6 notes IPO's β "interpretation shifts slightly — the target margin is `1/(2β)` so smaller β means larger target margin (opposite direction from DPO's β)."
2. **IPO loss at β=1.0 is 12.25** because the margin (4.0) massively *overshot* the target (0.5) — the squared loss punishes overshoot in a way DPO's sigmoid does not. At DPO, that same β=1.0 margin of 4.0 drives the loss to ~0.02 (near-saturated and happy). This is the regularization: once you hit the target, stop pulling. Chapter 6: "the loss reaches zero when the margin hits the target, and *stops* pulling the policy further. DPO's log-sigmoid keeps pulling forever (asymptotically)."
3. **The IPO loss is minimized near β=0.30** on this batch (loss ≈ 0.22), where `4β ≈ 1/(2β)` (i.e., β ≈ 1/√8 ≈ 0.354). This is the "margin hits target" point. The curvature is asymmetric: `β=1.0` overshoots to 12.25; `β=0.01` under-shoots to 2496.

Chapter 6 recommends IPO "when your DPO run visibly overfits" — the stop-pulling property is the direct fix for the overfitting failure.

### Step 7 — SimPO: length-normalized, reference-free

Chapter 6's SimPO defines the implicit reward as `(β / |y|) · Σ_t log π_θ(y_t | ...)` and the loss as `−log σ(r_w − r_l − γ)`. No reference model; length-normalized; explicit margin γ.

```python
import numpy as np
from dpo_math import log_sigmoid

def simpo_loss(logp_w, len_w, logp_l, len_l, beta, gamma):
    """
    logp_* are sum log-probs over the response tokens; len_* are response
    lengths in tokens. Chapter 6's SimPO: r = (β / |y|) · sum logp.
    """
    r_w = (beta / len_w) * logp_w
    r_l = (beta / len_l) * logp_l
    margin = r_w - r_l - gamma
    loss = -log_sigmoid(margin).mean()
    return float(loss), float(r_w.mean()), float(r_l.mean()), float(margin.mean())

# Short-vs-long-response experiment.
# Case A: chosen and rejected are roughly the same length (120 and 110 tokens).
logp_w_A = np.array([-240.0, -240.0, -240.0, -240.0])
len_w_A  = np.array([120, 120, 120, 120])
logp_l_A = np.array([-230.0, -230.0, -230.0, -230.0])
len_l_A  = np.array([110, 110, 110, 110])

# Case B: identical TOTAL log-prob preference, but now rejected is HALF the length.
# A DPO objective on sum-log-probs would call rejected "equally confident."
# SimPO length-normalizes, so the SHORT rejected becomes HIGHER per-token confidence.
logp_w_B = np.array([-240.0, -240.0, -240.0, -240.0])
len_w_B  = np.array([120, 120, 120, 120])
logp_l_B = np.array([-110.0, -110.0, -110.0, -110.0])    # same per-token confidence, half length
len_l_B  = np.array([55, 55, 55, 55])

BETA, GAMMA = 2.0, 1.0      # chapter 6's SimPO defaults (NOT DPO's β=0.1)
for tag, (lw, Lw, ll, Ll) in [("A (matched len)", (logp_w_A, len_w_A, logp_l_A, len_l_A)),
                               ("B (short reject)", (logp_w_B, len_w_B, logp_l_B, len_l_B))]:
    loss, rw, rl, m = simpo_loss(lw, Lw, ll, Ll, beta=BETA, gamma=GAMMA)
    print(f"{tag:17s} r_w={rw:+.4f}  r_l={rl:+.4f}  margin-γ={m:+.4f}  loss={loss:+.4f}")
```

**Expected output (loss is `log(1 + e⁻ᵐᵃʳᵍⁱⁿ⁻ᵞ)`):**

```
A (matched len)   r_w=-4.0000  r_l=-4.1818  margin-G=-0.8182  loss=+1.1836
B (short reject)  r_w=-4.0000  r_l=-4.0000  margin-G=-1.0000  loss=+1.3133
```

Read this: in case A, both responses are similar length, the chosen has a slightly better *per-token* log-prob, and SimPO (correctly) reports a near-zero margin. In case B, the two responses have identical *per-token* log-prob — the "rejected" is just a shorter response with the same confidence. SimPO's length-normalization cancels the length difference exactly, so the margin is zero and the loss is *higher* than in case A. Chapter 6: "Longer responses no longer automatically have larger magnitude log-probs."

A DPO objective on the *sum* log-probs would have scored rejected in case B as `−110` (a much larger — i.e., less negative — total log-prob than `−240` on chosen), which would look like *rejected is more confident* — a spurious length artifact. SimPO's length normalization is the mechanical fix for the length-bias failure chapter 7 names.

Also note: SimPO's `β = 2.0` and `γ = 1.0` are chapter 6's paper defaults. If you reused DPO's `β = 0.1`, the margin would be 20× smaller, the sigmoid would sit near 0.5, and the gradient would vanish — exactly what chapter 6 warns about in "SimPO's `β` is not DPO's `β`."

### Step 8 — The DPO-family one-liners

Chapter 6's "A parallel implementation sketch" gives pseudo-code for DPO / IPO / ORPO / SimPO / KTO. In a scratchpad, map each to the three-column pattern:

- **Column 1 — What the loss evaluates on.** (The pair's log-ratios? The chosen's raw log-prob too? The length-normalized average?)
- **Column 2 — Does it need a reference model?**
- **Column 3 — What is the "free" hyperparameter that moves the policy?**

**Expected scratchpad answer:**

| Method | Column 1 | Column 2 | Column 3 |
|---|---|---|---|
| DPO | `β · (Δ_w − Δ_l)` through `−log σ(·)` | Yes (`π_ref`) | `β` |
| IPO | `β · (Δ_w − Δ_l)` through `(· − 1/(2β))²` | Yes (`π_ref`) | `β` (target margin = `1/(2β)`) |
| SimPO | `(β / |y|) · Σ log π_θ` through `−log σ(r_w − r_l − γ)` | No | `β` and `γ` |
| ORPO | SFT loss on chosen + `−λ · log σ(log-odds_w − log-odds_l)` | No | `λ` |
| KTO | `−σ(β · (Δ − kl_ref))` or its mirror, per label | Yes (`π_ref`) | `β`, `desirable_weight`, `undesirable_weight` |

Chapter 6: "The core loop shape — forward the policy on candidates, compute a loss, backprop — is identical across DPO / IPO / ORPO / SimPO / KTO. GRPO adds a sampling step; PPO adds a full value/advantage estimation pipeline."

### Step 9 — Sanity-check against a TRL log line

When you later run a real `DPOTrainer`, the trainer logs the same metric names (`rewards/chosen`, `rewards/rejected`, `rewards/margins`, `rewards/accuracies`, `logps/chosen`, `logps/rejected`) at every `logging_steps`. Chapter 5 is explicit: these metrics should satisfy three identities. Write them in your scratchpad from memory.

1. `rewards/chosen − rewards/rejected ≈ rewards/margins` (within a floating-point epsilon; the difference of batch means equals the mean of batch differences).
2. If `rewards/accuracies == 1.0` for many steps running, the loss is near zero and the gradient has saturated — chapter 5 flags this as overfitting-adjacent.
3. If both `logps/chosen` and `logps/rejected` are trending down together while `rewards/margins` grows, you are in log-prob deflation (chapter 5 / chapter 7) — the margin is a distraction.

These three checks catch almost every DPO log-reading mistake before it becomes a run-interpretation mistake.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the DPO loss in one line from memory: `L = −log σ(β · [(logπ_θ(y_w) − logπ_ref(y_w)) − (logπ_θ(y_l) − logπ_ref(y_l))])`.
- Explain in one sentence why `β · log Z(x)` cancels within a pair (same prompt, same partition, the term appears on both sides of the Bradley-Terry subtraction).
- Describe what happens to `rewards/margins` when both `logps/chosen` and `logps/rejected` drop together, and name the failure mode (log-prob deflation; chapter 5 / chapter 7).
- Name the two SimPO-specific changes relative to DPO (length normalization, no reference model, explicit γ margin — any two) and why `β = 0.1` fails in SimPO.
- State the IPO target margin as a function of β (`1 / (2β)`) and why smaller β means a *larger* target.

If any of those is fuzzy, close your editor and redo Steps 3, 5, and 6 on a fresh pair of log-prob arrays.

## Hand-off

The `dpo_components` helper you built here is the arithmetic that [`exercise-04`](../exercises/exercise-04-dpo-run-and-comparison-to-ppo.md) asks you to validate your `DPOTrainer` log line against in Part B ("capture `train/rewards/chosen` and `train/rewards/rejected` ... their trajectories are the DPO analog to PPO's reward curve"), and that [`exercise-05`](../exercises/exercise-05-orpo-kto-simpo-grpo-survey-experiment.md) assumes you can reason about when comparing `rewards/margins` across DPO / IPO / ORPO / SimPO / KTO. [`lab-02`](lab-02-preference-failure-mode-diagnostics-drill.md) extends this muscle from "compute the numbers" to "read a run's trajectory and name the failure mode."
