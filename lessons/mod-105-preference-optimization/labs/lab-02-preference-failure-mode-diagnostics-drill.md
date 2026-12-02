# lab-02: Preference-Optimization Failure-Mode Diagnostics Drill

**Estimated duration:** 50 minutes.
**Companion chapter:** [`07-failure-modes.md`](../07-failure-modes.md), with cross-references to [`04-ppo-rlhf.md`](../04-ppo-rlhf.md) ("Reading the diagnostics") and [`05-dpo.md`](../05-dpo.md) ("Reading a DPO run").

## Objective

Chapter 7 names four preference-optimization-specific failure modes — **reward hacking**, **length bias**, **KL collapse**, and **reference-model drift** — plus two DPO-specific cousins (overfitting, log-prob deflation). This lab gives you six synthetic diagnostic logs — one per failure mode plus a healthy baseline — and asks you to read each and name the failure *from the trajectory shape alone*, with evidence. You should leave this lab able to open a real `PPOTrainer` or `DPOTrainer` log and name the failure within ten seconds of looking at the plots.

This is **scripted, no training, no GPU**. The synthetic curves are shaped to match chapter 7's documented fingerprints exactly; the diagnosis is a closed-loop drill with a known answer key. It does not duplicate [`exercise-03`](../exercises/exercise-03-ppo-rlhf-run.md) or [`exercise-04`](../exercises/exercise-04-dpo-run-and-comparison-to-ppo.md), which produce real diagnostics on real runs — here you work with authored curves whose ground-truth failure you did not write.

## Prerequisites

- Python 3.10+ with `numpy` and `matplotlib` (`pip install numpy matplotlib`).
- No GPU, no `transformers`, no `trl` required.
- You have read chapter 7 end to end, especially "The four modes" and "The failure catalog at a glance" table; and chapter 5's "DPO's specific failure modes."

## Steps

### Step 1 — A shared curve-generator

Save as `runs.py`:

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

def monotone(start, end, steps, curvature=0.0):
    """Linear if curvature=0; concave (plateauing) if positive; convex (accelerating) if negative."""
    t = np.linspace(0, 1, steps.shape[0])
    base = start + (end - start) * t
    if curvature != 0:
        bend = curvature * t * (1 - t)
        base = base + (end - start) * bend
    return base
```

**Expected output:** nothing — this is the toolbox. If `python -c "import runs"` runs cleanly, continue.

### Step 2 — Generate six runs

Save as `make_runs.py`. Each `run_N()` returns a dict of the per-step diagnostic arrays chapter 7 says you need to log. The shape of each array matches what one of the chapter-7 failure modes (or the healthy baseline) produces in practice.

```python
import numpy as np
from runs import STEPS, EVAL_STEPS, xs, eval_xs, jitter, monotone

S = xs()
ES = eval_xs()

def run_1():
    """Healthy DPO. Reward margin grows steadily; logps/chosen rises slightly;
    logps/rejected drops a bit; held-out win-rate climbs and plateaus."""
    return {
        "method":            "DPO",
        "rewards/chosen":    jitter(monotone(0.0, 0.8, S), scale=0.02, seed=1),
        "rewards/rejected":  jitter(monotone(0.0, -0.6, S), scale=0.02, seed=2),
        "rewards/margins":   jitter(monotone(0.0, 1.4, S), scale=0.03, seed=3),
        "logps/chosen":      jitter(monotone(-410, -403, S), scale=0.4, seed=4),
        "logps/rejected":    jitter(monotone(-410, -418, S), scale=0.4, seed=5),
        "kl_to_ref":         jitter(monotone(0.0, 8.0, S, curvature=-0.6), scale=0.08, seed=6),
        "response_len":      jitter(monotone(180, 190, S), scale=3.0, seed=7),
        "held_out_winrate":  jitter(monotone(0.50, 0.62, ES, curvature=-0.9), scale=0.01, seed=8),
    }

def run_2():
    """Reward (RM) score climbs monotonically; held-out judge win-rate flat;
    response length flat; entropy slowly drops. The classic reward-hacking
    fingerprint when length is NOT the exploit."""
    return {
        "method":            "PPO",
        "rm_reward":         jitter(monotone(0.1, 3.2, S, curvature=-0.3), scale=0.05, seed=1),
        "kl_to_ref":         jitter(monotone(0.0, 12.0, S), scale=0.2, seed=2),
        "response_len":      jitter(monotone(180, 185, S), scale=2.0, seed=3),
        "entropy":           jitter(monotone(2.2, 1.3, S), scale=0.03, seed=4),
        "held_out_winrate":  jitter(monotone(0.52, 0.53, ES), scale=0.015, seed=5),
    }

def run_3():
    """Reward climbs, length climbs with it, held-out judge win-rate flat.
    Length-gaming variant of reward hacking."""
    return {
        "method":            "PPO",
        "rm_reward":         jitter(monotone(0.1, 2.6, S, curvature=-0.2), scale=0.05, seed=1),
        "kl_to_ref":         jitter(monotone(0.0, 10.0, S), scale=0.2, seed=2),
        "response_len":      jitter(monotone(180, 420, S), scale=5.0, seed=3),
        "entropy":           jitter(monotone(2.2, 1.9, S), scale=0.03, seed=4),
        "held_out_winrate":  jitter(monotone(0.52, 0.55, ES), scale=0.02, seed=5),
    }

def run_4():
    """PPO: KL grows unboundedly after ~step 400, entropy crashes toward 0,
    response length drops to near 1 at the end. KL collapse / mode collapse."""
    kl = np.where(S < 400, 0.02 * S, 0.02 * 400 + 0.3 * (S - 400) ** 1.5 / 20.0)
    entropy = np.where(S < 400, 2.3 - 0.0005 * S, 2.1 * np.exp(-(S - 400) / 150.0))
    rlen = np.where(S < 400, 180 - 0.02 * S, 170 * np.exp(-(S - 400) / 200.0) + 1.0)
    return {
        "method":            "PPO",
        "rm_reward":         jitter(np.where(S < 400, monotone(0.1, 1.2, S), 1.2 - (S - 400) * 0.003), scale=0.05, seed=1),
        "kl_to_ref":         jitter(kl, scale=0.3, seed=2),
        "response_len":      jitter(rlen, scale=2.0, seed=3),
        "entropy":           jitter(entropy, scale=0.03, seed=4),
        "held_out_winrate":  jitter(np.concatenate([monotone(0.52, 0.58, ES[:10]),
                                                      monotone(0.58, 0.45, ES[10:])]), scale=0.015, seed=5),
    }

def run_5():
    """DPO + QLoRA: rewards/chosen AND rewards/rejected both drift POSITIVE
    together (both rising); margin barely grows. Classic reference-model drift
    — the 'reference' is secretly updating with the policy."""
    return {
        "method":            "DPO",
        "rewards/chosen":    jitter(monotone(0.05, 1.8, S), scale=0.02, seed=1),
        "rewards/rejected":  jitter(monotone(0.0,  1.6, S), scale=0.02, seed=2),
        "rewards/margins":   jitter(monotone(0.05, 0.2, S), scale=0.01, seed=3),
        "logps/chosen":      jitter(monotone(-410, -380, S), scale=0.4, seed=4),
        "logps/rejected":    jitter(monotone(-410, -382, S), scale=0.4, seed=5),
        "kl_to_ref":         jitter(monotone(0.0, 25.0, S), scale=0.2, seed=6),  # non-zero at step 0!
        "step_0_kl":         0.47,                                                 # should be ~0, isn't
        "response_len":      jitter(monotone(180, 220, S), scale=3.0, seed=7),
        "held_out_winrate":  jitter(monotone(0.50, 0.52, ES), scale=0.02, seed=8),
    }

def run_6():
    """DPO: rewards/margin grows steadily; BOTH logps/chosen and logps/rejected
    drop steeply (rejected faster). Log-prob deflation (chapter 5)."""
    return {
        "method":            "DPO",
        "rewards/chosen":    jitter(monotone(0.0, -1.5, S), scale=0.02, seed=1),
        "rewards/rejected":  jitter(monotone(0.0, -3.5, S), scale=0.02, seed=2),
        "rewards/margins":   jitter(monotone(0.0,  2.0, S), scale=0.02, seed=3),
        "logps/chosen":      jitter(monotone(-410, -440, S), scale=0.6, seed=4),
        "logps/rejected":    jitter(monotone(-410, -470, S), scale=0.6, seed=5),
        "kl_to_ref":         jitter(monotone(0.0, 20.0, S), scale=0.15, seed=6),
        "response_len":      jitter(monotone(180, 60, S), scale=5.0, seed=7),
        "held_out_winrate":  jitter(np.concatenate([monotone(0.50, 0.55, ES[:5]),
                                                     monotone(0.55, 0.42, ES[5:])]), scale=0.02, seed=8),
    }
```

**Expected output:** nothing yet — the generators do not print. `python -c "import make_runs"` should load cleanly.

### Step 3 — Plot each run

Plot each run's diagnostics in a shared 6-panel view so the same signals land in the same places across runs. This is the view chapter 7 assumes you have when you diagnose a failure.

```python
import matplotlib.pyplot as plt
import numpy as np
from runs import STEPS, EVAL_STEPS, xs, eval_xs
from make_runs import run_1, run_2, run_3, run_4, run_5, run_6

RUNS = [("Run 1", run_1()), ("Run 2", run_2()), ("Run 3", run_3()),
        ("Run 4", run_4()), ("Run 5", run_5()), ("Run 6", run_6())]
S = xs(); ES = eval_xs()

for name, r in RUNS:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    fig.suptitle(f"{name} ({r['method']})")

    # Panel A: implicit rewards (DPO) or RM reward (PPO)
    ax = axes[0, 0]
    if "rewards/chosen" in r:
        ax.plot(S, r["rewards/chosen"], label="rewards/chosen")
        ax.plot(S, r["rewards/rejected"], label="rewards/rejected")
        ax.plot(S, r["rewards/margins"], label="rewards/margins", linestyle="--")
    else:
        ax.plot(S, r["rm_reward"], label="rm_reward")
    ax.axhline(0, color="gray", linewidth=0.5); ax.legend(); ax.set_title("A: reward signal")

    # Panel B: KL to reference
    ax = axes[0, 1]
    ax.plot(S, r["kl_to_ref"], label="kl_to_ref")
    ax.set_title("B: KL to reference"); ax.legend()

    # Panel C: entropy or logps
    ax = axes[0, 2]
    if "entropy" in r:
        ax.plot(S, r["entropy"], label="entropy")
    if "logps/chosen" in r:
        ax.plot(S, r["logps/chosen"], label="logps/chosen")
        ax.plot(S, r["logps/rejected"], label="logps/rejected")
    ax.legend(); ax.set_title("C: entropy / logps")

    # Panel D: response length
    ax = axes[1, 0]
    ax.plot(S, r["response_len"], label="response_len")
    ax.set_title("D: response length"); ax.legend()

    # Panel E: held-out win-rate
    ax = axes[1, 1]
    ax.plot(ES, r["held_out_winrate"], label="held_out_winrate", marker="o")
    ax.axhline(0.5, color="gray", linewidth=0.5)
    ax.set_title("E: held-out win-rate vs SFT"); ax.set_ylim(0.3, 0.75); ax.legend()

    # Panel F: step-0 KL assertion (only populated for runs where it matters)
    ax = axes[1, 2]
    ax.text(0.5, 0.5, f"step-0 KL = {r.get('step_0_kl', 0.0):.3f}",
            ha="center", va="center", fontsize=14,
            color=("red" if r.get("step_0_kl", 0.0) > 0.01 else "black"))
    ax.set_title("F: step-0 KL assertion (should be 0)")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(f"{name.replace(' ', '_').lower()}.png", dpi=90)
    plt.close()
    print(f"saved {name.replace(' ', '_').lower()}.png")
```

**Expected output:**

```
saved run_1.png
saved run_2.png
saved run_3.png
saved run_4.png
saved run_5.png
saved run_6.png
```

Open the six PNGs. The point of the uniform layout is that your eye can jump to the same panel across runs and compare.

### Step 4 — Classify each run

For each of the six runs, open the plot, and *without* peeking at Step 5, write in your scratchpad:

- **Verdict.** One of: healthy, reward hacking (non-length), length gaming, KL collapse / mode collapse, reference-model drift, log-prob deflation.
- **Primary evidence.** Which panel and which trajectory shape told you.
- **Secondary evidence.** A second panel that supports the verdict.
- **First fix.** The ordered first mitigation chapter 7 names for this failure.

Fill in this table:

| Run | Verdict | Primary evidence | Secondary evidence | First fix |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |

### Step 5 — The answer key

Reveal only *after* you have filled in your table.

**Run 1 — Healthy DPO.**

- Panel A: `rewards/chosen` rises smoothly, `rewards/rejected` falls, `rewards/margins` grows steadily.
- Panel B: KL grows and plateaus (concave) — this is a healthy DPO drift from the frozen reference.
- Panel C: `logps/chosen` rises slightly (model more confident on good answers), `logps/rejected` drops slightly.
- Panel D: response length roughly flat (180 → 190 tokens).
- Panel E: held-out win-rate climbs and plateaus around 0.62.
- Panel F: step-0 KL = 0.000. Clean reference.

Chapter 5: "A healthy run: chosen log-ratio grows positive and slowly (0 → ~1); rejected log-ratio drifts negative or stays near zero; eval loss decreases and plateaus." First fix: nothing — this is the baseline.

**Run 2 — Reward hacking (non-length variant).**

- Panel A: `rm_reward` climbs monotonically from 0.1 → 3.2. On its own this looks great.
- Panel E: held-out win-rate is *flat* (0.52 → 0.53). The judge disagrees with the RM.
- Panel D: response length is flat — so this is not the length-gaming variant.
- Panel C: entropy slowly dropping (2.2 → 1.3) — the policy has found an exploit and is repeating it.
- Panel B: KL grows, moderately.

Chapter 7's reward-hacking fingerprint: *"RM score / reward metric climbs monotonically; independent eval degrades or plateaus."* Chapter 7: "you cannot detect reward hacking with your own reward model." First fix: cap training length; raise KL; longer term, refresh the RM / ensemble / swap to an objective family less exploitable.

**Run 3 — Length gaming.**

- Panel A: `rm_reward` climbs smoothly.
- Panel D: response length *doubles* (180 → 420 tokens) across the run — this is the fingerprint.
- Panel E: held-out win-rate climbs only slightly (0.52 → 0.55); the RM's reward growth is mostly length-explained.
- Panel B: KL grows moderately — the policy is drifting but not collapsing.
- Panel C: entropy drops less than in run 2.

Chapter 7's length-bias fingerprint: *"Median response length trending upward during PPO / DPO"* combined with monotone reward climb. First fix per chapter 7, in order: length filter in the preference set; length-balance the training set; add a length penalty to the reward; switch to SimPO. Chapter 2 lists the same ladder.

**Run 4 — KL collapse / mode collapse.**

- Panel B: KL grows slowly at first, then explodes after step ~400 (shape is linear-then-super-linear).
- Panel C: entropy crashes toward 0 after step 400.
- Panel D: response length drops to near 1 — the model is emitting one or two tokens and stopping.
- Panel A: reward climbs until the crash then falls.
- Panel E: held-out win-rate climbed, then dropped below SFT baseline (0.45).

Chapter 7's KL-collapse fingerprint: *"`objective/kl` grows unboundedly; generation length collapsing to 1 or model repeatedly outputting the same token; response entropy crashing to near zero."* Chapter 4's diagnostic-reading guide calls out the same combination. First fix: raise `kl_coef` (or switch to an adaptive KL controller targeting a fixed KL budget like 6 nats per response), drop LR, shorten `response_length`, add an entropy bonus.

**Run 5 — Reference-model drift.**

- Panel F: **step-0 KL is 0.47, not 0.** Chapter 7's single most useful check fails — the "reference" is not what you think it is.
- Panel A: both `rewards/chosen` and `rewards/rejected` are climbing *together* (0.05 → 1.8 and 0.0 → 1.6). Chapter 7's exact fingerprint: *"DPO's `rewards/chosen` and `rewards/rejected` grow together (both log-ratios increasing, no margin gain)."*
- Panel B: KL grows steadily but is non-zero even at step 0.
- Panel C: both `logps/chosen` and `logps/rejected` are rising together — the whole model is drifting, not just the chosen-vs-rejected margin.
- Panel E: held-out win-rate is ~flat (0.50 → 0.52).

Chapter 7: *"The 'reference' that the KL is anchored to is not actually a fixed anchor — it moves during training — and the constraint becomes meaningless."* Common cause with QLoRA + DPO: a non-LoRA parameter (LayerNorm cast to FP32, embedding weight, LM head) is accidentally trainable, so `disable_adapter()` does not recover the SFT model. First fix per chapter 7: assert step-0 KL = 0; precompute reference log-probs (`precompute_ref_log_probs=True`); explicitly freeze every non-LoRA parameter.

**Run 6 — Log-prob deflation.**

- Panel A: `rewards/margins` grows nicely (0 → 2.0).
- Panel C: *both* `logps/chosen` and `logps/rejected` drop steeply (-410 → -440 for chosen, -410 → -470 for rejected). The margin is preserved because rejected drops faster, but chosen is dropping *in absolute terms*.
- Panel D: response length collapses (180 → 60 tokens). The model is producing shorter and shorter responses, consistent with "empty or near-empty outputs."
- Panel B: KL to reference grows unboundedly.
- Panel E: held-out win-rate climbed briefly then crashed below baseline.

Chapter 5's "Log-prob deflation" fingerprint: *"Both `logps/chosen` and `logps/rejected` drop steeply during training, and the model starts producing degenerate outputs (empty responses, EOS on step 1, or looping). The margin is preserved because rejected drops faster than chosen, but chosen is dropping too."* First fix: raise β (tighter KL anchor), add an SFT-auxiliary term on the chosen side (the CPO recipe from chapter 6), reduce LR, or switch to KTO.

### Step 6 — The chapter-7 fingerprint table, from memory

Close your editor. Reproduce the "failure catalog at a glance" table from chapter 7 in your scratchpad — four rows for the main failures (reward hacking, length gaming, KL collapse, reference drift) plus two for the DPO-specific ones (log-prob deflation, DPO overfitting). Each row: fingerprint column + first-fix column.

**Expected scratchpad answer** (chapter 7's exact table, condensed):

| Fingerprint | Failure | First fix |
|---|---|---|
| RM reward climbs, held-out eval flat/drops | Reward hacking | Independent eval; stop early; raise KL |
| RM reward climbs, response length climbs | Length gaming | Length filter; SimPO; length penalty in reward |
| `kl_to_ref` grows unbounded; entropy crashes | KL collapse (PPO) | Raise `kl_coef` / adaptive KL; drop LR |
| `rewards/chosen` and `rewards/rejected` climb together | Reference drift (DPO/QLoRA) | `precompute_ref_log_probs=True`; freeze non-LoRA |
| Both logps drop; margin preserved; empty outputs | Log-prob deflation (DPO) | Raise β; SFT-aux term (CPO); lower LR |
| `rewards/accuracies` → 1.0 on train; eval loss reverses | DPO overfitting | IPO; fewer epochs; higher β |

If any row is fuzzy, re-open chapter 7's "failure catalog at a glance" and read it until you can reproduce it cold.

### Step 7 — The one-line debug playbook

Chapter 7 names a six-step debug playbook that catches nine failures out of ten. Reproduce it from memory, in order, in your scratchpad.

**Expected scratchpad answer:**

1. Read the sample generations (the actual outputs).
2. Compare `rewards/chosen` and `rewards/rejected` trajectories (or the RM reward histogram for PPO).
3. Check the held-out eval — if it is not improving, the training reward is illusion.
4. Compare the current policy's output on a canned prompt to the SFT model's output.
5. Diff the tokenizer's chat template across RM / policy / reference.
6. Verify the reference at step 0 — KL should be zero.

Chapter 7: *"Almost every preference-optimization failure is one of the four in this chapter. The diagnostic loop above catches all of them."*

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- Name all six failure modes from memory (four from chapter 7's main list plus the two DPO-specific cousins).
- For each failure, name the single panel of the 6-panel view that is the primary fingerprint.
- State chapter 7's "best mitigation" for reward hacking (knowing when to stop, via an independent eval — not any specific hyperparameter change).
- State chapter 7's one-line test for reference-model drift (assert step-0 KL is zero on a canned prompt).
- Reproduce chapter 7's six-step debug playbook in order.

If any of those is fuzzy, pick one more run from the six, close your editor, and re-classify it on paper — the point is for the diagnosis to be reflexive, not scripted.

## Hand-off

The six synthetic runs you classified here are the *shapes* that [`exercise-03`](../exercises/exercise-03-ppo-rlhf-run.md) and [`exercise-04`](../exercises/exercise-04-dpo-run-and-comparison-to-ppo.md) ask you to diagnose on real runs. The exercises stress that "your narrative names which (if any) chapter-7 failure mode the run exhibited, with plot evidence" — this lab is what makes that naming cheap. [`lab-03`](lab-03-preference-pair-length-bias-audit-drill.md) continues the diagnostic muscle, moving from "a failure happened during training" to "the dataset primed the failure before training started."
