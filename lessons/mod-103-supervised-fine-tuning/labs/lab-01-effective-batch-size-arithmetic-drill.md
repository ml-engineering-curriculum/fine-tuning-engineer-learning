# lab-01: Effective Batch Size and Step-Count Arithmetic Drill

**Estimated duration:** 40 minutes.
**Companion chapters:** [`02-masking-packing-and-effective-batch-size.md`](../02-masking-packing-and-effective-batch-size.md), [`03-learning-rate-warmup-and-checkpoint-cadence.md`](../03-learning-rate-warmup-and-checkpoint-cadence.md).

## Objective

Build the mechanical fluency the chapters assume: given a `(per_device_train_batch_size, gradient_accumulation_steps, world_size, max_length, packing_efficiency, dataset_rows, avg_tokens_per_row, num_epochs)` tuple, produce the effective batch size in sequences and in tokens, the total number of optimizer steps, a sensible `warmup_steps`, and a pair of `save_steps` / `eval_steps` values that satisfy the chapter-3 checkpoint invariant. You should leave this lab able to open any SFT YAML and know within ten seconds whether the numbers add up.

This is **scripted, pure arithmetic, no training required**. It does not duplicate [`exercise-01`](../exercises/exercise-01-first-sft-run-on-a-1b-model.md), which commits a full run; here you are only computing the numbers you would commit to.

## Prerequisites

- Python 3.10+.
- No GPU, no `transformers`, no `trl` required — this is a drill in the formulas from chapters 2 and 3.
- You have read chapter 2's "Effective batch size and gradient accumulation" and chapter 3's "Checkpoint cadence" and "Warmup" sections.

## Steps

### Step 1 — Encode the chapter-2 formula as a function

Save as `batch_math.py`:

```python
from dataclasses import dataclass
from math import ceil

@dataclass
class RunPlan:
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    world_size: int
    max_length: int
    packing_efficiency: float          # 1.0 if packing is off; 0.85-0.95 with packing on
    dataset_rows: int
    avg_tokens_per_row: int
    num_epochs: int

    @property
    def effective_batch_sequences(self) -> int:
        return (self.per_device_train_batch_size
                * self.gradient_accumulation_steps
                * self.world_size)

    @property
    def effective_tokens_per_step(self) -> int:
        return int(round(self.effective_batch_sequences
                         * self.max_length
                         * self.packing_efficiency))

    @property
    def tokens_per_epoch(self) -> int:
        return self.dataset_rows * self.avg_tokens_per_row

    @property
    def steps_per_epoch(self) -> int:
        return ceil(self.tokens_per_epoch / self.effective_tokens_per_step)

    @property
    def total_steps(self) -> int:
        return self.steps_per_epoch * self.num_epochs

    def warmup_steps(self, ratio: float = 0.03, floor: int = 25) -> int:
        return max(floor, int(round(self.total_steps * ratio)))

    def summary(self) -> str:
        return (f"effective_batch_sequences = {self.effective_batch_sequences}\n"
                f"effective_tokens_per_step = {self.effective_tokens_per_step:,}\n"
                f"tokens_per_epoch          = {self.tokens_per_epoch:,}\n"
                f"steps_per_epoch           = {self.steps_per_epoch}\n"
                f"total_steps               = {self.total_steps}\n"
                f"warmup_steps (3%, floor 25) = {self.warmup_steps()}")
```

**Expected output:** no stdout yet — this is the toolbox. If `python -c "import batch_math"` runs cleanly, continue.

### Step 2 — Reproduce chapter 3's "Full-parameter SFT of Llama-3.2-1B on a 20k-row mix" worked example

The chapter walks the reader through the numbers on a specific run. Reproduce them here and confirm your `batch_math.py` lands on the same answers.

```python
from batch_math import RunPlan

plan = RunPlan(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    world_size=1,
    max_length=2048,
    packing_efficiency=1.0,          # chapter 3's example states "~32k tokens per step" without a packing adjustment
    dataset_rows=20_000,
    avg_tokens_per_row=1_000,
    num_epochs=1,
)
print(plan.summary())
```

**Expected output:**

```
effective_batch_sequences = 16
effective_tokens_per_step = 32,768
tokens_per_epoch          = 20,000,000
steps_per_epoch           = 611
total_steps               = 611
warmup_steps (3%, floor 25) = 25
```

Chapter 3 estimates "~625 steps per epoch" and rounds the 3% warmup up to 25; your numbers should land within a step or two of the chapter's figures. If not, re-check the four-factor formula from chapter 2.

### Step 3 — Pick `save_steps` / `eval_steps` that satisfy the chapter-3 invariant

Chapter 3 is explicit: `save_steps == eval_steps` (or `save_steps` is a small multiple of `eval_steps`), so `load_best_model_at_end=True` can pick a checkpoint that actually exists on disk.

For the 611-step plan above, the chapter's "eval / save: 100 / 100" is one valid answer. Write a helper that suggests values by resolution target:

```python
def suggest_cadence(total_steps: int, target_readings: int = 10) -> tuple[int, int]:
    """Return (eval_steps, save_steps) with eval_steps == save_steps and at least
    `target_readings` points across the run (chapter 3: a few hundred steps → 10
    readings minimum; a few thousand → 25 is fine)."""
    cadence = max(1, total_steps // target_readings)
    return cadence, cadence

eval_steps, save_steps = suggest_cadence(plan.total_steps, target_readings=10)
print(f"suggested eval_steps = {eval_steps}, save_steps = {save_steps}")
# Chapter 3 invariant:
assert save_steps % eval_steps == 0, "save_steps must be a (small) multiple of eval_steps"
assert save_steps <= plan.total_steps, "save_steps must not exceed total steps"
```

**Expected output:** `suggested eval_steps = 61, save_steps = 61`. The exact number is not the point; the point is that `save_steps` is not smaller than `eval_steps` and the two divide. Chapter 3's "eval_steps=200 on a run with 5,000 optimizer steps: 25 eval readings — enough resolution" gives you a rule of thumb for the `target_readings` parameter.

### Step 4 — Four scripted scenarios

For each row of the table, instantiate a `RunPlan` and print its summary. Before you do, write your own prediction on a scratch piece of paper for `effective_tokens_per_step`, `total_steps`, and `warmup_steps`; then compare.

| Scenario | `per_device` | `grad_accum` | `world_size` | `max_length` | `packing_efficiency` | `dataset_rows` | `avg_tokens_per_row` | `num_epochs` |
|---|---|---|---|---|---|---|---|---|
| A. Single 24 GB GPU, 1B base, short dataset | 2 | 16 | 1 | 2048 | 0.90 | 10_000 | 800 | 1 |
| B. Single 80 GB GPU, 7B QLoRA, long contexts | 4 | 4 | 1 | 4096 | 0.90 | 25_000 | 1_600 | 1 |
| C. 4×A100 node, 7B full-param, moderate rows | 2 | 8 | 4 | 4096 | 0.90 | 50_000 | 1_200 | 1 |
| D. Tiny high-signal LIMA-style set | 1 | 8 | 1 | 2048 | 1.00 | 1_000 | 1_500 | 3 |

Example for scenario A:

```python
plan_a = RunPlan(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=16,
    world_size=1,
    max_length=2048,
    packing_efficiency=0.90,
    dataset_rows=10_000,
    avg_tokens_per_row=800,
    num_epochs=1,
)
print(plan_a.summary())
```

**Expected output for A:**

```
effective_batch_sequences = 32
effective_tokens_per_step = 58,982
tokens_per_epoch          = 8,000,000
steps_per_epoch           = 136
total_steps               = 136
warmup_steps (3%, floor 25) = 25
```

Run all four. For each one, also compute `suggest_cadence(plan.total_steps, target_readings=10)` and write down the pair on your scratch paper.

### Step 5 — Spot the three traps

For each of these three decisions, write one or two sentences in a scratchpad explaining why it is wrong, with a reference to the chapter and section. Then correct the number.

**Trap 1 — Halving `gradient_accumulation_steps` to speed up iteration.** A teammate on scenario A proposes dropping `gradient_accumulation_steps` from 16 to 8 to "iterate faster," keeping the learning rate at 2e-5. Chapter 2 names a specific consequence for the loss curve and chapter 3 names a specific consequence for warmup. What are they?

**Trap 2 — `save_steps=500` with `eval_steps=200` on the 136-step scenario A plan.** What goes wrong per chapter 3's checkpoint-policy section, and what is the fix the chapter prescribes?

**Trap 3 — `warmup_ratio=0.03` on scenario D (3 epochs × 125 steps per epoch = 375 total steps).** Chapter 3 explicitly flags very short runs. What floor does the chapter recommend, and how does it change the warmup step count for scenario D?

**Expected scratchpad answers:**

- Trap 1 — Halving `gradient_accumulation_steps` halves `effective_tokens_per_step` (chapter 2), so the gradient estimate is noisier; at the same LR the curve is noisier and the "LR scheduled over N optimizer steps" gets *more* optimizer steps because `total_steps` doubles, which also effectively shortens warmup per-token. If you want the exact same effective batch, you need to double another factor (per-device batch, world size) or accept a different run.
- Trap 2 — `save_steps > total_steps` means the final checkpoint is never saved via the step-based policy; `load_best_model_at_end=True` picks the best eval, but there is no on-disk checkpoint from an unsaved step. Chapter 3's fix: set `save_steps == eval_steps` or set `save_strategy="epoch"` for short runs.
- Trap 3 — Chapter 3 prescribes `warmup_steps=50` as a floor for very short runs and considers `warmup_ratio=0.1` for runs under 200 optimizer steps. Scenario D's 3% × 375 = 11 steps is well below the floor; the chapter would have you bump to at least 25–50, or compute `0.1 × 375 ≈ 38`.

### Step 6 — Sanity-check against TRL's reported step count

When you later run a real `SFTTrainer`, the trainer prints `***** Running training *****` with its own count of `Total optimization steps`. If that number does not match what `batch_math.py` predicted for your `(per_device, grad_accum, world_size, dataset_rows, num_epochs)`, chapter 2 is explicit: **stop the run and figure out why** before spending compute.

Write, in your scratchpad, the specific three things to check in that case:

1. Is `packing` on when I thought it was off (or vice versa)? Packing collapses the dataset-row count the trainer sees.
2. Is `dataset_rows` what I think, or did a silent `.filter(...)` drop rows I did not expect?
3. Is `gradient_accumulation_steps` the one I set, or is an accelerate/DeepSpeed config overriding it?

These three checks catch almost every "trainer step-count is wrong" bug at the 1B–8B scale.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the four-factor formula for effective batch size in sequences and the extra factor that converts it to tokens per step (chapter 2's `× max_length × packing_efficiency`).
- Derive the total optimizer-step count from dataset rows, average tokens per row, and effective tokens per step.
- Pick `save_steps` / `eval_steps` that satisfy the chapter-3 checkpoint invariant for a run of any size.
- Name the chapter-3 floor for warmup on very short runs and apply it correctly.
- List the three "trainer step-count is wrong" checks from Step 6.

If any of those is fuzzy, pick one more plan out of the table in step 4, close your editor, and compute the numbers on paper — the point is for the arithmetic to be reflexive, not scripted.

## Hand-off

The `RunPlan` helper you built here is the arithmetic that [`exercise-01`](../exercises/exercise-01-first-sft-run-on-a-1b-model.md) asks you to defend in prose ("be able to point at every line of the config and say what it does and why you chose that value") and that [`exercise-03`](../exercises/exercise-03-lr-schedule-and-loss-diagnosis.md) assumes you can do in your head while sweeping LR × schedule. [`lab-02`](lab-02-loss-curve-shape-classifier-drill.md) builds the diagnosis side of this muscle: given curves, pick the shape.
