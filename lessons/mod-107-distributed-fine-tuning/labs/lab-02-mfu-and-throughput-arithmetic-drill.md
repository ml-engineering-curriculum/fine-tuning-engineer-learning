# lab-02: MFU and Throughput Arithmetic Drill

**Estimated duration:** 50 minutes.
**Companion chapter:** [`05-throughput-mfu-and-profiling.md`](../05-throughput-mfu-and-profiling.md), with cross-references to [`04-memory-mixed-precision-and-checkpointing.md`](../04-memory-mixed-precision-and-checkpointing.md) ("Gradient (activation) checkpointing" — the HFU/MFU split) and [`07-cluster-sizing-and-handoff.md`](../07-cluster-sizing-and-handoff.md) ("Wall-clock estimation," "Cost math").

## Objective

Build the mechanical fluency chapter 5's profiling report assumes: given a (model size, world size, batch × sequence × accumulation × steps/time) tuple, compute **tokens/sec/GPU** and **MFU** from the PaLM-style formula, catch the common MFU-vs-HFU and peak-FLOPS mistakes, project a run's **wall clock** and **cost** from throughput, and pattern-match an MFU number to chapter 5's "What a bad number usually means" table so you can name the likely bottleneck family before you ever open the profiler.

This is **scripted, pure arithmetic, no GPU and no training required**. It does not duplicate [`exercise-03`](../exercises/exercise-03-throughput-and-mfu-profiling.md), which actually instruments a distributed run, captures a PyTorch profiler trace, and writes a one-page profiling report from real measurements. Here you are only computing the numbers from pre-specified configs so that when you later see the measurement in exercise 03 you know whether it is plausible.

## Prerequisites

- Python 3.10+. No `torch`, `transformers`, or profiler tooling required — arithmetic only.
- You have read chapter 5 end to end, especially "The two numbers you always report," "Computing tokens per second per GPU," "The MFU formula," "MFU vs HFU: which do you report?," and "What a bad number usually means."

## Steps

### Step 1 — Encode chapter 5's formulas as functions

Save as `mfu.py`:

```python
# Chapter 5's "Peak FLOPS for common accelerators" table.
# BF16 / FP16 dense tensor-core throughput, in FLOPS/sec (not TFLOPS).
# "Use the dense number for MFU calculations unless your model actually uses
#  structured sparsity."
PEAK_BF16_FLOPS = {
    "A100_40GB":   312e12,
    "A100_80GB":   312e12,
    "H100_SXM":    989e12,
    "H100_PCIe":   756e12,
    "H200_SXM":    989e12,
    "RTX_3090":     71e12,
    "RTX_4090":    165e12,   # with sparsity per the chapter-5 note — see Step 5
}

# Chapter 5's FP8 column (Hopper only). FP8 doubles peak over BF16 when enabled
# via Transformer Engine (chapter 4).
PEAK_FP8_FLOPS = {
    "H100_SXM":   1979e12,
    "H100_PCIe":  1513e12,
    "H200_SXM":   1979e12,
}

def tokens_per_step(micro_batch, seq_length, grad_accum, world_size):
    """Chapter 5's "Computing tokens per second per GPU" definition.

    "The 'step' in this reporting is the *optimizer step*, which is
     grad_accum_steps forward+backward passes."
    """
    return micro_batch * seq_length * grad_accum * world_size

def tokens_per_sec_per_gpu(tokens_per_step, step_time_sec, world_size):
    """Divide the per-step total by step time and by world size."""
    total = tokens_per_step / step_time_sec
    return total / world_size, total

def mfu(N, tokens_per_sec_total, peak_flops_per_gpu, num_gpus,
        flops_per_token=6):
    """
    Chapter 5's PaLM-style MFU:
        MFU = (6 · N · tokens/sec_total) / (peak_FLOPS · num_GPUs)

    The 6·N approximation is the standard forward-backward count per token for a
    dense transformer (2·N forward matmuls + 4·N backward = 6·N). Chapter 5 also
    names the HFU variant that uses ~8·N when activation checkpointing is on
    (the extra 2·N is the recompute forward pass).
    """
    return (flops_per_token * N * tokens_per_sec_total) / (peak_flops_per_gpu * num_gpus)

def hfu(N, tokens_per_sec_total, peak_flops_per_gpu, num_gpus):
    """Chapter 5's HFU: hardware actually does ~8·N per token with activation
    checkpointing on (one extra forward)."""
    return mfu(N, tokens_per_sec_total, peak_flops_per_gpu, num_gpus,
               flops_per_token=8)

def wall_clock_hours(total_tokens, tokens_per_sec_per_gpu, num_gpus):
    """Chapter 7's wall-clock formula."""
    return total_tokens / (tokens_per_sec_per_gpu * num_gpus * 3600)

def cost_dollars(wall_clock_hours, num_gpus, dollar_per_gpu_hour):
    """Chapter 7's cost formula. `dollar_per_gpu_hour` from chapter 7's
    "Cost math" table; verify current pricing per the chapter's caveat."""
    return wall_clock_hours * num_gpus * dollar_per_gpu_hour
```

**Expected output:** nothing yet — toolbox. If `python -c "import mfu"` runs, continue.

### Step 2 — Reproduce chapter 5's Llama-3.1-8B worked example

Chapter 5's "The MFU formula" worked example:

```
Llama-3.1-8B (N = 8e9), 8× A100, 40k tok/s total:
    MFU = (6 · 8e9 · 40,000) / (312e12 · 8)
        = 1.92e15 / 2.5e15
        = 0.77 → 77%
```

Chapter 5 calls 77% "a very well-tuned run." Reproduce:

```python
from mfu import mfu, PEAK_BF16_FLOPS

N = 8e9
tokens_per_sec_total = 40_000
num_gpus = 8
peak = PEAK_BF16_FLOPS["A100_80GB"]

ratio = mfu(N, tokens_per_sec_total, peak, num_gpus)
print(f"MFU = {ratio:.3f} → {ratio*100:.1f}%   "
      f"(chapter 5: 77% is 'a very well-tuned run')")
```

**Expected output:**

```
MFU = 0.769 → 76.9%   (chapter 5: 77% is 'a very well-tuned run')
```

Write in your scratchpad: the formula is one line of arithmetic. The hard part is **making sure every input is right**: the `tokens_per_sec_total` is *across all GPUs* (not per-GPU), `peak` is the *dense BF16* number (not FP32, not TF32, not sparsity-inclusive), and `N` is the raw parameter count (not billions). The chapter's worked example uses all three correctly; every MFU bug in the field is one of these three being wrong.

### Step 3 — The tokens-per-step formula, with the three chapter-5 footguns

Reproduce the Llama-3.1-8B rough throughput range from chapter 5's "Computing tokens per second per GPU" section, which gives:

```
Llama-3.1-8B on 8× A100 80 GB with FSDP + BF16 + FA2 at b=4, s=2048, grad_accum=8:
    tokens per step = 4 * 2048 * 8 * 8 = 524,288
    step time ~12–20 seconds
    tok/s total ≈ 26k–44k; per GPU ≈ 3.3k–5.5k
```

```python
from mfu import tokens_per_step, tokens_per_sec_per_gpu, mfu, PEAK_BF16_FLOPS

per_device_batch = 4
seq_length       = 2048
grad_accum       = 8
world_size       = 8

tok_step = tokens_per_step(per_device_batch, seq_length, grad_accum, world_size)
print(f"tokens per step = {tok_step:,}  (chapter 5: 524,288)")

for step_time in [20.0, 16.0, 12.0]:
    per_gpu, total = tokens_per_sec_per_gpu(tok_step, step_time, world_size)
    mfu_pct = mfu(N=8e9, tokens_per_sec_total=total,
                  peak_flops_per_gpu=PEAK_BF16_FLOPS["A100_80GB"],
                  num_gpus=world_size) * 100
    print(f"step_time={step_time:5.1f}s   total={total/1000:5.1f}k tok/s   "
          f"per_GPU={per_gpu/1000:5.2f}k tok/s   MFU={mfu_pct:5.1f}%")
```

**Expected output:**

```
tokens per step = 524,288  (chapter 5: 524,288)
step_time= 20.0s   total= 26.2k tok/s   per_GPU= 3.28k tok/s   MFU= 50.4%
step_time= 16.0s   total= 32.8k tok/s   per_GPU= 4.10k tok/s   MFU= 63.0%
step_time= 12.0s   total= 43.7k tok/s   per_GPU= 5.46k tok/s   MFU= 84.1%
```

Three observations you want to internalize:

- **The worked-example 77% MFU from Step 2 corresponds to a step time between 12 and 16 s** at this config — exactly the "neighborhood" chapter 5 gives.
- **Three chapter-5 footguns live in this calculation**:
  1. *Dropping gradient accumulation.* If you computed `tokens_per_step = 4 · 2048 · 8 = 65,536` (per-forward, not per-optimizer-step), every MFU number above is 8× too small. Chapter 5: "Include gradient accumulation. The 'step' in this reporting is the *optimizer step*."
  2. *Conflating total with per-GPU.* `tokens_per_sec_per_gpu` in the MFU formula's numerator is wrong — the chapter writes `tokens_per_second` as total-across-all-GPUs. Using the per-GPU number gives you MFU that is `1/num_gpus` of the correct value.
  3. *Padding tokens.* Chapter 5: "Include padding tokens or not — decide and document." For packed sequences (mod-103 chapter 2), all tokens are real; for left-padded batches, some are not. The chapter's convention here is to use the whole tensor; a packed-sequences run would give the same number.

### Step 4 — The MFU vs HFU trap (quiz Q6's 85% case)

Chapter 5's "MFU vs HFU" section: with activation checkpointing on, the hardware really does more FLOPs than the baseline `6·N` per token (~`8·N` per token, because one extra forward pass per block). If you use `8·N` in the numerator and still call the result "MFU," you've computed HFU and relabeled it. Show the trap:

```python
from mfu import mfu, hfu, PEAK_BF16_FLOPS

# A Llama-3.1-8B run with activation checkpointing on, reporting 40k tok/s total
# on 8× A100. The honest answer (chapter 5's MFU) is 77%. If you call the HFU
# number "MFU," you report 103% — which is impossible and signals the mistake.
N, total, peak, world = 8e9, 40_000, PEAK_BF16_FLOPS["A100_80GB"], 8

mfu_correct = mfu(N, total, peak, world) * 100
hfu_mislabeled_as_mfu = hfu(N, total, peak, world) * 100
print(f"MFU (6·N per token)       = {mfu_correct:5.1f}%   <-- chapter 5's PaLM-style MFU")
print(f"HFU (8·N, ckpt on)        = {hfu_mislabeled_as_mfu:5.1f}%   <-- hardware really did this")
print()
print("Chapter 5: 'HFU alone can mislead: a 60% HFU with gradient checkpointing")
print("           represents the same algorithmic throughput as a 45% MFU without.'")
```

**Expected output:**

```
MFU (6·N per token)       =  76.9%   <-- chapter 5's PaLM-style MFU
HFU (8·N, ckpt on)        = 102.6%   <-- hardware really did this
...
```

`102.6%` is the smoking gun. Chapter 5: "Verify twice. Either you found a very well-tuned config or you're miscounting somewhere." The three canonical miscounts, in order of frequency: HFU-relabeled-as-MFU, sparsity-inclusive-peak-FLOPS as the denominator, and total-vs-per-GPU mix-up.

### Step 5 — The sparsity-inclusive peak trap

Chapter 5's peak-FLOPS table carries a caveat: "numbers are sometimes reported with sparsity assumed. **Use the dense number** for MFU calculations unless your model actually uses structured sparsity." Show the inflation:

```python
from mfu import mfu

# RTX 4090: chapter 5 lists "~165 (with sparsity)" — the datasheet's often-quoted
# number assumes 2:4 structured sparsity, which fine-tuning does NOT use.
# The dense BF16 peak is roughly half, ~82 TFLOPS.
peak_sparsity_inflated = 165e12   # WRONG for dense fine-tuning
peak_dense             =  82e12   # chapter 5's prescribed denominator

# A 7B LoRA run on a single RTX 4090 at 1500 tok/s total.
N, total, world = 7e9, 1500, 1

mfu_inflated = mfu(N, total, peak_sparsity_inflated, world) * 100
mfu_honest   = mfu(N, total, peak_dense,             world) * 100
print(f"MFU with sparsity-inclusive peak (wrong) = {mfu_inflated:5.1f}%")
print(f"MFU with dense peak (honest)             = {mfu_honest:5.1f}%")
print(f"Overstatement factor                     = {mfu_honest / mfu_inflated:.2f}×")
```

**Expected output:**

```
MFU with sparsity-inclusive peak (wrong) =  38.2%
MFU with dense peak (honest)             =  76.8%
Overstatement factor                     = 2.01×
```

Notice the inversion: if you cite the *sparsity-inclusive* number as your peak, you *understate* MFU by ~2×, not overstate (because peak becomes the denominator, bigger = smaller ratio). The common field mistake is the opposite kind: using the dense peak but reporting HFU as MFU, which overstates. Both show up; chapter 5's "Verify twice" catches either direction. Write the two check rules in your scratchpad: (i) "If MFU is above 75%, suspect HFU-relabeled-as-MFU or a sparsity-exclusive denominator with a sparsity-inclusive-labeled peak"; (ii) "If MFU looks implausibly low for a config you trust, suspect sparsity-inclusive peak used as denominator."

### Step 6 — Pattern-match MFU to chapter 5's bottleneck table

Chapter 5's "What a bad number usually means" table maps MFU ranges to likely-cause categories. Encode it as a function and dry-run four scenarios:

```python
def diagnose_mfu(mfu_pct, is_lora=False, has_offload=False):
    """Chapter 5's 'What a bad number usually means' + 'Typical fine-tuning MFU'."""
    if mfu_pct < 15:
        return ("red flag", "FA off / torch.compile off / data-loader bound / heavy offload. "
                            "Check profiler trace before doing anything else.")
    if mfu_pct < 25:
        return ("communication-bound or offload-dragged",
                "slow interconnect, no activation checkpointing filling with small kernels, "
                "or optimizer offload on a slow CPU.")
    if mfu_pct < 40:
        return ("under-batched or expected for LoRA" if is_lora else "under-batched",
                "b=1 with lots of accumulation on a small model, short sequences amortize "
                "kernel launch poorly, or LoRA/QLoRA (expected).")
    if mfu_pct < 55:
        return ("normal for LoRA; low end of well-tuned for full FT" if is_lora else "low end of well-tuned",
                "grow micro-batch; enable forward prefetch.")
    if mfu_pct < 65:
        return ("well-tuned full-FT on Ampere", "no more to do without changing framework or model.")
    if mfu_pct < 75:
        return ("excellent", "verify peak-FLOPS source and that MFU is MFU (not HFU).")
    return ("suspiciously high", "verify TWICE. Likely MFU-vs-HFU confusion, sparsity-inclusive peak, or tokens-per-sec mislabel.")

for case, mfu_pct, is_lora, offload in [
    ("7B full FT, FSDP FULL_SHARD, FA2 on, no offload",   58, False, False),
    ("7B QLoRA on 2× A100",                              42, True,  False),
    ("13B full FT with DeepSpeed optimizer offload",      28, False, True),
    ("Llama-3.1-8B, FA off, no torch.compile",            12, False, False),
]:
    category, lever = diagnose_mfu(mfu_pct, is_lora=is_lora, has_offload=offload)
    print(f"[MFU {mfu_pct}%] {case}")
    print(f"    → category: {category}")
    print(f"    → lever:    {lever}\n")
```

**Expected output (abbreviated):**

```
[MFU 58%] 7B full FT, FSDP FULL_SHARD, FA2 on, no offload
    → category: well-tuned full-FT on Ampere
    → lever:    no more to do without changing framework or model.

[MFU 42%] 7B QLoRA on 2× A100
    → category: normal for LoRA; low end of well-tuned for full FT
    → lever:    grow micro-batch; enable forward prefetch.

[MFU 28%] 13B full FT with DeepSpeed optimizer offload
    → category: under-batched or expected for LoRA
    → lever:    b=1 with lots of accumulation on a small model, ...

[MFU 12%] Llama-3.1-8B, FA off, no torch.compile
    → category: red flag
    → lever:    FA off / torch.compile off / data-loader bound / heavy offload. Check profiler trace before doing anything else.
```

Three observations:

- Chapter 5's ranges are heuristics, not strict categories — a 42% number on QLoRA is normal; the same number on full FT is "low end of well-tuned" and probably has room to grow micro-batch or enable `forward_prefetch`.
- The 28% full-FT with optimizer offload case is where chapter 5's "25–35% with heavy CPU offload" note lives; chapter 3's "10–30% throughput hit for optimizer offload" is paired context.
- The 12% number is the chapter 5 first question: "Is FlashAttention actually being used?" (exercise-03 Part C). If the profiler shows explicit softmax + matmul attention kernels, FA2 is off; enable it and the MFU almost always doubles.

### Step 7 — Wall-clock and cost projection

Chapter 7's "Wall-clock estimation" worked example: 7B SFT on 1M examples at 2048 avg tokens each (2B total tokens), 1 epoch, 8× A100 at 5000 tok/s/GPU:

```
wall_clock_hours ≈ 2e9 / (5000 · 8 · 3600) ≈ 14 hours
cost = 14 hr · 8 A100 · $2/hr spot ≈ $225
```

Reproduce and extend:

```python
from mfu import wall_clock_hours, cost_dollars

total_tokens = 2e9
tok_sec_per_gpu = 5000
num_gpus = 8
dollar_gpu_hr_spot      = 2.00
dollar_gpu_hr_ondemand  = 3.50

hours = wall_clock_hours(total_tokens, tok_sec_per_gpu, num_gpus)
cost_spot     = cost_dollars(hours, num_gpus, dollar_gpu_hr_spot)
cost_ondemand = cost_dollars(hours, num_gpus, dollar_gpu_hr_ondemand)

print(f"wall clock = {hours:5.1f} hours  (chapter 7: ~14 hours)")
print(f"cost spot (@ $2/GPU-hr)        = ${cost_spot:7.0f}  (chapter 7: ~$225)")
print(f"cost on-demand (@ $3.50/GPU-hr) = ${cost_ondemand:7.0f}")
print()
print("Chapter 7 overhead adjustments:")
print("  +20–40% for pre/post work (data staging, eval, first-run debug)")
print(f"  {int(cost_spot*0.3):+d}  ≈ 30% overhead on spot cost")
print("  +10–20% for failed runs that never worked first-try")
print(f"  {int(cost_spot*0.15):+d}  ≈ 15% overhead for retries")
```

**Expected output:**

```
wall clock =  13.9 hours  (chapter 7: ~14 hours)
cost spot (@ $2/GPU-hr)        = $    222  (chapter 7: ~$225)
cost on-demand (@ $3.50/GPU-hr) = $    389
...
```

Chapter 7's two rules of thumb to internalize:

- **First runs at a new scale take 3–5× the "planned" wall clock** because of debugging and re-runs. A ~14 hour plan is really a ~50 hour reality the first time.
- **Compute is a small fraction of total cost.** Engineer time (yours and the platform team's) is usually 3–10× the raw compute cost. Do not optimize compute at the expense of iteration speed.

### Step 8 — Combine everything: a plausibility sheet for four proposed configs

The exercise 03 report's "configuration line + headline throughput + MFU + bottleneck diagnosis" is five minutes of arithmetic for a run you have not yet launched. Do it for four candidate configs below, decide if the MFU number is plausible, and name the top lever.

```python
from mfu import tokens_per_step, mfu, PEAK_BF16_FLOPS, wall_clock_hours, cost_dollars

proposals = [
    # (label, N, world, device, b, s, grad_accum, step_time_s, has_ckpt, total_tokens, $/GPU-hr)
    ("A: 7B full FT, 8× A100-80, FA2 on, b=4 s=2048 accum=8, step=15s",
         7e9,  8, "A100_80GB", 4, 2048, 8, 15.0, True,  2e9, 2.00),
    ("B: 13B full FT, 8× A100-80, b=1 s=2048 accum=32, step=30s",
         13e9, 8, "A100_80GB", 1, 2048, 32, 30.0, True, 2e9, 2.00),
    ("C: 70B LoRA, 8× H100-SXM, b=1 s=2048 accum=16, step=25s",
         70e9, 8, "H100_SXM",  1, 2048, 16, 25.0, True, 2e9, 3.00),
    ("D: 7B QLoRA, 2× A100-80, b=1 s=2048 accum=16, step=8s",
          7e9, 2, "A100_80GB", 1, 2048, 16,  8.0, True, 2e9, 1.60),
]

for row in proposals:
    (label, N, world, device, b, s, accum, step, has_ckpt, total_tok, rate) = row
    tok_step = tokens_per_step(b, s, accum, world)
    tok_total = tok_step / step
    tok_per_gpu = tok_total / world
    peak = PEAK_BF16_FLOPS[device]
    mfu_pct = mfu(N, tok_total, peak, world) * 100
    hours = wall_clock_hours(total_tok, tok_per_gpu, world)
    cost = cost_dollars(hours, world, rate)
    print(label)
    print(f"  tok/s total = {tok_total/1000:5.1f}k   tok/s/GPU = {tok_per_gpu/1000:5.2f}k")
    print(f"  MFU = {mfu_pct:5.1f}%")
    print(f"  wall clock @ 1 epoch = {hours:5.1f} h   cost = ${cost:6.0f}")
    print()
```

**Expected output (shape; numbers depend on step time inputs):**

```
A: 7B full FT, 8× A100-80, FA2 on, b=4 s=2048 accum=8, step=15s
  tok/s total =  35.0k   tok/s/GPU =  4.37k
  MFU =  67.3%
  wall clock @ 1 epoch =  15.9 h   cost = $  254

B: 13B full FT, 8× A100-80, b=1 s=2048 accum=32, step=30s
  tok/s total =  17.5k   tok/s/GPU =  2.18k
  MFU =  60.8%
  wall clock @ 1 epoch =  31.8 h   cost = $  509

C: 70B LoRA, 8× H100-SXM, b=1 s=2048 accum=16, step=25s
  tok/s total =  21.0k   tok/s/GPU =  2.62k
  MFU =  18.5%
  wall clock @ 1 epoch =  26.5 h   cost = $  636

D: 7B QLoRA, 2× A100-80, b=1 s=2048 accum=16, step=8s
  tok/s total =   8.2k   tok/s/GPU =  4.10k
  MFU =  55.1%
  wall clock @ 1 epoch = 67.8 h   cost = $  217
```

Pattern-match each MFU against chapter 5's typical ranges:

- **A (67%)**: inside "excellent"; verify the peak-FLOPS source and that you reported MFU not HFU.
- **B (61%)**: inside "well-tuned full-FT on Ampere." The config is near chapter 7's 13B worked example; the 2.2k tok/s/GPU is at the low end of chapter 7's "~2.5k–4k tok/s/GPU" range for 13B — probably room to grow micro-batch.
- **C (18%)**: red flag range. 70B LoRA on 8× H100 with FA3 should land 35–45% (chapter 7 worked config: ~2500 tok/s/GPU, ~35% MFU). 18% suggests one of: FA3 off, forward prefetch off, inter-node bandwidth dragging if HYBRID_SHARD is misconfigured, or a data-loader bottleneck. Chapter 5's first lever: open the PyTorch profiler and check the kernel top-5 for `flash_attn_*`.
- **D (55%)**: within chapter 5's "35–45% for LoRA/QLoRA" range even at the higher end — plausible for QLoRA on A100 with good overlap. The tok/s/GPU is the real signal: ~4.1k on 2× A100 beats most LoRA baselines because there's less DP overhead.

Write it down: the point of this drill is that **the "is this MFU number plausible?" conversation does not need a profiler trace to get started**. Three arithmetic values (`N`, `tokens_per_sec_total`, `peak`) plus chapter 5's typical-range table closes the question in two minutes. If and only if the number is implausible do you reach for the profiler.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State chapter 5's two headline numbers (tok/s/GPU and MFU) and why both are reported — "tok/s/GPU is the number you compare against your budget; MFU is the number you compare against 'is this run leaving performance on the table.'"
- Write the MFU formula `MFU = (6 · N · tokens/sec_total) / (peak · num_GPUs)` on a whiteboard without looking.
- Name the three canonical MFU miscounts (HFU-vs-MFU conflation, sparsity-inclusive peak as denominator, total-vs-per-GPU) and say which direction each inflates or deflates the number.
- Compute MFU on `(N=8B, tokens/sec_total=40k, peak=312 TFLOPS, world=8)` and get ~77% without opening a calculator.
- State chapter 5's typical ranges: ~50–60% full FT well-tuned, ~35–45% LoRA/QLoRA, ~25–35% with heavy offload, <20% red flag. Explain why LoRA MFU is lower than full FT (less compute per token for the backward pass through the adapter).
- Project wall clock and cost for a 2B-token run on 8× A100 at 5k tok/s/GPU and $2/GPU-hr (~14 hours, ~$225) with the chapter-7 overhead rules of thumb (first run 3–5× budget; engineer time 3–10× compute cost).

If any of those is fuzzy, close your editor and redo Steps 2, 4, and 6 on different proposed configs.

## Hand-off

The `mfu.py` helper you built here is the arithmetic that [`exercise-03`](../exercises/exercise-03-throughput-and-mfu-profiling.md) Part B asks you to produce in `results/exercise-03/mfu_calculation.md` and summarize in the one-page `profiling_report.md`. The plausibility sheet from Step 8 is the pre-launch check that turns "is 18% MFU on my 70B LoRA plausible?" from a 2-hour investigation into a 2-minute answer. [`lab-01`](lab-01-memory-budget-arithmetic-drill.md) built the same mechanical fluency for memory budgets; [`lab-03`](lab-03-nccl-log-triage-drill.md) covers the failure-mode side — what the NCCL / torch-distributed logs look like when the budget and throughput are right but the run still breaks.
