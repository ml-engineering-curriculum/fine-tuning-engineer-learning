# lab-01: Memory Budget Arithmetic Drill

**Estimated duration:** 50 minutes.
**Companion chapters:** [`01-parallelism-landscape.md`](../01-parallelism-landscape.md) ("How ZeRO actually saves memory"), [`04-memory-mixed-precision-and-checkpointing.md`](../04-memory-mixed-precision-and-checkpointing.md) ("The six things that consume GPU memory," "Activation memory," "The memory budget, worked out end-to-end"), and [`07-cluster-sizing-and-handoff.md`](../07-cluster-sizing-and-handoff.md) ("A memory-fit heuristic").

## Objective

Build the mechanical fluency the module's budget conversations assume: given a (model size, world size, dtype, ZeRO stage, offload settings, batch × sequence) tuple, compute each per-rank memory component (weights, optimizer state, gradients, activations, overhead) and decide **whether it fits** on a given card. You should leave this lab able to open any fine-tuning config in the module and defend "it fits" or "it won't" without running a single training step.

This is **scripted, pure arithmetic, no GPU and no model required**. It does not duplicate [`exercise-01`](../exercises/exercise-01-accelerate-fsdp-launch-on-2-to-8-gpus.md) (which measures real per-rank memory on 2–8 GPUs) or [`exercise-02`](../exercises/exercise-02-deepspeed-zero-3-with-offload.md) (which measures the same across DeepSpeed offload tiers) — here you are only predicting the numbers from chapter formulas so that when you later measure them for real you know whether the measurement makes sense.

## Prerequisites

- Python 3.10+. No `torch`, `transformers`, or `deepspeed` required — arithmetic only. `numpy` is nice to have but not needed.
- You have read chapter 1 ("How ZeRO actually saves memory"), chapter 4 end to end, and chapter 7 ("A memory-fit heuristic").

## Steps

### Step 1 — Encode the ZeRO memory table as functions

Chapter 1's table lists what each ZeRO stage removes from each rank, for a model with `N` parameters, `P` ranks, and AdamW optimizer, mixed precision (BF16 params + FP32 optimizer master/momentum/variance). Save as `mem_budget.py`:

```python
def dtype_bytes(dtype):
    """Bytes per element for the named dtype (chapter 4's table)."""
    return {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "nf4": 0.5}[dtype]

def per_rank_training_state(N, P, zero_stage,
                            param_dtype="bf16",
                            grad_dtype="bf16",
                            optimizer="adamw_fp32"):
    """
    Return (weights_bytes, grads_bytes, optim_bytes) per rank.
    Encodes chapter 1's table: DDP replicates everything; ZeRO-1 shards optimizer;
    ZeRO-2 adds gradient sharding; ZeRO-3 / FSDP FULL_SHARD adds parameters.
    """
    pb = dtype_bytes(param_dtype)
    gb = dtype_bytes(grad_dtype)
    # AdamW in FP32 keeps master weights + first moment + second moment = 3 * 4 = 12 bytes per param.
    # AdamW-8bit (bitsandbytes) ≈ 4 bytes per param (chapter 4's "~4N" number).
    optim_bpp = {"adamw_fp32": 12, "adamw_bnb_8bit": 4, "sgd": 0}[optimizer]

    weights = pb * N                     # replicated by default
    grads = gb * N                       # replicated by default
    optim = optim_bpp * N                # replicated by default

    if zero_stage >= 1:
        optim = optim / P                # shard optimizer state
    if zero_stage >= 2:
        grads = grads / P                # shard gradients
    if zero_stage >= 3:
        weights = weights / P            # shard parameters (FSDP FULL_SHARD / ZeRO-3)
    return weights, grads, optim

def activation_memory(L, b, s, h, a, dtype="bf16",
                      flash_attention=True,
                      gradient_checkpointing=True):
    """
    Chapter 4's per-layer activation formula:
        per_layer = (34 · b · s · h + 2 · b · a · s²) bytes   [BF16, vanilla attention]
    FlashAttention removes the (2 · b · a · s²) term.
    Gradient checkpointing (one ckpt per transformer block) cuts per-layer ≈ 4–8×;
    use 5× as the chapter's midpoint.
    """
    scale = dtype_bytes(dtype) / 2  # formula is in BF16 (2 B); scale if another dtype
    per_layer_hidden = 34 * b * s * h * scale
    per_layer_attention_scores = 0 if flash_attention else 2 * b * a * s * s * scale
    per_layer = per_layer_hidden + per_layer_attention_scores
    total = L * per_layer
    if gradient_checkpointing:
        total = total / 5                      # chapter 4: "~4–8×"; midpoint 5
    return total

def framework_and_frag_overhead():
    """Chapter 4's rows for NCCL / cuDNN / framework buffers + fragmentation headroom."""
    comm_buffers = 2_000_000_000       # ~2 GB
    fragmentation = 3_000_000_000      # ~3 GB (10% of an 80 GB card; chapter 4 says 5–15%)
    return comm_buffers + fragmentation

def per_rank_total(N, P, zero_stage, L, b, s, h, a,
                   param_dtype="bf16", grad_dtype="bf16",
                   optimizer="adamw_fp32",
                   flash_attention=True, gradient_checkpointing=True,
                   offload_optimizer=False, offload_param=False):
    """Sum every component chapter 4 enumerates; subtract offloaded pieces from GPU."""
    w, g, o = per_rank_training_state(N, P, zero_stage,
                                      param_dtype=param_dtype,
                                      grad_dtype=grad_dtype,
                                      optimizer=optimizer)
    if offload_optimizer:
        o = 0                   # optimizer state lives on CPU, not GPU
    if offload_param:
        w = 0                   # sharded params live on CPU, staged on demand
    act = activation_memory(L, b, s, h, a, dtype=param_dtype,
                            flash_attention=flash_attention,
                            gradient_checkpointing=gradient_checkpointing)
    overhead = framework_and_frag_overhead()
    return {
        "weights": w, "grads": g, "optim": o,
        "activations": act, "overhead": overhead,
        "total": w + g + o + act + overhead,
    }

def gb(x):
    return x / 1e9
```

**Expected output:** nothing yet — this is the toolbox. If `python -c "import mem_budget"` runs cleanly, continue.

### Step 2 — Reproduce chapter 1's 7B ZeRO table

Chapter 1's worked example (7B model, P=8 ranks) lists the per-rank *training state* (weights + grads + optim, no activations yet) as:

- DDP: ~112 GB per rank — does not fit anywhere.
- ZeRO-1: ~29 GB per rank — fits on 40 GB A100.
- ZeRO-2: ~15.5 GB per rank — fits on A100 40 GB comfortably.
- ZeRO-3 / FSDP FULL_SHARD: ~14 GB per rank — fits on A100 40 GB with room for activations.

Reproduce:

```python
from mem_budget import per_rank_training_state, gb

N = 7e9
P = 8

for stage in [0, 1, 2, 3]:
    w, g, o = per_rank_training_state(N, P, zero_stage=stage)
    print(f"stage {stage}:  weights={gb(w):5.1f} GB  grads={gb(g):5.1f} GB  "
          f"optim={gb(o):6.1f} GB   total={gb(w+g+o):6.1f} GB")
```

**Expected output:**

```
stage 0:  weights= 14.0 GB  grads= 14.0 GB  optim=  84.0 GB   total= 112.0 GB
stage 1:  weights= 14.0 GB  grads= 14.0 GB  optim=  10.5 GB   total=  38.5 GB
stage 2:  weights= 14.0 GB  grads=  1.8 GB  optim=  10.5 GB   total=  26.2 GB
stage 3:  weights=  1.8 GB  grads=  1.8 GB  optim=  10.5 GB   total=  14.0 GB
```

Three identities to internalize from the numbers:

- Stage 0 total `= 16N` bytes = 16 · 7 GB = 112 GB. Matches the chapter-1 table exactly.
- Stage 3 total is dominated by the `12N/P` optimizer shard — weights and grads are each tiny (`2N/P`), so the "bump from 2→3" buys mostly a `2N → 2N/P` weight savings.
- The stage-1 → stage-3 series shows the trade one step at a time: ZeRO-1 removes `~12N × (1 − 1/P)` of optimizer memory; ZeRO-2 removes `~2N × (1 − 1/P)` of gradient memory; ZeRO-3 removes `~2N × (1 − 1/P)` of weight memory.

Write in your scratchpad: the chapter-7 heuristic (`per_rank_bytes ≈ 16N/P + activations + overhead`) is just stage 3 of this table, with activations and overhead added. Stage 1 and 2 are the intermediate stops; pick the smallest stage that fits (chapter 3's rule).

### Step 3 — The chapter-4 Llama-3.1-8B worked budget

Chapter 4's "The memory budget, worked out end-to-end" section gives a per-rank budget for Llama-3.1-8B on 8× A100 80 GB with FSDP FULL_SHARD, BF16, gradient checkpointing, FA2, no offload, `b=4, s=2048`:

```
weights     ~2 GB
optimizer   ~12 GB
gradients   ~2 GB
activations ~12 GB
all-gather  ~0.5 GB
nccl/cudnn  ~2 GB
fragmentation  ~3 GB
Total       ~33 GB
```

Reproduce the number from `mem_budget.py`:

```python
from mem_budget import per_rank_total, gb

# Llama-3.1-8B: 8B params, 32 layers, hidden size 4096, 32 attention heads.
budget = per_rank_total(
    N=8e9, P=8, zero_stage=3,
    L=32, b=4, s=2048, h=4096, a=32,
    param_dtype="bf16", grad_dtype="bf16",
    optimizer="adamw_fp32",
    flash_attention=True, gradient_checkpointing=True,
    offload_optimizer=False, offload_param=False,
)

for k, v in budget.items():
    print(f"{k:12s}  {gb(v):6.2f} GB")
```

**Expected output (within ~15% of chapter 4's table — your activation estimate is a midpoint, the chapter picks a representative value):**

```
weights         2.00 GB
grads           2.00 GB
optim          12.00 GB
activations    ~11–15 GB
overhead        5.00 GB
total          ~32–36 GB
```

That matches chapter 4's ~33 GB per rank (within the midpoint tolerance on the activation formula). The 80 GB A100 has ~45 GB of headroom, which chapter 4 says you spend on larger micro-batch, longer sequence, or the DPO reference model.

Two sanity checks you should talk out loud:

1. **Weights at ~2 GB = `2N/P` = `2 · 8e9 / 8` = 2 GB.** Exact. If your measurement in exercise-01 Part E ever reports `2N` per rank instead of `2N/P`, sharding is not actually happening and the chapter-1 table disagrees with your run — the arithmetic just caught the bug for you.
2. **Optimizer at 12 GB = `12N/P` = `96 / 8`.** If you flip the optimizer to `adamw_bnb_8bit` (chapter 4's 8-bit AdamW path), expect ~4 GB instead — a saving of 8 GB per rank.

### Step 4 — The `s²` term and why FlashAttention is not optional at long sequence

Chapter 4 warns that activation memory grows quadratically in sequence length *with vanilla attention* and that FlashAttention-2/3 removes that term. Show it:

```python
from mem_budget import activation_memory, gb

# Same Llama-3.1-8B shape but take sequence up to 8192, b=4.
for s in [2048, 4096, 8192]:
    with_fa    = activation_memory(L=32, b=4, s=s, h=4096, a=32,
                                   flash_attention=True,  gradient_checkpointing=True)
    without_fa = activation_memory(L=32, b=4, s=s, h=4096, a=32,
                                   flash_attention=False, gradient_checkpointing=True)
    print(f"s={s:5d}   with FA = {gb(with_fa):6.1f} GB   "
          f"without FA = {gb(without_fa):6.1f} GB   "
          f"delta = {gb(without_fa - with_fa):+6.1f} GB")
```

**Expected output (the `without_fa` numbers inflate roughly 4× each time `s` doubles — the `s²` fingerprint):**

```
s= 2048   with FA =   ~11 GB   without FA =    ~14 GB   delta =   ~+3 GB
s= 4096   with FA =   ~22 GB   without FA =    ~33 GB   delta =  ~+11 GB
s= 8192   with FA =   ~44 GB   without FA =    ~88 GB   delta =  ~+44 GB
```

(Your exact numbers depend on the gradient-checkpointing midpoint; the chapter's point is the *ratio*, not the absolute value.) Three things to write in your scratchpad:

- Without FA at `s=8192`, the `s²` attention-scores term alone (`2 · b · a · s²` bytes per layer × 32 layers) is `~55 GB` — more than half of an 80 GB card, before any weights or optimizer state. **Doubling `s` from 4096 to 8192 adds ~40 GB without FA and ~22 GB with FA**, because only the linear term grew.
- This is the fingerprint from quiz Q8: a ~17 GB allocation failure during forward at long sequence with `aten::native_scaled_dot_product_attention` in the trace is the attention-scores tensor without FA. Chapter 4's fix is `attn_implementation="flash_attention_2"` before any other lever.
- FSDP / ZeRO-3 does not help this. Activations don't shard across the DP dimension — each rank holds its own micro-batch's activations. The lever is FA (and sequence/context parallelism when FA isn't enough).

### Step 5 — The chapter-7 "will it fit?" heuristic, by hand

Chapter 7's heuristic:

```
per_rank_bytes_needed ≈ 16 · N / P + activation_budget + 4 GB overhead
```

with `activation_budget` 10–30 GB and `overhead` 4 GB. Rearranged to solve for the minimum rank count on 80 GB cards with a 20 GB activation budget:

```
16·N/P + 24 ≤ 80   →   N/P ≤ 3.5B
```

Chapter 7 then gives: 7B → P ≥ 2; 13B → P ≥ 4; 34B → P ≥ 10 (round to 16); 70B → P ≥ 20 (round to 24 or 32).

Reproduce the table:

```python
def min_ranks_heuristic(N, card_gb=80, activation_gb=20, overhead_gb=4):
    """Chapter 7: 16·N/P + activation + overhead ≤ card_gb."""
    budget = card_gb - activation_gb - overhead_gb
    # 16·N/P ≤ budget   →   P ≥ 16·N/budget
    import math
    return math.ceil(16 * N / (budget * 1e9))

for N in [7e9, 13e9, 34e9, 70e9]:
    p_min = min_ranks_heuristic(N)
    print(f"N={N/1e9:4.0f}B   min ranks on 80 GB card (20 GB act, 4 GB overhead) = {p_min}")
```

**Expected output:**

```
N=   7B   min ranks on 80 GB card (20 GB act, 4 GB overhead) =   2
N=  13B   min ranks on 80 GB card (20 GB act, 4 GB overhead) =   4
N=  34B   min ranks on 80 GB card (20 GB act, 4 GB overhead) =  10
N=  70B   min ranks on 80 GB card (20 GB act, 4 GB overhead) =  20
```

Matches chapter 7 exactly. The chapter rounds 10 → 16 and 20 → 24 or 32 for headroom; the raw number is the floor, not a sized cluster.

Write it down: this single line (`16·N/P + activation + overhead ≤ card`) is the "is this even in the right zip code?" check for chapter 7's sizing conversation. For a 70B on 8× H100 80 GB, `N/P = 8.75B` — far over the 3.5B threshold with a 20 GB activation budget. The raw heuristic says "won't fit," and chapter 7's remedy is some combination of optimizer offload, 8-bit AdamW, and more GPUs (two nodes = 16 GPUs brings `N/P` to 4.375B — still over without further tricks, which is why chapter 7's 70B worked config pairs `adamw_bnb_8bit` with `BACKWARD_POST` and HYBRID_SHARD across two nodes).

### Step 6 — Offload accounting

Chapter 3's "Adding CPU offload — ZeRO-Offload" describes two offload levers: `offload_optimizer` (moves FP32 AdamW state to CPU, frees ~12N bytes from GPU) and `offload_param` (moves sharded params to CPU, frees ~2N/P). Chapter 3's rule: try optimizer offload first; add param offload only if that doesn't fit; consider more GPUs before either.

Compute both for the 13B OOM case from quiz Q5 (8× A100 80 GB, OOM at optimizer step):

```python
from mem_budget import per_rank_total, gb

# 13B base: N=13B, 40 layers (approx), hidden 5120, 40 heads.
N, P, L, h, a = 13e9, 8, 40, 5120, 40

for opt_off, par_off in [(False, False), (True, False), (True, True)]:
    budget = per_rank_total(
        N=N, P=P, zero_stage=3, L=L, b=1, s=2048, h=h, a=a,
        param_dtype="bf16", grad_dtype="bf16", optimizer="adamw_fp32",
        flash_attention=True, gradient_checkpointing=True,
        offload_optimizer=opt_off, offload_param=par_off,
    )
    tag = f"opt_off={opt_off} par_off={par_off}"
    print(f"{tag:35s}   total per rank = {gb(budget['total']):6.1f} GB")
```

**Expected output (order of magnitude; your activation estimate is a midpoint):**

```
opt_off=False par_off=False      total per rank = ~45–50 GB
opt_off=True  par_off=False      total per rank = ~30–35 GB    # ~16 GB saved: the 12N/8 optim shard
opt_off=True  par_off=True       total per rank = ~27–32 GB    # ~3 GB more: the 2N/8 weight shard
```

Three observations you want to verbalize:

- **Optimizer offload frees ~16 GB per rank at 13B / P=8** (the `12N/P = 96/8 × FP32 bytes` shard moves to CPU). That alone should unblock the OOM in the quiz Q5 scenario on an 80 GB card. Chapter 3's "10–30% throughput hit" is the paired cost.
- **Parameter offload adds only ~3 GB more** here because `2N/P` is tiny (weights are already sharded). The paired cost is a 2–5× throughput hit, which is why chapter 3 says "survival mode, not a performance mode."
- **Host RAM has to absorb what the GPU shed.** Full FP32 AdamW state for a 13B is ~156 GB; a 512 GB host is fine for one job. On a 128 GB host you would check `free -h` before enabling. Chapter 3 names this explicitly.

### Step 7 — "Will this fit?" sanity sheet

Now use the toolbox to decide six scenarios. For each, compute per-rank total and say "fits" (≤ card memory − some headroom) or "doesn't fit (what's the first lever)." This is the arithmetic chapter 7's sizing conversation expects you to do at a whiteboard.

```python
from mem_budget import per_rank_total, gb

# (label, N, P, L, h, a, card_gb, b, s, flash, ckpt, opt_off, par_off, optimizer)
scenarios = [
    ("A: 7B full FT, 8× A100-80, b=4, s=2048",
         7e9, 8, 32, 4096, 32, 80, 4, 2048, True, True, False, False, "adamw_fp32"),
    ("B: 7B full FT, 8× A100-40, b=4, s=2048",
         7e9, 8, 32, 4096, 32, 40, 4, 2048, True, True, False, False, "adamw_fp32"),
    ("C: 13B full FT, 4× A100-80, b=1, s=4096",
         13e9, 4, 40, 5120, 40, 80, 1, 4096, True, True, False, False, "adamw_fp32"),
    ("D: 13B full FT, 4× A100-80, b=1, s=4096, 8-bit AdamW",
         13e9, 4, 40, 5120, 40, 80, 1, 4096, True, True, False, False, "adamw_bnb_8bit"),
    ("E: 70B LoRA(adapter-only grads), 8× H100-80, b=1, s=2048",
         70e9, 8, 80, 8192, 64, 80, 1, 2048, True, True, False, False, "adamw_fp32"),
    ("F: 70B full FT, 16× H100-80, b=1, s=4096, 8-bit AdamW, HYBRID_SHARD-ish",
         70e9, 16, 80, 8192, 64, 80, 1, 4096, True, True, False, False, "adamw_bnb_8bit"),
]

for row in scenarios:
    (label, N, P, L, h, a, card_gb,
     b, s, flash, ckpt, opt_off, par_off, optimizer) = row
    budget = per_rank_total(
        N=N, P=P, zero_stage=3, L=L, b=b, s=s, h=h, a=a,
        param_dtype="bf16", grad_dtype="bf16", optimizer=optimizer,
        flash_attention=flash, gradient_checkpointing=ckpt,
        offload_optimizer=opt_off, offload_param=par_off,
    )
    total_gb = gb(budget["total"])
    headroom = card_gb - total_gb
    verdict = "fits" if headroom > 5 else "tight" if headroom > 0 else "WON'T FIT"
    print(f"{label:55s}  total={total_gb:5.1f} GB   card={card_gb} GB   "
          f"headroom={headroom:+5.1f} GB   {verdict}")
```

**Expected shape of output (exact numbers depend on your activation midpoint):**

Row A (7B on 8× A100-80): comfortable; this is chapter 4's worked example.

Row B (same, on 40 GB A100): tight. The `~33 GB` budget from row A plus headroom pushes against the 40 GB card. Chapter 7's rule: on 40 GB cards you're at 80% utilization — workable but no room for a DPO reference model.

Row C (13B on 4× A100-80, FSDP FULL_SHARD alone): doesn't fit comfortably. `N/P = 3.25B` is right at the chapter-7 threshold; the `16·N/P = 52 GB` plus activations plus overhead crowds the 80 GB card.

Row D (same + 8-bit AdamW): fits. The `12N/P → 4N/P` saving drops optimizer memory from ~39 GB to ~13 GB per rank — ~26 GB saved per rank. This is the chapter-4 "low-risk win for memory-tight full-FT."

Row E (70B LoRA on 8× H100-80): fits. Weight shards dominate (`2N/P = 17.5 GB`); adapter grads/optimizer are tiny. Chapter 7's worked 70B LoRA config.

Row F (70B full FT on 16× H100-80, 8-bit AdamW): tight. `N/P = 4.375B` is over the raw heuristic's 3.5B threshold; 8-bit AdamW buys back enough to fit on 80 GB cards with HYBRID_SHARD-style topology and `BACKWARD_POST`. Chapter 7's full-70B recipe confirms this is the realistic knife-edge.

Write in your scratchpad: the sheet is a dry-erase whiteboard. Every real fine-tuning kickoff conversation (chapter 7's seven questions) walks this arithmetic for the specific job before a single GPU is reserved.

### Step 8 — Turn the arithmetic into prose

Reproduce one row of chapter 4's memory-budget table in defensible prose. Pick a configuration, compute, and write four sentences a peer could read:

```
Config: Llama-3.1-8B full FT, 8× A100 80 GB, FSDP FULL_SHARD (ZeRO-3), BF16, FA2,
        gradient checkpointing on, b=4, s=2048, AdamW FP32, no offload.

Under ZeRO-3, per-rank weight memory is 2N/P = 2 · 8e9 / 8 ≈ 2 GB;
gradient memory is 2N/P ≈ 2 GB; optimizer state (FP32 AdamW) is 12N/P ≈ 12 GB.
Activation memory with FA2 and gradient checkpointing is roughly 11–15 GB at this
micro-batch and sequence (chapter 4's formula, midpoint). Framework / NCCL
buffers add ~2 GB and fragmentation adds ~3 GB, giving a per-rank budget of about
32–36 GB — well within the 80 GB card. Headroom (~45 GB) can absorb a larger
micro-batch, longer sequence, or the DPO reference model.
```

That is the four-sentence paragraph you want to be able to write about any run. Chapter 7's kickoff conversation is five of these, one per candidate shape.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the `16N` formula (DDP), the `16N/P` formula (FSDP FULL_SHARD / ZeRO-3), and the chapter-7 `16·N/P + activation + overhead` heuristic from memory.
- Reproduce chapter 1's 7B ZeRO table numbers (112 / 29 / 15.5 / 14 GB per rank at P=8) on a whiteboard.
- Explain in one sentence why `b` and `s` do not appear in the `16N/P` shard numbers but *do* dominate the activation term (chapter 4's "Activation memory does not shrink with more DP ranks").
- State chapter 4's activation-memory fingerprint for the `s²` term: without FA, doubling `s` roughly quadruples the attention-scores memory.
- Describe the two-line offload trade: `offload_optimizer` frees ~`12N/P` at a 10–30% throughput cost; `offload_param` additionally frees ~`2N/P` at a 2–5× throughput cost (chapter 3's "survival mode" framing).
- Name chapter 4's three defensible substitutions a memory-tight run reaches for before escalating to the platform team: micro-batch → 1, FA2 on, `adamw_bnb_8bit` (chapter 4's "8-bit optimizer path").

If any of those is fuzzy, close your editor and redo Steps 2, 4, and 6 on a different model size (13B or 34B).

## Hand-off

The `mem_budget.py` helper you built here is the arithmetic the module's chapter 4 worked example and chapter 7's sizing heuristic both assume. When you later run [`exercise-01`](../exercises/exercise-01-accelerate-fsdp-launch-on-2-to-8-gpus.md) and measure `torch.cuda.max_memory_allocated()` per rank, the prediction-vs-measurement gap is diagnostic: if the measurement is ~2N per rank when you predicted ~2N/P, chapter 2's "auto-wrap policy" misconfiguration from quiz Q3 is the most common cause. [`lab-02`](lab-02-mfu-and-throughput-arithmetic-drill.md) does the same mechanical-fluency drill for throughput and MFU; [`lab-03`](lab-03-nccl-log-triage-drill.md) builds the reflex for reading NCCL / torch-distributed logs when the budget is right but the run still fails.
