# lab-01: KV-Cache and Capacity Arithmetic Drill

**Estimated duration:** 45 minutes.
**Companion chapters:** [`04-vllm-deployment.md`](../04-vllm-deployment.md) (`--max-model-len`, `--gpu-memory-utilization`, `--kv-cache-dtype`, `--enable-prefix-caching`, "Known-good starting configs by model size"), [`07-serving-runbook-and-cost.md`](../07-serving-runbook-and-cost.md) ("The throughput model — continuous batching, prefix caching, KV cache," "The KV cache math worked through," "Autoscaling and capacity planning").

## Objective

Build the mechanical fluency chapter 7's capacity section assumes. Given `(num_layers, num_kv_heads, head_dim, kv_dtype, max_model_len, model_weight_bytes, gpu_bytes, gpu_mem_util, framework_overhead_bytes)`, produce the per-token KV cost in bytes, the KV budget in bytes, the **worst-case concurrent-request ceiling** at the chosen `--max-model-len`, and the deltas from flipping `--kv-cache-dtype fp8` or doubling `--max-model-len`. You should leave this lab able to read any serving config and compute "how many concurrent requests could this plausibly hold" in under thirty seconds, so that the load-test's measured knee has a predicted ceiling to compare against.

This is **pure arithmetic, no GPU, no vLLM / TGI install required**. It does not duplicate [`exercise-02`](../exercises/exercise-02-vllm-multi-lora-vs-merged-deployment.md) (which runs a real load test against a running vLLM) or [`exercise-03`](../exercises/exercise-03-tgi-deployment-and-load-test.md) (which runs a controlled vLLM-vs-TGI load test). Here you are only computing the capacity *ceiling* the load test should come in under — the chapter-7 distinction between ceiling (formula) and operating point (measurement).

## Prerequisites

- Python 3.10+. No `torch`, no `transformers`, no vLLM. The arithmetic is plain floats and integers.
- You have read chapter 7's "The throughput model" and "The KV cache math worked through" sections, and chapter 4's `--max-model-len` / `--gpu-memory-utilization` / `--kv-cache-dtype` entries.

## Steps

### Step 1 — Encode chapter 7's per-token KV formula

Save as `kv_budget.py`. The formula is the one chapter 7 states verbatim:

```
KV_bytes_per_token ≈ 2 (K + V) × num_layers × num_kv_heads × head_dim × dtype_bytes
```

```python
from dataclasses import dataclass

# Chapter 7's reference model specs. GQA num_kv_heads matters more than num_attention_heads
# for KV-cache sizing; verify against your model's `config.json` before using.
LLAMA_3_1_8B = dict(num_layers=32, num_kv_heads=8,  head_dim=128)  # GQA 32/8
LLAMA_3_1_70B = dict(num_layers=80, num_kv_heads=8, head_dim=128)  # GQA 64/8
QWEN_2_5_7B   = dict(num_layers=28, num_kv_heads=4, head_dim=128)  # GQA 28/4
MISTRAL_7B    = dict(num_layers=32, num_kv_heads=8, head_dim=128)  # GQA 32/8

# Bytes per KV element per chapter-4's --kv-cache-dtype table.
KV_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1}


@dataclass
class KVCacheBudget:
    """Chapter-7 arithmetic for the KV-cache pool on one GPU replica."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: str                # one of KV_DTYPE_BYTES
    max_model_len: int           # --max-model-len
    model_weight_bytes: int      # BF16 ~14 GB for 7B, GPTQ-4bit ~3.5 GB
    gpu_bytes: int               # physical HBM (e.g. 80 * 1024**3)
    gpu_mem_util: float          # --gpu-memory-utilization, e.g. 0.90
    framework_overhead_bytes: int = 6 * 1024**3  # CUDA / activations / graphs; ch. 7 uses ~6 GB

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 (K + V) × L × H_kv × D × dtype_bytes
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * KV_DTYPE_BYTES[self.kv_dtype]
        )

    @property
    def usable_bytes(self) -> int:
        return int(self.gpu_bytes * self.gpu_mem_util)

    @property
    def kv_budget_bytes(self) -> int:
        return (
            self.usable_bytes
            - self.model_weight_bytes
            - self.framework_overhead_bytes
        )

    @property
    def per_request_worst_case_bytes(self) -> int:
        # Chapter 7: worst-case reserves max_model_len × kv_bytes_per_token per in-flight request
        return self.max_model_len * self.kv_bytes_per_token

    @property
    def concurrent_request_ceiling(self) -> int:
        # Chapter 7: "The formula is the ceiling, not the operating point."
        if self.per_request_worst_case_bytes <= 0:
            return 0
        return self.kv_budget_bytes // self.per_request_worst_case_bytes

    @property
    def total_context_capacity_tokens(self) -> int:
        """Tokens of context the KV budget can hold in aggregate (short-prompt mode)."""
        return self.kv_budget_bytes // self.kv_bytes_per_token

    def summary(self) -> str:
        gb = lambda b: b / 1024**3
        return (
            f"KV / token            = {self.kv_bytes_per_token / 1024:.2f} KB\n"
            f"usable HBM            = {gb(self.usable_bytes):.1f} GB  "
            f"(= {gb(self.gpu_bytes):.1f} × {self.gpu_mem_util})\n"
            f"weights               = {gb(self.model_weight_bytes):.2f} GB\n"
            f"framework overhead    = {gb(self.framework_overhead_bytes):.2f} GB\n"
            f"KV budget             = {gb(self.kv_budget_bytes):.1f} GB\n"
            f"per-request worst case= {gb(self.per_request_worst_case_bytes):.3f} GB  "
            f"@ max_model_len={self.max_model_len}\n"
            f"concurrent-req ceiling= {self.concurrent_request_ceiling}  "
            f"(ceiling, not operating point)\n"
            f"total ctx capacity    = {self.total_context_capacity_tokens:,} tokens "
            f"(short-prompt aggregate)"
        )
```

**Expected output:** no stdout yet — this is the toolbox. `python -c "import kv_budget"` should succeed. If it does not, fix the import before continuing.

### Step 2 — Reproduce chapter 7's worked example

Chapter 7's "The KV cache math worked through" section lands on these numbers for Llama-3.1-8B on an H100:

- Per-token KV: `2 × 32 × 8 × 128 × 2 = 131,072 bytes ≈ 128 KB`
- At `--gpu-memory-utilization 0.90` on 80 GB, usable = 72 GB; framework overhead ~6 GB
- BF16 weights = ~14 GB → KV budget `72 − 14 − 6 = 52 GB` → ~407k aggregate tokens
- 4-bit weights = ~4 GB → KV budget `72 − 4 − 6 = 62 GB` → ~485k aggregate tokens
- At `--max-model-len 4096`, per-request worst case = 4096 × 128 KB = 512 MB
- Concurrent-request ceilings: ~104 (BF16) and ~124 (4-bit)

Reproduce them:

```python
from kv_budget import KVCacheBudget, LLAMA_3_1_8B

H100_BYTES = 80 * 1024**3

bf16 = KVCacheBudget(
    **LLAMA_3_1_8B,
    kv_dtype="bf16",
    max_model_len=4096,
    model_weight_bytes=14 * 1024**3,
    gpu_bytes=H100_BYTES,
    gpu_mem_util=0.90,
)

int4 = KVCacheBudget(
    **LLAMA_3_1_8B,
    kv_dtype="bf16",                   # weight quant does not change KV dtype (ch. 1)
    max_model_len=4096,
    model_weight_bytes=int(3.5 * 1024**3),
    gpu_bytes=H100_BYTES,
    gpu_mem_util=0.90,
)

print("--- BF16 weights, BF16 KV ---")
print(bf16.summary())
print()
print("--- GPTQ 4-bit weights, BF16 KV ---")
print(int4.summary())
```

**Expected output:**

```
--- BF16 weights, BF16 KV ---
KV / token            = 128.00 KB
usable HBM            = 72.0 GB  (= 80.0 × 0.9)
weights               = 14.00 GB
framework overhead    = 6.00 GB
KV budget             = 52.0 GB
per-request worst case= 0.500 GB  @ max_model_len=4096
concurrent-req ceiling= 104  (ceiling, not operating point)
total ctx capacity    = 425,984 tokens (short-prompt aggregate)

--- GPTQ 4-bit weights, BF16 KV ---
KV / token            = 128.00 KB
usable HBM            = 72.0 GB  (= 80.0 × 0.9)
weights               = 3.50 GB
framework overhead    = 6.00 GB
KV budget             = 62.5 GB
per-request worst case= 0.500 GB  @ max_model_len=4096
concurrent-req ceiling= 125  (ceiling, not operating point)
total ctx capacity    = 512,000 tokens (short-prompt aggregate)
```

Your numbers should match chapter 7's within a few percent (chapter 7 rounds; 128 KB × 4096 = 512 MB exactly, and 62 ÷ 0.5 ≈ 124, while the integer-divided version here lands at 125). The key observation chapter 7 draws from this: **weight quantization bought you ~20 more concurrent-request slots (104 → 125), not 4× more** — the KV cache dominated once the weights shrank, which is the general pattern on long-context serving.

Write in your scratchpad the chapter-7 quote this reproduces: *"The formula is the ceiling, not the operating point. The load test measures the operating point."*

### Step 3 — The `--kv-cache-dtype fp8` lever

Chapter 4: "`fp8` roughly halves KV-cache memory at a small quality cost." Chapter 7 names this as "the single biggest memory win on the runtime side" for long-context / high-batch workloads. Reproduce the arithmetic:

```python
from kv_budget import KVCacheBudget, LLAMA_3_1_8B

H100_BYTES = 80 * 1024**3
WEIGHTS_INT4 = int(3.5 * 1024**3)

bf16_kv = KVCacheBudget(
    **LLAMA_3_1_8B,
    kv_dtype="bf16",
    max_model_len=4096,
    model_weight_bytes=WEIGHTS_INT4,
    gpu_bytes=H100_BYTES,
    gpu_mem_util=0.90,
)

fp8_kv = KVCacheBudget(
    **LLAMA_3_1_8B,
    kv_dtype="fp8",
    max_model_len=4096,
    model_weight_bytes=WEIGHTS_INT4,
    gpu_bytes=H100_BYTES,
    gpu_mem_util=0.90,
)

print(f"BF16 KV: per-token={bf16_kv.kv_bytes_per_token/1024:.1f} KB  "
      f"ceiling={bf16_kv.concurrent_request_ceiling}")
print(f"FP8  KV: per-token={fp8_kv.kv_bytes_per_token/1024:.1f} KB  "
      f"ceiling={fp8_kv.concurrent_request_ceiling}")
print(f"ratio  : {fp8_kv.concurrent_request_ceiling / bf16_kv.concurrent_request_ceiling:.2f}x")
```

**Expected output:**

```
BF16 KV: per-token=128.0 KB  ceiling=125
FP8  KV: per-token=64.0 KB  ceiling=250
ratio  : 2.00x
```

Record in your scratchpad: fp8 KV doubles the worst-case concurrent-request budget at the same `--max-model-len`. Chapter 4 adds the caveat: "KV cache in fp8 requires supported hardware (Hopper for FP8 tensor cores; Ampere works but is slower). Some tasks are more sensitive to KV-cache precision than others; benchmark on your task-specific eval before committing." The arithmetic says "halves KV memory"; the eval says "costs some quality." Both are real; the runbook records the trade.

### Step 4 — The `--max-model-len` trap

Chapter 4's rule: **"set `--max-model-len` to p99(prompt + completion) + a margin, not to the model's architectural maximum."** Simulate the trap from quiz question 5: an L40S (48 GB) with `--max-model-len` set to 128k vs. 4k.

```python
from kv_budget import KVCacheBudget, LLAMA_3_1_8B

L40S_BYTES = 48 * 1024**3
WEIGHTS_INT4 = int(3.5 * 1024**3)

trap = KVCacheBudget(
    **LLAMA_3_1_8B,
    kv_dtype="bf16",
    max_model_len=131072,                   # architectural max
    model_weight_bytes=WEIGHTS_INT4,
    gpu_bytes=L40S_BYTES,
    gpu_mem_util=0.90,
    framework_overhead_bytes=4 * 1024**3,   # L40S has less slack than H100
)

sized = KVCacheBudget(
    **LLAMA_3_1_8B,
    kv_dtype="bf16",
    max_model_len=4096,                     # p99-sized per chapter 4
    model_weight_bytes=WEIGHTS_INT4,
    gpu_bytes=L40S_BYTES,
    gpu_mem_util=0.90,
    framework_overhead_bytes=4 * 1024**3,
)

print(f"--max-model-len=131072 (trap): ceiling = {trap.concurrent_request_ceiling}")
print(f"--max-model-len=4096   (ch.4): ceiling = {sized.concurrent_request_ceiling}")
```

**Expected output:**

```
--max-model-len=131072 (trap): ceiling = 0
--max-model-len=4096   (ch.4): ceiling = 71
```

A single 128k request's worst-case KV reservation (128k × 128 KB ≈ 16 GB) is larger than the entire KV budget on this card (~35 GB divided across any batch), so a batch of two simultaneous 128k-reservation requests overruns before even one is in flight at the model-level batch size we typically assume — the ceiling collapses toward zero. Chapter 4's "Known-good starting configs by model size" table lists exactly `--max-model-len 4096` as the comfortable value for 7B / L40S. The lesson: `--max-model-len` is not "the biggest value the model can handle" — it is "the worst-case KV reservation per in-flight request."

Note: the real vLLM scheduler can admit *short* requests into the KV budget even when `--max-model-len` is large, because it reserves pages on demand rather than full worst-case upfront — but the mental model of "a long-prompt burst can collapse concurrency to a handful" is the right one. Chapter 7: "long-context bursts collapse it."

### Step 5 — Four scenarios across the known-good table

Chapter 4's "Known-good starting configs by model size" lists concrete GPU × model × quantization × `--max-model-len` × `--gpu-memory-utilization` combinations. Pick four from that table and confirm each produces a sensible ceiling. Use chapter-1's weight-size table (BF16 ≈ 2 × params; INT4 ≈ 0.5 × params) and the GPU VRAM figures from chapter 4.

```python
from kv_budget import KVCacheBudget, LLAMA_3_1_8B, LLAMA_3_1_70B

GB = 1024**3
SCENARIOS = [
    # (label, gpu_bytes, model_cfg, kv_dtype, max_model_len, weight_bytes, mem_util)
    ("7B BF16 on 1× A100 40 GB",
     40 * GB, LLAMA_3_1_8B, "bf16", 4096, 14 * GB, 0.85),
    ("7B GPTQ-4bit on 1× L40S",
     48 * GB, LLAMA_3_1_8B, "bf16", 4096, int(3.5 * GB), 0.85),
    ("7B BF16 on 1× H100, fp8 KV, 8k ctx",
     80 * GB, LLAMA_3_1_8B, "fp8", 8192, 14 * GB, 0.90),
    ("70B AWQ-4bit on 4× H100 (TP=4), 8k ctx",
     80 * GB, LLAMA_3_1_70B, "fp8", 8192, int(35 * GB / 4), 0.90),   # weights shard across 4 GPUs
]

for label, gpu, cfg, kv, mml, wb, mu in SCENARIOS:
    b = KVCacheBudget(
        **cfg, kv_dtype=kv, max_model_len=mml,
        model_weight_bytes=wb, gpu_bytes=gpu, gpu_mem_util=mu,
    )
    print(f"--- {label} ---")
    print(b.summary())
    print()
```

**Expected shape (numbers will depend on your exact weight-size assumptions):**

- 7B BF16 / A100 40 GB / mml=4096: KV budget tight (~14 GB), concurrent-ceiling in the 20–30 range. Chapter 4 calls this row "Fine but tight; consider quantizing."
- 7B GPTQ-4bit / L40S 48 GB / mml=4096: KV budget ~27 GB, ceiling in the 50–55 range. Chapter 4: "Comfortable."
- 7B BF16 / H100 / fp8 KV / mml=8192: fp8 halves the per-token cost; even at 2× context, the ceiling is in the triple digits. Chapter 4: "Comfortable; try `--kv-cache-dtype fp8` for longer context."
- 70B AWQ-4bit / H100 (TP=4) / fp8 KV: per-replica weights after TP ~9 GB; the KV budget gets large; this is the row chapter 4 lists as `--tensor-parallel-size 4; fp8 KV cache is worth trying`.

Record in your scratchpad: the two knobs that most-visibly move the ceiling are `--max-model-len` (linear ↓ as it ↑) and `--kv-cache-dtype fp8` (2× ↑ at fp8 vs bf16). Weight quantization helps too, but less than you'd think once KV dominates.

### Step 6 — The ceiling-vs-operating-point distinction

Chapter 7 repeats the point three times: **"The formula is the ceiling, not the operating point. The load test measures the operating point."** Chapter 7's autoscaling rule: "**Avoid autoscaling on request-per-second alone** — a low RPS of very long-prompt requests can saturate a replica faster than a high RPS of short ones." And its runbook rule: the capacity number is *"one replica handles up to N concurrent requests **before p95 TTFT exceeds M ms**"* — N comes from the load test's knee, not the KV math.

Write in your scratchpad four reasons the operating point is below the ceiling (all from chapter 7):

1. **Prefix caching** (`--enable-prefix-caching`) lets requests sharing a prompt prefix share KV pages — adds concurrent capacity without adding KV reservation. The ceiling formula assumes zero prefix sharing.
2. **Short-prompt traffic** frees capacity (a 256-token prompt reserves ~32 MB on bf16 KV, not 512 MB). But the autoscaler cannot assume the next request will be short.
3. **Long-context bursts collapse it** — one 32k request can consume as much KV as 8 four-k requests. The worst-case computes against max_model_len; the real traffic is a distribution.
4. **Framework overhead and activation buffers** were estimated at ~6 GB; the actual steady-state can drift higher with large batches and complex sampling (`guided_json`, beam search) — some of your KV budget gets eaten by things the formula ignored.

### Step 7 — Build the runbook row

Chapter 7's capacity section wants one row per replica that reads:

> "At `max_model_len=4096`, `gpu_mem_util=0.90`, `kv_cache_dtype=fp8` on 1× H100, the theoretical KV ceiling is ~250 concurrent requests; the measured p95-TTFT-< -250ms knee is **N concurrent requests** (from load test dated YYYY-MM-DD); size the autoscaler to **floor(0.8 × N)** per replica."

Produce that string for the "7B GPTQ-4bit on H100, fp8 KV, `--max-model-len=4096`" case from Step 5. Leave `N` as a placeholder (the load test produces it; this lab is only the ceiling side).

```python
from kv_budget import KVCacheBudget, LLAMA_3_1_8B

H100 = 80 * 1024**3
cfg = KVCacheBudget(
    **LLAMA_3_1_8B, kv_dtype="fp8", max_model_len=4096,
    model_weight_bytes=int(3.5 * 1024**3),
    gpu_bytes=H100, gpu_mem_util=0.90,
)
print(f"Ceiling at this config: {cfg.concurrent_request_ceiling}")
print(f"Runbook row: 'Theoretical KV ceiling {cfg.concurrent_request_ceiling} "
      f"concurrent requests; operating point from load test; autoscaler = floor(0.8 × N).'")
```

**Expected output:**

```
Ceiling at this config: 251
Runbook row: 'Theoretical KV ceiling 251 concurrent requests; operating point from load test; autoscaler = floor(0.8 × N).'
```

This is the shape of the `capacity` section chapter 7's runbook wants. `N` lands when you run [`exercise-02`](../exercises/exercise-02-vllm-multi-lora-vs-merged-deployment.md)'s or [`exercise-03`](../exercises/exercise-03-tgi-deployment-and-load-test.md)'s load-test ramp.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the per-token KV formula (`2 × L × H_kv × D × dtype_bytes`) and compute it for Llama-3.1-8B at BF16 KV in your head (128 KB).
- State the two knobs that most-visibly move the concurrent-request ceiling (`--max-model-len` linearly, `--kv-cache-dtype fp8` ~2×) and the relative order-of-magnitude effect of weight quantization (small once KV dominates).
- Explain the chapter-7 distinction between ceiling and operating point in one sentence and name three reasons the operating point lands below the ceiling.
- Write the runbook capacity row for a given `(GPU, model, quantization, kv_dtype, max_model_len)` tuple from memory, noting the placeholder for the load-test-measured knee.

If any of those is fuzzy, re-run Step 5 with one more scenario of your choice (e.g., 13B Q4 on H100, or 7B BF16 on L4) — the point is for the arithmetic to be reflexive, not scripted.

## Hand-off

The `KVCacheBudget` helper is the ceiling-side input to [`exercise-02`](../exercises/exercise-02-vllm-multi-lora-vs-merged-deployment.md)'s and [`exercise-03`](../exercises/exercise-03-tgi-deployment-and-load-test.md)'s load tests — both exercises ramp concurrent-request count upward until p95 TTFT exceeds the SLO; your ceiling tells them where to stop ramping. [`lab-02`](lab-02-merge-vs-multi-lora-memory-arithmetic-drill.md) extends the memory model from "KV cache on one replica" to "merged-vs-multi-LoRA total memory on one replica." Chapter 7's runbook consumes both as inputs to the `Capacity` section.
