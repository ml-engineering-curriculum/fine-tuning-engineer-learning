# lab-02: Merge vs. Multi-LoRA Memory Arithmetic Drill

**Estimated duration:** 40 minutes.
**Companion chapters:** [`03-merge-vs-multi-lora-serving.md`](../03-merge-vs-multi-lora-serving.md) ("The four scenarios that decide the answer," "The memory model," "The latency model," "When merging is the right call at serving time," "When multi-LoRA is the right call," "Base-revision safety"), with cross-references to [`04-vllm-deployment.md`](../04-vllm-deployment.md) ("Multi-LoRA with vLLM") and [`01-quantization-landscape.md`](../01-quantization-landscape.md) (weight-size table).

## Objective

Build the mechanical fluency chapter 3's serving decision assumes. Given `(base_size, quantization, adapter_rank, adapter_dtype, target_modules, num_adapters)`, produce the **merged path** total VRAM (N × quantized base) and the **multi-LoRA path** total VRAM (one quantized base + N adapters), compute the per-N break-even threshold, and run the four chapter-3 decision-table scenarios. You should leave this lab able to read a product requirement ("serve K per-tenant adapters on one GPU") and answer "merge or multi-LoRA?" in under a minute, with the memory math backing the answer.

This is **pure arithmetic, no GPU, no vLLM / `peft` install required**. It does not duplicate [`exercise-02`](../exercises/exercise-02-vllm-multi-lora-vs-merged-deployment.md), which stands up two real vLLM deployments and load-tests them — this lab is the planning-side input that tells you which configurations are even worth testing, and which are physically impossible on your hardware.

## Prerequisites

- Python 3.10+. No `torch`, `transformers`, or `peft` required. The arithmetic is plain integers.
- You have read chapter 3 (especially "The memory model" and "The four scenarios that decide the answer") and have skimmed chapter 4's "Multi-LoRA with vLLM" so the engine-arg names (`--max-loras`, `--max-lora-rank`, `--max-cpu-loras`, `--lora-modules`) are familiar.
- Recommended: [`lab-01`](lab-01-kv-cache-and-capacity-arithmetic-drill.md), so you can subtract KV + framework overhead from usable VRAM to get a `weights-only` budget.

## Steps

### Step 1 — Encode chapter 3's two memory formulas

Save as `serving_memory.py`. Chapter 3 states two formulas:

- Merged path (per adapter you serve): one **full quantized base** per tenant.
- Multi-LoRA path: **one quantized base + N adapters**, each adapter `≈ 2 · r · (d_in + d_out) · num_target_layers · dtype_bytes`.

```python
from dataclasses import dataclass

# Chapter-1 weight-size table + chapter-3 formula reference inputs.
# All sizes in bytes.
GB = 1024**3

# Base-weight bytes by quantization, from chapter 1's weight-size table. These are
# approximate — exact value depends on packed-tensor layout, scales, zero-points.
WEIGHT_BYTES_PER_PARAM = {
    "bf16":   2.0,
    "fp16":   2.0,
    "fp8":    1.0,
    "int8":   1.0,   # LLM.int8() or SmoothQuant W8A8
    "gptq-4bit": 0.5 + 0.03,   # 4-bit weights + ~1-byte-per-128 group scale
    "awq-4bit":  0.5 + 0.03,
    "nf4":       0.5 + 0.03,
    "gguf-q4_k_m": 0.6,        # ~4.8 bits per weight per chapter-6 ladder
    "gguf-q5_k_m": 0.69,       # ~5.5 bits
    "gguf-q8_0":   1.06,       # ~8.5 bits
}

# Reference LLaMA-family linear shapes (same table as mod-104 lab-01).
# Values are (d_out, d_in) per linear.
LLAMA3_8B_SHAPES = {
    "q_proj":    (4096, 4096),
    "k_proj":    (1024, 4096),
    "v_proj":    (1024, 4096),
    "o_proj":    (4096, 4096),
    "gate_proj": (14336, 4096),
    "up_proj":   (14336, 4096),
    "down_proj": (4096, 14336),
}
LLAMA3_8B_LAYERS = 32
LLAMA3_8B_PARAMS = 8_030_000_000


@dataclass
class ServingMemory:
    """Chapter-3 arithmetic for merged vs. multi-LoRA deployments."""

    base_params: int                  # e.g. 8.03e9
    quantization: str                 # key of WEIGHT_BYTES_PER_PARAM
    adapter_rank: int                 # LoRA r
    adapter_dtype_bytes: int          # 2 for BF16, 1 for fp8 adapters
    shapes: dict                      # {linear_name: (d_out, d_in)}
    target_modules: list              # subset of shapes.keys()
    num_layers: int
    num_adapters: int

    @property
    def base_weight_bytes(self) -> int:
        return int(self.base_params * WEIGHT_BYTES_PER_PARAM[self.quantization])

    @property
    def adapter_bytes(self) -> int:
        """Chapter 3: M_adapter ≈ 2 · r · (d_in + d_out) · num_target_layers · dtype_bytes
        (the 2× is for A and B matrices). Sum across all target modules."""
        per_layer = sum(
            self.adapter_rank * (d_in + d_out)        # A: r × d_in; B: d_out × r
            for name, (d_out, d_in) in self.shapes.items()
            if name in self.target_modules
        )
        return per_layer * self.num_layers * self.adapter_dtype_bytes

    @property
    def merged_total_bytes(self) -> int:
        """Serving N merged tenants = N × full quantized base."""
        return self.num_adapters * self.base_weight_bytes

    @property
    def multi_lora_total_bytes(self) -> int:
        """Serving N tenants = 1 quantized base + N adapters."""
        return self.base_weight_bytes + self.num_adapters * self.adapter_bytes

    @property
    def savings_bytes(self) -> int:
        return self.merged_total_bytes - self.multi_lora_total_bytes

    def summary(self) -> str:
        gb = lambda b: b / GB
        mb = lambda b: b / (1024**2)
        return (
            f"base ({self.quantization})  = {gb(self.base_weight_bytes):.2f} GB\n"
            f"adapter (r={self.adapter_rank})  = {mb(self.adapter_bytes):.2f} MB\n"
            f"N = {self.num_adapters}\n"
            f"merged path total   = {gb(self.merged_total_bytes):.2f} GB  "
            f"(N × base)\n"
            f"multi-LoRA total    = {gb(self.multi_lora_total_bytes):.2f} GB  "
            f"(base + N × adapter)\n"
            f"saved by multi-LoRA = {gb(self.savings_bytes):.2f} GB"
        )
```

**Expected output:** no stdout — this is the toolbox. If `python -c "import serving_memory"` runs cleanly, continue.

### Step 2 — Reproduce chapter 3's "80–100 MB per adapter" claim

Chapter 3: "For a 7B, LoRA rank 16, all-linear target modules, BF16 adapter dtype: ~80–100 MB per adapter."

```python
from serving_memory import ServingMemory, LLAMA3_8B_SHAPES, LLAMA3_8B_LAYERS, LLAMA3_8B_PARAMS

all_linear = ["q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"]

s = ServingMemory(
    base_params=LLAMA3_8B_PARAMS,
    quantization="gptq-4bit",
    adapter_rank=16,
    adapter_dtype_bytes=2,              # BF16
    shapes=LLAMA3_8B_SHAPES,
    target_modules=all_linear,
    num_layers=LLAMA3_8B_LAYERS,
    num_adapters=1,                     # single-adapter baseline
)
print(s.summary())
```

**Expected output (approximately — scales with GQA vs MHA k/v shapes):**

```
base (gptq-4bit)  = 3.96 GB
adapter (r=16)  = 73.00 MB
N = 1
merged path total   = 3.96 GB  (N × base)
multi-LoRA total    = 4.03 GB  (base + N × adapter)
saved by multi-LoRA = 0.00 GB
```

Numbers in the ~70–100 MB/adapter range are inside the chapter-3 band. If yours is >> 100 MB, you probably summed BF16 shapes without the GQA k/v reduction (chapter 1's per-token KV math; Llama-3.1 uses `num_kv_heads=8`, so k_proj / v_proj are `(1024, 4096)`, not `(4096, 4096)` — the shape dict above encodes that). The chapter-3 claim assumes a modern GQA base.

At N=1 the two paths are nearly identical; the multi-LoRA path adds ~70 MB of overhead for nothing. This is chapter 3's scenario A ("Single-tenant, one adapter, high QPS") where the chapter picks **merge**.

### Step 3 — Sweep N and find the break-even

Rerun across `N ∈ {1, 2, 3, 4, 5, 10, 20, 50}` and print each row. Where does the merged-path total first exceed the multi-LoRA total by a meaningful (>10%) margin? Where does it exceed the L40S 48 GB VRAM?

```python
from serving_memory import ServingMemory, LLAMA3_8B_SHAPES, LLAMA3_8B_LAYERS, LLAMA3_8B_PARAMS, GB

all_linear = ["q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"]
L40S = 48 * GB

print(f"{'N':>3} | {'merged GB':>10} | {'multi GB':>10} | {'saved GB':>10} | "
      f"{'merged fits L40S?':>18} | {'multi fits L40S?':>17}")
for n in [1, 2, 3, 4, 5, 10, 20, 50]:
    s = ServingMemory(
        base_params=LLAMA3_8B_PARAMS,
        quantization="gptq-4bit",
        adapter_rank=16,
        adapter_dtype_bytes=2,
        shapes=LLAMA3_8B_SHAPES,
        target_modules=all_linear,
        num_layers=LLAMA3_8B_LAYERS,
        num_adapters=n,
    )
    print(f"{n:>3} | {s.merged_total_bytes/GB:>10.2f} | {s.multi_lora_total_bytes/GB:>10.2f} | "
          f"{s.savings_bytes/GB:>10.2f} | "
          f"{'yes' if s.merged_total_bytes < L40S else 'NO':>18} | "
          f"{'yes' if s.multi_lora_total_bytes < L40S else 'NO':>17}")
```

**Expected output (approximate):**

```
  N |  merged GB |   multi GB |   saved GB |  merged fits L40S? |  multi fits L40S?
  1 |       3.96 |       4.03 |      -0.07 |                yes |               yes
  2 |       7.93 |       4.10 |       3.83 |                yes |               yes
  3 |      11.89 |       4.17 |       7.72 |                yes |               yes
  4 |      15.85 |       4.25 |      11.61 |                yes |               yes
  5 |      19.81 |       4.32 |      15.50 |                yes |               yes
 10 |      39.63 |       4.68 |      34.95 |                yes |               yes
 20 |      79.26 |       5.42 |      73.84 |                 NO |               yes
 50 |     198.14 |       7.61 |     190.53 |                 NO |               yes
```

Write in your scratchpad:

- The merged path grows **linearly in N**; the multi-LoRA path grows almost not at all (adapters are ~70 MB each, base is ~4 GB).
- At N=2, the saving is already ~50% of a base — the chapter-3 break-even threshold ("Multi-LoRA for N > ~3 adapters").
- At N ≈ 12, the merged path stops fitting on an L40S; multi-LoRA fits all 50 tenants on the same card.

This is chapter 3's scenarios C and D ("Multi-tenant, N adapters stable, adapters per tenant" and "Rapidly-added adapters") where the chapter picks **multi-LoRA**.

### Step 4 — The fifteen-tenant L40S decision

Concrete scenario from quiz question 3 (slightly rescaled): you need seven per-tenant adapters on one H100 (80 GB). Compute both paths and the chapter-3 decision.

```python
from serving_memory import ServingMemory, LLAMA3_8B_SHAPES, LLAMA3_8B_LAYERS, LLAMA3_8B_PARAMS, GB

all_linear = ["q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"]

H100 = 80 * GB

for n in [7, 15, 50]:
    s = ServingMemory(
        base_params=LLAMA3_8B_PARAMS,
        quantization="gptq-4bit",
        adapter_rank=16,
        adapter_dtype_bytes=2,
        shapes=LLAMA3_8B_SHAPES,
        target_modules=all_linear,
        num_layers=LLAMA3_8B_LAYERS,
        num_adapters=n,
    )
    # Leave 20 GB for KV + framework overhead per lab-01's math on an H100.
    serving_budget = 60 * GB
    print(f"N={n:>2}  merged {s.merged_total_bytes/GB:>5.2f} GB  "
          f"multi {s.multi_lora_total_bytes/GB:>5.2f} GB  "
          f"| merged fits (budget {serving_budget/GB:.0f} GB)? "
          f"{'yes' if s.merged_total_bytes < serving_budget else 'NO'}  "
          f"| multi fits? "
          f"{'yes' if s.multi_lora_total_bytes < serving_budget else 'NO'}")
```

**Expected output (approximate):**

```
N= 7  merged 27.74 GB  multi  4.48 GB  | merged fits (budget 60 GB)? yes  | multi fits? yes
N=15  merged 59.45 GB  multi  5.06 GB  | merged fits (budget 60 GB)? yes  | multi fits? yes
N=50  merged 198.14 GB  multi  7.61 GB  | merged fits (budget 60 GB)? NO   | multi fits? yes
```

Write in your scratchpad the chapter-3 decision for each:

- **N=7:** both fit; multi-LoRA wins on "churning tenants" (scenario D) if new tenants arrive, otherwise on operational simplicity (adapters hot-swap at runtime via `POST /v1/load_lora_adapter`). Chapter 3's decision table lands on multi-LoRA for N > 3.
- **N=15:** merged barely fits the serving budget with no KV headroom; multi-LoRA fits comfortably. Clear multi-LoRA.
- **N=50:** merged is impossible on one H100; multi-LoRA solves it with room to spare.

Note the chapter-3 caveat — multi-LoRA over quantized bases is version-and-runtime-dependent: "LoRA-over-quantized-base support in vLLM and TGI changes rapidly. The exercise for this module includes a smoke-test step that verifies current-version behavior for the reader's chosen (base, quantization, adapter) tuple before designing around it." The arithmetic says multi-LoRA fits; the smoke test says whether your version actually supports the combination. Both are preconditions.

### Step 5 — The vLLM multi-LoRA engine args that follow from this

Given the N=15 plan above, write out the `vllm serve` command. Chapter 4's multi-LoRA section lists the four relevant flags.

**Expected scratchpad answer** (replace paths with your adapter directory):

```bash
vllm serve meta-llama/Llama-3.1-8B \
  --dtype bfloat16 \
  --quantization gptq \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --enable-lora \
  --max-loras 8 \
  --max-lora-rank 16 \
  --max-cpu-loras 32 \
  --lora-modules tenant1=/adapters/t1 tenant2=/adapters/t2 ... tenant15=/adapters/t15
```

Chapter 4 on each flag:

- `--enable-lora` — turns on the multi-LoRA path.
- `--max-loras 8` — concurrent-adapter batch cap; set to expected concurrent-adapter fan-out, not N. Chapter 4's common default. Setting `--max-loras 15` would also work; the tradeoff is per-step batch slots.
- `--max-lora-rank 16` — hard cap on adapter rank; set to the maximum rank across adapters you plan to serve (not larger — "setting it higher than needed costs a bit of memory").
- `--max-cpu-loras 32` — CPU-side LRU cache; keep it ≥ N so no adapter gets evicted to disk under normal rotation.
- `--lora-modules name=path ...` — adapter registry at startup. Additional adapters can be registered at runtime via `POST /v1/load_lora_adapter`.

Pair with chapter 3's base-revision safety pattern: pin `revision=<hash>` on the base, and verify each adapter's `adapter_config.json` `base_model_name_or_path` matches at load.

### Step 6 — Three traps from chapter 3

For each, do one arithmetic check and write the chapter-3 mitigation.

**Trap 1 — N=2 justifies "we'll just merge both."**
A product manager says "we have exactly two personas; merge each and ship two replicas." Compute both paths for N=2 and name the chapter-3 rule.

```python
s = ServingMemory(
    base_params=LLAMA3_8B_PARAMS, quantization="gptq-4bit",
    adapter_rank=16, adapter_dtype_bytes=2,
    shapes=LLAMA3_8B_SHAPES, target_modules=all_linear,
    num_layers=LLAMA3_8B_LAYERS, num_adapters=2,
)
print(f"N=2: merged={s.merged_total_bytes/GB:.2f} GB  multi={s.multi_lora_total_bytes/GB:.2f} GB")
```

Expected: `N=2: merged=7.93 GB  multi=4.10 GB`. Chapter 3's decision table: at N=2, both answers can be defended. "Merge" wins if adapters won't churn and latency SLO is tight (scenario B). "Multi-LoRA" wins if there's any chance of N growing (scenario D) and the ~5-15% per-request overhead is acceptable. The rule is not "N>3 = multi-LoRA mechanically"; it is "the slope of N is the real decision axis." Record both answers; the PM makes the call with your numbers.

**Trap 2 — "Just merge for latency" on a quantized-INT4 base.**
Chapter 3 names a specific gotcha: "merging the LoRA into an NF4 base before quantizing" (also called out in chapter 2's failure mode #5). Write the chapter-3 / chapter-2 fix path in your scratchpad.

**Expected scratchpad answer:** You cannot cleanly merge a BF16 LoRA into an NF4 (or GPTQ / AWQ) base — the quantized base's rounded weights plus a BF16 delta gives incorrect reconstructed matmuls. Chapter 2 failure mode #5: "merged the LoRA into an NF4 base before quantizing — both operations are corrupted." Fix path: dequantize the base to BF16 (or reload from the original BF16 checkpoint), `peft.merge_and_unload()` into BF16, then quantize the merged BF16 model with GPTQ / AWQ. The order matters.

**Trap 3 — adapter-churn without pre-warming.**
Chapter 3's "cold-start model": "The first request per adapter loads that adapter into GPU (~50–500 ms for a typical 7B adapter)... For adapter churn (new tenants added continuously), pre-warming matters: at deploy time, force-load every adapter that will see traffic in the first minutes to avoid the first-request tax."

Write the chapter-3 / chapter-4 fix in your scratchpad.

**Expected scratchpad answer:** At server startup, issue one dummy `/v1/chat/completions` request per registered LoRA adapter (model name = adapter name) with `max_tokens=1`. Chapter 4 phrases this as "a five-line startup script that iterates registered adapters and issues a one-token generation to each is standard." Pre-warming trades 50–500 ms × N at boot for zero first-request cold-start on real traffic.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the merged vs. multi-LoRA memory formulas (`N × base` vs. `base + N × adapter`) and the approximate adapter size for a 7B at `r=16` all-linear (~70–100 MB).
- Compute, for a given `(quantization, N, GPU VRAM budget)`, whether the merged path fits and whether the multi-LoRA path fits.
- Name the four chapter-3 scenarios (A: single-tenant → merge; B: single-tenant tight-SLO → merge; C: multi-tenant stable → multi-LoRA; D: churning tenants → multi-LoRA + warehouse).
- Name the three traps from Step 6 and the chapter-3 mitigation for each.
- Write a vLLM multi-LoRA launch command from memory, with the four load-bearing flags (`--enable-lora`, `--max-loras`, `--max-lora-rank`, `--max-cpu-loras`) and the `--lora-modules` registry.

## Hand-off

The `ServingMemory` helper is the planning-side input to [`exercise-02`](../exercises/exercise-02-vllm-multi-lora-vs-merged-deployment.md), which stands up the two deployments and runs a shared load test — your break-even analysis tells the exercise which N values are worth comparing and whether the chosen GPU can even hold the merged path. [`lab-01`](lab-01-kv-cache-and-capacity-arithmetic-drill.md)'s KV budget combines with this lab's weights + adapters budget: usable HBM = weights (merged or base+adapters) + KV cache + framework overhead. Chapter 7's runbook `Capacity` section is where both drops in.
