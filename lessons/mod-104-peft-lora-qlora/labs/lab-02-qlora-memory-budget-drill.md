# lab-02: QLoRA Memory Budget and Multi-Adapter Serving Drill

**Estimated duration:** 45 minutes.
**Companion chapters:** [`02-qlora-and-4bit-base-weights.md`](../02-qlora-and-4bit-base-weights.md) ("The memory budget, worked out for a 7B on 24 GB"), [`03-merging-and-multi-adapter-serving.md`](../03-merging-and-multi-adapter-serving.md) ("Multi-adapter routing on one base" — memory math only).

## Objective

Build the mechanical fluency chapter 2's memory table assumes: given a `(base_params, regime, use_double_quant, paged_optimizer, grad_checkpointing, activations_gb)` tuple, reproduce the chapter-2 table's rows for full-FT, BF16 LoRA, and NF4 QLoRA on a 7B base, then plug four scenarios (7B on 24 GB, 13B on 24 GB, 7B on 80 GB, 34B on 80 GB) into the same function and decide which fit. Then use the multi-adapter formula from chapter 3 to compare "ship N merged bases" with "ship one base + N attached adapters" at serving time. You should leave this lab able to open a `BitsAndBytesConfig` + `SFTConfig` pair and know within ten seconds whether the run will fit on the card you have.

This is **scripted, pure arithmetic, no training and no GPU required.** It does not duplicate [`exercise-02`](../exercises/exercise-02-qlora-on-a-7b-base-single-gpu.md), which has you *run* QLoRA on real hardware and reconcile peak VRAM against the table; here you are only computing the budget you would commit to.

## Prerequisites

- Python 3.10+.
- No `torch`, `transformers`, `peft`, or `bitsandbytes` required for the arithmetic — this is a drill in the chapter 2 table and the chapter 3 serving-memory formula.
- You have read chapter 2, especially "The memory budget, worked out for a 7B on 24 GB," "Three techniques stacked together," and "Line-by-line, what each argument buys you"; and chapter 3's "Multi-adapter routing on one base" / "Memory math for the pattern" paragraph.

## Steps

### Step 1 — Encode chapter 2's memory table

Save as `vram_budget.py`. The four components from chapter 2's table — base weights, optimizer moments, gradients, activations — go into one dataclass, with knobs for the three QLoRA levers (`double_quant`, `paged`, `grad_checkpointing`). All numbers are **approximate**; chapter 2 is explicit that they are for order-of-magnitude reasoning.

```python
from dataclasses import dataclass

REGIMES = {"full_ft", "lora_bf16", "qlora_nf4"}


@dataclass
class VRAMBudget:
    """Chapter-2 memory table, parameterized."""

    base_params: int              # e.g. 7e9 for a 7B base
    regime: str                   # "full_ft" | "lora_bf16" | "qlora_nf4"
    trainable_params: int = 0     # LoRA / QLoRA adapter param count (0 for full FT)
    adamw_bits: int = 32          # 32 or 8 (paged_adamw_8bit)
    double_quant: bool = True     # chapter-2 "+0.37 bits/param" switch
    grad_checkpointing: bool = True
    activations_gb: float = 6.0   # chapter-2 "3–10 GB (depends on gc)"

    @property
    def base_weights_gb(self) -> float:
        if self.regime == "qlora_nf4":
            # 4 bits per weight for NF4, plus block scales.
            # Chapter 2: ~0.5 bits/weight for single-quant scales; double-quant saves ~0.37 of that.
            bits_per_weight = 4.0 + (0.5 - (0.37 if self.double_quant else 0.0))
            return self.base_params * bits_per_weight / 8 / 1e9
        else:
            # BF16 or FP16 = 2 bytes/weight.
            return self.base_params * 2 / 1e9

    @property
    def optimizer_moments_gb(self) -> float:
        # AdamW: two moments per trainable parameter.
        # 32-bit AdamW -> 8 bytes/param (4 bytes × 2 moments). 8-bit AdamW -> 2 bytes/param.
        bytes_per_param = 8 if self.adamw_bits == 32 else 2
        if self.regime == "full_ft":
            return self.base_params * bytes_per_param / 1e9
        return self.trainable_params * bytes_per_param / 1e9

    @property
    def gradients_gb(self) -> float:
        # BF16 grads, 2 bytes/param, on trainables only (or everything for full FT).
        if self.regime == "full_ft":
            return self.base_params * 2 / 1e9
        return self.trainable_params * 2 / 1e9

    @property
    def effective_activations_gb(self) -> float:
        # Chapter 2: "~30% throughput for ~50% activation memory" with grad checkpointing.
        return self.activations_gb * (0.5 if self.grad_checkpointing else 1.0)

    @property
    def total_gb(self) -> float:
        return (self.base_weights_gb
                + self.optimizer_moments_gb
                + self.gradients_gb
                + self.effective_activations_gb)

    def fits(self, gpu_gb: float, headroom_gb: float = 2.0) -> bool:
        return self.total_gb + headroom_gb <= gpu_gb

    def summary(self) -> str:
        return (
            f"regime               = {self.regime}\n"
            f"base_params          = {self.base_params / 1e9:g}B, "
            f"trainable = {self.trainable_params / 1e6:g}M\n"
            f"base_weights_gb      = {self.base_weights_gb:.2f}\n"
            f"optimizer_moments_gb = {self.optimizer_moments_gb:.2f} "
            f"(AdamW {self.adamw_bits}-bit)\n"
            f"gradients_gb         = {self.gradients_gb:.2f}\n"
            f"activations_gb       = {self.effective_activations_gb:.2f} "
            f"(gc={'on' if self.grad_checkpointing else 'off'})\n"
            f"TOTAL                = {self.total_gb:.2f} GB"
        )
```

**Expected output:** no stdout yet — this is the toolbox. If `python -c "import vram_budget"` runs cleanly, continue.

### Step 2 — Reproduce chapter 2's "7B on 24 GB" table rows

Chapter 2's table lists three rows for a 7B base: full FT (~87–94 GB), BF16 LoRA (~19–25 GB), QLoRA NF4 (~8–14 GB). Reproduce the midpoint for each, using the all-linear r=16 adapter from lab-01 (~40M trainable on a 7B — slightly smaller than 8B because of the smaller hidden). Use `activations_gb=6.0` as the midpoint between "3–10" with grad checkpointing on.

```python
from vram_budget import VRAMBudget

SEVEN_B = 7_000_000_000
ADAPTER_PARAMS = 40_000_000     # ~40M for all-linear r=16 on a 7B

full_ft = VRAMBudget(base_params=SEVEN_B, regime="full_ft",
                     trainable_params=0, adamw_bits=32,
                     activations_gb=6.0, grad_checkpointing=True)
lora    = VRAMBudget(base_params=SEVEN_B, regime="lora_bf16",
                     trainable_params=ADAPTER_PARAMS, adamw_bits=32,
                     activations_gb=6.0, grad_checkpointing=True)
qlora   = VRAMBudget(base_params=SEVEN_B, regime="qlora_nf4",
                     trainable_params=ADAPTER_PARAMS, adamw_bits=8,
                     double_quant=True,
                     activations_gb=6.0, grad_checkpointing=True)

for name, b in [("full_ft", full_ft), ("lora_bf16", lora), ("qlora_nf4", qlora)]:
    print(f"=== {name} ===")
    print(b.summary())
    print(f"fits on 24 GB (2 GB headroom)? {b.fits(24)}")
    print()
```

**Expected output (approximate):**

```
=== full_ft ===
regime               = full_ft
base_params          = 7B, trainable = 0M
base_weights_gb      = 14.00
optimizer_moments_gb = 56.00 (AdamW 32-bit)
gradients_gb         = 14.00
activations_gb       = 3.00 (gc=on)
TOTAL                = 87.00 GB
fits on 24 GB (2 GB headroom)? False

=== lora_bf16 ===
regime               = lora_bf16
base_params          = 7B, trainable = 40M
base_weights_gb      = 14.00
optimizer_moments_gb = 0.32 (AdamW 32-bit)
gradients_gb         = 0.08
activations_gb       = 3.00 (gc=on)
TOTAL                = 17.40 GB
fits on 24 GB (2 GB headroom)? True

=== qlora_nf4 ===
regime               = qlora_nf4
base_params          = 7B, trainable = 40M
base_weights_gb      = 3.61
optimizer_moments_gb = 0.08 (AdamW 8-bit)
gradients_gb         = 0.08
activations_gb       = 3.00 (gc=on)
TOTAL                = 6.77 GB
fits on 24 GB (2 GB headroom)? True
```

The three totals (87, 17, 7 GB) sit inside chapter 2's table ranges (87–94, 19–25, 8–14). The chapter's headline claim lands: the 7B full-FT path needs an 80 GB card; both LoRA and QLoRA fit a 24 GB consumer card, with QLoRA leaving ~17 GB of headroom.

If your numbers are off by more than ~10%, recheck `adamw_bits` and `double_quant`. If `base_weights_gb` for QLoRA is not in the 3.5–3.8 range, your NF4 bits-per-weight math is off.

### Step 3 — Four scripted scenarios

For each row, instantiate the appropriate `VRAMBudget` and decide (a) does it fit on the card, (b) if not, which chapter-2 lever would you reach for first.

| Scenario | base | regime | adapter params | AdamW | gc | activations | GPU |
|---|---|---|---|---|---|---|---|
| A. 7B QLoRA on 24 GB, short seq | 7B | qlora_nf4 | 40M | 8-bit | on | 4.0 | 24 GB |
| B. 13B QLoRA on 24 GB, long seq | 13B | qlora_nf4 | 70M | 8-bit | on | 9.0 | 24 GB |
| C. 7B BF16 LoRA on 40 GB | 7B | lora_bf16 | 40M | 32-bit | on | 6.0 | 40 GB |
| D. 7B full-FT on 80 GB (gc on) | 7B | full_ft | 0 | 32-bit | on | 8.0 | 80 GB |

Run all four. For A–C compute `fits(gpu_gb)` and print whether the run goes. For D, compute whether the full-FT path actually fits an 80 GB card — chapter 2 is explicit that it does *not* without some further tricks (ZeRO, offload), which is why QLoRA exists.

```python
from vram_budget import VRAMBudget

CASES = [
    dict(name="A. 7B QLoRA, 24 GB",
         base_params=7e9, regime="qlora_nf4", trainable_params=40e6,
         adamw_bits=8, double_quant=True, activations_gb=4.0, gpu_gb=24),
    dict(name="B. 13B QLoRA, 24 GB, long ctx",
         base_params=13e9, regime="qlora_nf4", trainable_params=70e6,
         adamw_bits=8, double_quant=True, activations_gb=9.0, gpu_gb=24),
    dict(name="C. 7B LoRA, 40 GB",
         base_params=7e9, regime="lora_bf16", trainable_params=40e6,
         adamw_bits=32, activations_gb=6.0, gpu_gb=40),
    dict(name="D. 7B full-FT, 80 GB",
         base_params=7e9, regime="full_ft", trainable_params=0,
         adamw_bits=32, activations_gb=8.0, gpu_gb=80),
]

for case in CASES:
    gpu = case.pop("gpu_gb"); name = case.pop("name")
    b = VRAMBudget(**{k: int(v) if k.endswith("params") else v for k, v in case.items()})
    print(f"{name}: total = {b.total_gb:.2f} GB, "
          f"fits on {gpu} GB? {b.fits(gpu)}")
```

**Expected output (approximate):**

```
A. 7B QLoRA, 24 GB: total = 5.77 GB, fits on 24 GB? True
B. 13B QLoRA, 24 GB, long ctx: total = 11.49 GB, fits on 24 GB? True
C. 7B LoRA, 40 GB: total = 17.40 GB, fits on 40 GB? True
D. 7B full-FT, 80 GB: total = 88.00 GB, fits on 80 GB? False
```

Scenario D reproduces chapter 2's motivating observation: "At BF16 with AdamW, a 7B base sits around 84 GB *before* activations. … Neither does a single A100 40 GB." A plain full-FT 7B does not fit an 80 GB card without offloading — the whole reason the PEFT family exists.

Scenario B is also worth sitting with: chapter 2's "**On a 24 GB card, QLoRA leaves you 10+ GB of headroom to use for longer contexts, larger micro-batches, or a 13B base instead of a 7B.**" Our total of ~11.5 GB on a 13B with long contexts matches the "with room to spare" framing.

### Step 4 — Spot the three flag traps

Each trap is drawn from chapter 2's line-by-line section. For each, flip one flag on the "7B QLoRA, 24 GB" base case and print what the total becomes.

```python
from vram_budget import VRAMBudget

def qlora_7b_24gb(**overrides) -> VRAMBudget:
    defaults = dict(base_params=int(7e9), regime="qlora_nf4",
                    trainable_params=int(40e6), adamw_bits=8,
                    double_quant=True, grad_checkpointing=True,
                    activations_gb=4.0)
    defaults.update(overrides)
    return VRAMBudget(**defaults)

baseline = qlora_7b_24gb()
trap1    = qlora_7b_24gb(grad_checkpointing=False)
trap2    = qlora_7b_24gb(double_quant=False)
trap3    = qlora_7b_24gb(adamw_bits=32)   # non-paged 32-bit AdamW (proxy for "no paging")

for tag, b in [("baseline", baseline),
               ("Trap 1 — gc off", trap1),
               ("Trap 2 — double_quant off", trap2),
               ("Trap 3 — AdamW 32-bit (no paging)", trap3)]:
    print(f"{tag}: total = {b.total_gb:.2f} GB, fits on 24 GB? {b.fits(24)}")
```

**Expected output (approximate):**

```
baseline: total = 5.77 GB, fits on 24 GB? True
Trap 1 — gc off: total = 7.77 GB, fits on 24 GB? True
Trap 2 — double_quant off: total = 6.10 GB, fits on 24 GB? True
Trap 3 — AdamW 32-bit (no paging): total = 6.01 GB, fits on 24 GB? True
```

All three still fit on a 24 GB card at these parameters — the baseline already had ~18 GB of slack. That is the deliberate pedagogical point: **individual flag mistakes do not obviously blow the budget on a short-sequence 7B QLoRA**; you only see the failure when activations are at the high end of chapter 2's "3–10 GB" range or when the base is 13B / 34B. Write in your scratchpad:

- **Trap 1 (gc off):** +2 GB on activations alone (chapter 2: "~50% activation memory" saving from gc). On a 13B QLoRA at long contexts (scenario B), flipping gc off pushes total from ~11.5 to ~16 GB. The chapter's recommendation — "On a 24 GB card training 7B QLoRA, you want it on" — scales with sequence length, not just base size.
- **Trap 2 (double_quant off):** +0.32 GB (`0.37 bits × 7B / 8`). Small in absolute terms; chapter 2's "It has essentially no runtime cost. Use it." stands — there is no tradeoff against turning it on.
- **Trap 3 (32-bit AdamW):** +0.24 GB vs 8-bit paged AdamW. Small for a LoRA-sized adapter; chapter 2 flags paged AdamW's *real* win as surviving activation spikes, not raw bytes, and "Paged optimizers" names the specific failure mode: "If the optimizer state + activations exceed VRAM, the run OOMs."

The important lesson is that the flag you miss is the one that silently removes your margin on the next, larger run. Chapter 2's test for this is the memory-table reconciliation: `torch.cuda.max_memory_allocated()` at the top of your training loop, and check that peak VRAM is within a couple of GB of what the table predicts.

### Step 5 — Multi-adapter serving-memory math (chapter 3)

The bridge from "we trained an adapter" to "we serve it" is chapter 3's observation that one base + N attached adapters costs far less VRAM than N merged bases. Encode the formula.

From chapter 3's "Memory math for the pattern":

- Base: `M_base` (14 GB BF16 for a 7B, or ~3.5 GB NF4).
- Each adapter: `M_adapter ≈ 2 · r · (d_in + d_out) · num_target_layers · 2 bytes` (BF16 `A` and `B`). For a 7B all-linear r=16 adapter, ~85 MB.

```python
def serving_memory(num_adapters: int,
                   base_gb: float,
                   adapter_mb: float,
                   mode: str) -> float:
    """Chapter 3: memory to serve N adapters over one base, two patterns."""
    if mode == "merged":
        # One full dense model per adapter.
        return num_adapters * base_gb
    elif mode == "attached":
        # One base + N adapter files loaded alongside.
        return base_gb + num_adapters * (adapter_mb / 1024)
    else:
        raise ValueError(mode)

BASE_BF16_GB = 14.0
ADAPTER_MB   = 85.0

for n in [1, 5, 25, 50]:
    merged   = serving_memory(n, BASE_BF16_GB, ADAPTER_MB, "merged")
    attached = serving_memory(n, BASE_BF16_GB, ADAPTER_MB, "attached")
    print(f"N={n:>2d} adapters: merged={merged:6.2f} GB, "
          f"attached={attached:6.2f} GB, ratio={merged/attached:4.1f}x")
```

**Expected output:**

```
N= 1 adapters: merged= 14.00 GB, attached= 14.08 GB, ratio= 1.0x
N= 5 adapters: merged= 70.00 GB, attached= 14.42 GB, ratio= 4.9x
N=25 adapters: merged=350.00 GB, attached= 16.08 GB, ratio=21.8x
N=50 adapters: merged=700.00 GB, attached= 18.15 GB, ratio=38.6x
```

Chapter 3's "Loading 50 adapters alongside a 7B BF16 base adds ~4.3 GB to a 14 GB base — you serve 50 fine-tunes for the price of ~1.3 bases" lands in the right neighborhood of your N=50 number (~18 GB total vs. "the price of ~1.3 bases"; the small difference comes from MB-vs-MiB conversion conventions). Write in your scratchpad: at N=1 the merged and attached memory are nearly identical — chapter 3's recommendation to merge for single-adapter production serving is a latency argument ("removes a forward-pass matmul and eliminates a whole class of 'wait, is the adapter applied?' bugs"), not a memory argument. Multi-adapter is where the pattern wins on memory, decisively.

### Step 6 — Sanity-check against a real `torch.cuda.max_memory_allocated()`

When you later run `exercise-02`, the trainer will hit `torch.cuda.max_memory_allocated()` after the first step and print a number. Chapter 2 is explicit: "The numbers above should be within a couple of GB of what you observe. If they are not, either your architecture is atypical or you missed a flag (usually gradient checkpointing)." Write in your scratchpad the three specific things to check if the observed peak diverges from your `VRAMBudget.total_gb` by more than a few GB:

1. Is `gradient_checkpointing=True` actually enabled on the model (after `prepare_model_for_kbit_training`)? If `max_memory_allocated()` is 2× what the table predicts, gc is probably off.
2. Is `bnb_4bit_use_double_quant=True`, and are you actually on NF4 (not FP4 and not INT8)? FP4 is the same bytes but INT8 is ~2×.
3. Are you accounting for `max_length`-driven activations correctly? Doubling `max_length` roughly doubles the activation column — on a 13B QLoRA at 4096 contexts this is the dominant term on a 24 GB card.

These three checks catch almost every "memory table was off" bug at the 7B–13B QLoRA scale.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the four columns of chapter 2's memory table (base weights, optimizer moments, gradients, activations) and the ballpark numbers for a 7B QLoRA run on 24 GB.
- State the factor-of-4 win NF4 delivers on base-weight memory and name the two extra levers (double quantization, paged optimizers) that make the remaining budget fit a 24 GB card.
- State the chapter-3 multi-adapter memory formula and compute how many attached adapters you could run alongside one 7B BF16 base in, say, 24 GB of VRAM (answer: ~100 before you hit the base-plus-adapters cap, well before you run out of activation memory).
- List the three "observed vs predicted VRAM" checks from Step 6.

If any of those is fuzzy, pick one more scenario out of Step 3 or Step 5 and compute the total on paper — the point is for the budget to be reflexive, not scripted.

## Hand-off

The `VRAMBudget` helper you built here is the arithmetic that [`exercise-02`](../exercises/exercise-02-qlora-on-a-7b-base-single-gpu.md) asks you to defend when it says "defend every flag against the chapter-2 memory table," and that [`exercise-03`](../exercises/exercise-03-adapter-merging-and-multi-adapter-routing.md) assumes you can do when it asks for a "merge vs. attach" recommendation backed by numbers. [`lab-03`](lab-03-lora-health-check-and-rank-collapse-drill.md) covers the other side of a trained adapter: the chapter-5 health check that tells you whether the parameters you budgeted for are doing any work.
