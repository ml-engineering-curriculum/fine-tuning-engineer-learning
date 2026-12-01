# lab-01: LoRA Parameter Budget and Alpha / r Scaling Drill

**Estimated duration:** 40 minutes.
**Companion chapters:** [`01-lora-math-and-implementation.md`](../01-lora-math-and-implementation.md), [`05-adapter-failure-modes.md`](../05-adapter-failure-modes.md) ("Alpha mis-scaling" and "Target-module mis-selection" sections).

## Objective

Build the mechanical fluency chapter 1 assumes: given a `(hidden, intermediate, num_layers, target_modules, r, alpha)` tuple, produce the trainable-parameter count, the fraction of the base it represents, the adapter's on-disk file size in BF16, and the scaling factor `alpha / r`. Then use those numbers to spot three traps — copying `alpha` across `r`, picking wrong target strings, and accidentally sweeping the LM head into `target_modules="all-linear"`. You should leave this lab able to read a `LoraConfig` and know within ten seconds whether the numbers add up to what the chapter predicts.

This is **scripted, pure arithmetic, no training and no GPU required**. It does not duplicate [`exercise-01`](../exercises/exercise-01-lora-from-scratch-and-against-peft.md), which commits to a full from-scratch LoRA run against `peft`; here you are only computing the numbers you would commit to.

## Prerequisites

- Python 3.10+.
- No `torch`, `transformers`, or `peft` required for the arithmetic itself — this is a drill in chapter 1's formulas.
- You have read chapter 1, especially "Parameter-count math you should be able to do in your head" and "`r`, `alpha`, and target modules — the three knobs", and chapter 5's "Alpha mis-scaling" and "Target-module mis-selection" sections.

## Steps

### Step 1 — Encode chapter 1's per-layer formula

Save as `lora_budget.py`:

```python
from dataclasses import dataclass, field

# Chapter-1 per-layer linear shapes. Key = (d_out, d_in). Edit if your base uses
# different shapes; the Llama-3-8B numbers in the chapter are the reference.
LLAMA3_8B_SHAPES = {
    "q_proj":    (4096, 4096),
    "k_proj":    (4096, 4096),   # MHA; GQA bases use (1024, 4096) etc.
    "v_proj":    (4096, 4096),
    "o_proj":    (4096, 4096),
    "gate_proj": (14336, 4096),
    "up_proj":   (14336, 4096),
    "down_proj": (4096, 14336),
}
LLAMA3_8B_LAYERS = 32
LLAMA3_8B_TOTAL_PARAMS = 8_030_000_000  # approx; used only for the "% trainable" print


@dataclass
class LoRABudget:
    """Chapter-1 arithmetic for a LoRA config against a known base shape."""

    shapes: dict               # name -> (d_out, d_in)
    num_layers: int
    target_modules: list       # subset of shapes.keys()
    r: int
    alpha: int
    base_total_params: int     # for the trainable-% print

    @property
    def scaling(self) -> float:
        # Chapter 1: ΔW = (alpha / r) · B · A. This is the knob chapter 5 warns
        # about copying across r values. Classic LoRA; rslora would use alpha / sqrt(r).
        return self.alpha / self.r

    @property
    def params_per_adapted_linear(self) -> dict:
        # r · (d_in + d_out) per adapted linear — chapter 1.
        return {
            name: self.r * (d_in + d_out)
            for name, (d_out, d_in) in self.shapes.items()
            if name in self.target_modules
        }

    @property
    def params_per_layer(self) -> int:
        return sum(self.params_per_adapted_linear.values())

    @property
    def trainable_params(self) -> int:
        return self.num_layers * self.params_per_layer

    @property
    def trainable_fraction(self) -> float:
        return self.trainable_params / self.base_total_params

    @property
    def adapter_file_bytes_bf16(self) -> int:
        # Chapter 3 "disk artifact": A, B tensors in BF16. 2 bytes per parameter.
        return 2 * self.trainable_params

    def summary(self) -> str:
        return (
            f"target_modules      = {self.target_modules}\n"
            f"r / alpha / scaling = {self.r} / {self.alpha} / {self.scaling:g}\n"
            f"params per layer    = {self.params_per_layer:,}\n"
            f"total trainable     = {self.trainable_params:,}\n"
            f"trainable %         = {self.trainable_fraction * 100:.4f}%\n"
            f"adapter size (BF16) = {self.adapter_file_bytes_bf16 / 1e6:.2f} MB"
        )
```

**Expected output:** no stdout yet — this is the toolbox. If `python -c "import lora_budget"` runs cleanly, continue.

### Step 2 — Reproduce chapter 1's Llama-3-8B worked example

Chapter 1's "Parameter-count math" section works out the Llama-3-8B, `r=16`, all-linear targets number explicitly: ~45M trainable params, ~0.56% of the 8B base. Reproduce it.

```python
from lora_budget import LoRABudget, LLAMA3_8B_SHAPES, LLAMA3_8B_LAYERS, LLAMA3_8B_TOTAL_PARAMS

all_linear = ["q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"]

b = LoRABudget(
    shapes=LLAMA3_8B_SHAPES,
    num_layers=LLAMA3_8B_LAYERS,
    target_modules=all_linear,
    r=16,
    alpha=32,
    base_total_params=LLAMA3_8B_TOTAL_PARAMS,
)
print(b.summary())
```

**Expected output:**

```
target_modules      = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
r / alpha / scaling = 16 / 32 / 2
params per layer    = 1,409,024
total trainable     = 45,088,768
trainable %         = 0.5615%
adapter size (BF16) = 90.18 MB
```

Chapter 1 lands on 1,409,024 params per layer and ~45M total; your numbers should match exactly. Chapter 3's "disk artifact" section predicts a ~85 MB BF16 file for a 7B all-linear r=16 adapter — the ~90 MB here is the 8B-scale analog. If your `trainable_params` differs by more than a few percent from the chapter, re-check your target list or the shape dict.

### Step 3 — Attention-only vs all-linear, at the same `r`

Chapter 1's "Target modules" section names three target-module choices from cheapest to most capable: `q,v` only; all four attention; all seven linears. Compute all three for Llama-3-8B at `r=16, alpha=32`.

```python
from lora_budget import LoRABudget, LLAMA3_8B_SHAPES, LLAMA3_8B_LAYERS, LLAMA3_8B_TOTAL_PARAMS

CONFIGS = {
    "q+v only":       ["q_proj", "v_proj"],
    "all attention":  ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all linear":     ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
}

for name, targets in CONFIGS.items():
    b = LoRABudget(
        shapes=LLAMA3_8B_SHAPES, num_layers=LLAMA3_8B_LAYERS,
        target_modules=targets, r=16, alpha=32,
        base_total_params=LLAMA3_8B_TOTAL_PARAMS,
    )
    print(f"--- {name} ---")
    print(b.summary())
    print()
```

**Expected output (numbers):**

```
--- q+v only ---
total trainable     = 8,388,608
trainable %         = 0.1045%
adapter size (BF16) = 16.78 MB

--- all attention ---
total trainable     = 16,777,216
trainable %         = 0.2089%
adapter size (BF16) = 33.55 MB

--- all linear ---
total trainable     = 45,088,768
trainable %         = 0.5615%
adapter size (BF16) = 90.18 MB
```

Confirm in your scratchpad: all-linear is ~2.7× attention-only, and chapter 1 notes "roughly 3× the trainable parameters of attention-only on modern MLP-heavy architectures" — our 2.7× lands in the predicted range.

### Step 4 — The alpha / r trap: copy-a-config-from-a-paper

Chapter 5's "Alpha mis-scaling / The trap: copying alpha across ranks" calls this out as the most common `alpha`-tuning bug. Simulate it with three configs, all at all-linear targets.

```python
from lora_budget import LoRABudget, LLAMA3_8B_SHAPES, LLAMA3_8B_LAYERS, LLAMA3_8B_TOTAL_PARAMS

all_linear = ["q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"]

# Config P: the "paper-reported" starting point. QLoRA-paper style.
P = LoRABudget(shapes=LLAMA3_8B_SHAPES, num_layers=LLAMA3_8B_LAYERS,
               target_modules=all_linear, r=64, alpha=16,
               base_total_params=LLAMA3_8B_TOTAL_PARAMS)

# Config Q: you drop r to 8 to save memory, and — forgetting chapter 5 — leave alpha=16.
Q = LoRABudget(shapes=LLAMA3_8B_SHAPES, num_layers=LLAMA3_8B_LAYERS,
               target_modules=all_linear, r=8, alpha=16,
               base_total_params=LLAMA3_8B_TOTAL_PARAMS)

# Config R: you drop r to 8 correctly, holding alpha / r constant.
R = LoRABudget(shapes=LLAMA3_8B_SHAPES, num_layers=LLAMA3_8B_LAYERS,
               target_modules=all_linear, r=8, alpha=2,
               base_total_params=LLAMA3_8B_TOTAL_PARAMS)

for tag, b in [("P (paper)", P), ("Q (trap)", Q), ("R (correct)", R)]:
    print(f"{tag}: r={b.r}, alpha={b.alpha}, scaling={b.scaling}, "
          f"trainable={b.trainable_params:,}, adapter_MB={b.adapter_file_bytes_bf16/1e6:.2f}")

# How much did the effective LoRA-path LR change going P -> Q?
print(f"\nQ vs P scaling ratio = {Q.scaling / P.scaling}  "
      f"(chapter 5 says this is an effective-LR change by this factor)")
```

**Expected output:**

```
P (paper): r=64, alpha=16, scaling=0.25, trainable=180,355,072, adapter_MB=360.71
Q (trap): r=8, alpha=16, scaling=2.0, trainable=22,544,384, adapter_MB=45.09
R (correct): r=8, alpha=2, scaling=0.25, trainable=22,544,384, adapter_MB=45.09

Q vs P scaling ratio = 8.0  (chapter 5 says this is an effective-LR change by this factor)
```

Write in your scratchpad: the trap config Q accidentally raised the effective LR on the LoRA path by **8×** at identical trainable-parameter count. Chapter 5's "The trap: copying alpha across ranks" matches: *"A paper that used `r=64, alpha=16` (ratio 0.25) is not the same recipe at `r=8, alpha=16` (ratio 2.0). You changed the effective LR by 8×."* The fix per chapter 5: either rescale `alpha` to hold `alpha / r` constant (config R) or flip `use_rslora=True` in `LoraConfig` so the scaling becomes `alpha / sqrt(r)` and sweeping `r` no longer silently re-tunes the LR.

### Step 5 — Three target-module traps

For each, add one assertion and print the mismatch. Each trap is drawn from chapter 5's "Target-module mis-selection" catalog.

**Trap 1 — Wrong strings for the base (fused QKV).** Some GPT-2-family bases have a fused `c_attn` linear with shape `(3 · hidden, hidden)` instead of separate `q_proj`, `k_proj`, `v_proj`. Encode a GPT-2-small-style base and attempt the Llama target list against it:

```python
GPT2_SMALL_SHAPES = {
    "c_attn":   (3 * 768, 768),    # fused QKV
    "c_proj":   (768, 768),        # output proj
    "c_fc":     (3072, 768),       # MLP up
    "c_proj_2": (768, 3072),       # MLP down (name collision; GPT-2 reuses c_proj)
}

b = LoRABudget(
    shapes=GPT2_SMALL_SHAPES, num_layers=12,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # wrong strings for GPT-2
    r=16, alpha=32,
    base_total_params=124_000_000,
)
print("Trap 1 — wrong strings for GPT-2 family:")
print(b.summary())
assert b.trainable_params == 0, "If wrong strings matched anyway, the trap is harmless; if 0, the bug is real."
```

**Expected output:**

```
Trap 1 — wrong strings for GPT-2 family:
...
total trainable     = 0
trainable %         = 0.0000%
adapter size (BF16) = 0.00 MB
```

Chapter 5's "Target-module mis-selection / The diagnostics" lists this exact signal: "`print_trainable_parameters()` reports a suspiciously small number (or zero if nothing matched); loss basically flat." The fix: dump the model's linear names (`[n for n, m in model.named_modules() if isinstance(m, nn.Linear)]`) and target the actual names, or use `target_modules="all-linear"` and verify the LM head is not swept in.

**Trap 2 — `all-linear` quietly pulled in the LM head.** On some `peft` versions, `target_modules="all-linear"` includes the LM head. Simulate the resulting parameter count against the chapter-1 attention+MLP expectation.

```python
LLAMA3_8B_SHAPES_WITH_LM_HEAD = {
    **LLAMA3_8B_SHAPES,
    "lm_head": (128_000, 4096),    # Llama-3 vocab; tied embedding in some configs
}

all_linear_inside_block = ["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"]
all_linear_plus_head    = all_linear_inside_block + ["lm_head"]

expected = LoRABudget(shapes=LLAMA3_8B_SHAPES_WITH_LM_HEAD, num_layers=LLAMA3_8B_LAYERS,
                     target_modules=all_linear_inside_block, r=16, alpha=32,
                     base_total_params=LLAMA3_8B_TOTAL_PARAMS)
observed = LoRABudget(shapes=LLAMA3_8B_SHAPES_WITH_LM_HEAD, num_layers=LLAMA3_8B_LAYERS,
                     target_modules=all_linear_plus_head, r=16, alpha=32,
                     base_total_params=LLAMA3_8B_TOTAL_PARAMS)

# lm_head is one linear across the whole model, not per-layer; back it out.
lm_head_params = 16 * (128_000 + 4096)
observed_fixed = expected.trainable_params + lm_head_params
print(f"expected (block-linear only) = {expected.trainable_params:,}")
print(f"observed (with LM head)      = {observed_fixed:,}")
print(f"ratio                        = {observed_fixed / expected.trainable_params:.2f}x")
print(f"delta                        = {observed_fixed - expected.trainable_params:,} "
      f"params attributable to the LM head alone")
```

**Expected output:**

```
expected (block-linear only) = 45,088,768
observed (with LM head)      = 47,202,304
ratio                        = 1.05x
delta                        = 2,113,536 params attributable to the LM head alone
```

Here the LM head adds ~5% — small in count, but chapter 5 warns: "Training loss looks great. Eval on held-out prompts regresses on tasks the base was already good at (base capabilities are being unlearned by hitting the embedding / LM head). Catastrophic forgetting via LoRA." The fix: **remove `lm_head` from `target_modules` and retrain from scratch** — not from the regressed adapter. The *diagnostic* that catches this early is chapter 5's step 1: compare `print_trainable_parameters()` to your chapter-1 math and investigate any delta over 2–3%.

> Note on the delta magnitude: an LM head contribution of ~5% is easy to miss if you are only reading the percent-trainable field at startup. Chapter 5's step 2 ("Grep the model for the target strings") is what makes the LM head *visible* in the target set independently of the overall percentage.

**Trap 3 — Attention-only when the task wants MLP.** Chapter 5 names this: "Attention adapts *what* the model attends to; MLP adapts *what it computes* per position. Domain adaptation with new terminology / new patterns typically wants MLP; style transfer often does not." Write a one-line note in your scratchpad: given a domain-adaptation SFT whose training loss has plateaued above a known full-FT baseline, which target-module change does chapter 5's "The fix" ladder recommend *before* increasing rank?

**Expected scratchpad answer:** Extend `target_modules` to include the MLP projections (`gate_proj`, `up_proj`, `down_proj`) — chapter 5: *"If you were attention-only and stalled: extend to MLP (`gate_proj`, `up_proj`, `down_proj`). Almost always a strict improvement on modern SwiGLU architectures at similar r."* Only then do you climb the `r`-doubling ladder from the rank-collapse section.

### Step 6 — Sanity-check against `print_trainable_parameters()`

When you later run real `peft` code, `get_peft_model(...).print_trainable_parameters()` will emit a line like `trainable params: 45,088,768 || all params: 8,030,261,248 || trainable%: 0.5615`. Chapter 5's diagnostic is explicit: if that number differs from your chapter-1 math by more than ~2–3%, **stop and investigate** before training.

Write in your scratchpad the three things to check in that case, drawn from chapter 5's "Target-module mis-selection / The diagnostics":

1. Did a target string fail to match on this model family? Grep `[n for n, m in model.named_modules() if isinstance(m, nn.Linear)]` and compare to your target list.
2. Did `target_modules="all-linear"` sweep the LM head or embeddings into the set? If `trainable_params / expected > 1.05`, suspect the head.
3. Did you accidentally set `modules_to_save=[...]` and add a full-precision copy of some layer on top of the adapter? Those show up in the count too.

These three checks catch almost every "the trainable % looks wrong" bug before it burns compute.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State the per-adapted-linear formula `r · (d_in + d_out)` and compute it for a `(4096, 4096)` attention projection at `r=16` in your head (65,536).
- State the effective scaling factor for a given `(r, alpha)` pair and name the rule for sweeping `r` (`alpha / r` constant, or `use_rslora=True`).
- Name the three target-module choices from chapter 1 (q+v, all-attention, all-linear) and their rough size ratios on a modern SwiGLU 7B/8B base.
- List the three "trainable-params-look-wrong" checks from Step 6.

If any of those is fuzzy, pick one more scenario out of Steps 3 or 4, close your editor, and compute the numbers on paper — the point is for the arithmetic to be reflexive, not scripted.

## Hand-off

The `LoRABudget` helper you built here is the arithmetic that [`exercise-01`](../exercises/exercise-01-lora-from-scratch-and-against-peft.md) asks you to defend in prose when it says "confirm `sum(p.numel() for p in model.parameters() if p.requires_grad)` matches the parameter-count math from chapter 1," and that [`exercise-04`](../exercises/exercise-04-peft-methods-comparison-matrix.md) assumes you can do in your head when it asks for a trainable-params column across methods. [`lab-02`](lab-02-qlora-memory-budget-drill.md) extends the arithmetic from "how big is the adapter" to "how big is the whole training-time memory footprint" for QLoRA on a single consumer GPU.
