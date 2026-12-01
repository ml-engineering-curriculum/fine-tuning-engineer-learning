# lab-03: LoRA Health Check and Rank-Collapse Classifier Drill

**Estimated duration:** 45 minutes.
**Companion chapter:** [`05-adapter-failure-modes.md`](../05-adapter-failure-modes.md), especially "Rank collapse," "The one-shot LoRA health check," and "The failure catalog, at a glance."

## Objective

Generate six synthetic `(A, B)` tensor pairs — each one constructed to match one of chapter 5's named adapter-level fingerprints — run the chapter-5 one-shot health check against them, and classify each one by its singular-value signature. You should leave this lab able to read the output of `lora_health(model)` on a real run and name the failure mode (or lack of one) without hedging, and know which chapter-5 fix to try first.

This lab is **scripted, no training required.** It does not duplicate [`exercise-01`](../exercises/exercise-01-lora-from-scratch-and-against-peft.md), which asks you to reproduce the health check on *trained* adapters and reconcile the numbers; here you work with synthetic adapters whose ground-truth shape you authored, so the diagnosis is a closed-loop drill with a known key.

## Prerequisites

- Python 3.10+ with `torch` installed (`pip install torch`). CPU-only is fine — the tensors here are tiny.
- No `transformers`, `peft`, or GPU required.
- You have read chapter 5, especially "Rank collapse / The diagnostic," "Target-module mis-selection / What each mis-selection looks like," "Alpha mis-scaling / The diagnostic," and the "One-shot LoRA health check" script.

## Steps

### Step 1 — Lift the chapter-5 health check into a standalone function

Chapter 5's `lora_health` runs over a `peft`-wrapped model. For a drill, re-express it so it operates on a plain `dict[str, tuple[A, B]]` — no model required. Save as `health.py`:

```python
import math
import torch


def health(adapter: dict, r: int) -> list:
    """Chapter-5 health check, stripped of the peft-model walk.

    adapter: layer_name -> (A: Tensor(r, d_in), B: Tensor(d_out, r))
    Returns a list of per-layer reports, same fields as chapter 5's script.
    """
    reports = []
    for name, (A, B) in adapter.items():
        A_f = A.float()
        B_f = B.float()
        delta = B_f @ A_f                                  # (d_out, d_in)
        s = torch.linalg.svdvals(delta)                    # (min(d_out, d_in),)
        eff_rank = (s.sum() ** 2 / (s ** 2).sum()).item()  # Roy-Vetterli stable rank
        max_sv = s.max().item()
        min_sv = s[:r].min().item()
        reports.append({
            "layer": name,
            "r": r,
            "eff_rank": eff_rank,
            "max_sv": max_sv,
            "min_sv": min_sv,
            "sv_ratio": max_sv / max(min_sv, 1e-12),
            "update_norm": torch.linalg.norm(delta).item(),
        })
    return reports


def pretty(reports: list, r: int) -> None:
    """Chapter-5 flagging rules, printed as a table."""
    print(f"{'layer':<10} {'r':>3} {'eff_rank':>9} {'max_sv':>9} "
          f"{'min_sv':>9} {'sv_ratio':>11} {'||BA||':>9}  flags")
    for row in reports:
        flags = []
        if row["eff_rank"] < row["r"] / 3:
            flags.append("RANK_COLLAPSE")              # chapter 5: eff_rank < r / 3
        if row["sv_ratio"] > 1e6:
            flags.append("DEGENERATE_SV")              # chapter 5: sv_ratio > 1e6
        if row["update_norm"] < 1e-6:
            flags.append("NO_UPDATE")                  # chapter 5 "base-model outputs" row
        if row["update_norm"] > 1e3:
            flags.append("HOT_UPDATE")                 # alpha / r too high
        print(f"{row['layer']:<10} {row['r']:>3} {row['eff_rank']:>9.2f} "
              f"{row['max_sv']:>9.3f} {row['min_sv']:>9.3e} "
              f"{row['sv_ratio']:>11.2e} {row['update_norm']:>9.2f}  "
              f"{','.join(flags) if flags else 'OK'}")
```

**Expected output:** nothing — this is the toolbox. If `python -c "import health"` runs cleanly, continue.

### Step 2 — Synthesize six adapters

Each of the six adapters below is constructed to match one of chapter 5's named failure modes (or the healthy baseline). Each adapter is a single layer with `d_in = d_out = 64` for speed; the diagnostic depends on the rank structure, not the absolute size. `r = 16` across the board — the thing that varies is *how* `A` and `B` were trained-to-look. Save as `make_adapters.py`:

```python
import math
import torch

D_IN = D_OUT = 64
R = 16
torch.manual_seed(0)


def healthy() -> tuple:
    # A full-rank update: B and A both drawn from well-conditioned Gaussians,
    # update magnitude O(1). Singular values decay smoothly across all r ranks.
    A = torch.randn(R, D_IN) * 0.3
    B = torch.randn(D_OUT, R) * 0.3
    return A, B


def rank_collapsed() -> tuple:
    # Only 4 of the 16 ranks carry any weight. B's trailing 12 columns are
    # ~0; A's trailing 12 rows are ~0. Hard cliff in the singular values.
    A = torch.randn(R, D_IN) * 0.3
    B = torch.randn(D_OUT, R) * 0.3
    A[4:, :] *= 1e-6
    B[:, 4:] *= 1e-6
    return A, B


def no_update() -> tuple:
    # B never moved off zero-init. Chapter-5 "adapter loads but produces
    # base-model outputs" fingerprint.
    A = torch.randn(R, D_IN) * 0.3
    B = torch.zeros(D_OUT, R)
    return A, B


def hot_update() -> tuple:
    # alpha / r way too high: the whole update exploded. Singular values are
    # fine-shaped but the norm of BA is large; chapter-5 "Loss noisy / diverges".
    A = torch.randn(R, D_IN) * 3.0
    B = torch.randn(D_OUT, R) * 3.0
    return A, B


def overpaid_for_rank() -> tuple:
    # Trained well, but half the ranks are structurally zero. Chapter 5:
    # "effective rank ~ half of r, training loss OK -> overpaid for rank".
    A = torch.randn(R, D_IN) * 0.3
    B = torch.randn(D_OUT, R) * 0.3
    A[R // 2:, :] *= 1e-6
    B[:, R // 2:] *= 1e-6
    return A, B


def degenerate_sv() -> tuple:
    # One rank carries ~everything; the rest are numerically present but tiny.
    # sv_ratio explodes; chapter-5 "sv_ratio > 1e6" flag.
    A = torch.randn(R, D_IN) * 1e-6
    A[0, :] = torch.randn(D_IN) * 5.0
    B = torch.randn(D_OUT, R) * 1e-6
    B[:, 0] = torch.randn(D_OUT) * 5.0
    return A, B


ADAPTERS = {
    "adapter_1": {"layer_0": healthy()},
    "adapter_2": {"layer_0": rank_collapsed()},
    "adapter_3": {"layer_0": no_update()},
    "adapter_4": {"layer_0": hot_update()},
    "adapter_5": {"layer_0": overpaid_for_rank()},
    "adapter_6": {"layer_0": degenerate_sv()},
}

if __name__ == "__main__":
    for name, payload in ADAPTERS.items():
        A, B = payload["layer_0"]
        print(f"{name}: ||A||={A.norm():.3f} ||B||={B.norm():.3f}")
```

**Expected output (approximate — ranges from the seed should land close; exact decimals will vary by PyTorch version and seed path):**

```
adapter_1: ||A||≈9-10   ||B||≈9-10   # 16·64 entries ~ N(0, 0.3²) → ||·||_F ≈ sqrt(1024·0.09) ≈ 9.6
adapter_2: ||A||≈4-5    ||B||≈4-5    # only 4 of 16 rows/cols non-trivial → ≈ 0.5 × healthy
adapter_3: ||A||≈9-10   ||B||=0.000  # B is zero-init; A is normal
adapter_4: ||A||≈95-100 ||B||≈95-100 # 10× scale on both
adapter_5: ||A||≈6-7    ||B||≈6-7    # 8 of 16 non-trivial → ≈ sqrt(0.5) × healthy
adapter_6: ||A||≈35-45  ||B||≈35-45  # one row of A / column of B carries all the mass
```

Each row foreshadows a different diagnosis. Note that `adapter_1`, `adapter_2`, and `adapter_5` sit in the same order of magnitude — you cannot tell them apart from `‖A‖`, `‖B‖` alone. The singular-value spectrum is what separates them, which is exactly chapter 5's argument for using it as the health check.

### Step 3 — Run the health check across the six

```python
from health import health, pretty
from make_adapters import ADAPTERS, R

for name, payload in ADAPTERS.items():
    print(f"\n=== {name} ===")
    pretty(health(payload, r=R), r=R)
```

**Expected output (approximate — `eff_rank` within ±1, `sv_ratio` orders of magnitude are what matter, and the `flags` column is what you should fixate on):**

```
=== adapter_1 ===  # healthy
layer      r  eff_rank    max_sv    min_sv    sv_ratio    ||BA||  flags
layer_0   16    10-14    ~5-10    ~0.5-2.0    ~5-20       ~10-20  OK

=== adapter_2 ===  # rank-collapsed to 4 of 16
layer      r  eff_rank    max_sv    min_sv    sv_ratio    ||BA||  flags
layer_0   16    ~3-5     ~3-8     ~1e-7       >1e6        ~5-10   RANK_COLLAPSE,DEGENERATE_SV

=== adapter_3 ===  # B stuck at zero-init
layer      r  eff_rank    max_sv    min_sv    sv_ratio    ||BA||  flags
layer_0   16    nan      0.000    0.0         0           0       NO_UPDATE

=== adapter_4 ===  # alpha/r way too high
layer      r  eff_rank    max_sv    min_sv    sv_ratio    ||BA||  flags
layer_0   16    10-14    ~500-1000 ~50-200   ~5-20       ~1000+  HOT_UPDATE

=== adapter_5 ===  # overpaid for rank (8 of 16 used)
layer      r  eff_rank    max_sv    min_sv    sv_ratio    ||BA||  flags
layer_0   16    ~7-9     ~4-8     ~1e-7       >1e6        ~8-15   DEGENERATE_SV

=== adapter_6 ===  # one rank carries everything
layer      r  eff_rank    max_sv    min_sv    sv_ratio    ||BA||  flags
layer_0   16    ~1.0-1.5 ~20-40   ~1e-7       >1e8        ~25-40  RANK_COLLAPSE,DEGENERATE_SV
```

The exact decimals move with the random seed; the shape of the `flags` column does not. If you get `NO_UPDATE` on an adapter that was *not* `adapter_3`, re-check your `make_adapters.py`. If `adapter_1` flags anything other than `OK`, re-check your `health.py` — in particular the `r / 3` divider on `eff_rank`.

Note the subtlety at `adapter_5`: with 8 of 16 ranks carrying weight, `eff_rank ≈ 8` — which sits **above** the `r / 3 ≈ 5.33` `RANK_COLLAPSE` threshold. Chapter 5's "Flag any layer whose `eff_rank < r / 3` or whose `sv_ratio > 1e6`" is correctly cautious here: half-used rank is not collapsed capacity, it is overpaid rank, and the `DEGENERATE_SV` flag alone is enough to surface it ("a layer that is not carrying its share"). The step-5 table below unpacks the diagnosis.

### Step 4 — Classify each adapter against chapter 5's catalog

Before you scroll to step 5, write a one-sentence diagnosis in your scratchpad for each adapter, in this form: `(name, likely cause from chapter 5, first fix from chapter 5)`. You should be able to do this from the flags column alone, with the singular-value numbers as corroboration.

```
adapter_1: ______________ | ______________ | ______________
adapter_2: ______________ | ______________ | ______________
adapter_3: ______________ | ______________ | ______________
adapter_4: ______________ | ______________ | ______________
adapter_5: ______________ | ______________ | ______________
adapter_6: ______________ | ______________ | ______________
```

### Step 5 — Answer key

| adapter | fingerprint | chapter-5 row | first fix |
|---|---|---|---|
| adapter_1 | `eff_rank ≈ 13/16`, smooth decay, `sv_ratio ~10` | "A healthy adapter's singular values decay smoothly" | None — proceed to downstream eval. |
| adapter_2 | `eff_rank ≈ 3/16`, hard cliff after rank 4 | "Rank collapse" / "hard cliff — the first `k < r` values are non-trivial and the rest are numerically zero" | Try `r = 2r` as a *diagnostic*; if `eff_rank` moves, you were rank-bound. If not, `alpha / r` is next. |
| adapter_3 | `‖BA‖ = 0`, `eff_rank = nan` (0/0) | "Adapter loads but produces base-model outputs — `set_adapter` never called OR adapter files are placeholder / empty" | Verify `A` has non-zero rows (yes here — but `B` did not move), confirm `set_adapter` was called at serve time, and *in training* check that the optimizer actually saw the LoRA params (`requires_grad=True` on A and B). |
| adapter_4 | `eff_rank ≈ 13/16` (healthy spectrum) but `‖BA‖ = 1411` — two orders of magnitude above adapter_1 | "Alpha mis-scaling" / "Loss noisy / diverges — `alpha / r` too high" | Halve `alpha`. Chapter-5 ladder then sweeps `alpha ∈ {r/4, r/2, r, 2r, 4r}` at fixed `r` and picks the smallest `alpha` that gets you to the target loss. |
| adapter_5 | `eff_rank ≈ 7/16` (half the ranks), training otherwise healthy | "Effective rank ~ half of `r`, training loss OK — overpaid for rank" | Cut `r` in half, keep `alpha / r` constant. Saves memory and wall-clock at no quality cost. |
| adapter_6 | `eff_rank = 1`, `sv_ratio > 1e8` — one rank carries everything | Hybrid: deep rank collapse + severe singular-value imbalance. Chapter 5 flags any layer with `sv_ratio > 1e6` as "a layer that is not carrying its share." | Apply the rank-collapse ladder: double `r` as a diagnostic, then rescale `alpha`, then raise the LoRA-path LR, then add data. For this synthetic case the generator stuffs everything into rank 0; in a real run this fingerprint usually means rank too small *and* alpha too low. |

For each adapter where you missed the shape, go back to the health report and re-read chapter 5's named section (listed in the "chapter-5 row" column).

### Step 6 — The trap: healthy spectrum, wrong bytes

Not every failure is in the spectrum. Chapter 5's catalog has one row — "**Trainable params << expected**" — whose diagnosis never uses `lora_health` at all. Simulate it:

```python
import torch
from health import health, pretty

# "I wrapped a GPT-2 base with Llama target strings; nothing matched; peft
# attached zero LoRA parameters." The adapter dict is empty.
empty_adapter = {}
reports = health(empty_adapter, r=16)
print(f"len(reports) = {len(reports)}")
print("flags: nothing to check — the trap is upstream.")
```

**Expected output:**

```
len(reports) = 0
flags: nothing to check — the trap is upstream.
```

Write in your scratchpad: chapter 5's diagnostic for this one is *not* the health check — it is step 1 of "Target-module mis-selection / The diagnostics": "`print_trainable_parameters()` at model construction. The number should be within a small factor of your parameter-count math (chapter 1). Off by 10× means you missed a target family; off by 2× means the LM head is in or out unexpectedly." The health check only catches problems in adapters that *exist*; the wrong-target-string bug catches the adapters that do not. This is why [`lab-01`](lab-01-lora-parameter-budget-and-alpha-r-drill.md) is step 1 and this lab is step 2 in the diagnosis flow.

### Step 7 — Extend to a multi-layer adapter

In reality you run the health check over every adapted layer. Build one synthetic 4-layer adapter where layers 0 and 1 are healthy and layers 2 and 3 have the overpaid-for-rank signature:

```python
import torch
from health import health, pretty
from make_adapters import healthy, overpaid_for_rank

multi = {
    "layer_0": healthy(),
    "layer_1": healthy(),
    "layer_2": overpaid_for_rank(),
    "layer_3": overpaid_for_rank(),
}
pretty(health(multi, r=16), r=16)
```

**Expected output:** `layer_0` and `layer_1` print `OK`; `layer_2` and `layer_3` are flagged `DEGENERATE_SV` (the overpaid-for-rank construction leaves `eff_rank ≈ 8`, which sits above the `r/3 ≈ 5.33` `RANK_COLLAPSE` threshold — only the singular-value-ratio flag fires). In a real run, a partial-layer pattern — some layers overpaying, others healthy — is the signal chapter 5 reads as "the task genuinely needs less capacity in some places than others," and dropping `r` globally is the cheapest response.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- State chapter 5's two numeric thresholds (`eff_rank < r / 3`, `sv_ratio > 1e6`) that flag a layer and name which failure each corresponds to.
- Name the first fix from chapter 5's ladder for each of: rank collapse (double `r` *as diagnostic*), alpha too high (halve `alpha`), overpaid for rank (cut `r`, hold `alpha / r`), no update (verify `requires_grad`, verify `set_adapter`), wrong target strings (not caught by the health check — use `print_trainable_parameters()` from lab-01).
- Explain in a sentence why `‖A‖` and `‖B‖` cannot distinguish `adapter_1` (healthy) from `adapter_2` (collapsed) but the singular-value spectrum can.

If any of those is fuzzy, re-plot the offending adapter's singular-value list with `torch.linalg.svdvals(B @ A)` and re-read the chapter-5 section flagged in step 5's table.

## Hand-off

The `health` / `pretty` helpers you built here are the diagnostic that [`exercise-01`](../exercises/exercise-01-lora-from-scratch-and-against-peft.md) asks you to reproduce against a `peft`-wrapped trained adapter, and that [`exercise-02`](../exercises/exercise-02-qlora-on-a-7b-base-single-gpu.md) asks you to run on a real QLoRA run and defend the resulting numbers. The classifier vocabulary you built — `RANK_COLLAPSE`, `DEGENERATE_SV`, `NO_UPDATE`, `HOT_UPDATE`, `OK` — is what [`exercise-03`](../exercises/exercise-03-adapter-merging-and-multi-adapter-routing.md) assumes you can apply when it says "verify `A` has non-zero rows" before trusting the multi-adapter routing path.
