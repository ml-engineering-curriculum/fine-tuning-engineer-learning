# quiz-01: PEFT, LoRA, and QLoRA Knowledge Check

**Format:** 12 multiple-choice questions.
**Covers:** chapters 1–5 of `mod-104-peft-lora-qlora`.
**How to use:** answer every question before scrolling to the key. Each explanation names the chapter the question is drawn from. Distractors are written to sound plausible if you only skimmed — reason from the chapter's underlying rule, not from the surface phrasing.

The questions test whether you can *apply* the chapter's rules to a decision you would make on a real LoRA / QLoRA run, not whether you can recite the chapter's prose.

---

## Questions

### 1. A teammate reads the LoRA forward pass as `y = W x + (alpha/r) · B · A · x` and asks why `B @ A` is not computed once and cached. Chapter 1 answers this explicitly. Which answer matches the chapter?

- A. `B @ A` *is* computed once and cached — `LoRALinear` materializes the `d_out × d_in` product at construction and the two-matmul form in the chapter is an exposition artefact.
- B. At training time, the two-matmul form (`x @ A.T @ B.T`) is faster because you never materialize the `d_out × d_in` product; `B @ A` only shows up at *merge* time, when the adapter is folded into the base.
- C. Caching `B @ A` would break backpropagation because `A` and `B` need separate gradient tapes.
- D. PyTorch's autograd cannot differentiate through `B @ A` composed with a frozen base, so the two-matmul form is required for correctness.

### 2. In the reference `LoRALinear`, `A` is initialized with Kaiming-uniform and `B` is initialized to zero. A colleague proposes flipping it: zero `A`, Kaiming-uniform `B`. Chapter 1 says why one specific zero matters and the other direction loses the property. Which reason matches?

- A. Either direction works; the asymmetry is purely conventional.
- B. The reference choice (`B = 0`) makes `ΔW = BA = 0` at step 0, so the adapted model is *exactly* the base at step 0 and training then moves `B` (and `A`) away from that initialization. Flipping it also gives `ΔW = 0` at step 0 — but `B` sits on the left of the product, so an all-zero `B` sits next to the output and keeps gradients flowing into both factors on the very first backward pass. A zero `A` would stall the gradient on `B` at step 0.
- C. Kaiming-uniform on `B` would NaN the first forward pass because `d_out` is larger than `d_in`.
- D. The paper uses Gaussian init on both and the chapter's choice is a local variation.

### 3. You copy a config that says `r=64, alpha=16` and want to run it instead at `r=8`. You leave `alpha=16` and keep the same learning rate. Chapter 1 and chapter 5's "alpha mis-scaling" section call this out as a specific bug. What happened and what is the fix?

- A. Nothing happened: `alpha` is a free hyperparameter and `r` only sets capacity.
- B. The effective update magnitude `alpha / r` changed from `0.25` to `2.0` — an 8× increase — equivalent to an 8× learning rate increase on the LoRA path; the fix is to scale `alpha` proportionally with `r` so the ratio is held constant (here, `alpha=2` for `r=8` to preserve `0.25`), or switch to `use_rslora=True` which replaces the scaling with `alpha / sqrt(r)` and removes the sweep-r-forget-to-rescale-alpha footgun.
- C. The parameter count fell by 8× so capacity dropped; the fix is to raise the base learning rate to compensate.
- D. `alpha` is multiplicative on `A`, so copying it is always safe; the fix is to leave the ratio alone.

### 4. Chapter 1 explains that LoRA on `q_proj` and `v_proj` alone "shapes what queries and values the attention head is asking / carrying, but the attention *pattern* is only weakly steered." A task you are running needs the attention pattern itself to change. Which target-module choice follows from chapter 1's argument, and what is the trade-off?

- A. Add `k_proj` — the softmax operates on `q · k^T`, so adapting `q_proj` and `k_proj` (not `q_proj` and `v_proj`) is what lets the attention pattern itself change; the trade-off is more trainable parameters and more compute per step, but no new failure mode relative to attention-only.
- B. Drop `v_proj` and keep `q_proj` — softmax only sees queries.
- C. Adapt the LM head instead, since the attention pattern is downstream of what the head ultimately emits.
- D. Chapter 1's claim is wrong on modern GQA architectures and `k_proj` must not be adapted.

### 5. Your QLoRA load uses `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")` but you skip `prepare_model_for_kbit_training`. Training starts, the loss curve looks noisy, and gradient-checkpointing-related warnings appear in the log. Chapter 2 lists three specific things that function does. Which set matches the chapter?

- A. It only enables flash attention; the warnings are unrelated.
- B. It (a) casts LayerNorm parameters to FP32 for numerical stability, (b) casts the LM head output to FP32 for the same reason, and (c) calls `enable_input_require_grads()` so gradient checkpointing works with a frozen base. Skipping it tends to produce exactly the noisy-loss and gc-warning pattern you are seeing.
- C. It re-quantizes the base weights to a different format each epoch to combat quantization drift.
- D. It copies the base weights to CPU and runs forward passes on CPU to save GPU memory.

### 6. Chapter 2 names three techniques stacked inside QLoRA: NF4 weight quantization, double quantization, and paged optimizers. Which statement about these three, taken together, matches the chapter?

- A. NF4 is a 4-bit floating-point format with a standard 1-2-1 sign/exponent/mantissa split; double quantization halves the bits per weight from 4 to 2; paged optimizers run the full optimizer step on CPU for every step.
- B. NF4's 16 codepoints are chosen as the quantiles of `N(0, 1)` (matched to the approximately-Gaussian distribution of pretrained weights); double quantization compresses the per-block scale factors themselves, saving ~0.37 bits per weight; paged optimizers live in CPU pinned memory and fault pages onto the GPU only when the optimizer step touches them — the cost is a slower optimizer step, the benefit is surviving activation-memory spikes that would otherwise OOM.
- C. NF4 is identical to INT4; double quantization is a lossy image codec repurposed for weights; paged optimizers are a Windows-only feature.
- D. NF4, FP4, and INT8 all take the same memory per weight; double quantization is the choice between them; paged optimizers are an alternative to AdamW with no memory footprint difference.

### 7. You trained a LoRA adapter against a QLoRA-loaded base (NF4, double-quant on). At serve time, you plan to dequantize the base to BF16, merge the adapter, and ship a single dense model. Chapter 3 says this specific path is allowed but names a *property* of the QLoRA-trained adapter that matters. Which property is it?

- A. The adapter is incompatible with the dequantized base because the 4-bit weights are stored with a different layout.
- B. The QLoRA-trained adapter learned *in the presence of quantization noise* — its `A`, `B` values are subtly different from a full-precision LoRA run's values on identical data, partly because the update learned to compensate for quantization error. Merging it into a BF16 base therefore gives a model that is close to, but not bit-identical with, "what a full-precision LoRA run would have produced." The serving path works; just do not expect bit-identical behavior.
- C. Dequantizing the base requires calling `merge_and_unload` twice — the second call undoes the quantization.
- D. QLoRA adapters cannot be merged under any circumstances; the only option is to keep the 4-bit base and the adapter separate at serving time.

### 8. You build a multi-adapter server: one 7B BF16 base in memory, three LoRA adapters loaded with `load_adapter(..., adapter_name=...)` and a small router that calls `set_adapter(tenant)` per request. You roll out `add_weighted_adapter(["supportA", "supportB"], [0.5, 0.5], adapter_name="blend")` to A/B-test a persona blend. A reviewer warns that the blend may not behave like "half of A plus half of B at output time." Chapter 3 agrees with the reviewer on specific grounds. Which grounds?

- A. `add_weighted_adapter` runs at every request and is too slow to A/B-test.
- B. `add_weighted_adapter` precomputes a new `A`, `B` pair equal to the weighted sum — it is a real merge in *weight* space, not a soft mixture in *output* space. The blended adapter is the model that results from applying the blended weight matrix, which sometimes behaves as you hoped and sometimes does not. The chapter is explicit: always eval the combination separately, do not assume `0.6 · f_support + 0.4 · f_sales` output semantics.
- C. Weighted adapter blends only work on QLoRA, not BF16 LoRA.
- D. The blend requires `set_adapter` to be called with a list of names at request time; a single-name call always disables blending.

### 9. Chapter 4 contrasts IA³ (per-channel multiplicative rescaling) with LoRA (additive low-rank update). You are picking a method for two scenarios and need to pick correctly in both: (i) a few-hundred-example few-shot adaptation where you want the smallest possible per-tenant memory footprint and the task is "nudge the model's existing tone," and (ii) teaching a general base model to write SQL from scratch. Which pairing matches chapter 4's reasoning?

- A. IA³ for both — it is strictly cheaper than LoRA.
- B. LoRA for both — IA³ is a historical footnote.
- C. (i) IA³ — the scenario is near the base's existing behavior and the paper's low-data setting, so per-channel multiplicative gates that *inhibit or amplify* directions already in the frozen weights are a fit; (ii) LoRA (or full fine-tuning) — teaching a new capability requires inventing directions, and per-channel multiplicative gates "cannot conjure directions," so IA³ will plateau below LoRA no matter the hyperparameters.
- D. (i) Prompt tuning — a soft prompt is always cheapest; (ii) prefix tuning — attention-level steering is best for generation.

### 10. Chapter 4's decision matrix recommends **prompt tuning** in exactly one row — "very large base (70B+), light steering." A colleague reads this and proposes prompt tuning for a 1.5B base on a hard domain-adaptation task, citing "it is the cheapest, so we should default to it." Which chapter-4 objection applies most directly?

- A. Prompt tuning only works at FP16, not BF16, so Ampere GPUs cannot run it.
- B. Prompt tuning's effectiveness *scales with base model size* — Lester et al.'s central finding was that at small bases prompt tuning underperforms LoRA by a wide margin and only approaches full-fine-tuning quality at very large bases (10B+). A 1.5B base is on the wrong end of that scaling curve; combined with "hard domain adaptation" (a task that needs weight-level changes, which prompt tuning cannot deliver), it is the wrong first choice.
- C. Prompt tuning requires the base model to ship with a factory-calibrated soft prompt; most open bases do not.
- D. Prompt tuning writes to the LM head, so it causes catastrophic forgetting on small bases.

### 11. You wrap a 7B base with `r=16` LoRA on all seven linears per block, train for a while, and run chapter 5's health check. The report says one representative layer has `r=16` but `eff_rank ≈ 4` and a very steep singular-value cliff after the 4th value. Training loss has plateaued. Chapter 5 orders four fixes to try, in a specific order. Which first fix matches the chapter?

- A. Immediately increase `r` to 32 — more capacity is always the first move.
- B. Add dropout to the LoRA path — low effective rank is a sign of overfitting.
- C. First try doubling `r` *as a diagnostic*: if `eff_rank` shifts to ~8 out of 32 and loss drops, you were rank-bound; if it stays at ~4 out of 32 and loss did not move, the task genuinely wants low rank and increasing `r` further is overpaying. Only after that do you (2) raise `alpha` to preserve `alpha / r`, (3) raise the LoRA-path LR, and (4) grow the dataset. Chapter 5 also frames the finding as potentially benign — "you overpaid for rank" is a signal to drop `r`, not to panic.
- D. Switch to IA³ — the task clearly wants per-channel scaling, not low-rank updates.

### 12. Your held-out eval regresses on *base capabilities* (MMLU, HellaSwag) after a LoRA run whose training loss looks fine. The adapter used `target_modules="all-linear"` on a recent `peft` version; `print_trainable_parameters()` reported a number ~2× higher than your attention+MLP math from chapter 1 predicted. Chapter 5 maps this symptom to a specific failure mode and names the first mitigation. Which pairing matches?

- A. Rank collapse; first mitigation is to halve `r`.
- B. Alpha mis-scaling; first mitigation is to lower the base LR by 10×.
- C. Target-module mis-selection — `"all-linear"` on some `peft` versions sweeps the LM head (and sometimes embeddings) into the target set. Partially retraining the LM head is where "which token to emit" lives, so hitting it with LoRA produces exactly the training-loss-great / base-eval-regressed pattern, a form of catastrophic forgetting via LoRA. First mitigation: remove the LM head / embeddings from `target_modules` and retrain *from scratch* (not from the regressed adapter).
- D. Template leak; first mitigation is a byte-diff of training vs. inference templates.

---

## Answer key

1. **B.** Chapter 1's "Things worth pausing on" explicitly notes: "The forward pass is written as two matmuls (`x @ A.T @ B.T`) rather than one (`x @ (B @ A).T`). At training time the two-matmul form is faster because you never materialize the `d_out × d_in` product. `B @ A` only shows up when you *merge* the adapter into the base — chapter 3." A, C, and D invent properties PyTorch autograd does not have.

2. **B.** Chapter 1's "A working `LoRALinear` in PyTorch" section calls out `B = 0` as the load-bearing choice: "`B = 0`, `ΔW = 0` at step 0, so the adapted model is *exactly* the base model on the first forward pass. Training then moves `B` (and `A`) away from that initialization." The deeper reason B's position matters for gradient flow at step 0 is a direct consequence of the chain rule on `B @ A` with one factor at zero; the reference choice keeps gradients flowing into both parameters on the first backward pass.

3. **C.** Chapter 1's "Alpha" section is explicit: "doubling alpha is (approximately) equivalent to doubling the learning rate on the LoRA parameters" and "if you change `r`, either scale `alpha` proportionally to keep `alpha / r` constant, or accept that you are also changing the effective learning rate." Chapter 5's "alpha mis-scaling" section names this exact bug as "the most common alpha-mis-scaling bug is copying a config's `alpha` between different `r` values" and prescribes `rslora` as a scaling-invariant alternative via `LoraConfig(use_rslora=True)`.

4. **A.** Chapter 1's "Whom the update actually reaches" is explicit: "If you want to change attention *patterns*, LoRA `q_proj` *and* `k_proj`." The rest of the paragraph covers the symmetric MLP argument. The trade-off (more params, more compute) is standard target-module math from the same chapter.

5. **B.** Chapter 2's "Line-by-line, what each argument buys you" names exactly three jobs for `prepare_model_for_kbit_training`: "(a) casts the LayerNorm parameters to FP32 for numerical stability, (b) casts the LM head output to FP32 for the same reason, (c) turns on `enable_input_require_grads()` so gradient checkpointing plays nicely with a frozen base. Do not skip it." A, C, and D invent behaviors.

6. **B.** Chapter 2's "Three techniques stacked together" section defines each component precisely as stated in B. NF4 quantiles of `N(0, 1)` are in "NF4: a 4-bit format matched to weight distributions"; the ~0.37 bits/weight savings for double quantization is in "Double quantization"; the paging story (CPU pinned memory + CUDA unified memory + slower optimizer step as the cost, surviving activation spikes as the benefit) is in "Paged optimizers." A reverses the NF4 definition, C is nonsense, and D confuses the three.

7. **B.** Chapter 2's "The QLoRA layer, mechanically" explicitly warns: "**quantization introduces a small forward-pass error**, and the LoRA update learns partly to *compensate* for that error. A QLoRA run's `B, A` values are subtly different from a full-precision LoRA run's `B, A` values, even on identical data and hyperparameters." Chapter 3's "When merging is the wrong call" lists the BF16-base-merge path as an option — "Dequantize the base to BF16, merge, keep the BF16 merged model as your serving artifact" — but does not promise bit-identical behavior.

8. **B.** Chapter 3's "Adapter combination: weighted sum" is explicit: "Under the hood this pre-computes a new `A`, `B` pair equal to the weighted sum. It is a real merge — not a soft mixture. Set expectations accordingly: the blended adapter is not `0.6 · f_support + 0.4 · f_sales` in output space; it is the model that results from applying the blended weight matrix. Sometimes that behaves as you hoped. Sometimes it does not. Always eval the combination separately." A, C, and D invent mechanics `peft` does not have.

9. **C.** Chapter 4's IA³ section lays this out directly. "Where IA³ shines" lists few-shot / very-low-data and "serving-side style tweaks that are close to the base's existing behavior." "Where IA³ falls off" says: "Domain adaptation that requires new capabilities. Multiplicative gates cannot conjure directions." And the summary-decision paragraph names LoRA as the default when expressive capacity matters.

10. **B.** Chapter 4's "Prompt Tuning" section cites Lester et al.'s central finding ("prompt tuning's effectiveness scales with base model size … at smaller models it lags full fine-tuning noticeably; at larger models (T5-XXL, 10B+ base) it approaches full-fine-tuning quality"). The "Where it falls off" bullet list names "Small bases (< 3B). Prompt tuning underperforms LoRA by a wide margin" and "Tasks that require weight-level adaptation. Same limitation as prefix tuning." The decision matrix row that recommends prompt tuning is explicitly "very-large base (70B+), light steering" — the exact opposite of the colleague's proposal.

11. **C.** Chapter 5's "Rank collapse / The fix, in order" lists the fix ladder in exactly this order: (1) try `r = 2r` as a diagnostic, (2) increase `alpha` to keep `alpha / r` constant, (3) increase LR on the LoRA path, (4) add more / more-diverse training data. The chapter also reframes the finding as "often less of a bug and more of a 'you overpaid for rank.' Detecting it lets you drop `r` and save memory / wall-clock without losing quality." A skips the diagnostic step; B solves a different problem; D is a different method entirely.

12. **C.** Chapter 5's "Target-module mis-selection / What each mis-selection looks like" names the all-linear-including-LM-head pattern: "Training loss looks great. Eval on held-out prompts regresses on tasks the base was already good at (base capabilities are being unlearned by hitting the embedding / LM head). Catastrophic forgetting via LoRA." The fix in the same chapter: "If eval regressed: remove the LM head / embeddings from the target set. Retrain from scratch (not from the regressed adapter)." Chapter 1 also warns up front: "Do not adapt the LM head or the embeddings by default."

---

## If you missed several

- Questions 1–4 missed: re-read [`01-lora-math-and-implementation.md`](../01-lora-math-and-implementation.md), especially "A working `LoRALinear` in PyTorch," "`r`, `alpha`, and target modules — the three knobs," and "Whom the update actually reaches," then revisit [`exercise-01`](../exercises/exercise-01-lora-from-scratch-and-against-peft.md).
- Questions 5–6 missed: re-read [`02-qlora-and-4bit-base-weights.md`](../02-qlora-and-4bit-base-weights.md), especially "Three techniques stacked together" and the line-by-line loader recipe, then revisit [`exercise-02`](../exercises/exercise-02-qlora-on-a-7b-base-single-gpu.md).
- Question 7 missed: re-read "The QLoRA layer, mechanically" in chapter 2 together with "When merging is the wrong call" in [`03-merging-and-multi-adapter-serving.md`](../03-merging-and-multi-adapter-serving.md).
- Question 8 missed: re-read [`03-merging-and-multi-adapter-serving.md`](../03-merging-and-multi-adapter-serving.md), especially "Adapter combination: weighted sum," then revisit [`exercise-03`](../exercises/exercise-03-adapter-merging-and-multi-adapter-routing.md).
- Questions 9–10 missed: re-read [`04-peft-methods-in-context.md`](../04-peft-methods-in-context.md), especially the IA³ and Prompt Tuning sections and the decision matrix, then revisit [`exercise-04`](../exercises/exercise-04-peft-methods-comparison-matrix.md).
- Questions 11–12 missed: re-read [`05-adapter-failure-modes.md`](../05-adapter-failure-modes.md), especially "Rank collapse / The fix, in order" and "Target-module mis-selection / What each mis-selection looks like," then run the one-shot LoRA health check from the same chapter.
