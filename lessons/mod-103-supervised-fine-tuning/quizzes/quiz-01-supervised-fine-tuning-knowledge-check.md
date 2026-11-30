# quiz-01: Supervised Fine-Tuning End-to-End Knowledge Check

**Format:** 12 multiple-choice questions.
**Covers:** chapters 1–6 of `mod-103-supervised-fine-tuning`.
**How to use:** answer every question before scrolling to the key. Each explanation names the chapter the question is drawn from. Distractors are written to sound plausible if you only skimmed — reason from the chapter's underlying rule, not from the phrasing.

The questions test whether you can *apply* the chapter's rules to a decision you would make on a real SFT run, not whether you can recite the chapter's prose.

---

## Questions

### 1. A teammate claims that TRL's `SFTTrainer` implements a dedicated "instruction-following loss" that is distinct from the pretraining objective. Chapter 1's framing of SFT disagrees. Which description matches the chapter?

- A. SFT uses a sequence-level KL penalty against the base model's logits on top of cross-entropy.
- B. SFT is next-token cross-entropy on `(prompt, response)` conversations with `labels` set to `-100` on non-assistant tokens; the objective is the same one the base model was pretrained with, only the data distribution and the loss mask change.
- C. SFT replaces cross-entropy with a margin ranking loss between the gold response and sampled negatives.
- D. SFT computes cross-entropy on every token in the sequence but reweights assistant tokens 10× to prioritize them.

### 2. Chapter 1 enumerates three sanity checks you run before committing to a real training run. Which set matches the chapter?

- A. Benchmark the base on MMLU, run a 1-epoch LoRA warm-up, confirm `trainer.evaluate()` returns a finite number.
- B. Print one collated batch and verify `labels` masking; run one forward pass and confirm loss is finite and roughly 2–5 for a base model on well-formatted chat text; run a very short `max_steps=10` job and confirm loss decreases.
- C. Download three alternative base models to compare, verify GPU driver version, and confirm `wandb` login.
- D. Run a full pass through the dataset at `learning_rate=0` to establish an unbiased eval-loss baseline before training.

### 3. Your dataset is in `{"messages": [...]}` form and you rely on TRL's default masking path via `tokenizer.apply_chat_template(..., return_assistant_tokens_mask=True)`. Your tokenizer's chat template was hand-written and does not implement the `{% generation %}` block that marks assistant spans. Chapter 2 predicts a specific silent failure here. Which is it?

- A. `apply_chat_template` raises a `ValueError` at the start of training and refuses to tokenize.
- B. `assistant_masks` silently returns all 1s; every token — including the user prompt and scaffolding — contributes to the loss, so the model learns to mimic user turns as well as assistant turns. The chapter prescribes an assertion that `sum(assistant_masks) < len(assistant_masks)` at build time.
- C. The trainer falls back to `DataCollatorForCompletionOnlyLM` automatically with a reasonable default `response_template`.
- D. The loss is correctly masked but RoPE positions are wrong, causing gradient explosions in warmup.

### 4. You configure `per_device_train_batch_size=2`, `gradient_accumulation_steps=16`, on a single GPU (`world_size=1`), with `max_length=4096` and a packing efficiency of ~0.9. Which statement about this configuration is correct per chapter 2?

- A. The effective batch is 2 × 16 × 1 = 32 sequences, roughly 32 × 4096 × 0.9 ≈ 118k tokens per optimizer step; and the LR scheduler advances once per accumulated step, not once per micro-batch.
- B. The effective batch is 2 sequences per step; `gradient_accumulation_steps` only affects memory and has no effect on effective batch size.
- C. The trainer must be given `accumulated_learning_rate = learning_rate / gradient_accumulation_steps` manually, because TRL does not divide the per-micro-batch loss.
- D. With `packing=True` the effective batch is undefined, because each packed sequence contains an unknown number of examples.

### 5. `DataCollatorForCompletionOnlyLM` masks "everything before the first occurrence of a literal `response_template` string" in each example's `input_ids`. Chapter 2 names a specific case where this collator is the *wrong* tool. Which is it?

- A. Single-turn Alpaca-style data with a `### Instruction: … ### Response: …` separator.
- B. Multi-turn conversations with multiple assistant turns per example — the collator only masks before the *first* assistant turn, so the loss trains only on that turn and ignores every later assistant reply. Use the messages-format assistant-mask path instead.
- C. Any conversation with a system prompt — the collator cannot handle system content.
- D. Datasets with fewer than 1,000 rows — the string-match search is statistically unreliable below that threshold.

### 6. Chapter 3 anchors two starting-learning-rate ranges you should defend against before picking anything else. Which pair matches the chapter?

- A. Full-parameter SFT at 1e-3 to 5e-3; LoRA / QLoRA at 1e-5 to 5e-5.
- B. Both regimes at 5e-5 — the training loop does not care which parameters are trainable.
- C. Full-parameter SFT at 1e-5 to 5e-5 (e.g., Llama 2 SFT used 2e-5); LoRA / QLoRA at 1e-4 to 3e-4, because the adapter touches a fraction of a percent of the parameters and tolerates a much larger step.
- D. Full-parameter SFT at 1e-7 to 5e-7 to avoid catastrophic forgetting; LoRA / QLoRA at 1e-5 to 5e-5.

### 7. You set `save_steps=500`, `eval_steps=200`, `save_total_limit=3`, and `load_best_model_at_end=True` with `metric_for_best_model="eval_loss"`. Chapter 3 names a specific thing wrong with this configuration. Which is it?

- A. `save_total_limit=3` is incompatible with `load_best_model_at_end`; the flag must be `-1` for best-model loading to function.
- B. `metric_for_best_model="eval_loss"` requires `greater_is_better=True`; without it the trainer picks the worst checkpoint.
- C. `eval_steps < save_steps` and they do not divide evenly: the trainer evaluates at steps that it has not saved, so the "best" checkpoint identified by eval may not exist on disk. The chapter's rule is `save_steps == eval_steps` (or a small multiple), and this is the most common checkpoint-policy mistake.
- D. `save_total_limit=3` means the trainer keeps the three *best* checkpoints, which conflicts with cosine-schedule semantics.

### 8. Chapter 4's "two-plot rule" says: after a run, before running expensive downstream evals, look at *one* plot with *two* curves. Which two?

- A. Training loss and learning-rate schedule.
- B. Gradient norm and tokens-per-second throughput.
- C. Training loss (log-frequency through warmup) and eval loss (at every `eval_steps`) on the same axes. If the two curves do not match the healthy shape the chapter describes, no downstream eval will save the run.
- D. Cross-entropy on train and KL-to-base on eval.

### 9. A colleague shows you a loss curve where training loss decreases smoothly to ~0.3 while eval loss decreases for a while, bottoms out mid-run, and then begins to climb again. Per chapters 4 and 5, which diagnosis and first mitigation is correct?

- A. Suspiciously smooth curves — the mask is broken. Fix the mask before any training change.
- B. Textbook overfitting (chapter 4 pattern #3). First mitigation per chapter 5's ladder is to roll back to the eval-loss-minimum checkpoint — which `load_best_model_at_end=True` makes a config change rather than a code change — and only if that is insufficient, reduce epochs, then lower LR, then grow the dataset.
- C. Catastrophic forgetting. First mitigation is to switch to LoRA.
- D. Template leak. First mitigation is a byte-diff of training vs. inference template.

### 10. Your SFT run's training and eval loss both look healthy against chapter 4's shape guide. You then evaluate on MMLU and find the base model scores 45% while the SFT'd model scores 41% — a reproducible 4-point drop. Chapter 5 names this failure mode and prescribes a specific first step before changing any hyperparameters. Which is it?

- A. Over-refusal; the first step is to curate a benign-request pile and retrain.
- B. Template leak; the first step is to verify the terminator is in the loss.
- C. Catastrophic forgetting. The first step is *measurement* — never guess at forgetting; run the benchmark, report the number with a confidence interval, and confirm the delta is real. Only then descend the mitigation ladder (lower LR, LoRA, replay general data, fewer epochs).
- D. Under-training; the first step is to raise the peak LR.

### 11. Chapter 5 says the symmetric "positive leak" / "negative leak" variants of template leak are both signs of the same underlying bug class. Which root cause is listed **first** in the chapter's mitigation ladder, and what is the specific fix?

- A. Training template and inference template differ by a byte; fix by hand-authoring a new inference template.
- B. The turn terminator (`<|eot_id|>`, `<|im_end|>`, or equivalent) was masked to `-100` in your training labels, so the model never learned to emit it. Decode a training batch and confirm the terminator is in the loss; if it is not, fix the mask before any further training.
- C. The learning rate was too high during warmup, causing the model to forget the terminator token embedding. Fix by halving the LR.
- D. The base model's `tokenizer.json` is corrupted. Fix by re-downloading from the Hub.

### 12. You are assembling the six-section run manifest from chapter 6. Which of the following is consistent with the chapter's prescription?

- A. Pin the base model and tokenizer by *name* (`meta-llama/Llama-3.2-1B`) — the revision hash is implementation detail and introduces unnecessary coupling.
- B. The `training` section should be a hand-transcribed YAML of the config values you intended; transcribing from memory is fine because the trainer defaults do not change between versions.
- C. The `env` section needs only Python and CUDA versions; package versions are too volatile to pin.
- D. Pin base model + tokenizer by revision hash (open repos are mutable; a `tokenizer_config.json` push can silently change the chat template); freeze the `training` section from `trainer.args.to_dict()`, not by hand; capture the full `pip freeze` output into `env`; emit the manifest *before* `trainer.train()` so a crashed run still has one. The practical reproducibility target is same-shape loss curves and eval numbers within ~1 percentage point — not bit-identical.

---

## Answer key

1. **B.** Chapter 1 ("What SFT actually is, in one sentence") states this explicitly: "Supervised fine-tuning is next-token cross-entropy on a curated set of `(prompt, response)` conversations, with the loss masked so only the response tokens contribute to the gradient. The training objective is the same one the base model was pretrained with." A, C, and D invent objectives the chapter does not describe (and C is closer to a preference-optimization loss, which chapter 1 explicitly contrasts SFT against).

2. **B.** Chapter 1's "Sanity checks to run before the first `train()`" lists exactly these three: print one collated batch to verify the mask, run one forward pass and confirm a finite loss in a sane range (2–5 on a base over well-formatted text), and run a `max_steps=10` short run to confirm loss decreases at all. The chapter frames them as catching "90% of the 'the run finished but the model is broken' bugs."

3. **B.** Chapter 2 ("Messages format with the tokenizer's assistant mask") warns: "the template does not support `return_assistant_tokens_mask`, in which case the mask silently becomes all-1s and the model trains on every token including the user's prompt." The chapter prescribes the exact assertion in option B as a build-time check. A overstates the failure (it is silent, not loud); C invents a fallback that TRL does not do; D is unrelated.

4. **A.** Chapter 2's "Effective batch size and gradient accumulation" gives the formula `effective_batch_size = per_device_train_batch_size × gradient_accumulation_steps × world_size`, and `effective_tokens_per_step ≈ effective_batch_size × max_length × packing_efficiency`. The same section also warns: "the scheduler advances once per accumulated step, not once per micro-batch." B and C are the exact bugs the chapter calls out; D is wrong — packing's effect is captured by the packing-efficiency factor, not by making the quantity undefined.

5. **B.** Chapter 2's "Prompt / completion format with `DataCollatorForCompletionOnlyLM`" lists two footguns and names this specific one: "`DataCollatorForCompletionOnlyLM` masks everything before the *first* occurrence of the response template. For multi-turn conversations, that trains only on the first assistant turn. Use the messages format above for multi-turn." A is where the collator is *right*; C and D invent constraints the chapter does not mention.

6. **C.** Chapter 3 ("The hyperparameter that decides most of the outcome") pins the two ranges exactly as C states, citing Llama 2 SFT (2e-5), Tülu, Zephyr, OpenHermes clustering in 1e-5 to 2e-5, and the LoRA (Hu et al., 2021) rationale for the higher LoRA range: "the small trainable adapter can — and should — take a much larger step than the full parameter count would tolerate." A, B, and D invert, flatten, or wildly rescale the ranges.

7. **C.** Chapter 3 ("Checkpoint cadence") calls this out as "the single most common mistake in checkpoint policy": "An `eval_steps` that is smaller than `save_steps` and does not divide it evenly means the 'best' checkpoint may be an unsaved one. Set `save_steps == eval_steps` or a small multiple of it." A, B, and D invent constraints that the Hugging Face `Trainer` does not have.

8. **C.** Chapter 4 ("The two-plot rule") is explicit: "When you finish a run, the first thing you look at is one plot with two curves on it: training loss (with heavy log frequency during warmup, standard frequency after) and eval loss (at every `eval_steps`)." The chapter's point is that these two curves together carry nearly every training-loop diagnosis, which is why they come *before* expensive downstream evals.

9. **B.** Chapter 4 pattern #3 ("Train loss decreases, eval loss increases mid-run") names this as "classic overfitting" and sends you to chapter 5. Chapter 5's overfitting mitigation ladder begins: "1. Roll back to the eval-loss-minimum checkpoint. `load_best_model_at_end=True` from chapter 3 makes this a config change, not a code change. Costs nothing and often is enough. 2. Reduce epochs. … 3. Lower LR …". A, C, and D are different failure modes with their own ladders.

10. **C.** Chapter 5 ("Failure mode 2: catastrophic forgetting") says explicitly that this failure is "not visible in the loss curve" and that "The mitigation ladder is different from overfitting's: (1) *measure* is not optional here because the run's loss curve won't tell you." Only after measurement — report the delta with a confidence interval — do you proceed to lower LR, switch to LoRA, add general-domain replay data, etc.

11. **B.** Chapter 5's "Failure mode 3: template leak" mitigation ladder begins: "Decode a training batch and confirm the turn-terminator is in the loss. Chapter 2 assertion. If it is not, fix your mask; do not proceed with any run." The byte-diff of training vs. inference templates (A's phrasing is also wrong anyway — the fix is to match the documented template, not hand-author a new one) is step 2, not step 1. C and D are fabrications.

12. **D.** Chapter 6 ("The run manifest: what has to be in it") prescribes all four of these behaviors: pin by revision hash because "open model repos are mutable" and "a run pinned only to `meta-llama/Llama-3.2-1B` is not reproducible next week"; freeze `trainer.args.to_dict()` rather than hand-transcribing; capture `pip freeze` into `env` and ship `requirements.lock`; and "Emit the manifest *before* `trainer.train()` starts. If the run fails, you still have a manifest describing what you attempted." The chapter also sets the reproducibility target at "same-shape loss curves and eval numbers within a percentage point — not bit-identical." A, B, and C are the exact mistakes the chapter is written to prevent.

---

## If you missed several

- Questions 1–2 missed: re-read [`01-sft-training-loop-anatomy.md`](../01-sft-training-loop-anatomy.md), focusing on "What SFT actually is, in one sentence" and "Sanity checks to run before the first `train()`".
- Questions 3–5 missed: re-read [`02-masking-packing-and-effective-batch-size.md`](../02-masking-packing-and-effective-batch-size.md), especially "The three routes to a masked label tensor in TRL" and "Effective batch size and gradient accumulation," then revisit [`exercise-02`](../exercises/exercise-02-masking-and-packing-correctness.md).
- Questions 6–7 missed: re-read [`03-learning-rate-warmup-and-checkpoint-cadence.md`](../03-learning-rate-warmup-and-checkpoint-cadence.md), especially "The hyperparameter that decides most of the outcome" and "Checkpoint cadence".
- Questions 8–9 missed: re-read [`04-reading-loss-curves.md`](../04-reading-loss-curves.md), especially "The seven common deviations" and "The two-plot rule".
- Questions 10–11 missed: re-read [`05-overfitting-forgetting-template-leak.md`](../05-overfitting-forgetting-template-leak.md), especially "Failure mode 2" and "Failure mode 3", then revisit [`exercise-04`](../exercises/exercise-04-catastrophic-forgetting-investigation.md).
- Question 12 missed: re-read [`06-reproducibility-and-the-training-report.md`](../06-reproducibility-and-the-training-report.md), especially "The run manifest: what has to be in it" and "Producing the manifest without pain".
