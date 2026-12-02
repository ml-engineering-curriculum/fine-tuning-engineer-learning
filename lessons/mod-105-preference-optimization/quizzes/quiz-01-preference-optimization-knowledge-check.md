# quiz-01: Preference Optimization Knowledge Check

**Format:** 12 multiple-choice questions.
**Covers:** chapters 1–7 of `mod-105-preference-optimization`.
**How to use:** answer every question before scrolling to the key. Each explanation names the chapter the question is drawn from. Distractors are written to sound plausible if you only skimmed — reason from the chapter's underlying rule, not from the surface phrasing.

The questions test whether you can *apply* the chapter's rules to a decision you would make on a real preference-optimization run, not whether you can recite the chapter's prose.

---

## Questions

### 1. A colleague argues "if SFT trains on the chosen response via cross-entropy and the chosen response was indeed preferred, SFT and DPO should produce indistinguishable models on the same dataset." Chapter 1 names three specific things SFT cannot express that DPO can. Which option matches the chapter's argument?

- A. SFT and DPO are indeed equivalent under cross-entropy; the choice is purely about operational ergonomics (reference model, memory).
- B. SFT cannot express (i) that one plausible response is *better than* another when both look valid, (ii) behavior defined relative to alternatives like "be more concise than last time," and (iii) a gradient on responses the current policy actually generates — because SFT's target is a single fixed string, not a comparison between a winner and a loser. Chapter 1 names these as the three gaps motivating the InstructGPT recipe.
- C. SFT cannot be done at BF16 precision; DPO requires BF16; so the numerical dynamics differ.
- D. SFT and DPO use different tokenizers by construction; DPO's tokenizer adds a preference-marker token that SFT's does not.

### 2. The Bradley-Terry model (chapter 1) assigns `P(y_w > y_l | x) = σ(r*(x, y_w) − r*(x, y_l))`. A new hire reads the chapter and proposes a sanity-check assertion: "after training our RM, we should verify that for every pair in the training set, `r_φ(x, y_w)` is a *positive* number and `r_φ(x, y_l)` is a *negative* number." Why is this assertion wrong per chapter 1 and chapter 3?

- A. The assertion is correct; TRL's `center_rewards_coefficient` explicitly enforces this.
- B. Only the *difference* `r_φ(x, y_w) − r_φ(x, y_l)` enters the Bradley-Terry likelihood — adding a constant to every reward leaves every pairwise probability unchanged. Reward is defined only up to an additive constant, so the *absolute* sign of the chosen or rejected reward is meaningless. Chapter 3 restates this: "the absolute value of a reward is meaningless; only ranking matters."
- C. Rewards are always positive by construction of the reward head's `softplus` activation.
- D. The RM uses two separate heads (one for chosen, one for rejected), so the two scalars live on different number lines and cannot be compared.

### 3. Your preference set (from `HuggingFaceH4/ultrafeedback_binarized`) shows median `chosen` length of 310 tokens and median `rejected` length of 180 tokens on the training split. A teammate says "keep the raw set; longer *is* usually better, we'll let the model learn that." Chapter 2 names a specific well-documented failure this causes and three ordered mitigations. Which option most closely matches the chapter?

- A. Length is orthogonal to preference; the 70/40 token-count delta reflects content quality and is not a concern.
- B. Length correlates with chosen-ness in HH-RLHF / UltraFeedback; Singhal et al., 2023 showed that a *trivial* length-based scorer beats a nontrivially-trained RM on a nontrivial fraction of eval pairs. The three ordered mitigations: (1) filter pairs where `len(y_w) > 2·len(y_l)` or `< 0.5·len(y_l)`, (2) length-balance so "chosen longer" and "chosen shorter" are roughly equal, (3) use a length-normalized objective such as SimPO. Do at least one; all three for a production run.
- C. Dropping any pair is data destruction; the correct fix is always to triple the dataset so the signal averages out.
- D. Length bias is specific to human-labeled sets; LLM-judged sets like UltraFeedback are immune because GPT-4 is length-neutral.

### 4. You train a reward model with LoRA and your `print_trainable_parameters()` output lines up with the chapter-1 attention-only math exactly. After one epoch, eval pairwise accuracy is 52% — essentially random. You verify the dataset loads correctly; the issue is in your `LoraConfig`. Chapter 3 names two specific load-bearing lines for RM-with-LoRA that beginners miss. Which pairing matches?

- A. You forgot `lora_dropout=0.1` and `bias="none"`; without them the adapter cannot converge on a classification task.
- B. You forgot (a) `task_type=TaskType.SEQ_CLS` — leaving the default `CAUSAL_LM` makes `peft` wire the loss incorrectly — and (b) `modules_to_save=["score"]` (or whatever the head name is for your architecture). Without `modules_to_save`, the randomly-initialized scalar reward head is frozen (or LoRA-adapted, which is equivalent to frozen for a from-scratch head) and never trains. Result: ~50% pairwise accuracy regardless of the backbone.
- C. You forgot to set `num_labels=2`; the Bradley-Terry loss requires a two-class classifier.
- D. You trained on BF16; reward models require FP32 by numerical constraint of the Bradley-Terry loss.

### 5. In a PPO-RLHF run, `objective/kl` grows roughly linearly from 0 to ~40 nats across the first 300 steps, `objective/rlhf_reward` climbs smoothly, and `objective/entropy` crashes toward zero by step 200. Qualitative samples at step 300 show the policy outputting the same 40-token string on nearly every prompt. Chapters 4 and 7 both name this fingerprint. What is happening and what is the first fix?

- A. Normal convergence; let it run longer and the entropy recovers.
- B. KL collapse / mode collapse: the reward gradient has overwhelmed the KL penalty, the policy has diverged far from `π_ref`, and entropy has crashed to a very narrow (often single-mode) distribution. Chapter 7's first fix: raise `kl_coef` (or switch to an adaptive KL controller tracking a target KL like 6 nats per response), optionally add an entropy bonus, drop LR, shorten `response_length`. Chapter 4 names the entropy-crash-plus-rising-KL combination as *the* diagnostic.
- C. The value head is misfit; retrain the value head from scratch and continue PPO.
- D. Reward hacking exclusively; the fix is to swap to a different reward model.

### 6. Chapter 4 lists four "common PPO bugs with distinctive fingerprints." You run a small PPO and the reward model's scores on rollouts are *randomly distributed* (near-zero correlation with content quality) even though the same RM scored 75% pairwise accuracy on its own held-out preference set. Which of chapter 4's bugs matches, and what is the first thing to check?

- A. Reward scale drift: standardize the reward inside the PPO loop.
- B. Reference model not disabled: the policy's rollouts are now the reference.
- C. RM tokenizer / chat-template mismatch: the policy concatenates `prompt + rollout` with a chat template different from what the RM was trained on, so the RM sees out-of-distribution inputs and scores them essentially randomly. First check: tokenize a fixed `(prompt, response)` pair with both tokenizers / templates, byte-diff the results, confirm they match; fix the one that drifted.
- D. Wrong padding side: `tokenizer.padding_side = "right"` instead of `"left"`.

### 7. You read the DPO derivation in chapter 5 and notice the `β · log Z(x)` partition-function term disappears in the final loss. A teammate asks "but where did it go? It was in the expression for `r*(x, y)`." Which explanation matches the chapter's derivation?

- A. The `log Z(x)` term is approximated with a Monte Carlo sample from `π_ref` during training; it is not literally zero, only negligible in expectation.
- B. The DPO loss evaluates the *difference* of rewards on `y_w` and `y_l` for the *same* prompt `x`. `β · log Z(x)` is a function of `x` only, so it appears on both sides of the Bradley-Terry subtraction `r*(x, y_w) − r*(x, y_l)` and cancels exactly. This is why DPO needs no sampling: the intractable partition function marginalizes out analytically within each pair.
- C. The DPO paper replaces `Z(x)` with a learned auxiliary scalar head on the policy; TRL's `DPOTrainer` trains it jointly.
- D. The term is dropped as a practical approximation; this is one of the reasons DPO slightly underperforms exact PPO-RLHF on some benchmarks.

### 8. Chapter 5 lists a DPO failure where "both `logps/chosen` and `logps/rejected` drop steeply during training" even though `rewards/margin` keeps growing. A new hire sees it in their run and proposes "lower `β` so the margin can grow faster and the issue will resolve." Which chapter-5 diagnosis and fix matches?

- A. Lower `β` will indeed resolve it; the margin is the only metric that matters.
- B. "Log-prob deflation": the margin is preserved because `logps/rejected` drops faster than `logps/chosen`, but chosen is *also* dropping — the model is becoming less confident about everything. Lowering β would make it worse (looser KL anchor lets both log-probs fall further). Chapter 5's fixes, in order: raise β (tighter KL), add an SFT-auxiliary loss on the chosen side (the CPO recipe from chapter 6, or Pal et al., 2024's DPO+SFT), reduce LR, or switch to KTO which uses a different loss structure.
- C. The fix is to switch to IPO; log-prob deflation is a Bradley-Terry-shaped-loss artifact that IPO's squared loss fixes.
- D. Log-prob deflation is a hardware bug in `bitsandbytes` 4-bit kernels; the fix is to drop QLoRA.

### 9. You have 30k thumbs-up / thumbs-down signals collected from a deployed chatbot — one label per response, not paired. Your teammate proposes "just randomly pair a thumbs-up with a thumbs-down per prompt and run DPO; a pair is a pair." Chapter 6 argues against this. Which argument matches?

- A. The pairing idea is fine; DPO handles noisy pairs well.
- B. Random pairing across unrelated prompts throws away the per-prompt preference structure DPO assumes (chosen and rejected must respond to the *same* prompt — chapter 2 is explicit) and fabricates comparisons that were never made. KTO (Ethayarajh et al., 2024) exists exactly for this unpaired case: the Kahneman-Tversky loss works on `{prompt, completion, label: bool}` rows, with `desirable_weight ≈ 1` and `undesirable_weight ≈ (n_desirable / n_undesirable)` to balance the gradient. Chapter 6 flags KTO as the appropriate first choice for unpaired product-signal data.
- C. The pairing idea is fine for the DPO loss but ORPO is the correct method for thumbs-up/down data.
- D. Thumbs-up/down data cannot be used for preference optimization at all; the only option is to re-collect paired annotations.

### 10. Chapter 6 says SimPO's `β` and DPO's `β` "mean different things in the two objectives." A teammate on your team copies `β = 0.1` from the DPO default into a SimPO run and the loss immediately saturates near zero with no learning. What is going on per chapter 6, and what defaults does the paper recommend?

- A. The teammate used the wrong trainer class; `β` is identical across both.
- B. DPO's `β` scales the raw log-ratio `log(π_θ / π_ref)` inside the sigmoid; SimPO's `β` scales a *length-normalized* average log-probability `(1/|y|) · Σ_t log π_θ(y_t|·)`. Because the length-normalized quantity has a much smaller magnitude than the raw log-ratio, SimPO's working `β` is substantially larger — Meng et al., 2024's defaults are `β = 2.0` and `simpo_gamma = 1.0`. At `β = 0.1` the SimPO margin is tiny, the sigmoid sits near 0.5, and the gradient vanishes.
- C. SimPO requires `β = 0` always; the reference-free margin is all you need.
- D. SimPO was designed to be `β`-free; TRL's implementation ignores the `β` argument and the apparent no-learning is a bug in older TRL versions.

### 11. You run GRPO on a math-word-problem set with a rule-based verifier (checks the final numeric answer). Training is stable for 500 steps; then you notice that `fraction of groups with zero-variance reward` has been climbing and sits at 42% by step 600. The policy's correctness on the held-out math set is flat. Chapters 6 and 7 both name this. What is happening and what is the first fix?

- A. The model has mastered the task; zero-variance groups mean every sample gets the reward.
- B. Nothing to fix; GRPO always has some zero-variance groups and 42% is fine.
- C. With no value model, GRPO's baseline is the *group* of K samples. If all K samples for a prompt get the same reward (e.g., all fail on a hard prompt and score 0, or all succeed and score 1), the group-relative advantage is zero and no gradient flows for that prompt. Chapter 6: "if the group is uniformly bad (all K responses fail the verifier), you have zero variance and no learning signal on that prompt. Filter or resample." Chapter 7 reinforces: high zero-variance-group fraction means prompt difficulty is misaligned with the current policy — either filter prompts whose current pass-rate is 0 or 1, or raise K, or mix in easier/harder prompts.
- D. The fix is to drop the KL penalty — the KL penalty is zeroing out the gradient. GRPO does not need a KL penalty.

### 12. Chapter 7 claims the single hardest preference-optimization failure to detect is "the one where the RM reward climbs monotonically and the policy is nonetheless getting worse" (reward hacking / Goodhart). A new hire asks "why can't we just watch for the climb and stop if it looks suspicious?" Which option matches chapter 7's answer about the *detection* constraint, and names the mitigation it prescribes as "the best"?

- A. You can stop based on the climb alone; reward hacking always presents with a visibly pathological reward curve.
- B. You cannot detect reward hacking with your own reward model — by construction, the RM says the responses are getting better, that is the definition of the failure. You *must* compare against an *independent* signal: a different judge (stronger LLM, independent RM, or a held-out human eval); without one, you are flying blind. Chapter 7: "The best mitigation is *knowing when to stop*. Log an independent eval; watch it; when it plateaus, stop the run." Secondary mitigations (raise KL, ensemble the RM, iterative RM refresh, switch to a length-normalized or verifiable-reward method) all come after having the independent signal.
- C. The fix is to always use GRPO with a verifiable reward; reward models are inherently unsafe.
- D. The fix is to train the RM to larger capacity; a 70B RM cannot be hacked.

---

## Answer key

1. **B.** Chapter 1's "Why SFT is not enough" lists exactly these three gaps: no signal for what is "better" between two plausible responses; no way to express behavior defined relative to alternatives; and no gradient on responses the current policy generates. A, C, D invent constraints the chapter does not make.

2. **B.** Chapter 1's "The Bradley-Terry model" states: "only the *differences* between rewards matter — adding a constant to every `r_i` leaves every pairwise probability unchanged. Reward is defined up to an additive constant." Chapter 3's "The Bradley-Terry loss, worked out" repeats this: "the *absolute* value of a reward is meaningless; only ranking matters." `center_rewards_coefficient` keeps the scale sane across runs but does not enforce a sign.

3. **B.** Chapter 2's "Length bias — the specific failure worth naming" quotes Singhal et al., 2023's finding and names the three ordered mitigations in exactly this order: "1. Filter pairs where the length delta is extreme. 2. Length-balance the training set. 3. Use a length-normalized method [SimPO]." Chapter 6's "SimPO" section reinforces the third option.

4. **B.** Chapter 3's "RM training with PEFT" explicitly calls out *both* load-bearing settings: "`task_type=TaskType.SEQ_CLS`. If you leave this at the default `CAUSAL_LM`, `peft` will not correctly wire the loss" and "`modules_to_save=["score"]`. The scalar reward head *must* be fully trainable — you cannot LoRA a randomly-initialized output head and expect it to converge." The 52%-pairwise-accuracy fingerprint matches a from-scratch frozen head.

5. **B.** Chapter 4's diagnostics section lists both halves of the fingerprint: `objective/kl` growing fast and unboundedly ("KL blew up... reward hacking or catastrophic mode collapse is imminent") and `objective/entropy` crashing ("mode collapse. The policy is producing a very narrow distribution — often the same response over and over. Common when KL penalty is too weak"). Chapter 7's "KL collapse / Mitigations" prescribes the ordered fixes exactly as B describes.

6. **C.** Chapter 4's "Common bugs and their fingerprints" lists this precisely: "RM tokenizer mismatch. The RM was trained with a specific chat template; if the PPO loop concatenates prompt + rollout in a different template, the RM sees an out-of-distribution input and scores it randomly. Assert the chat template matches by tokenizing a fixed prompt with both tokenizers and diffing." A, B, D are the other three bugs in the same list — each has a different fingerprint than the "RM scored well on its own data, badly in PPO" pattern.

7. **B.** Chapter 5's derivation is explicit: "The `β · log Z(x)` term appears on both sides of the subtraction and cancels — the same prompt gives the same partition." This is the whole reason DPO can skip the reward model and the rollouts: the intractable partition function is prompt-indexed and marginalizes out within each pair. Neither Monte Carlo sampling nor a learned Z-head exists in the DPO loss.

8. **B.** Chapter 5's "Log-prob deflation" names this exactly: "Both `logps/chosen` and `logps/rejected` drop steeply during training, and the model starts producing degenerate outputs ... The margin is preserved because rejected drops faster than chosen." Fixes in order: "(a) higher `β`, (b) add an SFT-loss auxiliary term, (c) reduce LR, (d) switch to KTO." Lowering β is the *opposite* of the right move. IPO is the fix for a different failure (DPO overfitting via Bradley-Terry margin saturation).

9. **B.** Chapter 2's "The chosen response must actually be better" says pairs must respond to the same prompt; cross-prompt random pairing is a documented data bug. Chapter 6's "KTO" section names KTO as the method specifically built for unpaired labels with the asymmetric Kahneman-Tversky loss and the `desirable_weight / undesirable_weight` recipe. Chapter 6 also includes "Unpaired thumbs-up/down data → KTO" as a row in the decision matrix.

10. **B.** Chapter 6's "SimPO" section defines the SimPO reward as `(β / |y|) · Σ_t log π_θ(y_t | ...)` and notes `simpo_gamma` is the explicit margin. The chapter 6 bullet "SimPO's `β` is not DPO's `β`" and "use `β = 2.0` and `simpo_gamma = 1.0` as the paper defaults" describes exactly the failure in the question. Exercise 05's starter guidance repeats the same warning.

11. **C.** Chapter 6's "GRPO — When to be careful" is explicit: "With no value model, if the group is uniformly bad (all K responses fail the verifier), you have zero variance and no learning signal on that prompt. Filter or resample." Chapter 7's fingerprint table lists "Verifier reward flat but eval score climbs (GRPO) → verifier gaming / zero-variance groups → strengthen verifier; audit failures." Dropping the KL penalty (D) would make KL collapse more likely, not less.

12. **B.** Chapter 7's "Reward hacking / The fingerprint" states: "**you cannot detect reward hacking with your own reward model.** By construction, the RM says the responses are getting better — that is the definition of the failure. You *have* to compare against an independent signal — a different judge, human eval, or a held-out task the RM was not trained on." The "best mitigation is knowing when to stop" quote appears verbatim at the end of the mitigations list. C and D are over-prescriptions; the chapter is clear that the independent eval is the primary tool.

---

## If you missed several

- Questions 1–2 missed: re-read [`01-from-sft-to-preferences.md`](../01-from-sft-to-preferences.md), especially "Why SFT is not enough" and "The Bradley-Terry model."
- Question 3 missed: re-read [`02-preference-pair-datasets.md`](../02-preference-pair-datasets.md), especially "Length bias — the specific failure worth naming," then revisit [`exercise-01`](../exercises/exercise-01-preference-pair-dataset-construction.md).
- Question 4 missed: re-read [`03-reward-modeling.md`](../03-reward-modeling.md), especially "RM training with PEFT" and the `modules_to_save` discussion, then revisit [`exercise-02`](../exercises/exercise-02-reward-model-training.md).
- Questions 5–6 missed: re-read [`04-ppo-rlhf.md`](../04-ppo-rlhf.md), especially "Reading the diagnostics" and "Common bugs and their fingerprints," then revisit [`exercise-03`](../exercises/exercise-03-ppo-rlhf-run.md).
- Questions 7–8 missed: re-read [`05-dpo.md`](../05-dpo.md), especially "The derivation" and "DPO's specific failure modes," then revisit [`exercise-04`](../exercises/exercise-04-dpo-run-and-comparison-to-ppo.md).
- Questions 9–11 missed: re-read [`06-modern-preference-family.md`](../06-modern-preference-family.md), especially the KTO, SimPO, and GRPO sections and the decision matrix, then revisit [`exercise-05`](../exercises/exercise-05-orpo-kto-simpo-grpo-survey-experiment.md).
- Question 12 missed: re-read [`07-failure-modes.md`](../07-failure-modes.md), especially "Reward hacking" and "The failure catalog at a glance," then run the failure-mode drill in [`lab-02`](../labs/lab-02-preference-failure-mode-diagnostics-drill.md).
