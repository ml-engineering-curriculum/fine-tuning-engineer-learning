# quiz-01: SFT Dataset Engineering Knowledge Check

**Format:** 12 multiple-choice questions.
**Covers:** chapters 1–7 of `mod-102-sft-dataset-engineering`.
**How to use:** answer every question before scrolling to the key. Each explanation names the chapter the question is drawn from. Distractors are written to sound plausible if you only skimmed — reason from the chapter's underlying rule, not from the phrasing.

The questions test whether you can *apply* the chapter's rules to a decision you would make on a real SFT run, not whether you can recite the chapter's prose.

---

## Questions

### 1. The LIMA paper (Zhou et al., 2023) fine-tuned LLaMA-65B on 1,000 hand-curated prompt–response pairs and matched much larger instruction sets on human preference. Chapter 1's takeaway is:

- A. 1,000 is approximately the right size for most SFT runs; above it, additional data stops helping.
- B. Curation quality dominates raw count once a very small floor is cleared; "more rows" is not the right axis to optimize.
- C. LIMA proved that synthetic data is unnecessary — human-authored sets at any size beat distilled ones.
- D. LIMA's result holds only for 65B+ bases; it does not generalize below that scale.

### 2. Your curation pipeline on a scraped multi-source SFT pool runs these stages: toxicity classifier, PII regex, schema validation, judge-model quality score, language ID, dedup, decontamination. The chapter's ordering rule is "cheap filters first so expensive filters see fewer rows." Which reordering is correct?

- A. judge-model → toxicity → decontamination → dedup → PII → language → schema.
- B. schema → language → PII → toxicity → judge-model quality → dedup → decontamination.
- C. decontamination → dedup → judge-model → toxicity → PII → language → schema.
- D. dedup → decontamination → schema → language → PII → toxicity → judge-model.

### 3. You are deduplicating a 200k-row SFT pool unioned from OpenAssistant, ShareGPT, and an Alpaca-style synthetic set. You run `datasketch` MinHash + LSH on `(prompt + response)` with word-3-gram shingles and 128 permutations at Jaccard ≥ 0.75, and get clean counts. Which claim about this setup is **wrong**?

- A. Dedup on `(prompt + response)` prevents dropping rows that share a common prompt but have meaningfully different responses.
- B. Word-3-gram shingling with 128 permutations at Jaccard 0.7–0.8 is in the range SlimPajama / The Stack pipelines publish.
- C. MinHash + LSH at 0.75 Jaccard is a strict superset of embedding-based semantic dedup; running semantic dedup afterwards would not find any additional duplicates.
- D. Very short responses ("Yes.", "No.") produce single-shingle sets where every pair looks like a duplicate — impose a minimum length before running MinHash.

### 4. A teammate loads OpenAssistant, ShareGPT, and Alpaca separately, deduplicates each source internally, labels each row with its source, and then unions the three sets into the training pool. The chapter calls this the "cross-source dedup trap." What specifically goes wrong?

- A. The per-source dedup breaks SPDX license propagation, because dedup drops are not logged with their source's license.
- B. A ShareGPT thread that reproduces an OpenAssistant conversation verbatim will survive, because each source only deduped against itself — the pool contains the same conversation twice under different source labels.
- C. The MinHash signatures from different sources are not comparable, so cross-source overlap is undetectable even in principle.
- D. Internal dedup at the source level produces lower-quality signatures than a unified pass, so the final dedup rate is systematically underreported.

### 5. Chapter 3 specifies the canonical decontamination recipe — word n-gram overlap, following Brown et al. (2020, GPT-3 appendix C) and the Llama 2 / 3 model cards. Which description of its defaults matches the chapter?

- A. `n = 4` strict / `n = 8` conservative; scan the prompt only; flag on any single-shingle overlap.
- B. `n = 8` conservative-catch (≥ ~1% of a row's n-grams overlap), `n = 13` strict near-verbatim (any overlap flags); scan both prompt and response.
- C. `n = 50` for all evals; scan the response only; the threshold is a fixed 10% for every eval.
- D. The recipe is MinHash Jaccard against the eval set, with no n-gram-overlap step.

### 6. Your synthetic Self-Instruct pipeline paraphrases heavily, and MT-Bench prompts are only ~1–3 sentences. You run the chapter's n=13 n-gram scan against MT-Bench and get zero flags. The chapter's reason you should not declare victory is:

- A. MT-Bench is judged by GPT-4, so n-gram overlap cannot measure contamination for it in principle.
- B. For short evals, paraphrases share no long n-gram even when the underlying item is identical; the chapter recommends adding an embedding-similarity pass for short evals (MT-Bench, GSM8K) on top of n-gram.
- C. n = 13 is reserved for MMLU; MT-Bench must use n = 3.
- D. MT-Bench contamination is impossible by construction because the 80 prompts are hand-written — the zero-flag result is the correct answer and no backstop is needed.

### 7. For an SFT training example, chapter 4's loss-masking invariant is "loss only on assistant tokens." A teammate's pipeline currently sets `labels[i] = -100` for every system and user token and leaves every other token active. Which of their resulting failure modes is predicted by the chapter?

- A. Turn terminators (`<|eot_id|>` / `<|im_end|>`) must be excluded from the loss; leaving them in teaches the model to stop prematurely.
- B. If the tokenizer has no pad token and the trainer sets `pad_token = eos_token`, every padded position now contributes an EOS target to the loss — the model learns to emit EOS everywhere unless padding is explicitly masked.
- C. The assistant-turn opener `<|start_header_id|>assistant<|end_header_id|>` must always be masked; leaving it active teaches hallucinated roles.
- D. Tool-response tokens should contribute to loss as targets; masking them is the chapter's definition of incorrect.

### 8. Your dataloader is set to `max_seq_length = 4096`. A multi-turn conversation renders to 4,200 tokens. The chapter ranks three truncation policies in order of preference. Which is the chapter's **first**-choice policy, and why?

- A. Right-truncate the tail of the assistant response — it is the simplest and the loss over the preserved tokens is still valid.
- B. Drop the row entirely — if it does not fit, it should not train; log the drop rate and raise `max_seq_length` or curate shorter examples if drops are high.
- C. Pad to 4,096 by removing the system prompt; the system prompt is the least load-bearing part of any conversation.
- D. Keep the row but replace the assistant response with a placeholder `[truncated]` string so the model learns to handle truncation gracefully.

### 9. A junior engineer proposes running Evol-Instruct on a Self-Instruct seed pool for 10 rounds instead of WizardLM's ~4 to produce a "much harder" dataset. Chapter 5 flags at least one specific failure mode this escalation amplifies. Which one?

- A. The teacher's response length drops with each round, so by round 10 responses are below the length filter.
- B. Instructions drift toward over-constrained convolution ("Write a Python function but not using recursion or loops or built-ins and explain it in Latin") and teacher error rates rise, both compounding across rounds; the resulting data is less useful, not more.
- C. Evol-Instruct can only run on classification tasks, so after round 4 it exhausts the pool and silently halts.
- D. The ROUGE-L dedup threshold changes per round, so pool growth becomes undefined past round 4.

### 10. You are choosing a teacher for a synthetic SFT pipeline. Your downstream intent is to release a commercially-usable open-weights model. Which choice is most consistent with chapter 5's licensing guidance?

- A. Use GPT-4; the OpenAI Terms of Use are easy to work around because the dataset gets re-licensed under Apache-2.0 at the point of publishing.
- B. Use Claude 3.5 Sonnet; Anthropic's Commercial Terms do not apply to synthetic data by default.
- C. Prefer an open teacher whose output license permits training and redistribution for your intended downstream use (e.g., NVIDIA's Nemotron-4 340B, released explicitly as a synthetic-data teacher; a Llama 3.1 release under its community license, read carefully); record the license string in the provenance record **before** generating.
- D. The teacher license does not propagate to the fine-tuned model, so the choice is purely a quality tradeoff — pick whichever teacher gives the best responses.

### 11. Your 100k mix is 40% general chat, 20% reasoning, 20% code, 5% tool use, 5% persona, and 10% safety refusals. Internal red-team passes say the model under-refuses, so a teammate proposes raising safety refusals to 30%. Chapter 6 identifies both failure modes on the safety-data spectrum. Which mitigation set does the chapter recommend instead of "add more refusals"?

- A. Add more refusal exemplars at the current template, remove the general-chat category to make room, and skip over-refusal measurement — over-refusal is a rare edge case.
- B. For each refusal category you train in, curate a *benign-request* pile the model must not refuse; keep refusals a small fraction of the mix; measure over-refusal explicitly (e.g., XSTest). The chapter calls this one of the two or three central tensions of SFT.
- C. Switch to curriculum training — all safety rows first, then everything else. This isolates the safety signal from general chat.
- D. Set the mix to 100% safety refusals for one epoch of warm-up, then revert — a short safety-only pass transfers the refusal behavior without forgetting.

### 12. You are writing the data section of a model card. One of your mix sources is a Hugging Face dataset marked `license: other` with no further details, and another is CC-BY-SA-4.0. Your redistribution intent is a public open-weights release. Chapter 7's position on both:

- A. `license: other` on the Hub is equivalent to Apache-2.0 unless the dataset card explicitly says otherwise. CC-BY-SA-4.0 is unrestricted for ML training.
- B. `license: other` or a missing license is effectively all-rights-reserved for legal purposes — the dataset should not be included without permission, regardless of its presence on the Hub. CC-BY-SA is a share-alike (copyleft) license; the derivative obligation is contagious and you must verify the resulting model can inherit it before including CC-BY-SA data in a public release.
- C. Neither of these matters at the SFT stage; licensing is only enforced at the pretraining layer.
- D. `license: other` is automatically CC-BY-NC, which is fine for public open-weights release as long as attribution is given.

---

## Answer key

1. **B.** Chapter 1 ("Why curation is more than 'run a filter script'") frames LIMA's result exactly this way: "The takeaway is not '1k is the magic number' — it is that curation quality dominates raw count once you clear a very small floor." A and D add constraints the chapter does not make; C over-generalizes and conflicts with chapter 5.

2. **B.** Chapter 1's filter stack is explicitly ordered "cheap filters run first so expensive filters see fewer rows": **structural → language → PII → toxicity → response quality (judge-model) → dedup → decontamination**. B is the only option in that order.

3. **C.** Chapter 2 is explicit that "Semantic dedup is *not* a strict superset of MinHash" — and vice versa. The chapter recommends running all three passes (exact → MinHash → semantic) in sequence precisely because each catches cases the others miss. A, B, and D are all correctly stated per the chapter.

4. **B.** Chapter 2's "cross-source dedup trap" names this exact failure: "a ShareGPT thread that reproduces an OpenAssistant conversation verbatim" survives per-source dedup. The fix the chapter prescribes is to **union all sources first, then dedup the pool**, labeling source afterwards. A, C, and D are plausible-sounding inventions.

5. **B.** Chapter 3 ("The n-gram overlap recipe") specifies `n = 8` as conservative-catch with a ≥1% row-level threshold, `n = 13` as strict (any overlap is a flag because random 13-gram collisions on non-boilerplate text are vanishingly rare), and that the scan should cover **both prompt and response** of the training row.

6. **B.** Chapter 3 ("Where n-gram overlap fails") lists paraphrasing as the first failure mode and prescribes exactly this: "An embedding-similarity pass on top of n-gram is prudent when your eval items are short (MT-Bench, GSM8K) or when you know your synthetic pipeline paraphrases heavily." A is wrong because contamination can inflate judged scores too; C and D are inventions.

7. **B.** Chapter 4's section on the loss invariant, point 4, warns that "if you set `pad_token = eos_token` ... you must mask pad positions or the model learns to emit EOS everywhere." A is backwards (the chapter says turn terminators **go in** the loss so the model learns to stop); C is backwards (the assistant-opener convention on modern templates is to **include** it in the loss); D is backwards (tool responses are context, not targets).

8. **B.** Chapter 4 ("Truncation: the silent quality killer") ranks the policies in decreasing preference: **1) Drop the row. 2) Left-truncate the prompt. 3) Sliding-window across turns.** Right-truncation is exactly the silent failure the chapter warns against — it eats the terminator and teaches the model to end mid-sentence.

9. **B.** Chapter 5's "Evol-Instruct caveats" names these two risks directly: "difficulty drift" (over-constrained convolution) and "teacher failure amplification" (harder prompts, more teacher mistakes, compounding across rounds). A, C, and D invent constraints the chapter does not describe.

10. **C.** Chapter 5's "The licensing question you must answer first" prescribes this exact pattern: resolve the license of the teacher's outputs before generation, prefer open teachers with permissive terms for the downstream use (Nemotron-4 340B is cited as "released explicitly to be a synthetic-data teacher with a permissive license for that use"; Llama 3.1 is cited with the caveat "read the license carefully"), and record the license string in the provenance record. A, B, and D contradict the chapter outright.

11. **B.** Chapter 6's "safety-data catastrophic forgetting tradeoff" names three mitigations: (i) curate a benign-request pile per refusal category to teach the boundary explicitly, (ii) keep refusals a small fraction of the mix because refusal exemplars are template-heavy and low-diversity, (iii) measure over-refusal with datasets like XSTest. The chapter also explicitly warns against task-clustered training (C) as a known cause of catastrophic forgetting.

12. **B.** Chapter 7's "License: other / no license" section states: "The presence of a dataset on the Hub is not a license grant. Datasets marked `license: other` or with no license are effectively **all rights reserved** for legal purposes; you cannot include them in a mix intended for redistribution without permission." The same chapter's "Creative Commons" section calls CC-BY-SA "share-alike (any derivative must inherit the CC-BY-SA license). Contagious; verify compatibility with downstream uses before mixing." A, C, and D are inventions that contradict the chapter.

---

## If you missed several

- Questions 1–2 missed: re-read [`01-curation-and-quality-filtering.md`](../01-curation-and-quality-filtering.md), focusing on "Why curation is more than 'run a filter script'" and "The filter stack," then run [`exercise-01`](../exercises/exercise-01-sft-data-quality-audit.md).
- Questions 3–4 missed: re-read [`02-deduplication.md`](../02-deduplication.md), with a focus on "The cross-source dedup trap" and the MinHash defaults block.
- Questions 5–6 missed: re-read [`03-eval-decontamination.md`](../03-eval-decontamination.md), especially "The n-gram overlap recipe" and "Where n-gram overlap fails," then run [`exercise-02`](../exercises/exercise-02-eval-set-decontamination.md).
- Questions 7–8 missed: re-read [`04-chat-templates-and-multi-turn.md`](../04-chat-templates-and-multi-turn.md), especially "The invariant: loss only on assistant tokens" and "Truncation: the silent quality killer," then run [`exercise-03`](../exercises/exercise-03-chat-template-and-multi-turn-formatting.md).
- Questions 9–10 missed: re-read [`05-synthetic-data-self-instruct-evol-instruct.md`](../05-synthetic-data-self-instruct-evol-instruct.md), especially "Evol-Instruct caveats" and "The licensing question you must answer first."
- Question 11 missed: re-read [`06-dataset-mixing.md`](../06-dataset-mixing.md), especially "The safety-data catastrophic forgetting tradeoff."
- Question 12 missed: re-read [`07-licensing-provenance-model-card.md`](../07-licensing-provenance-model-card.md), especially "The license buckets you will meet."
