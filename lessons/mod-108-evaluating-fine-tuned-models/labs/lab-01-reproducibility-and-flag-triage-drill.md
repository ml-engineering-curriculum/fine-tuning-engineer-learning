# lab-01: Reproducibility and Flag Triage Drill

**Estimated duration:** 50 minutes.
**Companion chapters:** [`01-evaluation-landscape.md`](../01-evaluation-landscape.md) ("What 'reproducible eval' actually means"), [`02-lm-evaluation-harness.md`](../02-lm-evaluation-harness.md) ("The four things every invocation specifies," "Chat template and few-shot: the interaction that eats afternoons," "Reading the results JSON," "Sanity checks before you trust a number"), and [`07-eval-pitfalls-and-handoff.md`](../07-eval-pitfalls-and-handoff.md) (pitfalls 1–5).

## Objective

Build the judgment muscle chapter 1's eight-pin reproducibility list and chapter 2's flag matrix assume. You are handed a batch of **10 realistic `lm_eval` reports** — commands, results-JSON excerpts, model-card quotes, and one-line cross-run deltas — and you have to walk each one through the triage pipeline: identify which of chapter 1's eight dimensions is drifting (or missing), decide whether the reported number is *reproducible*, *comparable* to the reference it is being compared against, both, or neither, and prescribe the specific fix chapter 2 or chapter 7 names. Leave this lab able to open any eval report and defend "trust this delta" or "do not trust this delta" without rerunning a single task.

This is **pure judgment work, no GPU, no training, no eval run**. It does not duplicate [`exercise-01`](../exercises/exercise-01-lm-eval-harness-baseline-vs-tuned.md) (which runs the actual six-task suite against a base + tuned pair and produces the delta table), [`exercise-05`](../exercises/exercise-05-release-gate-eval-report.md) (which packages the gate), or [`lab-02`](lab-02-release-gate-statistics-arithmetic-drill.md) (which drills the statistics layer). Here you are only inspecting pre-generated artifacts and classifying them.

## Prerequisites

- No code required; you will annotate a Markdown table and produce a short triage report.
- Optionally Python 3.10+ with `pyyaml` if you want to validate the manifest snippets you emit — a one-line `python -c "import yaml; yaml.safe_load(open('...'))"` check catches obvious typos.
- You have read chapter 1's "What 'reproducible eval' actually means" (the eight pinned dimensions), chapter 2's "Chat template and few-shot" interaction table, chapter 2's "Reading the results JSON" field-by-field, and chapter 7's pitfalls 1–5.

## Steps

### Step 1 — Commit the eight reproducibility dimensions

Chapter 1's "What 'reproducible eval' actually means" section lists eight things that must be pinned for a number to be reproducible. Save as `reproducibility_pins.md`:

```markdown
A reported eval number is reproducible iff all eight of these are fixed:

1. **Model artifact.** The exact adapter / merged checkpoint hash (SHA of the safetensors files, not just "model v3").
2. **Tokenizer.** Same version, same special tokens, same chat template.
3. **Prompt template.** Byte-identical between runs. `lm-evaluation-harness` pins this per task; task-specific evals must pin it too.
4. **Sampling parameters.** Temperature, top-p, top-k, max_new_tokens, stop tokens.
5. **Random seed.** Where sampling is used, fixed. Log-likelihood tasks ignore it; generation tasks and judged evals do not.
6. **Task version.** `lm-evaluation-harness` tasks are versioned; a v1 → v2 bump means the prompt or scoring changed.
7. **Harness version.** Pinned to a commit SHA. Not floating on `main`.
8. **Backend.** `hf` vs. `vllm` vs. `sglang` differ on generation tasks because of sampling-implementation details.
```

**Expected output:** nothing yet — this is the rubric you will apply in Step 3. If `cat reproducibility_pins.md` shows all eight numbered items, continue.

The two useful distinctions chapter 1 makes about these pins:

- **Reproducible** means the same artifact + the same pins → the same number (within documented tolerances). A report is reproducible when all eight are either pinned in the report or recoverable from the results JSON.
- **Comparable** means two reports' numbers can be meaningfully diffed. Comparability requires pins 2–8 to *match between the two reports*; pin 1 is the thing being compared, so it is allowed (indeed required) to differ.

A report can be reproducible but not comparable (self-consistent, but computed differently from its reference), comparable but not reproducible (same pins as the reference but the pins are not actually recorded anywhere), or both, or neither. Chapter 7 pitfall 3 and pitfall 5 are the chapter's concrete failure modes for comparable-but-not-reproducible.

### Step 2 — The inbound bank

Save as `reports.md` — these are ten pre-generated eval artifacts in the "informal report" shape chapter 2 warns about. Do not pre-classify them; this is what you have to work with.

```markdown
## R-1  (release-gate candidate, chat-7b-v4.2 vs chat-7b-v4.1 on MMLU)

Command on both runs:
  lm_eval --model hf --model_args "pretrained=<model>,dtype=bfloat16" \
          --tasks mmlu --num_fewshot 5 --batch_size auto:4 \
          --seed 1234 --output_path results/<run>/ --log_samples --write_out

results JSON excerpts (both):
  "versions": {"mmlu": 2}
  "git_hash": "3f2a1b9c..."
  "config": {"model":"hf","batch_size":"auto:4","num_fewshot":null,"seed":[1234,1234,1234,1234]}

Delta:  v4.1 → 62.4   v4.2 → 54.1   (Δ −8.3 pp)
Context: v4.2 is v4.1 + one additional SFT pass on instruction-formatted
         conversations. Tokenizer unchanged. Both models are chat-tuned
         instruct variants.

## R-2  (replication of a model-card number, open-weights 8B base)

Your invocation:
  lm_eval --model vllm --model_args "pretrained=<model>,dtype=bfloat16,max_model_len=4096" \
          --tasks gsm8k --num_fewshot 5 --batch_size auto --seed 1234

Model card: "GSM8K (5-shot): 54.6"
Your number: 51.2

results JSON excerpts:
  "versions": {"gsm8k": 3}
  "config": {"gen_kwargs": "temperature=0.2,top_p=0.95,num_samples=1"}

Context: the model card's footnote reads "GSM8K scored at T=0, greedy, 1 sample,
         strict-match extraction. Harness commit abc123def (Feb 2026)."
Your harness commit: 3f2a1b9c (Oct 2026).

## R-3  (two consecutive adapter releases, task-specific held-out rubric)

Both adapters scored against holdout_gate.v7.jsonl with judge gpt-4o-2024-08-06,
rubric support_agent.v3, seed 1234. Results:
  v2.4 → 3.42 [3.28, 3.57]
  v2.5 → 3.61 [3.47, 3.75]
Paired Wilcoxon p = 0.002.

Context: the only changes between v2.4 and v2.5 were (a) LoRA rank 16 → 32,
         (b) a fresh SFT pass on 8,000 new rows that were drawn from production
         traffic in the two months after v2.4 shipped, (c) the eval judge was
         upgraded from gpt-4o-2024-05-13 (used for v2.4) to gpt-4o-2024-08-06
         (used for v2.5).

## R-4  (first eval of a fresh fine-tune, HumanEval pass@1)

Command:
  lm_eval --model vllm --model_args "pretrained=<model>,dtype=bfloat16" \
          --tasks humaneval --num_fewshot 0 --batch_size auto \
          --output_path results/first_run/

results JSON excerpts:
  "versions": {"humaneval": 1}
  "config": {"gen_kwargs": "temperature=0.0,top_p=1.0,num_samples=1",
             "seed": null}
  "git_hash": "<missing>"

Model card for the base you fine-tuned on:
  "HumanEval pass@1: 61.2 (temperature 0.2, n=20, mean pass rate per problem)"

Your number: 48.8

## R-5  (rerun-vs-first-run self-consistency check)

Same model, same artifact, same manifest, run twice on the same hardware:
  Run A (Mon): MMLU 62.1   GSM8K 65.9   HumanEval 41.5   IFEval-ps 71.2
  Run B (Tue): MMLU 62.1   GSM8K 65.8   HumanEval 39.0   IFEval-ps 71.2

All runs used --seed 1234. The GSM8K and HumanEval configurations both read
`gen_kwargs: "temperature=0.0,top_p=1.0,num_samples=1"`. The HumanEval setup used
vllm with gpu_memory_utilization=0.9 and default concurrency.

## R-6  (comparing a merged full-FT to its base, MMLU)

Base model's card: "MMLU (5-shot, --apply_chat_template --fewshot_as_multiturn): 68.4"
Your command on your merged full-FT:
  lm_eval --model hf --model_args "pretrained=<merged>,dtype=bfloat16" \
          --tasks mmlu --num_fewshot 5 --seed 1234

results JSON excerpts:
  "versions": {"mmlu": 2}
  "config": {"model_args": "pretrained=<merged>,dtype=bfloat16"}
            # note: --apply_chat_template and --fewshot_as_multiturn NOT set
Your reported number: 61.0

Context: your fine-tune was a style transfer (prose rewriting), not a general-
         capability retrain. The merge was performed with mergekit; tokenizer
         was kept identical to the base.

## R-7  (regression check, IFEval prompt-level strict)

Both v3.0 and v3.1 ran:
  lm_eval --model vllm --model_args "pretrained=<model>,dtype=bfloat16,max_model_len=2048" \
          --tasks ifeval --num_fewshot 0 --batch_size auto

v3.0: 68.4   v3.1: 51.3   (Δ −17.1 pp)

results JSON excerpts (v3.1):
  "versions": {"ifeval": 2}
  "config": {"gen_kwargs": "temperature=0.0,max_gen_toks=256"}

Model card note for v3.0: "IFEval prompt-level strict scored with
max_gen_toks=1024, which is the harness default; some instructions require
~900 tokens of output."

## R-8  (contamination-adjacent sanity, canonical-continuation on MMLU)

The v4.1 → v4.2 fine-tune shows canonical-continuation prefix-match of 3.1%
on MMLU for v4.2, versus 2.9% on v4.1 and 2.8% on the base model. All three
probes used the same harness commit and the same prefix-fraction (0.6).
You know your SFT set went through mod-102 chapter 3 decontam with 13-gram
exclusion against MMLU, residual 0 hits.

## R-9  (served artifact mismatch, release report)

The release-gate report for v2.5 was computed against the BF16 checkpoint.
Serving quantizes to INT4 via AWQ. The release-notes draft reads:
  "v2.5 ships with MMLU 62.1, GSM8K 68.0, IFEval 74.6 — within tolerance of v2.4."
Mod-109's INT4 tolerance band is ≤2 pp regression on academic tasks.
Nobody has run the gate against the INT4 artifact yet.

## R-10 (fewshot drift, ARC-Challenge)

Run A: lm_eval --model hf --tasks arc_challenge --num_fewshot 25 --seed 1234 \
                --output_path results/A/
Run B: lm_eval --model hf --tasks arc_challenge --num_fewshot 25 \
                --output_path results/B/

Same artifact, same commit, same hardware.
Run A reports acc_norm 58.1; Run B reports acc_norm 59.4.

results JSON config for both:
  "num_fewshot": 25
  "seed": [1234,1234,1234,1234] in A; [0,0,0,0] in B  (B used the harness default
                                                      because --seed was omitted)
```

**Expected output:** nothing — this is your inbox. Read all 10 before classifying. Chapter 2's "Sanity checks before you trust a number" discipline applies even at 10 items.

### Step 3 — Triage every report

For each of R-1..R-10, produce one row in `triage.jsonl` with fields:

- `id`: the `R-NN` label.
- `reproducible`: `true` if a future rerun with the inputs documented in the report would produce the same number (within the documented tolerance), else `false`.
- `comparable`: `true` if the number is meaningfully diffable against its reference (base model, prior adapter, or model card), else `false`.
- `drifted_pins`: a list naming the chapter-1 pins (`model`, `tokenizer`, `prompt_template`, `sampling`, `seed`, `task_version`, `harness_version`, `backend`) that are not aligned between the report and its reference. Include a pin if its value is unknown *or* known-to-differ. Empty list only when every pin is aligned.
- `primary_pitfall`: the chapter-7 pitfall number (1–7) or the chapter-2 section this report most closely matches. `null` if the report is clean.
- `prescribed_fix`: one short line naming the specific action chapter 2 or chapter 7 prescribes.

Do not drop information. If a field is unknown because the report does not record it, that *is* the finding — the pin is not aligned because it is unverifiable. Chapter 1: "If you cannot say all eight of these things about a reported number, someone will not be able to reproduce it."

### Step 4 — The per-row answer key

Compare your `triage.jsonl` to this key. If your assignment differs, re-read the chapter 2 or chapter 7 section cited in the *reasoning* column before committing to your own answer — the chat-template cases are the most frequently mis-classified.

| ID | reproducible | comparable | drifted_pins | primary_pitfall | prescribed_fix | Reasoning (chapter 2 / 7) |
|---|---|---|---|---|---|---|
| R-1 | yes | yes | — | ch 7 pitfall 1 (chat-template mismatch) | Re-run both v4.1 and v4.2 with `--apply_chat_template --fewshot_as_multiturn`; expect the gap to close to within ~1 pp. | Both runs used identical pins (same harness commit, same task version, same seed, same backend, same dtype). The number *is* reproducible. But both are instruct models, and neither run passed the chat-template flags — the −8.3 pp is the chapter-2 "5–10 points below the base model card's reported number" fingerprint, not a regression. Chapter 2: "If your instruct-model MMLU number is 5–10 points below the base's reported number, this interaction is almost certainly the reason." Chapter 7 pitfall 1: "There is no post-hoc correction to a score computed with the wrong template" — re-run. |
| R-2 | yes | **no** | sampling, harness_version | ch 7 pitfall 2 (sampling-parameter drift) | Re-run with greedy (T=0, top_p=1, num_samples=1) and the model-card's pinned harness commit; expect the gap to close substantially. | Your run used `temperature=0.2, top_p=0.95, num_samples=1`; the model card's number was greedy with 1 sample. Sampling-parameter drift is chapter 7 pitfall 2 exactly, and chapter 2's GSM8K note is explicit: "Sample count matters … Some papers report self-consistency majority vote over `K` samples (e.g., K=32); that is a strictly different eval and gives higher numbers." Harness commit also drifted (Feb 2026 → Oct 2026) — task versions and prompts can shift. Reproducible-within-the-report (your run would rerun the same at T=0.2) but not *comparable* to the model-card number. |
| R-3 | no | **no** | judge (counts as sampling + model), (and arguably rubric_version if it bumped) | ch 4 "Pin the judge's model version" | Re-run v2.4 under the new judge (gpt-4o-2024-08-06) before claiming the +0.19 delta; or treat the +0.19 as a mixed judge-and-adapter delta and disclose both. | Chapter 4 is emphatic: "Pin the judge's model version. `gpt-4o-2024-08-06` is a specific model; `gpt-4o` is a moving target. If the judge model silently upgrades between your baseline run and your regression run, your delta is a mixture of adapter delta and judge delta." The v2.4 baseline was scored with `gpt-4o-2024-05-13`; the v2.5 run with `gpt-4o-2024-08-06`. The paired-test p-value is computed against inconsistent per-item scorers, so neither "reproducible" nor "comparable" holds in the chapter-6 sense. The fix: re-score v2.4 under the new judge to establish a like-for-like baseline. |
| R-4 | **no** | no | seed, harness_version (`git_hash` missing), and the comparison is wrong-sampling too | ch 1 reproducibility pins + ch 2 HumanEval note | Record `git_hash` and `seed`; for a model-card comparison, match the card's (T=0.2, n=20) sampling setup. | Two problems. **Reproducibility:** `git_hash` is `<missing>` and the config `seed` is `null` — chapter 1 pins 5 and 7 are not recoverable. A future rerun has no way to know which harness commit or which seed produced the number. Chapter 2: "Always record the harness commit SHA *and* the task versions the run used (both appear in the results JSON)." **Comparability:** the base model card's HumanEval was scored at T=0.2 with 20 samples per problem, averaged — your number was T=0 with 1 sample. Chapter 2's HumanEval note is explicit about this discrepancy: "`pass@1` at temperature 0 with 1 sample is the low-cost default. `pass@1` at `T=0.2` with 20 samples per problem is the 'real' pass@1 (mean pass rate across samples); the two differ." |
| R-5 | **partial** (log-likelihood yes; HumanEval no) | — | sampling (HumanEval wobbles despite T=0) | ch 7 pitfall 5 (prompt cache / exemplar drift) + chapter 6 flake section | Pin `vllm` deterministic flags (`--enforce-eager` or the deterministic knob your version exposes); verify the HumanEval number stabilizes on rerun. | MMLU and IFEval match bitwise across runs, GSM8K wobbles by 0.1 pp (within the documented tolerance for greedy-generation across runs), but HumanEval is off by 2.5 pp with everything else held constant. Chapter 7 pitfall 5 names the pattern: "small, non-reproducible score wobble across reruns of the same eval on the same model." Chapter 6's flake section is the paired remediation: "Some `vllm` versions have small non-determinism at high concurrency; pin `--enforce-eager` or the deterministic flag your version exposes." A gate that reports different numbers on rerun is untrustworthy; chapter 6: "The first month of every new gate should include a 'run it twice, verify identical' sanity check." |
| R-6 | yes | **no** | prompt_template (chat template not applied; base's card number was) | ch 7 pitfall 1 (chat-template mismatch) | Re-run with `--apply_chat_template --fewshot_as_multiturn`; compare to base card's 68.4. (A merged full-FT of an instruct base inherits the instruct chat template.) | The fine-tune was from a chat-tuned base. The base card's number was computed with the chat-template flags; your invocation set neither. Chapter 2's "Chat template and few-shot" interaction table: "Match the flag combination the base model's card documents." Chapter 7 pitfall 1: this is chat-template mismatch. The 68.4 → 61.0 delta is not interpretable as a fine-tune regression until you re-run with matching flags. A style-transfer fine-tune should not drop 7 pp on MMLU; most of that is the flags. |
| R-7 | yes | **no** | sampling (`max_gen_toks` dropped from 1024 to 256) | ch 2 IFEval note + ch 7 pitfall 4 (stop-token / generation-length bugs) | Re-run v3.1 with `max_gen_toks=1024`; the −17 pp will largely vanish. | Chapter 2's IFEval-specific note: "Very sensitive to `max_gen_toks`. Some instructions require ~1000 tokens of output; a low cap silently zeros the score." The v3.1 run shrank `max_gen_toks` from the harness default of 1024 to 256 — many IFEval instructions do not fit, so their responses are silently truncated and the rule-based scorer fails them. This is chapter 7 pitfall 4's generation-length variant: the model never gets to emit the content the task is checking for. Not a model regression. |
| R-8 | yes | yes | — | ch 5 "Inherited" severity | Disclose inherited base-model contamination on MMLU; no further action. The delta (3.1 − 2.9 = 0.2 pp) is below the base's own base-to-base noise band (2.9 − 2.8 = 0.1 pp). | Chapter 5's severity table maps "canonical-continuation suspicious on base" to **Inherited** — disclose that the base is contaminated on this eval; report as-is. The fine-tune did not introduce contamination (the gap vs. base is within noise), and the SFT decontam pipeline reports 0 residual hits. The chapter-5 disclosure language: "Base-model contamination is a known artifact of pretraining on Common Crawl and is not something we can retract post-hoc; the fine-tune inherits it." |
| R-9 | — | **no** (BF16 report cannot certify INT4 production) | artifact (the served artifact is not the one gated) | ch 7 pitfall 7 (quantization changes the eval score) | Re-run the gate against the AWQ INT4 artifact; require within-tolerance (≤2 pp regression per mod-109's reference tolerances). Do not publish release notes until both numbers exist. | Chapter 7 pitfall 7 is explicit: "The release gate must eval the *served artifact*, not the training-time checkpoint. If quantization is part of the serving pipeline, run the gate against the quantized model too, and require the quantized number to be within a stated tolerance of the full-precision number." Chapter 7's reference tolerances (from mod-109): ≤1 pp regression for well-done INT8, ≤2 pp for INT4 with GPTQ/AWQ. Chapter 6's gate manifest encodes this as a hard gate. Signing off on the BF16 number when INT4 is shipping is the canonical "offline eval looks great; users complain in production" failure. |
| R-10 | yes | **no** | seed | ch 7 pitfall 5 (few-shot exemplar drift) | Set `--seed` explicitly in Run B and rerun; the two numbers should match bitwise (log-likelihood; no sampling). | Chapter 2: "For log-likelihood tasks, the exemplars are usually deterministic given the seed." But — critical — the 25-shot exemplars for ARC-Challenge are *sampled* from the dev split when the task configures sampling, and if the sampling seed shifts, the exemplars shift. Chapter 7 pitfall 5 covers this: "Few-shot exemplar drift — the task samples few-shot exemplars from the dev split. If the sampling depends on a random seed and the seed drifts between runs, the exemplars drift, the score drifts." Run A set `--seed 1234`; Run B omitted `--seed` and the harness fell back to `0`. Chapter 1 pin 5 is not aligned between the two runs — hence not comparable, even though each run on its own is reproducible given its own (recorded) seed. |

Three cross-row observations the key encodes:

1. **A reproducible number is not automatically a comparable one.** R-1, R-6, R-7, R-10 are each internally reproducible — rerunning with the same command gives the same answer — but not comparable to their reference because a pin that *matters for comparison* drifted (chat-template, generation length, seed). Chapter 7 pitfall 3's "tokenizer changes silently invalidate old numbers" is the same shape: the two runs are each self-consistent, the delta is not.
2. **Chat-template mismatch is the dominant false-alarm regression cause.** R-1 and R-6 are both 5–10 pp log-likelihood drops on instruct models caused by missing `--apply_chat_template`. Chapter 2 says this interaction "eats afternoons," and chapter 7 pitfall 1 is the fastest-amortizing reflex you can build — before deciding a fine-tune regressed on a log-likelihood task, re-run with the chat-template flags.
3. **Judge-, backend-, and quantization-drift are first-class pin failures too.** The chapter-1 list is a pre-training-era list; chapters 4 and 7 extend it. R-3 (judge drift), R-5 (backend non-determinism), and R-9 (served-artifact drift) are all comparable-breaking pin failures that a strict reading of chapter 1's eight might miss. Chapter 6's manifest treats `judge_model`, `vllm` version, and the served artifact hash as first-class pins.

### Step 5 — The manifest you would hand back

For each report in your triage that is salvageable (i.e., not a model-level retrain case), write one `release_gate` manifest *fragment* that pins the dimension that drifted. Save as `fixes.yaml`:

```yaml
# Pinning fixes for the R-N set, as additions / corrections to the existing manifest.
# Chapter 6: "Every field in the manifest has a reason. … Reviewing a change to
# release_gate.v3.yaml is reviewing the release contract itself."
R-1: &chat_template_flags
  lanes.academic.tasks[name=mmlu].apply_chat_template: true
  lanes.academic.tasks[name=mmlu].fewshot_as_multiturn: true
R-2:
  pins.lm_eval_harness_sha: "abc123def"       # match the model-card commit
  lanes.academic.tasks[name=gsm8k].gen_kwargs: {temperature: 0.0, top_p: 1.0, num_samples: 1}
R-3:
  pins.judge_model: "gpt-4o-2024-08-06"
  # and: a note that v2.4 baseline must be rescored under the pinned judge
R-4:
  # record pins; also match the model card's sampling for a fair comparison
  pins.lm_eval_harness_sha: "<record this at next run>"
  lanes.academic.tasks[name=humaneval].gen_kwargs: {temperature: 0.2, num_samples: 20}
R-5:
  pins.lm_eval_backends.vllm: "vllm==0.6.2"
  lanes.academic.tasks[name=humaneval].vllm_enforce_eager: true
R-6: *chat_template_flags                     # same fix category as R-1
R-7:
  lanes.academic.tasks[name=ifeval].gen_kwargs: {max_gen_toks: 1024}
R-9:
  pins.served_artifact_hash: "<INT4 AWQ artifact sha256>"
  gates.hard: [{task: mmlu,       rule: {no_regression_vs_bf16_gt: 2.0}},
               {task: gsm8k,      rule: {no_regression_vs_bf16_gt: 2.0}},
               {task: humaneval,  rule: {no_regression_vs_bf16_gt: 3.0}}]
R-10:
  pins.seed: 1234
  # and: every invocation in the gate runner passes --seed explicitly
```

**Expected output:** a YAML file where every salvageable report has an entry naming the manifest field that needs to be pinned or changed. R-8 has no fix (inherited severity; chapter 5 disclosure action); it goes in the `disclosure.md` section of the model card, not the manifest.

Chapter 6's prescription: "Every threshold change is a manifest bump and a captain review. Do not silently retune." The same discipline applies to pin changes — a change to `judge_model`, `vllm` version, or `apply_chat_template` is a manifest-level event because it changes which prior numbers are comparable going forward.

### Step 6 — Produce the one-page triage report

Chapter 2's "Sanity checks before you trust a number" closes with: "Chapter 6 turns those five checks into a script that the release gate runs automatically." This lab's deliverable is the pre-automation version — a `report.md` a release captain could read to decide which of the ten R-N items block the release. Produce `report.md` with:

- **Header.** Date (dated "today, lab run"), report batch id (`reports-lab-01`), number of items triaged (10).
- **Status table.** Count by `reproducible × comparable` (true/true, true/false, false/true, false/false) and by `primary_pitfall` (ch 7 pitfall 1 count, pitfall 2 count, …).
- **Drifted-pins histogram.** For each of chapter 1's eight pins (plus the chapter-4/6 additions `judge`, `backend version`, `served artifact`), count the number of reports where that pin drifted.
- **Action list.** One line per report of its prescribed fix (copied from the key in Step 4).
- **Trust-today list.** Which of the 10 items are safe to use as-is (R-8 only), which require a re-run before use (the rest), and which block the release (R-9 blocks; R-3 blocks the +0.19 claim pending re-score; R-1/R-6 block the regression claim).

**Expected output:** a one-page `report.md` where every R-N is accounted for exactly once. Counts in the status and pitfall tables should sum to 10. The trust-today list tells a captain in three bullets what the gate can defend today.

### Step 7 — Three disciplines to carry forward

Write in your scratchpad, in your own words:

1. **The chapter-1 eight pins are a checklist, not a reflex.** Chapter 1: "If you cannot say all eight of these things about a reported number, someone will not be able to reproduce it." The pins extend in practice to chapter-4's judge model version, chapter-6's manifest version, and chapter-7's served artifact. Reading an eval report is reading a fourteen-point checklist. R-3, R-5, R-9 drop out of the strict eight; they still matter.
2. **Chat-template mismatch is the fastest-amortizing reflex.** Chapter 2's "Chat template and few-shot" is one afternoon of reading that saves many afternoons of debugging. Any time you see an instruct-model log-likelihood number 5–10 pp below the base card, re-run with `--apply_chat_template --fewshot_as_multiturn` before writing anything down. R-1 and R-6 are both this reflex in action.
3. **"The number is reproducible" is a weaker claim than "the number is comparable to this reference."** Chapter 6's regression report compares; chapter 1's pins are the prerequisites. A self-consistent number computed with the wrong flags is still wrong for the decision at hand. The gate's job is to produce numbers that can be compared, not just numbers that can be reproduced.

## Checkpoint

You are done with this lab when you can, without re-reading the chapters:

- Name all eight chapter-1 reproducibility pins, plus three practical additions chapters 4 / 6 / 7 bring in (judge model version, manifest version, served artifact).
- Describe the four-way `reproducible × comparable` matrix and give one example from the triage per cell.
- State the chat-template-mismatch fingerprint (instruct model, log-likelihood task, 5–10 pp below base card) and the exact flag fix (`--apply_chat_template --fewshot_as_multiturn`).
- State chapter 7 pitfall 7 from memory: "The release gate must eval the *served artifact*, not the training-time checkpoint."
- Describe the difference between pin 5 (random seed) failures that break reproducibility (seed `null` / unrecorded; R-4) and pin 5 failures that break comparability (two runs with different seeds; R-10).

If any of those is fuzzy, close your editor and redo Step 3 on R-1, R-6, and R-10 in isolation, reading chapter 2's "Chat template and few-shot" and chapter 7's pitfalls 1 and 5 aloud each time your assignment differs from the key.

## Hand-off

The `triage.jsonl` and `report.md` artifacts you produce here are the pre-gate version of what [`exercise-01`](../exercises/exercise-01-lm-eval-harness-baseline-vs-tuned.md)'s Part E (chat-template sanity-check) and [`exercise-05`](../exercises/exercise-05-release-gate-eval-report.md)'s Part F (repro check, rerun-vs-first-run) both operationalize as scripts. The pin-drift reflex you built here is what reading the `results_*.json` `versions` and `config` fields in exercise 01 depends on; the `release_gate.v1.yaml` in exercise 05 is where the pins you called out in `fixes.yaml` land as first-class manifest fields. [`lab-02`](lab-02-release-gate-statistics-arithmetic-drill.md) picks up at the next layer — once the numbers *are* comparable, how big a delta is statistically real — and [`lab-03`](lab-03-judge-bias-triage-drill.md) builds the equivalent reflex for the chapter-4 judged lane.
