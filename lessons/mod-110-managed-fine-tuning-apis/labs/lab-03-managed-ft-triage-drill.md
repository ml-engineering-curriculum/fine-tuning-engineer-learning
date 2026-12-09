# lab-03: Managed Fine-Tune Triage Drill

**Estimated duration:** 50 minutes.
**Companion chapters:** [`02-openai-end-to-end.md`](../02-openai-end-to-end.md) ("Common bugs and their fixes," "The failure modes to expect," "Step 7 — Inference"), [`03-vendor-tour.md`](../03-vendor-tour.md) ("The two things that surprise OpenAI-natives" per vendor), [`04-dataset-format-conversion.md`](../04-dataset-format-conversion.md) ("The ten most common conversion bugs," "The six-check validator"), [`05-cost-privacy-ip-residency.md`](../05-cost-privacy-ip-residency.md) ("Common cost-and-privacy pitfalls"), [`07-eval-handoff-across-backends.md`](../07-eval-handoff-across-backends.md) ("Common eval-handoff bugs," "The log-likelihood gap," "Chat-template reconciliation").

## Objective

Build the diagnostic reflex the module's chapter-wide failure catalogs assume. Given a bank of 10 realistic managed-fine-tune failure scenarios — a JSONL ingest rejection, an inference quality cliff after promotion, a cross-backend eval score that is a methodology artifact, a residency / BAA fire drill, a Bedrock Provisioned Throughput cost surprise, a vendor-side base deprecation — classify each as the exact chapter-named failure mode, pick the specific chapter-named fix, and produce the one-line runbook entry a release captain could action at 3 AM. Leave this lab able to triage a managed-FT failure in under two minutes without rerunning the deploy, because the chapters' failure catalogs are only as useful as your reflex to apply them.

This is **a judgment drill, no API keys, no uploads, no training, no eval run**. You work entirely from log excerpts, launch snippets, and cross-backend leaderboards. It does not duplicate [`exercise-01`](../exercises/exercise-01-openai-fine-tuning-end-to-end.md) (which produces a real fine-tune end-to-end), [`exercise-02`](../exercises/exercise-02-managed-vs-self-hosted-cost-and-privacy-matrix.md) (which builds the defended cost / privacy matrix), or [`exercise-03`](../exercises/exercise-03-shared-eval-harness-across-vendors.md) (which drives the cross-backend eval). The exercises produce the symptoms; this lab trains the reflex to classify them.

## Prerequisites

- No Python required. A text editor and your notes.
- You have read chapter 2 (especially "Common bugs and their fixes" and "The failure modes to expect"), chapter 3 (the per-vendor "surprise OpenAI-natives" bullets), chapter 4 (especially "The ten most common conversion bugs" and "The six-check validator"), chapter 5 (especially "Common cost-and-privacy pitfalls"), and chapter 7 (especially "Common eval-handoff bugs," "The log-likelihood gap," and "Chat-template reconciliation").
- Recommended but not required: [`lab-01`](lab-01-per-vendor-converter-and-roundtrip-drill.md) and [`lab-02`](lab-02-four-lane-cost-arithmetic-drill.md), since several cases touch the conversion layer and the four-lane cost arithmetic directly.

## How to use

For each case:

1. Read the artifact (log excerpt, JSONL row, launch command, leaderboard snippet). Do not run anything.
2. Write the chapter-named failure mode (e.g., "chapter 2 common bug: fine-tune ignores the system prompt in production").
3. Write the chapter-named fix in one sentence (the specific JSONL change, API call, config correction, or manifest field to pin).
4. Write a one-line entry for the operational runbook (format: `symptom → check → remediate`).

Then scroll to the answer key for that case and compare. The key cites the exact chapter section.

## The cases

### Case 1 — OpenAI job fails validation with "content policy violation"

OpenAI fine-tuning job event log:

```
[2026-10-14T14:12:07Z] INFO  validating_files
[2026-10-14T14:12:19Z] ERROR training file failed content policy review
[2026-10-14T14:12:19Z] ERROR job status: failed
```

No per-row information surfaced in the event. The training JSONL is 50k rows of anonymized support transcripts. A teammate proposes resubmitting after "waiting for the moderation cache to clear."

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 2 — fine-tune ignores the system prompt in production

The OpenAI `ft:gpt-4.1-mini-...:support-triage-v3` passes mod-108's held-out gate at `temperature=0`. In production the model behaves as if the production system prompt is not there — it replies in a generic, non-task-specific voice and does not honor the role instructions. The training JSONL has no `role: "system"` messages; production always sends a 2-paragraph system prompt.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 3 — Cohere SFT upload silently dropped rows

Cohere SFT dataset upload returns success. The job reports `rows_trained: 48,041`. The source was 50,000 rows of a Hugging Face `messages` dataset passed through a converter a junior wrote this morning. Spot check of 5 "missing" rows: all have `{"role": "assistant", "content": "..."}` — lowercase `assistant`.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 4 — Vertex `SupervisedTuningJob` fails "service account cannot list bucket"

Launch:

```python
job = aiplatform.PreviewGenAiModelTuning.tune_supervised(
    source_model="gemini-2.5-flash-preview-04-17",
    train_dataset="gs://my-bucket/support/train.jsonl",
    validation_dataset="gs://my-bucket/support/val.jsonl",
    tuned_model_display_name="support-triage-v3",
    epochs=3,
)
```

Error: `PermissionDenied: Vertex AI Service Agent cannot list objects in gs://my-bucket/support/`. The developer's own `gsutil ls gs://my-bucket/support/` succeeds. The bucket is in `us-central1`; the Vertex project is also `us-central1`.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 5 — Bedrock PT bill is $3,600/month but traffic is ~15k requests/month

Platform review intake: a 90-day-old Bedrock custom Claude Haiku fine-tune has a Provisioned Throughput reservation of 1 Model Unit at $5/hour, incurring ~$3,600/month. The service calls it ~15,000 times a month (0.006 requests/second average). A teammate proposes "just let it run; we need reliable availability."

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 6 — Anthropic job rejects a row with `{"role": "system", "content": "..."}` inside `messages`

An Anthropic Bedrock fine-tune job fails at ingest with:

```
error: row 73 'messages[0]' role must be one of ['user', 'assistant']
```

Your converter was a quick adaptation of `to_openai` — you kept the same `{"messages": [{"role": "system", ...}, ...]}` shape and pointed it at Anthropic.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 7 — Cross-backend leaderboard: OpenAI FT scores 8 pp above self-hosted on MMLU

Weekly release-gate leaderboard excerpt:

```
Candidate                           GSM8K  IFEval  MMLU  task_held_out
self_hosted_llama_8b_ft_v3          67.1   62.8    61.2  3.52
openai_ft_gpt_4_1_mini_v3           66.3   64.1    69.4  3.54
```

Gate manifest excerpt (for MMLU):

```yaml
- name: mmlu
  self_hosted_llama_8b_ft_v3: {backend: local-chat-completions, variant: log_likelihood}
  openai_ft_gpt_4_1_mini_v3:  {backend: openai-chat-completions, variant: generative}
```

The release captain is about to declare the OpenAI candidate "better on MMLU by 8 points" and ship.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 8 — `ft:...` model returns "model not found"

The engineer who trained the model confirms the job reached `status: "succeeded"` and the model ID is `ft:gpt-4.1-mini-2025-07-14:acme::support-triage-v3:AbCdEf12`. The on-call engineer hits `models.retrieve("ft:gpt-4.1-mini-2025-07-14:acme::support-triage-v3:AbCdEf12")` and sees HTTP 404. The on-call engineer's API key is a different OpenAI organization than the one the training job ran under.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 9 — OpenAI announces deprecation of the pinned base in 90 days

Platform intake: OpenAI emails a deprecation notice for `gpt-4.1-mini-2025-07-14`, your fine-tune's base, effective in 90 days. The production fine-tune, `ft:gpt-4.1-mini-2025-07-14:acme::support-triage-v3:AbCdEf12`, will stop serving at that date. The ADR for this project exists but the manifest fields `train_file.sha256`, `base_pinned_version`, and the `training_file_uri` were never actually populated — they were left as TBD at ship time.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 10 — eval-through-API bill is 5× the estimate on an Azure Foundry FT

Pre-eval estimate: 140M tokens across the eval suite at $0.60 / 1M input + $2.40 / 1M output. Actual bill: 5× the estimate. Investigation: the engineer tokenized the eval inputs with `len(text) / 4` as a proxy; the eval content is heavy on code snippets and non-English text; the Azure Foundry deployment applies a server-side chat template on every call.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

---

## Answer key

### Case 1 — content policy violation at ingest

- **Failure mode:** Chapter 2's "The failure modes to expect" entry #2: "Content policy violation — your training data tripped OpenAI's safety filters at ingestion. The event message will not always tell you which rows; you'll need to run the moderation endpoint against your data locally to find them." The vendor's safety filter rejected the file wholesale; rerunning the same file will reject again.
- **Fix:** Run the OpenAI moderation endpoint against your JSONL locally, extract the rows that trip filters, decide per-row whether to drop or rewrite, then resubmit. Chapter 2: "Mod-106 chapter 4's safety-review discipline is the prevention." The right upstream fix is wiring moderation as a pre-ingest validator (alongside the chapter-4 six-check validator) so a wholesale-rejected upload becomes a row-level report before you spend an upload on it.
- **Runbook entry:** `managed FT ingest fails "content policy" → run vendor moderation endpoint against the JSONL locally → drop or rewrite flagged rows and resubmit.`

### Case 2 — fine-tune ignores the system prompt in production

- **Failure mode:** Chapter 2's "Common bugs and their fixes" entry: "fine-tune ignores the system prompt in production. Cause: training data had no system prompt (or an empty one) but production sends one." Chapter 2 also names this up front in Step 7: "The system prompt is not baked in. If your training data all included the same system prompt, you still need to send that same system prompt at inference. The model has learned 'given this system prompt, produce this shape of assistant response' — omit the system prompt at inference and quality drops." This case is the inverse: the training data had no system prompt, so the model never learned to condition on one, and production's 2-paragraph system prompt has no effect on behavior.
- **Fix:** Chapter 2's prescribed options are both structural: "retrain with the production system prompt present in every training row, or rewrite the production call to omit the system prompt (rarely the right answer — system prompts control safety in production)." The right move is to re-run the converter (chapter 4 `to_openai`) with the production system prompt injected at the first `messages` position for every training row, re-validate, re-upload, retrain. For the fast remediation path, align training and production: whichever the product actually needs, both must agree.
- **Runbook entry:** `managed FT ignores production system prompt → compare training JSONL first-message to production call's system message → retrain with the production system prompt in every training row (preferred).`

### Case 3 — Cohere SFT dropped lowercase roles

- **Failure mode:** Chapter-4 **bug #1 (wrong role name)** on Cohere specifically. Chapter 3: "The role names are the Cohere convention: **`System`**, **`User`**, **`Chatbot`** (capitalized, and `Chatbot` where OpenAI would say `assistant`). Convert accordingly." Chapter 4's converter `to_cohere` encodes `ROLE_MAP = {"system": "System", "user": "User", "assistant": "Chatbot"}`; a converter that shipped lowercase `assistant` to Cohere has rows silently dropped (or rejected) at ingest. Chapter 4's "ten most common conversion bugs" ranks this as bug #1 for a reason.
- **Fix:** Run the converter through `to_cohere` from chapter 4, which maps roles correctly. Add validator check #3 (at-least-one `Chatbot` turn per row) and check #2 (expected vendor schema shape) to the pre-upload CI gate. Re-run the training with the corrected JSONL.
- **Runbook entry:** `managed FT trained row count below source row count on Cohere → check role names in the uploaded JSONL for lowercase assistant → re-convert with to_cohere and resubmit.`

### Case 4 — Vertex IAM / service-account read error

- **Failure mode:** Chapter 3's Vertex "two things that surprise OpenAI-natives": "Everything is a GCP resource. IAM permissions on the training bucket, on the Vertex Model Registry, and on the endpoint are three separate things — a job that 'works' for the developer often fails for the service account that runs eval." Chapter 3 also calls GCS permissions "the biggest procedural difference from OpenAI and the source of most first-time-user friction: if the service account cannot list the bucket or read the file, the job fails opaquely." This is the canonical first-run Vertex failure.
- **Fix:** Grant the Vertex AI Service Agent (the specific `service-<PROJECT_NUMBER>@gcp-sa-aiplatform.iam.gserviceaccount.com` service account used by Vertex AI; the exact principal shape varies by project configuration — verify in the Vertex / IAM console) read access to the training bucket, typically with `roles/storage.objectViewer` on the bucket or a tighter path-scoped equivalent. Do *not* grant your own developer access as a workaround — the job runs under the service agent's identity, not yours. Same discipline at inference time: the serving endpoint has its own IAM principal.
- **Runbook entry:** `Vertex job fails "service agent cannot list bucket" → grant storage.objectViewer to the Vertex AI Service Agent on the training bucket → retry job.`

### Case 5 — Bedrock PT cost mismatch for a low-QPS workload

- **Failure mode:** Chapter 5's Lane 2 arithmetic and the "Common cost-and-privacy pitfalls" list: "We forgot the hosting rent. OpenAI hosting rent per fine-tune, multiplied by 20 retained fine-tunes, is a real line item. Bedrock Provisioned Throughput, at $/hour × 24 × 30, is a much larger line item. Delete unused fine-tunes; audit PT usage monthly." Chapter 5's QPS rule: "for low-QPS workloads, per-token inference beats provisioned hosting; for high-QPS workloads, provisioned wins on unit cost." 15k req/month ≈ 0.006 req/sec is deep in the low-QPS regime where PT is the wrong cost shape.
- **Fix:** Three structural options in order of chapter-5 preference: (i) switch to Bedrock on-demand invocation for this base model if it supports it (not all Bedrock bases do — verify in the current docs); (ii) switch to a direct-vendor path (Anthropic direct or OpenAI direct equivalent) whose cost shape is per-token inference, where 15k × ~500 input + 300 output tokens at Lane-3 premium is a much smaller number than the PT reservation; (iii) consolidate to a single PT MU across multiple low-QPS custom models if Bedrock currently supports multi-model PT on your SKU. "Let it run" is chapter-5-named pitfall "We forgot the hosting rent" in disguise.
- **Runbook entry:** `Bedrock custom model costs ~$3,600/month on PT with <low-QPS> traffic → evaluate Bedrock on-demand vs. direct-vendor per-token pricing → migrate to the per-token path for low-QPS workloads.`

### Case 6 — Anthropic system message rejected

- **Failure mode:** Chapter-4 **bug #3 (system prompt in `messages` instead of top-level)**. Chapter 3's Anthropic section: "`system` is a top-level field on each row, not the first message in `messages`. This matches Claude's inference API shape." Chapter 4's converter `to_anthropic` explicitly moves the system message to the top-level `system` field: "existing = out.get('system', ''); out['system'] = existing + '\\n\\n' + m['content'] if existing else m['content']." A converter that keeps the OpenAI shape sends a `role: "system"` message inside `messages`, which Anthropic's ingest rejects (newer behavior) or silently ignores (older behavior).
- **Fix:** Run the dataset through `to_anthropic` from chapter 4. Add validator check #2 (vendor schema shape — Anthropic allows only `messages` and optionally `system` at the top level) to the pre-upload CI gate. Chapter 4's validator exactly encodes the allowed top-level set per vendor.
- **Runbook entry:** `Anthropic SFT rejects "system" role inside messages → run through to_anthropic which moves system to the top-level field → re-upload.`

### Case 7 — MMLU variant mismatch across backends

- **Failure mode:** Chapter 7's "The log-likelihood gap" section and "Common eval-handoff bugs" entry #1 ("managed candidate scores 20 points higher on MMLU than self-hosted. Likely cause: ... (c) MMLU-logprob-vs-generative variant mismatch across the two candidates"). Chapter 7's rule verbatim: "Your leaderboard cannot mix 'MMLU-logprob for self-hosted, MMLU-generative for managed' — pick one and use it for all candidates, or run both and compare within each. ... The two variants produce slightly different scores on the same model — usually within 1–3 points but the direction is not guaranteed." An 8-point delta is suspicious in its own right; a 8-point delta where the two candidates were scored under different variants is first a methodology-artifact check, not a quality signal.
- **Fix:** Pick one MMLU variant and run both candidates under it, or drop MMLU from the shared leaderboard entirely. Chapter 7's generalized rule: "for cross-backend comparability, prefer generation-based evals across the board" — IFEval, GSM8K, HumanEval, task-specific held-out, judged evals. The self-hosted candidate's `local-chat-completions` endpoint can run MMLU-generative with the right task group; the gate manifest should specify the variant uniformly. Update `gate.yaml` so the `mmlu` task line reads `variant: generative` for every candidate; re-run; the 8-point delta likely collapses to 1–3 points, at which point chapter 7's base-model contamination disclosure (lens-3 probe) is what decides whether the remaining delta is meaningful.
- **Runbook entry:** `cross-backend MMLU delta >5 pp → check gate manifest for per-candidate variant mismatch → pin one variant across all candidates and re-run.`

### Case 8 — model ID visible but not callable

- **Failure mode:** Chapter 2's "Common bugs and their fixes" entry: "job succeeded, but calling the model returns 'model not found.' Cause: you called `models.retrieve(base_model_id)` instead of `models.retrieve(job.fine_tuned_model)`, **or the API key you're calling with is a different org than the one that trained**. Fix: fine-tuned models are org-scoped. Use the same API key / org that ran the job." This case is the second cause — the on-call API key belongs to a different OpenAI organization.
- **Fix:** Call the fine-tuned model with a key that belongs to the training org. If the on-call team needs access, either issue them a key in the training org or (preferred) promote the fine-tune to a shared org / project per your organization's OpenAI account structure. Chapter 2 is explicit: "fine-tuned models are org-scoped." The right platform-level fix is to document the training org / project per fine-tune in the chapter-2 manifest `org:` field so on-call runbook entries know which key to use.
- **Runbook entry:** `fine-tuned model returns 404 on retrieve but training job succeeded → verify the API key belongs to the training org/project → retry with the correct key or add the on-call team to the training org.`

### Case 9 — base deprecation with no portable manifest

- **Failure mode:** Chapter 2's "Deletion, portability, and the exit" section names this exact scenario: "OpenAI has deprecated model bases before (see: `davinci-002` sunset). When a base model is deprecated, fine-tunes on that base become unusable. The safe posture: (a) keep the training JSONL in your source of truth (source control or object storage), (b) keep the manifest with pinned base version, (c) know which alternate base you'd re-fine-tune to and have run at least one comparison eval against it, so the migration is a re-run of a known recipe, not new engineering." The project violated (a), (b), and (c); the deprecation notice is a fire drill, not a drill. Chapter 6's ADR exit-trigger discipline calls this out explicitly: "Vendor announces deprecation of <BASE_MODEL_ID> — forced migration" is one of the four named exit triggers; chapter 6's pitfalls list adds "We planned exit via 'we'll re-fine-tune on a different vendor if we need to.' True, but retraining takes time, requires the JSONL to be portable, and requires the alternate vendor to be provisioned and evaluated ahead of time."
- **Fix:** Immediate: (i) reconstruct the training JSONL from source control or from the Hugging Face intermediate (if the mod-102 dataset still exists). (ii) Pick the alternate base per chapter 6's capability-probe discipline — the OpenAI "next closest" base in the same tier is the fast path; a managed-cloud-surface (Bedrock, Vertex, Azure) alternate is the slower path with the better portability properties. (iii) Re-run the chapter-4 converter and the chapter-4 validator on the reconstructed JSONL. (iv) Re-run the fine-tune on the new base; eval against mod-108's gate; promote. Platform-level: back-populate the manifest fields that were left as TBD so the next deprecation is a fire drill, not an outage. Chapter 2 is explicit: "The whole point of the manifest is that 'OpenAI deprecates the base you're on' is a fire drill, not an outage."
- **Runbook entry:** `vendor base deprecation notice → verify training JSONL is in source control and manifest is complete → re-fine-tune on the identified alternate base; promote via mod-108's gate.`

### Case 10 — token count estimation and chat-template inflation

- **Failure mode:** Two chapter-named failures stacked. Chapter 2's "Common bugs and their fixes" entry #4: "fine-tune costs 5× what you estimated. Cause: the token count in the JSONL was estimated by character count / 4, not by tokenizing with `tiktoken`. Long code / non-English / emoji-heavy content tokenizes to more tokens per character than English prose." Chapter 7's "Common eval-handoff bugs" entry #3: "eval-through-API bill is 5x what you estimated. Likely cause: the input token count was estimated for the base tokenizer, but the actual chat template on the managed side inflates by 20–30% (system prompt + wrapping). Add a 30% headroom to your estimate, then measure actuals on the first eval and re-baseline." Both apply here — the `/4` proxy is off for the content, and the server-side chat template adds visible wrapping on every call.
- **Fix:** Chapter 4's tokenization discipline: use the base model's actual tokenizer (`tiktoken.encoding_for_model("gpt-4o")` for the GPT-4 family, Anthropic's `count_tokens` endpoint for Claude, Vertex's `count_tokens` for Gemini, etc.) instead of `len(text)/4`. Chapter 7: "Add a 30% headroom to your estimate, then measure actuals on the first eval and re-baseline." For a managed FT, the chat-template inflation is unavoidable server-side — the manifest's `base_model_tokenizer` field should be set and the eval-cost estimate should apply the 30% headroom before any budget is committed.
- **Runbook entry:** `eval-through-API bill multiple× estimate → check estimate used the base model's tokenizer (not len/4) and added ~30% chat-template headroom → re-baseline after first eval measures actuals.`

## Checkpoint

You are done with this lab when you can, without rechecking the answer key:

- Name the top three OpenAI-side failure modes from chapter 2 ("fine-tune ignores system prompt," "job rejected for content policy," "job succeeded but model returns 'model not found'") and the chapter-2 fix for each.
- Classify a cross-backend eval discrepancy as (a) chat-template mismatch (chapter 7), (b) log-likelihood-vs-generative variant mismatch (chapter 7), (c) base-model contamination disclosure (chapter 7), or (d) sampling-parameter drift (chapter 7) from the shape of the leaderboard anomaly.
- State the chapter-3 Vertex "two things that surprise OpenAI-natives": GCP IAM on three separate resources, and `role: "model"` not `"assistant"`.
- State the chapter-5 QPS rule: PT dominates at low QPS, per-token inference dominates at high QPS — and name a workload shape for each.
- State the chapter-2 fire-drill posture: keep the training JSONL in source control + a manifest with the pinned base version + at least one comparison eval against an alternate base, so deprecation is a drill, not an outage.

## Hand-off

The reflex you built here is the operational runbook that chapter 6's ADR and chapter 7's cross-backend eval report both assume exists. Chapter 6: every ADR lists exit triggers (vendor deprecation, residency change, volume crossover) — those triggers only reach you as a 3 AM email if the runbook exists. Chapter 7's "The SLO — quality contract linkage" (the mod-108 release-gate manifest re-run against the hosted endpoint on a schedule) is one of the mechanisms that *produces* the symptoms in cases 2, 7, and 10 above. The 10 cases here are the starting kit; add to it as you accumulate real incidents from [`exercise-01`](../exercises/exercise-01-openai-fine-tuning-end-to-end.md) (training-side failures), [`exercise-02`](../exercises/exercise-02-managed-vs-self-hosted-cost-and-privacy-matrix.md) (cost / privacy surprises), and [`exercise-03`](../exercises/exercise-03-shared-eval-harness-across-vendors.md) (cross-backend reconciliation mismatches), and from production. [`lab-01`](lab-01-per-vendor-converter-and-roundtrip-drill.md) and [`lab-02`](lab-02-four-lane-cost-arithmetic-drill.md) give you the conversion-layer and cost-arithmetic reflexes that cases 3, 5, 6, and 10 draw on directly.
