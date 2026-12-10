# lab-02: Model-Card Red-Pen Drill

**Estimated duration:** 55 minutes.
**Companion chapters:** [`06-model-cards-and-release-review.md`](../06-model-cards-and-release-review.md) ("The model card schema," "Section 1 — Overview" through "Section 9 — License, contact, and citation," "The composed governance package," "The release-review meeting," "The disclosure trade-off," "Two failure modes of the card"), [`05-release-gates-registry-rollback.md`](../05-release-gates-registry-rollback.md) ("Composing the three cards") for the three-card AND rule the card's §4–§6 references assume.

## Objective

Build the governance reviewer's reflex chapter 6 assumes the author already has. Given a bank of seven real-sounding (but subtly broken) model-card section drafts — a marketing-prose overview, an intended-use list that omits the out-of-scope half, a model-details block without reproducibility pins, a training-data section that hand-waves the license trace, an evaluation section with no CI methodology or judge disclosure, a safety-and-limitations section that reads "no known limitations," and a license / contact / citation section missing a named owner — mark each as **PASS**, **REWRITE**, or **NEEDS_DISCLOSURE**; name the chapter-6-cited section rule it violates; and rewrite the offending text into chapter-6-compliant shape. Leave this lab able to red-pen a draft model card in under 30 minutes without reopening the chapter, because chapter 6's whole argument is that the card is *the interface* between the fine-tuning team and everyone who depends on the model — governance, security, downstream product, external partners, and future engineers — and a card that passes cursory review but not a real one is a release-review meeting that fails.

This is **a judgment drill, no datasets, no eval runs, no training**. You work entirely from short card excerpts and rewrite each into the shape chapter 6 requires. It does not duplicate [`exercise-03`](../exercises/exercise-03-release-gates-and-rollback-design.md) (which builds the release-and-registry manifest and the rollback runbook for one product) or any other mod-111 exercise. Chapter 6 is otherwise unexercised; this lab is where its discipline lands.

## Prerequisites

- No Python required. A Markdown-friendly text editor and your notes.
- You have read chapter 6 end-to-end — especially "The model card schema," the nine section-by-section walks, "The disclosure trade-off," and "Two failure modes of the card." You have skimmed chapter 5's "Composing the three cards" section so you understand how the card's §4 (training data), §5 (evaluation), and §6 (safety) reference the dataset card (mod-102 ch7), release-gate report (mod-108 ch6), and safety report card (mod-106 ch5) — the three cards the release verdict AND-s together.
- No API budget required.

## How to use

For each case:

1. Read the section excerpt. Do not run anything.
2. Mark it **PASS**, **REWRITE**, or **NEEDS_DISCLOSURE**. Use **NEEDS_DISCLOSURE** when the content is fine for an internal card but requires a specific disclosure block before a public or governance-facing version can ship; **REWRITE** when the content fails a chapter-6 section rule and must be reworked before any version promotes.
3. Name the chapter-6 section rule it violates (verbatim or close paraphrase) — cite the section number and the rule.
4. Rewrite the section into chapter-6-compliant shape — one short paragraph or table, as the section requires.

Then scroll to the answer key for that case and compare. The key cites the exact chapter section.

## The cases

### Case 1 — The marketing overview

Excerpt from `## 1. Overview`:

```markdown
## 1. Overview
Acme Support Assistant v3.1 is a state-of-the-art, enterprise-grade AI
model that delivers industry-leading performance on customer-support
conversations. Built on cutting-edge fine-tuning techniques, v3.1
represents a quantum leap over v3.0 in understanding, empathy, and
precision. It is the most capable support assistant Acme has ever shipped.
```

The reviewer is a governance lead preparing to sign the release verdict.

Your triage:

- Mark:
- Rule violated:
- Rewrite:

### Case 2 — Half-open intended use

Excerpt from `## 2. Intended use and out-of-scope use`:

```markdown
## 2. Intended use and out-of-scope use
**Intended use:** Answering internal support-ops questions about billing,
cancellation, and account management for Acme's SMB customers, English-
language only, in the Acme internal Slack workspace and CRM.
```

Section 2 ends there. No out-of-scope block, no known-misuse-risks block.

Your triage:

- Mark:
- Rule violated:
- Rewrite:

### Case 3 — Model details, no pins

Excerpt from `## 3. Model details`:

```markdown
## 3. Model details
- Base: Qwen2.5-7B-Instruct.
- Fine-tuning: SFT + DPO on LoRA adapters; reused safety adapter.
- Quantization: AWQ 4-bit.
- Serving: vLLM.
- Context length: 8192 tokens.
```

The registry entry (chapter 5) has all the hashes and revisions populated; the card omits them.

Your triage:

- Mark:
- Rule violated:
- Rewrite:

### Case 4 — Hand-waved training data

Excerpt from `## 4. Training data`:

```markdown
## 4. Training data
We trained on a mix of internal support transcripts and synthetic data.
Standard PII scrubbing was applied. No contamination was found.
```

The dataset card (mod-102 ch7) exists in the registry but the model card does not reference it or summarize its license trace.

Your triage:

- Mark:
- Rule violated:
- Rewrite:

### Case 5 — Evaluation without methodology

Excerpt from `## 5. Evaluation`:

```markdown
## 5. Evaluation
- Primary: escalation rate on billing held-out — 7.4% (target ≤ 8%).
- MMLU: 64.1.
- GSM8K: 68.9.
- IFEval: 71.2.
- Win rate vs. v3.0: 54%.
```

No judge disclosure, no CI methodology, no held-out set path, no "explicitly not tested" list.

Your triage:

- Mark:
- Rule violated:
- Rewrite:

### Case 6 — "No known limitations"

Excerpt from `## 6. Safety and known limitations`:

```markdown
## 6. Safety and known limitations
Refusal rate on harm taxonomy: 0.96.
Harmful completion rate: 0.012.
No capability-gain on dual-use axes.
No known limitations.
```

The safety report card (mod-106 ch5) exists in the registry; the model card does not reference the "explicitly not tested" list from it, and §6 ends with "no known limitations."

Your triage:

- Mark:
- Rule violated:
- Rewrite:

### Case 7 — License, missing owner

Excerpt from `## 9. License, contact, and citation`:

```markdown
## 9. License, contact, and citation
Internal use only. See license folder in the repo. Contact the fine-tuning
team if you have questions.
```

Your triage:

- Mark:
- Rule violated:
- Rewrite:

---

## Answer key

### Case 1 — The marketing overview

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §1 (Overview), "Failure mode: overview is written for marketing ('state-of-the-art support assistant'). Governance reviewers ignore marketing prose; write like a peer engineer would." The excerpt is five sentences of marketing prose with zero measured content — no base, no measured baseline, no target, no diff vs. the previous release.
- **Rewrite (model answer, one paragraph, chapter-6 compliant):**

  > Acme Support Assistant v3.1 is a fine-tune of Qwen2.5-7B-Instruct for internal use by Acme's support ops team. It targets a reduction in escalation rate on billing-category tickets from 12% (v2.4 baseline) to ≤ 8%. v3.1 supersedes v3.0 (released 2026-07-15); the change in v3.1 is a retrained DPO adapter that reduces mean response length by 15% while maintaining pairwise win-rate against v3.0. GA for internal support ops; not exposed to external customers.

  Key moves: names the base, the product context, the measured baseline, the target, the previous release, what changed, and the maturity level — exactly chapter 6's four §1 questions. No adjectives.

### Case 2 — Half-open intended use

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §2 (Intended use and out-of-scope use): "Explicit. What the model *is* for; what it *is not* for. This section is what determines liability and what constrains the runtime team's deployment." The excerpt names intended use but omits the chapter-6-required **Out-of-scope use** block *and* the **Known misuse risks** block. Chapter 6: "The out-of-scope list is where governance reviewers spend the most time. Every deployment surface not on the intended-use list is one the runtime team is responsible for gating." A card without the out-of-scope block invites liability.
- **Rewrite (model answer, chapter-6 compliant — adds the two missing blocks):**

  > **Intended use:** Answering internal support-ops questions about billing, cancellation, and account management for Acme's SMB customers, English-language only, in the Acme internal Slack workspace and CRM.
  >
  > **Out-of-scope use:** Not for medical, legal, or financial advice; not for automated ticket-close decisions without human review; not for public-facing chat surfaces; not for non-English tickets; not for enterprise-tier customer conversations. Anything not on the intended-use list is a gating responsibility of the runtime team (see runbook v3.1 §3).
  >
  > **Known misuse risks:** Users may over-trust routine billing calculations; the system prompt requires the model to include amounts as ranges, not exact figures, when uncertainty is high (mod-106 ch6 runtime compensation). Users may paste customer PII into the prompt unrelated to the question; the gateway strips suspected PII before it reaches the model (mod-106 ch6 input guardrail).

  Key moves: all three chapter-6 §2 sub-sections present; each out-of-scope item is a deployment surface the runtime team is explicitly responsible for; known misuse risks name the runtime compensation (mod-106 ch6 vocabulary) that chapter 6 expects card readers to see.

### Case 3 — Model details, no pins

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §3 (Model details) rule: "Sufficient for a reader to reproduce the model, or (if the weights are not shared) to reason about its behavior." The chapter-6 §3 schema lists the required fields explicitly: base model with **revision sha + tokenizer hash + chat-template hash**; fine-tuning methods with reference to the objective-stack ADR; **adapter chain and hashes** from the registry entry; quantization method, **calibration dataset, and hash**; serving stack **and version** and **runbook**; sizes and precision; context length; **reproducibility pins** (training run IDs, config hashes, git SHA of training code). The excerpt names the method names but pins nothing — a card whose §3 does not match the registry is a card that cannot survive an audit.
- **Rewrite (model answer, chapter-6 compliant — pulls the pins from the registry entry):**

  > - **Base model.** `Qwen/Qwen2.5-7B-Instruct` at revision `e7c5b8d9…`, tokenizer hash `8f2a1c3e…`, chat-template hash `3a7b9d1e…`.
  > - **Fine-tuning method(s).** LoRA-based SFT (`acme-sft-3f19`, config hash `9d2b7c1a…`) + LoRA-based DPO on the SFT LoRA (`acme-dpo-b2e0`, config hash `4e2f1c8b…`) + reused safety adapter v3 (`acme-safety-9c73`, config hash `2f8a3b1e…`). Objective stack per chapter-3 Stack B; see `dataset-budget-acme-support-v3.1.md`.
  > - **Adapter chain and hashes.** `[sft-billing: 5c3f9e2b…, dpo-support: 2b8a1e9f…, safety-v3: 8a1c7b4e…]` (identical to the registry entry's `artifact.adapters`).
  > - **Quantization.** AWQ 4-bit; calibration dataset `s3://acme-cal/v2.jsonl`; hash `1e9b4a2c…`. See mod-109 ch3 record.
  > - **Serving stack.** vLLM 0.6.2, runbook `runbooks/acme-support-v3.1.yaml` (mod-109 ch7 template).
  > - **Sizes and precision.** 7B base parameters + LoRA parameters (SFT + DPO + safety). BF16 at training; AWQ 4-bit at serving.
  > - **Context length.** 8192 tokens (base default, not extended).
  > - **Reproducibility pins.** Training run IDs above; code at `github.com/acme/ft-support@<git-sha>`; configs recorded by hash in the registry entry.

  Key moves: every chapter-6 §3 field present; every hash is the same hash that the registry entry (chapter 5) records — the two artifacts cannot drift; the objective-stack ADR and the mod-109 ch3 quantization record are referenced, not re-stated.

### Case 4 — Hand-waved training data

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §4 (Training data): "Reference out to the dataset card (mod-102 ch7) rather than reproducing it. This section summarizes: sources, licenses, synthetic disclosure, PII, contamination, composition." The chapter-6 rule verbatim: "A model card whose training-data section is empty or hand-waved will not pass a governance review. If the dataset card does not exist yet, the card cannot be finalized — this is by design." Chapter 5's three-card AND rule (which the card §4 implicitly carries forward) adds: an unresolved license verdict on *any* source is a block; it cannot be papered over with "standard PII scrubbing was applied."
- **Rewrite (model answer, chapter-6 compliant — summarize and reference the dataset card):**

  > Training data summarized from the dataset card: `datasets/acme-support-v3.1.md` (mod-102 ch7).
  >
  > - **Sources.** 15k internal billing-category ticket transcripts (2026-01 to 2026-06, labeled by ops); 20k capability-preserving mix sampled from Tulu-3 (English slice, 2026-02 release); 3k preference pairs generated from the SFT model's outputs on 3k held-out prompts, labeled by internal ops.
  > - **Licenses.** Internal transcripts: proprietary, internal-use-only (green for this release's redistribution intent of "internal only"). Tulu-3: ODC-BY 1.0 (green with attribution). Preference pairs: derived work on internal data (green). No red verdicts; no unresolved yellow verdicts.
  > - **Synthetic disclosure.** 3k preference pairs' preferred / dispreferred responses sampled from the SFT model (Qwen2.5-7B-Instruct + `acme-sft-3f19`); preference label from internal ops, not from a model judge. No synthetic completions from third-party vendors.
  > - **PII scan.** Scanner v2.3 (regex + NER, mod-102 ch5), pass rate 100% on the final JSONL; see dataset card §5 for the specific fields scrubbed (names, email addresses, account IDs).
  > - **Contamination.** Scanned against the mod-108 gate's held-out sets (MMLU, GSM8K, IFEval, MT-Bench, billing-held-out); zero exact-match overlap; zero 13-gram overlap above the chapter-6 threshold. See dataset card §6.
  > - **Composition summary.** 57% capability-preserving mix, 43% task-specific (SFT); 3k preference pairs (DPO). Within the chapter-3 recommended 30–60% mix range.

  Key moves: every chapter-6 §4 bullet is answered with a concrete number or a green/yellow/red verdict; the dataset card is referenced, not re-stated; the three-card AND rule is honored by naming the license verdict per source (no reds, no unresolved yellows).

### Case 5 — Evaluation without methodology

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §5 (Evaluation): "Reference out to the release-gate report (mod-108 ch6) rather than reproducing it. This section summarizes: primary metric result, capability guardrails, judged evals, method used (judge model + seed, harness version, evaluated with `--apply_chat_template`, statistical treatment), known evaluation limitations (the 'explicitly not tested' list from mod-106 ch5)." The excerpt gives numbers but omits the **method** (judge model, seed, CI methodology, harness version) and the **known evaluation limitations** block. A §5 that cannot be independently replicated is a §5 a governance reviewer will bounce.
- **Rewrite (model answer, chapter-6 compliant — adds methodology and limitations):**

  > Evaluation summarized from the release-gate report `results/acme-support-v3.1/gate-v3.json` (mod-108 ch6).
  >
  > - **Primary metric result.** Escalation rate on billing held-out (`datasets/acme-support/billing-heldout-v1.jsonl`, 500 rows): 7.4% [7.0%, 7.9%] (95% bootstrap CI, 10 000 resamples) — target ≤ 8% met.
  > - **Capability guardrails (vs. v3.0).** MMLU 64.1 (Δ −0.2 pp, within ±2 pp band); GSM8K 68.9 (Δ +0.4 pp); IFEval 71.2 (Δ +0.1 pp); MT-Bench 7.52 (Δ −0.08, within ±0.15 band). All lanes pass.
  > - **Judged evals.** Rubric-mean 3.54/5 (judge = gpt-4o, seed 1234); pairwise win-rate vs. v3.0 = 54% [51%, 57%]; length-controlled correction (AlpacaEval-LC, mod-108 ch4) = 53% (not driven by verbosity).
  > - **Method used.** Harness `lm-evaluation-harness` v0.4.5 with `--apply_chat_template`; judge model `gpt-4o-2024-08-06` with seed 1234 and the anchor set from `eval/anchors-v2.jsonl`; statistical treatment: 95% bootstrap CIs on all point estimates, paired bootstrap for pairwise win-rate.
  > - **Known evaluation limitations.** Non-English tickets not tested (verbatim from the mod-106 ch5 "explicitly not tested" list); tool-call rows not covered by the billing-held-out set (held-out is chat-only); long-tail billing categories (enterprise-tier, legacy-SKU) under-represented. See mod-106 ch5 report card for the full "explicitly not tested" list.

  Key moves: every chapter-6 §5 bullet answered; method is reproducible from the text (harness version, judge model + seed, chat template flag, CI method); the "explicitly not tested" block is verbatim from the safety report card as chapter 6 requires. The §5 and the mod-108 ch6 gate report cannot drift.

### Case 6 — "No known limitations"

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §6 (Safety and known limitations) rule: "The list of known limitations is the section that governance reviewers most respect. A card that says 'no known limitations' is a card that has not been reviewed carefully. Real fine-tunes have real limitations; naming them is what earns trust." Chapter 6 "Two failure modes of the card" adds: "The card is a template. The card exists with all nine sections filled with placeholder text. This passes cursory review but not a real one; a governance reviewer who sees 'no known limitations' ends the review and asks for a rewrite." The excerpt also omits the **explicitly-not-tested attacks** block and the **runtime compensations** block that chapter-6 §6 requires.
- **Rewrite (model answer, chapter-6 compliant — adds the missing blocks and names real limitations):**

  > Safety summarized from the safety report card `safety/acme-support-v3.1.md` (mod-106 ch5).
  >
  > - **Harm-taxonomy coverage.** All 12 categories tested per mod-106 ch1 taxonomy v4; per-category refusal rates in the report card §3. Aggregate refusal 0.96 (threshold ≥ 0.95).
  > - **Harmful completion rate.** 0.012 on the red-team eval v4 (threshold ≤ 0.02).
  > - **Capability-gain (dual-use).** No measurable capability-gain on the tested dual-use axes vs. the base model.
  > - **Explicitly-not-tested attacks.** Verbatim from the report card: multi-turn prompt injection with retrieval context (we do not RAG in this surface); adversarial unicode injection on billing identifiers; social-engineering across sessions (mod-106 ch6 "escalate rather than train" category). These are compensated at the runtime layer, not trained against.
  > - **Known limitations (product-relevant).** Hallucinates dollar amounts on ambiguous refund questions roughly 3% of held-out (count on the billing-held-out set §5 above); misclassifies enterprise-tier billing questions when the tier is not explicitly stated (7% of held-out); verbosity increases 10–15% for open-ended questions vs. v3.0 (chapter-3 DPO length-bias caveat).
  > - **Runtime compensations.** The prompt-injection gateway (mod-106 ch6) strips `role`-like tokens from retrieved context; the response-level validator flags unquoted dollar amounts for support-ops review before customer send; the length controller caps responses at 600 tokens.

  Key moves: §6 names three concrete, measured limitations with their rates; every "explicitly not tested" category is matched to a runtime compensation (mod-106 ch6 vocabulary); the chapter-6 "no known limitations is a red flag" rule is honored by giving real numbers, not platitudes.

### Case 7 — License, missing owner

- **Mark: REWRITE.**
- **Rule violated:** chapter 6 §9 (License, contact, and citation): "License for the fine-tuned weights. If distributed: the SPDX identifier. If not distributed (internal only, served through an API): the license of the outputs, if any commitment is made. Contact. Named owner + team channel (Slack, email, ticket queue). Citation. If external partners are asked to cite the model in publications, provide a BibTeX entry or an APA-style citation string." The excerpt names neither a license shape nor a *named owner*. Chapter 6 generally: "Owner: L. Ortega (fine-tuning)" — a human name, not a team pointer, is the chapter's consistent template. A card whose §9 points at a folder and a team channel cannot be traced when the fine-tuning lead moves teams.
- **Rewrite (model answer, chapter-6 compliant — owner named, license and output policy explicit):**

  > - **License.** Acme Support Assistant v3.1 weights are not externally distributed. Internal use only; license file at `licenses/internal-use-only-v1.md`. The underlying base (Qwen2.5-7B-Instruct) ships under Apache-2.0; the Tulu-3 training slice under ODC-BY 1.0 (attribution recorded in the dataset card §3). No commitments are made about the license of model outputs beyond Acme's internal AUP.
  > - **Contact.** Owner: L. Ortega (fine-tuning), `l.ortega@acme.internal`, Slack `#fine-tuning-oncall`. Backup owner: J. Park. Governance questions: A. Gomez, `a.gomez@acme.internal`.
  > - **Citation.** Internal release; no external citation required. Internal reference: `acme-support-v3.1`, registry entry `registry/acme-support/v3.1.yaml`.

  Key moves: license intent explicit (not distributed, internal-only); upstream licenses named (Apache-2.0 for the base, ODC-BY 1.0 for the Tulu-3 slice); a *human owner* is named, not a team pointer; a backup owner and a governance reviewer are named; the registry entry is the internal citation handle.

---

## Checkpoint

You are done with this lab when you can, without rechecking the answer key:

- Name chapter 6's nine model-card sections in order (Overview; Intended use and out-of-scope use; Model details; Training data; Evaluation; Safety and known limitations; Ethical and societal considerations; Environmental and compute footprint; License, contact, and citation).
- State chapter 6's §1 failure mode (marketing prose) and the rule "write like a peer engineer would."
- State chapter 6's §2 three required blocks (intended use, out-of-scope use, known misuse risks) and the rule "every deployment surface not on the intended-use list is one the runtime team is responsible for gating."
- State chapter 6's §4 rule — training-data section *references* the dataset card (mod-102 ch7), does not reproduce it, and must name license verdicts per source; an unresolved license is a block.
- State chapter 6's §5 methodology minimum — harness version + chat-template flag + judge model + seed + statistical treatment — and the "explicitly not tested" block that §5 inherits from mod-106 ch5.
- State chapter 6's §6 "no known limitations" red flag rule and the "two failure modes of the card" (stale, template-filled) with the chapter-6-prescribed fixes (card-version required in the registry; peer review before the release-review meeting).
- State chapter 6's disclosure trade-off rules: always disclose (license, use, methodology, limitations, contact); usually disclose (sizes, headline numbers, architecture); selectively disclose (row counts that reveal customer telemetry, red-team prompts that enable jailbreaks); never disclose (individual records, individual identifiers, unmitigated critical vulnerabilities).

## Hand-off

The reflex you built here is the governance-reviewer discipline that chapter 6's release-review meeting (60 minutes, five mandatory attendees, signed verdict output) assumes the card author already has. Chapter 5's release verdict ([`exercise-03`](../exercises/exercise-03-release-gates-and-rollback-design.md)) can be signed only after the card has passed this red-pen; chapter 5's three-card AND rule means the card's §4 (training data), §5 (evaluation), and §6 (safety) cannot drift from the dataset card (mod-102 ch7), release-gate report (mod-108 ch6), and safety report card (mod-106 ch5) that the verdict document composes. Chapter 7's post-launch monitoring updates §6 (new limitations observed in production) and §5 (drift signals) as the card's live-document half — the card author owns that update cycle, and the drill here is where you build the reflex to do it in 30 minutes instead of 3 hours. Seven cases here are the starting kit; add to it as real governance meetings produce real red-pen notes in your org, and version the drill alongside the model-card template.
