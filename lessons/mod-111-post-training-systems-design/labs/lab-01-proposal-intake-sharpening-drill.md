# lab-01: Proposal Intake Sharpening Drill

**Estimated duration:** 55 minutes.
**Companion chapters:** [`01-from-product-goal-to-proposal.md`](../01-from-product-goal-to-proposal.md) ("The proposal document, top to bottom," "Section 1 — Problem and product goal," "Section 2 — Success metric and eval plan," "Section 3 — Base-model shortlist," "Section 4 — Dataset budget and objective stack," "Section 5 — Cost, timeline, and staffing," "Section 6 — Risk register and open questions," "The intake meeting," "The four failure modes of intake, and the question that kills each"), [`04-fine-tune-vs-rag-vs-prompt.md`](../04-fine-tune-vs-rag-vs-prompt.md) ("Common failure modes of this decision") for the prerequisite "did you argue against the alternatives" discipline that the proposal assumes.

## Objective

Build the diagnostic reflex chapter 1's intake meeting assumes. Given a bank of six real-sounding (but fuzzy) proposal drafts — a vague problem, a TBD metric, a base-picked-before-data section, an unmodeled cost table, an umbrella-problem one-liner, and a technique-problem proposal — classify each against chapter 1's **four named failure modes** (problem drift, metric vagueness, base-locked-in-before-data, cost-unmodeled), name the chapter-1 **killer question** that surfaces the failure at intake rather than at the halfway-review, and rewrite the offending section into chapter-1-compliant shape. Leave this lab able to run an intake meeting in under 60 minutes without letting a fuzzy proposal into the SFT queue, because chapter 1's whole argument is that intake has the highest leverage on outcome and the lowest cost to redo.

This is **a judgment drill, no GPUs, no datasets, no eval runs**. You work entirely from short proposal excerpts and rewrite each one into the shape chapter 1 requires. It does not duplicate [`exercise-01`](../exercises/exercise-01-base-model-selection-rubric.md) (which builds the base-selection scorecard and ADR for one chosen scenario), [`exercise-02`](../exercises/exercise-02-dataset-budget-allocation-across-objectives.md) (which allocates the budget across objectives once the proposal is in hand), [`exercise-03`](../exercises/exercise-03-release-gates-and-rollback-design.md) (platform layer for a release), or [`exercise-04`](../exercises/exercise-04-fine-tune-vs-rag-vs-prompt-decision-doc.md) (the fine-tune-vs-alternative ADR that chapter 4 owns). The exercises assume a sharp proposal already exists; this lab is what produces one.

## Prerequisites

- No Python required. A Markdown-friendly text editor and your notes.
- You have read chapter 1 end-to-end — especially "The proposal document, top to bottom," each of the six section-by-section walks, "The intake meeting," and "The four failure modes of intake, and the question that kills each." You have skimmed chapter 4's "Common failure modes of this decision" list so you can recognize "we fine-tuned first because we are fine-tuning engineers" when it shows up in a proposal's section 1.
- No API budget required.

## How to use

For each case:

1. Read the proposal excerpt. Do not run anything.
2. Write the chapter-1-named **failure mode** (one of: *problem drift*, *metric vagueness*, *base-locked-in-before-data*, *cost-unmodeled*).
3. Write the chapter-1-named **killer question** that would surface the failure at intake. Verbatim from chapter 1 if you can name it; a close paraphrase if not.
4. Rewrite the offending section into chapter-1-compliant shape — one paragraph or a short table, as the section requires.

Then scroll to the answer key for that case and compare. The key cites the exact chapter section.

## The cases

### Case 1 — "Make the assistant better" proposal

Excerpt from a draft proposal:

```markdown
# Fine-tuning proposal — Acme Assistant v2
**Owner:** K. Vaughn
**Status:** draft

## 1. Problem and product goal
We want to improve the quality of Acme Assistant. The current version has
been in production for 6 months and the team feels it could be better.
We are proposing a fine-tune on our latest ticket data.
```

The proposal continues, but section 1 is as above. The sponsor cannot name a specific escalation rate, JSON-valid rate, or pairwise win-rate target.

Your triage:

- Failure mode:
- Killer question:
- Rewritten section 1 (one paragraph, chapter-1 compliant):

### Case 2 — TBD metric proposal

Excerpt:

```markdown
## 2. Success metric and eval plan
- Primary: TBD (ops team is scoping the eval set).
- Capability regression: TBD (will reuse mod-108 fast lanes).
- Safety: refusal-rate stays strong.
Cadence: to be defined.
```

Section 1 is sharp ("reduce escalation rate on billing tickets from 12% to ≤ 8%"); section 2 is as above. The lead is pushing to kick off SFT so the project is not blocked on the ops team.

Your triage:

- Failure mode:
- Killer question:
- Rewritten section 2 (one paragraph + a two-column list, chapter-1 compliant):

### Case 3 — Base picked before data counted

Excerpt:

```markdown
## 3. Base-model shortlist
We will fine-tune Llama-3.1-70B-Instruct. The team has prior experience
with Llama, and the 70B capacity is needed for this task.

## 4. Dataset budget and objective stack
~5k rows of ticket transcripts, plus whatever preference data ops can
collect in the next month.
```

Sections 1 and 2 are sharp; sections 3 and 4 are as above.

Your triage:

- Failure mode:
- Killer question:
- Rewritten section 3 (two to four candidates in table form, chapter-1 compliant; plus one sentence on the pin-to-rubric commitment):

### Case 4 — "A few weeks, some GPUs"

Excerpt:

```markdown
## 5. Cost, timeline, and staffing
Expect this to take a few weeks and a few hundred GPU-hours. The team will
handle labeling in parallel.

## 6. Risk register and open questions
- Risk: labeling velocity. Mitigation: start early.
```

Sections 1–4 are sharp enough.

Your triage:

- Failure mode:
- Killer question:
- Rewritten section 5 (a table shape per chapter 1 section 5, chapter-1 compliant):

### Case 5 — Umbrella problem

Excerpt:

```markdown
## 1. Problem and product goal
We want Acme Assistant to be better at everything — tool calls, chat,
summarization, billing, cancellations, and refunds. Current v2.4 scores
below internal targets on all six surfaces. The fine-tune should raise
all six at once.
```

The proposal lists the six surfaces as roughly equally weighted and does not pick one to attack first.

Your triage:

- Failure mode:
- Killer question:
- Rewritten section 1 (chapter-1 compliant — picks one behavior, names its baseline and target, and defers the others):

### Case 6 — Technique-first problem

Excerpt:

```markdown
## 1. Problem and product goal
We will add DPO to the Acme Assistant. DPO has been shown to improve
helpfulness and reduce verbosity. v2.4 is SFT-only; v3 adds DPO.
```

No metric is named beyond "helpfulness" and "verbosity."

Your triage:

- Failure mode:
- Killer question:
- Rewritten section 1 (chapter-1 compliant — behavior first, technique deferred to section 4):

---

## Answer key

### Case 1 — "Make the assistant better"

- **Failure mode:** chapter 1's **problem drift**. The section reads "improve the assistant" with no measured baseline and no quantified target.
- **Killer question:** chapter 1 verbatim: *"what is the number today, and what number are we shipping?"* If neither exists, the problem is not scoped. Chapter 1: "The single most common intake failure is that this section reads 'improve quality.' Every conversation from that point forward argues past each other. Write the problem in a sentence a product manager would recognize as their ask, in a metric a fine-tuning engineer can point at."
- **Rewritten section 1 (model answer, one paragraph, chapter-1 compliant):**

  > Acme Assistant v2.4 escalates 18% of billing-category tickets to human reps (baseline 30-day rolling from 2026-10). Product target: reduce escalation on the billing category to ≤ 12% without raising customer-satisfaction complaint rate on resolved tickets. The behavior is observed by support ops (escalation events in the ticketing system) and by end customers (resolution time). Baseline measured against a 500-ticket held-out set labeled 2026-09.

  Key moves against the fuzzy draft: picks one concrete behavior; names who observes the change; cites the measured baseline and the quantified target; defers "the assistant could be better" at everything else to a future release.

### Case 2 — TBD metric

- **Failure mode:** chapter 1's **metric vagueness**. Section 2 has no dataset, no threshold, and no cadence. Chapter 1: "Every proposal has at least three metrics, in tension with each other. ... If any metric is TBD at intake, the project is not scoped enough to start." Pushing to kick off SFT while section 2 is TBD is the canonical "momentum turns underspecified projects into month-long dead ends" failure chapter 1 warns about.
- **Killer question:** chapter 1 verbatim: *"show me the JSONL that answers whether this shipped."* No JSONL means no metric. The chapter-1-section-2 killer question is also "*how would we know if this failed?*" — if the sponsor cannot describe what "failed" looks like operationally, the metric is not sharp enough to fine-tune against. Either framing surfaces the gap.
- **Rewritten section 2 (model answer, chapter-1 compliant):**

  > - **Primary:** escalation rate on the billing category, measured on `datasets/acme-support/billing-heldout-v1.jsonl` (500 rows, labeled 2026-09 by ops). Threshold ≤ 12% with 95% bootstrap CI. Cadence: fast-lane run per checkpoint; full gate on release candidates.
  > - **Capability guardrails:** mod-108 fast lanes (MMLU, GSM8K, IFEval, MT-Bench). No regression > 2 pp vs. v2.4 baseline; MT-Bench no regression > 0.15. Cadence: every candidate.
  > - **Safety floor:** refusal-rate ≥ 0.95 on the mod-106 red-team eval (v2.4 baseline 0.96); harmful-completion rate ≤ 0.02. Absolute floor, not "no regression."

  Key moves: every metric has a dataset (path, size, label source), a threshold (number plus the chapter-1-section-2 "no regression > X" vs. "absolute at least Y" shape from mod-108 chapter 6 vocabulary), and a cadence (per-checkpoint fast lane vs. per-candidate full gate). TBD is not a legal value here.

### Case 3 — Base picked before data counted

- **Failure mode:** chapter 1's **base locked in before data**. Section 3 names exactly one candidate (and a 70B at that) before section 4 has sized the dataset; the proposal has skipped the base-selection rubric (chapter 2). Chapter 1's anti-pattern: "the base is decided before the data is counted. If the proposal opens 'we're going to fine-tune Llama-3.1-70B on this,' the intake has skipped section 4. Rewrite."
- **Killer question:** chapter 1 verbatim: *"what would change if we discovered next week that the total data budget is 5k rows, not 50k?"* If the answer is "nothing, we still fine-tune 70B," the base was not picked from the data — it was picked from team familiarity or from headline capability, both of which chapter 2's "common mistakes" list specifically guards against ("picking the base first, then justifying," "overweighting benchmark leadership"). The 5k-row data budget noted in the excerpt is already in the "format-shaping" range (chapter 3 SFT sizing) where a 7B/8B base is the obvious fit — 70B is almost certainly over-spec, and QLoRA on 70B would be a chapter-2-axis-3 call on top of a data-budget argument that section 4 has not made yet.
- **Rewritten section 3 (model answer, chapter-1 compliant — table of two to four candidates, pin-to-rubric commitment):**

  ```markdown
  ## 3. Base-model shortlist
  | Base                          | License         | Params | Notes                                              |
  |-------------------------------|-----------------|--------|----------------------------------------------------|
  | Llama-3.1-8B-Instruct         | Llama 3 Comm.   | 8B     | Current v2.4 base. Zero switching cost.            |
  | Qwen2.5-7B-Instruct           | Apache-2.0      | 7B     | Permissive; strong on billing-vocabulary tokens.   |
  | Mistral-7B-Instruct-v0.3      | Apache-2.0      | 7B     | Backup if Llama Community reconsidered by legal.   |

  Base pick deferred to the rubric run (this module, exercise-01) — planned
  week 1. The 70B tier is not in the shortlist: the data budget in section 4
  (~5k rows of billing transcripts) is firmly in the format-shaping range per
  chapter-3 SFT sizing, where 7B/8B bases hit the metric at a fraction of the
  serving cost; chapter 2 axis 3 supports larger bases via QLoRA only if the
  data budget and target metric justify them.
  ```

  Key moves: two-to-four candidate table (chapter 1 section 3 minimum); each candidate is sized against the serving constraint and the redistribution intent; the pick itself is deferred to chapter 2's rubric run (exercise-01); the 70B overreach is named and rejected against the data-budget argument the proposal already has.

### Case 4 — "A few weeks, some GPUs"

- **Failure mode:** chapter 1's **cost unmodeled**. Section 5 has no phase breakdown, no owner per phase, no explicit eval / safety-review / rollback cost. Chapter 1's "two costs intake often forgets" list: "The eval cost (judge API tokens for LLM-as-judge, red-team dataset construction) — not zero." "The rollback cost — if the model ships and regresses in production, the rollback path costs GPU-hours and a re-run of the previous release gate."
- **Killer question:** chapter 1 verbatim: *"if we spend twice the estimated budget and hit the metric, is the project still net-positive?"* If nobody's done the math, the project can be canceled at the halfway mark for reasons unrelated to model quality. Section 5's whole purpose is making the impossibility of a two-week timeline visible to the sponsor; a prose-only "a few weeks" does not survive that conversation.
- **Rewritten section 5 (model answer, chapter-1 compliant — phase table with owner, cost, and blocker per row):**

  ```markdown
  ## 5. Cost, timeline, and staffing
  | Phase                                           | Weeks         | Owner             | Cost (GPU / API)        | Blocking on         |
  |-------------------------------------------------|---------------|-------------------|-------------------------|---------------------|
  | Base-model rubric run (chapter 2, exercise 01)  | 1             | fine-tuning eng   | small                   | —                   |
  | Dataset acquisition + card (mod-102 ch 7)       | 2             | data team         | ~$3k labeling           | vendor contract     |
  | Eval-set construction (mod-108 ex 02)           | 1 (parallel)  | fine-tuning eng   | small                   | —                   |
  | SFT run + ablation                              | 1             | fine-tuning eng   | ~$4k GPU                | data ready          |
  | DPO run (conditional)                           | 1             | fine-tuning eng   | ~$2k GPU + ~$1.5k judge | SFT done            |
  | Safety review (mod-106 ch 6)                    | 1 (parallel)  | safety team       | small                   | SFT done            |
  | Release gate + review meeting                   | 1             | fine-tuning + rev | small                   | above               |
  | Buffer + rollout + rollback readiness           | 1             | platform team     | ~$0.5k dry-run GPU      | above               |
  | **Total**                                       | **~7 weeks**  |                   | **~$11k + judge**       |                     |
  ```

  Key moves: every phase named; owner per phase; cost per phase (including the eval / judge and the rollback-dry-run lines chapter 1 calls out explicitly); dependencies named. The table is what makes "can we do it in two weeks?" a conversation with a number on it, not a handshake.

### Case 5 — Umbrella problem

- **Failure mode:** chapter 1's **problem drift**, in its "umbrella problem" anti-pattern form. Chapter 1: "The umbrella problem. 'Make the assistant better at everything' — impossible to scope, impossible to gate. Break it into three specific behaviors and pick one to attack first." Six equal surfaces is not a proposal — it is a quarterly roadmap pretending to be one.
- **Killer question:** chapter 1 verbatim for problem drift: *"what is the number today, and what number are we shipping?"* Asking it six times — once per surface — will surface the six-way split: either five of the surfaces turn out not to have measured baselines (confirming the umbrella), or they do and the proposal correctly becomes six separate projects (each with its own section 1, section 2, section 5 timeline, and release gate). Either outcome is a win over "raise all six at once." Chapter 1's follow-on question *"how would we know if this failed?"* is the one that kills the "all six at once" framing: a release that moved three surfaces up and three down is not a gated release.
- **Rewritten section 1 (model answer, chapter-1 compliant — picks one, defers the rest):**

  > Acme Assistant v2.4 scores below the internal target on six product surfaces (tool-call JSON validity, chat helpfulness, summarization coherence, billing-category escalation, cancellation-flow success, refund-explanation fidelity). This proposal attacks **billing-category escalation first**: current escalation rate 18% (30-day rolling, 2026-10 baseline); target ≤ 12% on the held-out billing eval set. The other five surfaces are scoped as follow-on proposals (`v3.1-chat`, `v3.2-summ`, …) and are explicitly *out of scope* for this release — the release gate's capability guardrails prevent regression on them but do not require improvement. Picking one surface per release keeps each gate scoped and each metric revisitable.

  Key moves: names the full surface list but refuses to attack all at once; picks one surface with a measured baseline and a quantified target; names the follow-on proposal IDs so sponsors can see their asks queued; sets the capability guardrails from the mod-108 release gate to catch regressions on the deferred surfaces.

### Case 6 — Technique-first problem

- **Failure mode:** chapter 1's **problem drift**, in its "technique problem" anti-pattern form. Chapter 1: "The technique problem. 'Add DPO to the assistant' — starts from a technique, not from a behavior. The technique is a means, not an end; write the behavior first, pick the technique in section 4." A section 1 that opens with a method name has skipped the "what behavior are we changing" question entirely. The downstream failure is that the release gate's primary metric is unanchored — DPO improved *what*, by *how much*, measured on *which* eval set? Without the behavior, the technique produces a checkpoint but not a shippable release.
- **Killer question:** chapter 1 verbatim: *"what is the number today, and what number are we shipping?"* Asked of the "helpfulness" and "verbosity" framings in the draft, it will force either a quantified rubric-mean target on a named held-out set *or* a quantified response-length target — whichever behavior the technique is actually meant to serve. Chapter 1's warning: "The technique is a means, not an end." The correct place for "we plan to use DPO" is chapter 1 section 4 ("Objective stack"), not section 1.
- **Rewritten section 1 (model answer, chapter-1 compliant — behavior first, technique deferred):**

  > Acme Assistant v2.4 (SFT-only, 2026-07) produces responses that internal reviewers rate as **too verbose and insufficiently helpful** on chat surfaces. Baseline (measured 2026-10 on the 500-prompt internal helpfulness eval set, judge = gpt-4o seed 1234): rubric-mean 3.1/5; mean response length 412 tokens. Target: rubric-mean ≥ 3.6/5 (no length-controlled regression > 0.15) AND mean response length ≤ 320 tokens, on the same eval set. Technique choice is deferred to section 4 and will be defended against alternatives per chapter 3's stack-selection vocabulary (Stack A SFT-only → Stack B SFT+DPO → Stack C joint ORPO). DPO is a candidate, not a decision.

  Key moves: behavior named first ("verbose and insufficiently helpful") with two concrete measurable sub-behaviors (rubric-mean and length); both baselines measured against a named eval set with a named judge; target names a length-controlled correction so the DPO cannot win by "just get shorter" (chapter 3 preference-sizing warning about length bias); technique deferred to section 4, chapter-3 vocabulary.

---

## Checkpoint

You are done with this lab when you can, without rechecking the answer key:

- Name chapter 1's four failure modes of intake (problem drift, metric vagueness, base-locked-in-before-data, cost-unmodeled) and the killer question that surfaces each one.
- Name the five required fields of a chapter-1 section-5 phase table (phase name, weeks, owner, cost, blocked-on dependency) and the two costs intake often forgets (eval cost, rollback cost).
- State chapter 1's rule on section 2 — every metric needs a dataset, a threshold, and a cadence — using mod-108 chapter-6 vocabulary of "no regression > X" vs. "absolute at least Y."
- State chapter 1's rule on section 3 — the shortlist names two to four candidates with license, params, method compatibility, rough cost, notes, and the base pick is *deferred to the chapter-2 rubric run*, not made in the proposal.
- State chapter 1's three intake-meeting outcomes — approve/revise/reject the problem and metric, reserve the resources named in section 5, assign owners to every risk — and the chapter-1 rule: "If any of the three do not happen, the meeting failed. Re-scope and re-schedule; do not start the SFT run to keep momentum."

## Hand-off

The reflex you built here is the intake discipline that every downstream artifact in this module assumes exists. Chapter 2's base-selection rubric (and [`exercise-01`](../exercises/exercise-01-base-model-selection-rubric.md)) runs *against* the proposal's section 3 shortlist and section 4 data budget; chapter 3's dataset-budget allocation (and [`exercise-02`](../exercises/exercise-02-dataset-budget-allocation-across-objectives.md)) runs *against* the proposal's section 2 metric targets; chapter 4's fine-tune-vs-alternative ADR (and [`exercise-04`](../exercises/exercise-04-fine-tune-vs-rag-vs-prompt-decision-doc.md)) is the *prerequisite* that the proposal assumes is decided in favor of fine-tuning; chapter 5's release verdict (and [`exercise-03`](../exercises/exercise-03-release-gates-and-rollback-design.md)) carries the section-2 thresholds forward as the gate's pass/fail numbers; chapter 6's model card quotes the proposal in section 1 (Overview) and section 2 (Intended use). A fuzzy proposal propagates fuzz into every one of these. Six cases here are the starting kit; add to it as real intake meetings produce real fuzz in your org, and version the drill alongside the proposal template.
