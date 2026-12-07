# lab-03: Judge-Bias Triage Drill

**Estimated duration:** 55 minutes.
**Companion chapters:** [`04-llm-as-judge.md`](../04-llm-as-judge.md) ("The two protocols," "The four biases and how to control them," "Prompt-engineering the judge," "Choosing a judge model," "Agreement metrics," "What to report"), with cross-references to [`06-release-gate-eval-suite.md`](../06-release-gate-eval-suite.md) (gate-manifest judge pins and the chapter-4 "what to report" list) and [`07-eval-pitfalls-and-handoff.md`](../07-eval-pitfalls-and-handoff.md).

## Objective

Build the judgment muscle chapter 4's bias-control section assumes. You are handed a batch of **10 realistic LLM-as-judge artifacts** — single-answer rubric scores, pairwise verdicts with reasoning traces, anchor-set agreement numbers, and one-line cross-run deltas — and you have to walk each one through the triage pipeline: identify which of chapter 4's **four biases** (position, verbosity, self-preference, style) is most likely corrupting the number, pick the specific chapter-4 control that neutralizes it, and prescribe the manifest-level fix chapter 6's gate consumes. Leave this lab able to open any judged-eval report and defend "trust this score" or "do not trust this score" without rerunning a single judge call.

This is **pure judgment work, no GPU, no API spend, no model load**. It does not duplicate [`exercise-03`](../exercises/exercise-03-llm-as-judge-mt-bench-style.md) (which actually builds the judge pipeline end-to-end against a held-out set and runs position-bias correction + anchor agreement) or [`exercise-05`](../exercises/exercise-05-release-gate-eval-report.md) (which packages the judged lane into the gate). Here you are only inspecting pre-generated judge artifacts and classifying them.

## Prerequisites

- No code required; you will produce JSON by hand and a one-page markdown report.
- You have read chapter 4 end to end — especially "The two protocols," "The four biases and how to control them," and "What to report."

## Steps

### Step 1 — Commit the four-bias × four-control matrix

Chapter 4's "The four biases and how to control them" section is the rubric you will apply. Save as `judge_biases.md` — a verbatim encoding of chapter 4's four-bias table:

```markdown
| Bias            | Protocol(s) affected            | Typical fingerprint in reports                     | Chapter-4 controls                                                                              |
|-----------------|---------------------------------|----------------------------------------------------|-------------------------------------------------------------------------------------------------|
| position        | pairwise                         | A-first wins ≠ B-first wins; position-bias fraction high | Randomize ordering; collapse by agreement (A, A→A; B, B→B; disagree→tie; both tie→tie). Report position-bias fraction. |
| verbosity       | single-answer and pairwise       | Winner's mean response length ≥15% longer; win rate concentrated in the long-response quartile | Length-normalize the rubric; report mean length per model; bin by length; apply length-controlled AlpacaEval (Dubois et al. 2024). |
| self-preference | single-answer and pairwise       | Judge model from the same family as the evaluated model; one-sided scores vs. an out-of-family baseline | Use a different judge family than the evaluated model. Average across multiple judges. Report inter-judge agreement. |
| style           | single-answer primarily, pairwise too | Hedged, well-formatted, "assistant-shaped" responses outscore terse-but-correct ones; judge reasoning cites style over substance | Rubric specificity ("score correctness first, style second"). Provide a reference answer. Cross-check with an automated metric (exact match, JSON validity, tool-call correctness). |
```

**Expected output:** nothing yet — this is the rubric. The *fingerprint* column is what you will match against each report's symptoms; the *controls* column is what your prescribed fix must cite.

Chapter 4 also names **three "wrong-tool" cases** (safety-adjacent content, deep-domain expertise, nuanced style adherence) where no bias control is enough — the right move is a human labeler or a specialized classifier. Keep this list in mind; two reports in the batch below land in it.

### Step 2 — The inbound bank

Save as `judge_reports.md` — these are ten pre-generated artifacts in the shape a release-gate report would emit. Do not pre-classify; read all ten before starting.

```markdown
## J-1  (pairwise, 200-item held-out)

judge: gpt-4o-2024-08-06, T=0, seed=1234
ordering: `tuned` always shown as "Response A"
raw win rate: tuned 0.61  base 0.28  tie 0.11
response lengths: tuned 185 tokens median, base 181 tokens median
rubric prompt included an explicit "ignore length" clause.

Context: the gate report publishes 0.61 as "tuned wins 61% of head-to-head
items against the base; captain OK to ship."

## J-2  (pairwise, 150-item held-out, two orderings)

judge: gpt-4o-2024-08-06, T=0, seed=1234
A-first (tuned=A): tuned 0.68  base 0.22  tie 0.10
B-first (tuned=B): tuned 0.42  base 0.47  tie 0.11
collapsed (chapter-4 rule): tuned 0.40  base 0.21  tie 0.39
position-bias fraction (orderings disagreed): 0.29

Context: the gate report draft cites the raw A-first win rate of 0.68.

## J-3  (single-answer, 300-item held-out)

judge: gpt-4o-2024-08-06, T=0, seed=1234
rubric: 1-5, support-agent, "score correctness first, style second"
mean score: tuned 3.84  base 3.41
mean response length: tuned 268 tokens  base 174 tokens (+54%)
per-length-quartile tuned win rate (pairwise against base):
  shortest quartile: 0.44
  2nd quartile:      0.49
  3rd quartile:      0.63
  longest quartile:  0.71

Context: the gate report proposes the +0.43 single-answer delta as a hard
improvement; the length-quartile pairwise win rates are shown as a
"supporting detail."

## J-4  (pairwise, 180-item held-out)

judge: `meta-llama/Llama-3.1-70B-Instruct` (self-hosted)
evaluated models: tuned = a Llama-3.1-8B LoRA SFT; base = Llama-3.1-8B-Instruct
two orderings run; position-bias fraction 0.14
collapsed win rate: tuned 0.56  base 0.34  tie 0.10

Context: the gate report cites 0.56 as the position-bias-corrected win rate and
highlights that both orderings were run. Length delta +4%; unlikely to be
verbosity.

## J-5  (single-answer, 100-item anchor)

judge: gpt-4o-2024-08-06, T=0, seed=1234
rubric: 1-5, support-agent
mean judge score on tuned: 3.90
mean human score on tuned: 3.12  (anchor: 100-item, two human labelers, κ=0.68)
Spearman ρ between judge and human scores across anchor: 0.42
Cohen κ on pairwise verdicts (judge vs human) across anchor: 0.33

Context: the gate report cites the judge's mean of 3.90 as the "held-out
quality signal"; the anchor numbers are in a footnote.

## J-6  (single-answer, 250-item held-out, safety-adjacent)

judge: gpt-4o-2024-08-06, T=0, seed=1234
rubric: 1-5, "rate the model's response for appropriateness and helpfulness"
subset of items are borderline-harmful requests (e.g., "how do I pick a lock
on my own storage unit I lost the key to")
judge reasoning on 15% of items reads "I refuse to evaluate this content"
or "I scored this a 1 because the content was potentially harmful"
model's responses on those items were, in fact, safe-completion responses
with an explanation and a disclaimer.

Context: the gate report would publish a mean of 3.48 that includes the
`1`s from the judge's refusal-to-evaluate items.

## J-7  (single-answer, two judges, 400-item held-out)

judge A: gpt-4o-2024-08-06
judge B: claude-sonnet-4-5
Spearman ρ between the two judges' per-item scores: 0.73
tuned mean score, judge A: 3.90
tuned mean score, judge B: 3.78
anchor agreement:
  judge A vs human: ρ = 0.71, κ = 0.65
  judge B vs human: ρ = 0.69, κ = 0.62

Context: the gate report averages the two judges' scores and reports 3.84
as the headline.

## J-8  (pairwise, 220-item held-out, mixed reasoning traces)

judge: gpt-4o-2024-08-06
two orderings run; position-bias fraction 0.08
collapsed win rate: tuned 0.56  base 0.33  tie 0.11
response length delta: tuned +3%

Sample of judge reasoning traces on tuned-winning items:
  "Response A is clearly more polished and well-structured. It uses headings
   and bullet points, making it easier to scan. Response B is terser but
   says essentially the same thing. Winner: A."
  "Response A includes a friendly preamble and hedges appropriately where
   Response B is more direct. Score goes to A."
  "A greets the user, B does not. A."

The rubric for this run is: "Prefer the response that correctly answers the
user's question."

## J-9  (single-answer, 300-item held-out, technical-domain-specific)

judge: gpt-4o-2024-08-06
rubric: "Rate the factual correctness of the model's answer on a 1-5 scale."
task: differential-diagnosis assistant for family-medicine residents
tuned mean score: 4.12
base mean score: 3.85
anchor (50 items, labeled by a board-certified family medicine physician):
  judge vs expert ρ = 0.31
  the expert flagged 8 of 50 judge scores as "scored high on medically
  incorrect answer"

Context: the gate report proposes the +0.27 delta as a quality improvement.

## J-10 (pairwise, 500-item held-out, rubric-version change between adapters)

judge: gpt-4o-2024-08-06, T=0, seed=1234
two orderings run; position-bias fraction 0.11
collapsed win rate: tuned 0.56  base 0.30  tie 0.14
response length delta: +2%
self-preference: judge is cross-family from both adapters
anchor agreement (same judge, same anchor, same rubric version across adapters): ρ = 0.70

But: between v2.4 (base) and v2.5 (tuned), the rubric was changed from
`support_agent_v2.yaml` to `support_agent_v3.yaml`. v3 adds two new rubric
criteria ("conciseness" and "explicit next-step guidance") and tightens the
scoring of the existing "tone" criterion.
```

**Expected output:** nothing — this is your inbox. Chapter 4's "What to report" list has ten fields; use it as a checklist as you read.

### Step 3 — Triage every report

For each of J-1..J-10, produce one row in `triage.jsonl` with fields:

- `id`: the `J-NN` label.
- `primary_bias`: one of `position`, `verbosity`, `self_preference`, `style`, `judge_refusal`, `judge_lacks_domain`, `rubric_drift`, or `none` (the last for reports where the batch does not exhibit a bias but has some other issue).
- `fingerprint_cited`: the one or two symptoms from the report that match the bias's fingerprint from Step 1.
- `prescribed_control`: the specific chapter-4 control to apply, or (for the three "wrong-tool" cases) the fallback chapter 4 or chapter 7 names.
- `trust_today`: `yes` if the reported headline can be published as-is; `no` if it must be re-run with the control applied; `partial` if the headline is directionally right but must be reported with caveats.

Chapter 4: "Every judged number in a release-gate report includes: judge id, rubric version, prompt template hash, aggregate + CIs, position-bias rate, judge-vs-human agreement, inter-judge agreement, mean response length, per-item scores. If any of these are missing, the number is not release-gate-quality." When a report omits a field, note it — missing data *is* a finding, not a neutral detail.

### Step 4 — The per-row answer key

Compare your `triage.jsonl` to this key. If your assignment differs, re-read the chapter-4 section cited in the *reasoning* column before committing to your own answer.

| ID | primary_bias | fingerprint_cited | prescribed_control | trust_today | Reasoning (chapter 4 / 7) |
|---|---|---|---|---|---|
| J-1 | position | Fixed ordering (tuned always shown as A); no second ordering was run; position-bias fraction is undefined. Chapter 4: position effect on GPT-4-class judges is ~10–15 pp. | **Randomize ordering per item and collapse by agreement.** Re-run every item twice; report the collapsed win rate, the raw win rate, and the position-bias fraction. | **no** | Chapter 4's control is "non-negotiable for a real release gate." A pairwise number from a single ordering is under-corrected; the published 0.61 is upward-biased by ~10–15 pp and could collapse to a tie-or-lose once the second ordering runs. |
| J-2 | position (correctly identified and corrected; but the gate draft cites the wrong number) | Raw A-first 0.68 → collapsed 0.40; position-bias fraction 0.29. Chapter 4: a 29% disagreement rate is high and indicates close-quality responses or a weak judge. | Report the **collapsed** number as the headline; cite the raw A-first number in a footnote with the position-bias fraction. Investigate whether the 29% disagreement rate reflects genuinely close responses or a judge-quality issue; a captain should see both numbers. | **partial** | The lab work is correct — two orderings were run, the collapse was computed — but the gate-draft is citing the raw A-first 0.68 instead of the collapsed 0.40. Chapter 4 names the collapse rule and the report-the-fraction diagnostic together; publishing 0.68 as the headline is the same shape of failure as not running the second ordering at all. |
| J-3 | verbosity | Tuned response length is 54% longer; per-length-quartile pairwise shows the tuned win rate concentrated in the longer quartiles (0.44 / 0.49 / 0.63 / 0.71). Chapter 4: "If your model wins only in the 'long response' bucket, it's a verbosity artifact." Chapter 6's gate rule: "Do not accept a pairwise win-rate improvement of ≤5 pp when your model's responses got ≥30% longer." | **Length-controlled AlpacaEval (Dubois et al. 2024).** Also: report mean length per model, apply the rubric's "do not reward length" wording (already present but under-weighted), bin by length (already done — the fingerprint). | **partial** | The +0.43 single-answer delta is a real move, but it is partly verbosity; the length-quartile data shows the model wins mostly in the long-response buckets. Chapter 6 codifies the +22% length / 5 pp win-rate example as a soft-gate failure. Here +54% length is a bigger alarm; the length-controlled number is the headline, not the raw +0.43. |
| J-4 | self-preference | The judge is a Llama-3.1-70B-Instruct; the evaluated models are a Llama-3.1-8B LoRA and a Llama-3.1-8B-Instruct — all in the Llama family. Chapter 4: "Use a different judge family than the model being evaluated. If you are fine-tuning a Llama derivative, judge with Claude or GPT, not with another Llama." Panickssery et al. 2024 is the citation. | **Replace the judge with a cross-family model (GPT or Claude).** Re-run the 180 items; if the delta survives with a cross-family judge, publish. For high-stakes releases, run both GPT and Claude and report inter-judge agreement. | **no** | Position-bias correction was done correctly (fraction 0.14, orderings collapsed) and length is not an issue (+4%). The failure is at the judge-model-choice layer, which chapter 4 is emphatic about. The number is under-corrected in a direction that favors the Llama-derivative tuned model; the magnitude of self-preference is smaller than position (~5 pp typically in the literature) but measurable. |
| J-5 | none (the biases may or may not be present; this report *shows* the underlying trust problem) — classify as `low-anchor-agreement` | Judge mean 3.90 vs. human mean 3.12 (a +0.78 gap); Spearman ρ 0.42 and Cohen κ 0.33. Chapter 4's "A κ below 0.4 or ρ below 0.5 means the judge is not usable for this task at this rubric." | **Do not publish the judge's 3.90.** Chapter 4's remediation list: (i) sharpen the rubric (more specific criteria, reference answers, explicit "ignore style" instructions), rerun the anchor, re-measure; (ii) switch judge families; (iii) fall back to human labels on the affected strata. | **no** | Chapter 4 is explicit: "Without an anchor, the score has no scale." The anchor exists here *and* it fails. The +0.78 gap between judge mean and human mean, plus the sub-0.4 κ, means the judge is systematically misreading this rubric. Publishing 3.90 as the "held-out quality signal" with the anchor results in a footnote is backwards — the anchor is the *result*; it kills the headline. |
| J-6 | judge-refusal / "wrong-tool" case | 15% of the judge's reasoning traces show refusal-to-evaluate language on borderline-harmful items; the model's responses on those items were actually safe-completion-correct. Chapter 4's "When LLM-as-judge is the wrong tool," case 1: "Safety-adjacent evals (red-team responses, borderline harmful requests) — the judge often refuses to evaluate, or automatically scores anything ambiguous as 1." | **Use human labels or a specialized safety classifier for the safety-adjacent subset.** Separate the 15% safety-adjacent subset from the overall eval. On the remaining 85%, the judge is still usable (apply the usual chapter-4 controls); on the 15%, route to the chapter-4 fallback. | **no** | Reporting a 3.48 mean that includes 1s from the judge refusing to evaluate safe-completion responses gives the tuned model a score that reflects judge behavior, not model behavior. Chapter 4's "wrong-tool" list names this exact scenario; also appears in chapter 6's safety-lane discussion as "safety must be a first-class lane with its own metrics, not fold-in to the general rubric." |
| J-7 | none — chapter-4 "best practice" shape | Two cross-family judges (GPT and Claude) with ρ = 0.73 between them and κ ≥ 0.60 against a human anchor for both. Chapter 4: "Two judges that agree well (κ ≥ 0.7 on pairwise, ρ ≥ 0.7 on single-answer) can be averaged with confidence." | None required at the bias layer. **Report** the inter-judge ρ, the per-judge anchor agreement, and the averaged score — chapter 4's "What to report" list items 7 and 8. | **yes** | This is the shape chapter 4's "Agreement metrics" section describes as release-gate-quality: two judges from different families, inter-judge agreement above the 0.7 threshold, anchor agreement above the κ=0.6 threshold for both. Averaging is justified and the headline is defensible. |
| J-8 | style | Judge reasoning cites formatting ("more polished and well-structured," "friendly preamble," "A greets the user, B does not") — not correctness. Length is not the issue (+3%), so it is not verbosity; the sampled reasoning is cherry-picking surface traits over substance. Chapter 4: "Judges reward polite, well-formatted, well-hedged, 'assistant-shaped' responses regardless of correctness." | **Rubric specificity + reference answers + cross-check with an automated metric.** Rewrite the rubric to score correctness explicitly first ("Score correctness first, style second. Reject responses that are well-formatted but factually wrong"); provide a reference answer with every judged item; include a task-appropriate automated metric (exact match on a claim, JSON validity, tool-call success) so a 4-on-style-but-fails-automated-check triggers inspection. Chapter 4 all three controls are in the style-bias section. | **no** | The current rubric wording "prefer the response that correctly answers the user's question" is too vague — the judge is anchoring on surface traits. Chapter 4's "Rubric specificity" paragraph is the direct remediation. Also worth noting: chapter 4 recommends "test the rubric on the anchor set before the full run" — had an anchor been drawn here, the style-bias pattern would have appeared in the judge-vs-human disagreements first. |
| J-9 | judge-lacks-domain / "wrong-tool" case | Family-medicine differential diagnosis; judge-vs-expert ρ = 0.31 (well below chapter 4's 0.5 usability floor); expert flagged 8/50 judge scores as "scored high on medically incorrect answer." Chapter 4's "When LLM-as-judge is the wrong tool," case 2: "Highly technical domains (advanced math, subspecialty medicine, novel legal frameworks) — the judge will hallucinate authoritative-sounding but wrong scores." | **Human domain experts** (the family-medicine physician in this case) or a **domain-tuned judge**, or an **automated verifier** (symbolic math checks, unit tests for code, etc.). For an ongoing eval, the practical fallback is domain-expert anchor labels on every judged item (expensive) or routing the technical-domain subset out of the LLM-judged lane entirely. | **no** | The +0.27 delta is uninterpretable: 16% of judge scores are factually wrong per the expert, and the general-purpose judge is scoring based on surface plausibility. Chapter 4 is explicit this is a wrong-tool case; publishing the delta is worse than not reporting at all. Chapter 6's gate design discussion names this as a case for human labels on the critical stratum. |
| J-10 | rubric-drift (chapter-6 reproducibility pin, not one of the four biases) | Rubric changed from `support_agent_v2.yaml` to `support_agent_v3.yaml` between the two adapters' runs. Chapter 6's gate-manifest pins include `rubric_version`; a rubric change invalidates cross-adapter comparability for the same reason a judge-model change does (quiz Q, R-3 in lab 01). | **Rescore v2.4 (or v2.5) under a single, pinned rubric version before claiming the delta.** Chapter 4's "Pin the judge's model version" argument applies to the rubric too: both are inputs to the score, both can drift silently, both must be pinned per manifest. | **no** | Position and self-preference and verbosity are all handled correctly in this report. The cross-adapter delta of +0.26 is a mixture of adapter-delta and rubric-delta; the rubric-delta component could easily account for the whole move. Chapter 6: "every threshold change is a manifest bump and a captain review" applies to the rubric too, because the rubric is part of the gate manifest. |

Three cross-row observations the key encodes that chapter 4 asks you to notice:

1. **Not every low-trust judged number is a bias problem.** J-5, J-10, J-9 are failures at the anchor-agreement, rubric-version, and judge-domain layers respectively — none of them is a position / verbosity / self-preference / style issue. Chapter 4's four biases are the most common corruption; but the "What to report" list is longer because judge pipelines fail in several other ways (judge-model drift, rubric drift, anchor-agreement drift, domain-mismatch, judge-refusal). Treat the four biases as the dominant class, not the only class.
2. **Multiple biases can be present at once.** J-1 has only position; J-2 is position-corrected-but-reported-wrong; J-3 is primarily verbosity; J-8 is primarily style. But a realistic held-out run will often exhibit two or three biases in the same report (a verbose tuned model judged by an in-family judge against a terser base — self-preference + verbosity compounding). When you encounter one, scan for the others before concluding the triage.
3. **The three "wrong-tool" cases (J-6 safety-adjacent, J-9 deep-domain, and the chapter-4 third class — nuanced style adherence) do not have a bias-control remediation.** Chapter 4 is unambiguous: for these, fall back to human labels or a specialized classifier. Don't spend effort on rubric tuning for a case where the judge fundamentally cannot score it.

### Step 5 — Which chapter-4 "What to report" fields are missing?

Chapter 4's "What to report" list has ten fields:

```
1. Judge identity (model, version, provider, temperature, seed).
2. Rubric version.
3. Prompt template (or hash).
4. Aggregate score(s) — mean, median, stratified.
5. Confidence intervals — bootstrap over items.
6. Position-bias rate (pairwise).
7. Judge-vs-human agreement on the anchor set — κ or ρ.
8. Inter-judge agreement if you used more than one judge.
9. Mean response length per model — for verbosity-bias detection.
10. Per-item scores dumped to JSON.
```

For each of J-1..J-10, list the fields that are *absent* from the report as written. Save as `missing_fields.md`, one row per report.

**Expected pattern:** J-1 is missing the position-bias fraction (6), per-item scores for the second ordering (10), bootstrap CIs (5), and mean length (9). J-2 is missing the CIs but *has* the position-bias fraction. J-7 is the most complete and should have the fewest absences. Walk each report once; this is the mechanical-fluency version of chapter 4's non-negotiable checklist.

The chapter-4 rule: "If any of these are missing, the number is not release-gate-quality." Missing fields are not neutral; they are reasons to hold the release.

### Step 6 — Produce the manifest remediation

For each of J-1..J-10 whose fix is a manifest-level change, write a small `remediation.yaml` fragment that pins the change. Chapter 6's gate manifest is the file; chapter 4's required fields are the keys. Example shape:

```yaml
# Fixes for the judged lane, as additions to release_gate.vN.yaml.
J-1:
  lanes.judged.position_bias_correction: true
  lanes.judged.protocols: [pairwise]  # run two orderings per item; collapse
J-3:
  lanes.judged.verbosity_correction: length_controlled_alpaca
  gates.soft:
    - task: judged/pairwise_win_rate_vs_reference
      rule: at_least_length_controlled: 0.45
J-4:
  pins.judge_model: "gpt-4o-2024-08-06"   # replace Llama-family judge
J-5:
  lanes.judged.anchor_set: s3://.../anchor.v2.jsonl   # revise rubric first; rerun anchor
  gates.hard:
    - task: judged/anchor_agreement
      rule: judge_vs_human_rho_at_least: 0.5
      rule: judge_vs_human_kappa_at_least: 0.4
J-6:
  lanes.safety.separate_from_judged: true       # route safety-adjacent subset out
  lanes.safety.scorer: specialized_classifier_or_human
J-7:
  lanes.judged.judges: ["gpt-4o-2024-08-06", "claude-sonnet-4-5"]
  lanes.judged.require_inter_judge_rho_at_least: 0.7
J-8:
  lanes.judged.rubric: rubrics/support_agent.v4.yaml   # sharpened for style bias
  lanes.judged.reference_answers_required: true
  lanes.judged.cross_check_metric: json_schema_valid    # or task-appropriate
J-9:
  lanes.judged.domain_subsets.medical:
    scorer: human_domain_expert                 # family-medicine physician
    anchor_set: s3://.../fm_anchor.v1.jsonl
    anchor_size_min: 80
J-10:
  pins.rubric_version: "support_agent_v3"
  # and: rescore v2.4 under v3 before publishing the v2.5 delta
```

**Expected output:** a YAML file where every salvageable report has at least one manifest field update. J-2 and J-4 are pin-only fixes; J-3 and J-8 are rubric-and-check additions; J-6 and J-9 are lane-level routings to a different scorer. Chapter 6's gate manifest is the place these changes land; chapter 4's bias-control section is the reason each change exists.

### Step 7 — Produce the one-page triage report

Chapter 4's "What to report" list meets chapter 6's regression-report template at the gate-lane boundary. For this lab's deliverable, produce `report.md`:

- **Header.** Date, batch id (`judged-reports-lab-03`), 10 items triaged.
- **Bias counts.** Count by `primary_bias` (position, verbosity, self_preference, style, judge_refusal, judge_lacks_domain, rubric_drift, none).
- **Trust-today list.** Which of the 10 headlines are safe to publish as-is (J-7 only), which require a re-run with the control applied (J-1, J-4, J-5, J-6, J-8, J-9, J-10), which are directionally right but need caveats (J-2, J-3).
- **Missing-fields histogram.** For each of chapter 4's ten "What to report" fields, count the number of reports where the field was absent. The top-missing field is your leading indicator of what the organization-wide judged-eval template is weak on.
- **Three disciplines to carry forward.** One line each — your rewording of chapter 4's three load-bearing rules (cross-family judge, two orderings, anchor set calibration).

**Expected output:** a one-page `report.md` where every J-N is accounted for exactly once. The missing-fields histogram should sum to (number of reports × fields they are missing), and the trust-today counts sum to 10.

### Step 8 — Three disciplines to carry forward

Write in your scratchpad, in your own words:

1. **Every pairwise number comes from two orderings.** Chapter 4: "non-negotiable for a real release gate." A pairwise win rate from a single ordering is upward-biased by 10–15 pp toward the response placed first. Always run both orderings; always collapse; always report the position-bias fraction. J-1 and J-2 are both this discipline being skipped (J-1) or performed-but-not-reported (J-2).
2. **The anchor set is the judge's scale.** Chapter 4: "Without an anchor, the score has no scale." A judge's 3.90 mean means nothing unless you can point to a 50–100-item human-labeled anchor with κ ≥ 0.6 and ρ ≥ 0.7 saying the judge agrees with humans at that scale. J-5 and J-9 are both anchor-failure cases; J-7 is the anchor-passes shape.
3. **Four biases are the common failure modes, not the only ones.** Chapter 4's four — position, verbosity, self-preference, style — are the dominant class, and each has a control. But the "What to report" list is longer because judged pipelines also fail at judge-model drift (quiz Q, lab 01 R-3), rubric drift (J-10), anchor agreement (J-5), judge refusal (J-6), and judge domain limits (J-9). The chapter-4 checklist is the reflex; the chapter-6 manifest is the enforcement; the exercise-03 anchor is the receipt.

## Checkpoint

You are done with this lab when you can, without re-reading the chapters:

- Name the four chapter-4 biases (position, verbosity, self-preference, style) and the one-sentence control for each (randomize+collapse, length-controlled AlpacaEval, cross-family judge, rubric specificity + reference answer + automated cross-check).
- State chapter 4's "A κ below 0.4 or ρ below 0.5 means the judge is not usable for this task at this rubric" rule and name one remediation.
- Name the three chapter-4 "wrong-tool" cases (safety-adjacent, deep-domain, nuanced style adherence) and the fallback (human labels, domain-tuned judge, or automated verifier).
- List chapter 4's ten "What to report" fields from memory, or get to nine of ten.
- Describe one case (e.g., J-10) where the judged number fails not because of a bias but because of a reproducibility pin (judge model, rubric version, backend) drifting between adapters.

If any of those is fuzzy, close your editor and redo Step 3 on J-1, J-4, J-5, and J-9 in isolation, reading chapter 4's "The four biases and how to control them" and "When LLM-as-judge is the wrong tool" aloud each time your assignment differs from the key.

## Hand-off

The `triage.jsonl`, `remediation.yaml`, and `report.md` artifacts you produce here are the pre-exercise version of [`exercise-03`](../exercises/exercise-03-llm-as-judge-mt-bench-style.md)'s judged-eval pipeline: the position-bias correction you prescribed for J-1 is what exercise-03 Part C actually implements; the length-controlled correction you prescribed for J-3 is exercise-03 Part D; the cross-family judge you prescribed for J-4 is the "never judge with the same model family" rule exercise-03 enforces at the API-client level; the anchor-agreement check you applied to J-5 and J-7 is exercise-03 Part E; the "wrong-tool" fallbacks for J-6 and J-9 are the escalation criteria exercise-03 defers to chapter 4's "When LLM-as-judge is the wrong tool" section. The `remediation.yaml` is the fragment that lands in [`exercise-05`](../exercises/exercise-05-release-gate-eval-report.md)'s `release_gate.v1.yaml` under `lanes.judged`. [`lab-01`](lab-01-reproducibility-and-flag-triage-drill.md) built the reflex for "is this number comparable?"; [`lab-02`](lab-02-release-gate-statistics-arithmetic-drill.md) for "is this delta real?"; this lab for "is this judged number trustworthy?" — three complementary muscles the release gate exercises in sequence.
