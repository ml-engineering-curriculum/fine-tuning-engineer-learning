# lab-03: Post-Launch Drift and Maturity Drill

**Estimated duration:** 50 minutes.
**Companion chapters:** [`07-post-training-as-platform-property.md`](../07-post-training-as-platform-property.md) ("What to monitor after launch," "The three drift kinds," "Iteration cadence," "Cost and capacity management," "The maturity ladder," "The retirement conversation," "Post-launch incidents and how they feed the next release"), [`05-release-gates-registry-rollback.md`](../05-release-gates-registry-rollback.md) ("The rollback window," "Production → retired") for the retirement and rollback-window mechanics the drift responses reach for.

## Objective

Build the on-call diagnostic reflex chapter 7's monitoring loop assumes. Given a bank of eight post-launch incident signals — a p95-latency spike, a silent quality drift with no traffic change, a vendor base-deprecation notice, a weekly-drift report on a managed fine-tune, a stale registry entry, a retirement-pass refusal, a cadence mismatch, and an over-platforming warning — classify each by chapter 7's **three drift kinds** (traffic drift, artifact drift, vendor / dependency drift) or by its chapter-7-named post-launch category (cost / capacity, retirement, cadence, maturity), name the chapter-7 response one-liner, and pin the **incident-delta artifacts** (chapter 7's rollback / incident report / gate delta / card delta / ADR delta loop) that the incident should produce. Then place one team on the **four-rung maturity ladder** and name the chapter-7 move-up (or stay-put) signal. Leave this lab able to triage a post-launch signal in under two minutes without reopening the chapter, because chapter 7's argument is that incidents are the platform's most valuable teacher — and an incident that changes nothing is going to happen again.

This is **a judgment drill, no dashboards, no SSH access, no re-training**. You work entirely from short signal excerpts and classify each. It does not duplicate [`exercise-03`](../exercises/exercise-03-release-gates-and-rollback-design.md) (which authors the rollback runbook and the registry schema at build time) or any other mod-111 exercise. Chapter 7 is otherwise unexercised; this lab is where its discipline lands.

## Prerequisites

- No Python required. A text editor and your notes.
- You have read chapter 7 end-to-end — especially "The three drift kinds," "The maturity ladder" (all four rungs and their move-up signals), "The retirement conversation," and "Post-launch incidents and how they feed the next release." You have skimmed chapter 5's "The rollback window" and "Production → retired" sections so the retirement and rollback-window mechanics are at hand.
- No API budget required.

## How to use

For each case:

1. Read the signal excerpt. Do not run anything.
2. Write the chapter-7 **category** (one of: *traffic drift*, *artifact drift*, *vendor / dependency drift*, *cost / capacity*, *retirement*, *cadence*, *maturity*). Use the three drift kinds for the first three; use the four other categories for the four non-drift signals.
3. Write the chapter-7 **response** in one sentence (the specific monitoring-loop action, registry update, or ADR revisit the chapter prescribes).
4. Name the **incident-delta artifacts** the chapter-7 loop should produce (any of: *rollback*, *incident report*, *gate delta*, *card delta*, *ADR delta*). Not every signal needs all five; chapter 7's rule is "an incident that changes nothing is going to happen again" — name the ones that apply.

Then scroll to the answer key for that case and compare. The key cites the exact chapter section.

## The cases

### Case 1 — p95 latency spike with longer prompts

Production serving dashboard:

```
Metric                       1 week ago      yesterday      today
p95 TTFT (ms)                   380             410            620
p95 output length (tokens)      180             195            260
tool-call frequency / minute    12              18             31
```

Error rate is flat; model artifact unchanged for 2 weeks; new product launch (an agent surface) went live 36 hours ago.

Your triage:

- Category:
- Response:
- Deltas:

### Case 2 — silent quality drift, artifact unchanged

Weekly re-eval against the production endpoint, same gate manifest, same held-out set, same artifact hash:

```
Date         Primary metric        MMLU     IFEval
2026-10-01   escalation 7.4%       64.1     71.2
2026-10-08   escalation 7.5%       64.0     71.1
2026-10-15   escalation 7.4%       63.9     71.0
2026-10-22   escalation 9.1%       63.2     68.3
```

Traffic distribution (daily topic-mix classifier) is stable. No fine-tune deploy. mod-109 ch7 change log shows a vLLM 0.6.2 → 0.6.3 rollout on 2026-10-18.

Your triage:

- Category:
- Response:
- Deltas:

### Case 3 — vendor deprecation notice

Platform intake:

```
From: platform-vendor-notices
Subject: [action required] gpt-4.1-mini-2025-07-14 — end of life

The base model `gpt-4.1-mini-2025-07-14` will reach end-of-life on
2027-02-15 (90 days from today). Fine-tunes on this base will stop
serving on that date.
```

The production fine-tune is a managed OpenAI fine-tune of this base; the registry's `artifact.model_id` points at `ft:gpt-4.1-mini-2025-07-14:acme::support-triage-v3:AbCdEf12`. The ADR (chapter 4) is up to date; the manifest fields are populated.

Your triage:

- Category:
- Response:
- Deltas:

### Case 4 — weekly drift report on a managed fine-tune, vendor silently updated

Weekly fast-lane re-run against the managed endpoint:

```
Date         Judged helpfulness     Pairwise win-rate vs. release gate
2026-10-01   3.52                   50.0% (within CI of release baseline)
2026-10-08   3.54                   50.5%
2026-10-15   3.48                   48.1%
2026-10-22   3.34                   43.8%  (outside CI of release baseline)
```

The registry entry is unchanged; no fine-tune re-training; no prompt change. The vendor's changelog shows a routine inference-stack update on 2026-10-18.

Your triage:

- Category:
- Response:
- Deltas:

### Case 5 — stale registry entry

Audit script output:

```
registry/acme-support/v3.0.yaml
  deployed_endpoints.production: https://api.acme.internal/support/v3.0
    HTTP probe: 503 — endpoint not reachable
  status: production
  artifact hash: 5c3f9e2b… — present in artifact store
  rollback_target: acme-support-v2.4 — reachable, healthy
  last_commit: 2026-07-15 (108 days ago)
  superseded_by: acme-support-v3.1 (promoted 2026-08-14)
```

v3.0 has not served traffic for 68 days; the registry still lists it as `production`. The on-call engineer asks whether the entry should be moved to `retired` immediately.

Your triage:

- Category:
- Response:
- Deltas:

### Case 6 — retirement-pass refusal

Weekly retirement-pass log:

```
INFO  retirement pass starting
INFO  registry/acme-support/v2.4.yaml: age 142 days, superseded_by v3.0
WARN  retirement blocked: registry/acme-reports/v1.2.yaml references
      acme-support-v2.4 in routing_rule.adapter_chain
INFO  registry/acme-billing-v1.yaml: age 190 days, no superseded_by
WARN  retirement blocked: status is still "staged" (no production_at date)
INFO  retirement pass complete: 0 retirements, 2 skipped
```

The reviewing engineer proposes "just bypass the warnings and retire v2.4; the acme-reports product can be updated later."

Your triage:

- Category:
- Response:
- Deltas:

### Case 7 — cadence mismatch

A new product owner asks the platform team for **weekly** releases of a new fine-tune. The platform currently runs the release-review meeting bi-weekly and the mod-108 gate takes ~20 hours of judge API and ~8 hours of human review per release. The owner argues "the competitor ships weekly; we need to match."

Your triage:

- Category:
- Response:
- Deltas:

### Case 8 — over-platforming warning

A team supporting 2 fine-tunes has just built out a full chapter-5 registry, a chapter-6 release-review meeting cadence, a chapter-7 weekly drift re-eval, a chapter-5 quarterly rollback dry-run, and a chapter-7 weekly retirement pass. The platform engineer spent 60% of their time last quarter on platform maintenance; the fine-tuning engineer shipped 1 release.

Your triage:

- Category:
- Response:
- Deltas:

### Case 9 — maturity ladder placement

Team context: 3 products currently fine-tuned (support-assistant, legal-summary, dev-chat). Each has a chapter-1 proposal, a chapter-2 base-rubric scorecard, a chapter-3 dataset-budget allocation, and a chapter-6 model card written at release time. The mod-108 gate is run manually from a Jupyter notebook per release. There is no registry YAML; the artifact URIs live in an internal spreadsheet. Rollback runbooks exist for each product but have never been dry-run. Post-launch re-evals are run quarterly by hand.

Place the team on chapter 7's four-rung ladder and name the chapter-7 signal — if any — that would move the team up.

Your triage:

- Current rung:
- Move-up signal:
- Deltas (what needs to be in place to move up):

---

## Answer key

### Case 1 — p95 latency spike with longer prompts

- **Category:** chapter 7's **traffic drift**. Chapter 7: "The distribution of prompts served in production shifts away from the distribution the release gate evaluated. Signal: a spike in latency (longer prompts than the calibration set), a jump in tool-call frequency (users doing something new with the assistant), or a shift in the topic mix (measured via a lightweight classifier or a topic-modeling pass on a daily sample)." The excerpt matches the signal exactly — longer prompts, higher tool-call frequency, 36 hours after a new agent surface went live.
- **Response:** chapter 7 verbatim: "update the task-specific held-out set (mod-108 ex 02) with representative recent traffic, re-run the fast lanes, and refresh the release-gate baseline. If the metric drifted, that's what the next release should target." The runtime team handles the latency SLO half (serving-side); the fine-tuning team handles the held-out-refresh half (gate-side).
- **Deltas:** **gate delta** (add agent-surface traffic shapes to the task-specific held-out set); **card delta** (chapter 6 §2 Intended-use may need to add the new agent surface if it is not already covered, or §5 Evaluation needs the new held-out shapes). Not a rollback trigger on its own — the artifact itself is behaving as released against the old distribution; rollback would not help.

### Case 2 — silent quality drift, artifact unchanged

- **Category:** chapter 7's **artifact drift**. Chapter 7: "The served model behaves differently over time even though the artifact itself is unchanged. Signal: silent quality drift with no traffic-distribution change. Causes are almost always infrastructure — a serving-stack upgrade changed sampling defaults, a quantization recalibration was re-run on shifted data, a routing rule changed which adapter served which tenant." The vLLM 0.6.2 → 0.6.3 rollout on 2026-10-18 is the proximate suspect; traffic-distribution stability rules out case 1's traffic-drift path.
- **Response:** chapter 7 verbatim: "the served-endpoint quality re-eval catches this. When it fires, the diagnostic is a diff of the deploy history (mod-109 ch7 change log) against the last known-good date." Concretely: pin vLLM back to 0.6.2 on a staging endpoint, re-run the fast lanes, confirm the metric returns to baseline, then either (a) hold at 0.6.2 until the vLLM issue is understood and fixed, or (b) adjust the gate / sampling parameters to match 0.6.3's new defaults and re-baseline.
- **Deltas:** potentially **rollback** of the serving-stack version (not the artifact — v3.1 stays; only the vLLM version flips back, chapter 5 "rolling back to v3.0 will reproduce the incident" exception noted); **incident report** (24-hour window) with the deploy-history diff as the root cause; **gate delta** if sampling-parameter drift was the mechanism (chapter 7's "Chat-template reconciliation" / sampling-parameter-drift family is one of the mod-108 gate's blind spots that the gate should now pin explicitly); **card delta** on §3 (Model details) if the serving-stack version is pinned to 0.6.2 in the registry.

### Case 3 — vendor deprecation notice

- **Category:** chapter 7's **vendor / dependency drift**. Chapter 7: "For managed fine-tunes (mod-110), the underlying model tier can silently update in ways that affect the fine-tune. For open-weight models, a base-model deprecation announcement changes the rollback horizon." Chapter 7's response half: "subscribe to vendor changelogs. Chapter 6 of mod-110 warned about the vendor deprecation clock; this chapter's monitoring adds the reactive half. Every managed fine-tune's registry entry pulls in the vendor's changelog for the base; a change triggers a re-run of the fast lanes."
- **Response:** chapter 4's ADR template (see also mod-110 ch6) names exactly this exit trigger — "Vendor announces deprecation of `<BASE_MODEL_ID>` — forced migration." The response is to (a) identify the alternate base per the ADR's exit-trigger section, (b) re-run the chapter-4 Tests 1–6 on the alternate base at reduced scope (the ADR allows this as a pre-authorized escape hatch), (c) re-run chapter 3's budget allocation on the alternate base's data-conversion requirements, (d) fine-tune on the alternate base, (e) promote via chapter 5's gate. The 90-day window is the deadline; the ADR says what the alternate base is before the clock starts.
- **Deltas:** **ADR delta** (version the chapter-4 ADR to record the alternate-base migration); **gate delta** (re-run the gate on the alternate-base candidate, which may re-shape baselines); **card delta** (new model card for the new artifact ID; chapter 6 §3 model-details fields change in full); new registry entry with `kind: managed` and the new `model_id`; the old entry's status flips to `rolled-back` or `retired` after the migration promotes. Not a rollback event in itself — v3 of the fine-tune is still serving until 2027-02-15; this is a planned migration, not an incident.

### Case 4 — weekly drift report on a managed fine-tune, vendor silently updated

- **Category:** chapter 7's **vendor / dependency drift**, in its "silent vendor update" form. Chapter 7: "the underlying model tier can silently update in ways that affect the fine-tune." The excerpt's judged-helpfulness and pairwise-win-rate both fell *below the CI of the release baseline* within the same week as a vendor inference-stack update — the signal shape chapter 7 names.
- **Response:** chapter 7 verbatim: "Every managed fine-tune's registry entry pulls in the vendor's changelog for the base; a change triggers a re-run of the fast lanes." Concretely: re-run the mod-108 gate's fast lanes against the current endpoint, compare to the release baseline, open an incident if the gate's hard thresholds are breached, contact the vendor with the regression evidence, and in parallel re-score the chapter-6 ADR's exit triggers (chapter 4) for whether this update crosses "capability probe on the open alternative closes the gap to `<threshold>`" or "volume exceeds `<threshold>` — the cost curve crosses" from the ADR's exit-trigger list.
- **Deltas:** **incident report** (24 hours, root cause named as "vendor inference-stack update"); **gate delta** (add a post-launch drift gate that fires on cross-week win-rate shifts of the observed magnitude); potentially a **rollback** of production traffic to the self-hosted alternate if one exists in the registry (chapter 5's "cross-vendor releases" pattern — "two artifacts with a shared product"); **card delta** on §6 (Safety and known limitations) with the observed drift documented as a new known limitation of the managed path.

### Case 5 — stale registry entry

- **Category:** chapter 7's **retirement** (with a chapter-5 "registry that lags production" sub-pattern). Chapter 7: "Retirement is often skipped ('we'll deal with it later'). Skipping it is how registries grow to hundreds of entries, most of which nobody remembers, most of which cost a small ongoing sum, and one of which is a compliance issue nobody's noticed." Chapter 5 adds the registry-integrity rule: "A registry that lags production. Traffic served by an artifact not in the registry (or in the registry with the wrong hash) is invisible to audits, incident response, and cost dashboards. Deploy pipelines must fail closed if the artifact is not registered."
- **Response:** the correct status transition is `production` → `retired`, *not* immediately — chapter 5's rollback-window rule says v3.0 may still have been *eligible as a rollback target* during the window (default 30 days) after v3.1 promoted. 68 days later is well past the window; v3.0 can be retired. The correct sequence: (i) confirm no outstanding rollback demand (chapter 5's retirement-pass rule); (ii) update the registry entry's `status` to `retired` and record `retired_at`; (iii) for managed fine-tunes the mod-110 ch5 deletion call runs now (not applicable here — self-hosted); (iv) the artifact URI may be moved to cold storage per the retention policy in the model card §4. Do NOT also patch the 503-ing endpoint back up — the endpoint is correctly offline; the registry just needs to catch up to reality.
- **Deltas:** registry-entry commit flipping `status` to `retired` (chapter 5 PR shape); no incident report (this is a hygiene miss, not a production incident); no gate delta; **ADR delta** only if the broader pattern — retirement passes not being run on schedule — is worth revising the chapter-5-level operational discipline. Chapter 7's "weekly retirement pass keeps the registry honest" is the preventive discipline that would avoid this; if the team was not running it, the move is to start.

### Case 6 — retirement-pass refusal

- **Category:** chapter 7's **retirement**, in its "silent retirements" anti-pattern form (chapter 5's anti-pattern list verbatim: "Silent retirements. Retiring an artifact that another product still points at (routing rule, cross-references, or historical citation) breaks downstream. Retirement passes should refuse to retire when references exist"). The reviewer's proposed "bypass the warnings" move is exactly what chapter 5 bans.
- **Response:** the two warnings are correct and must be honored, not bypassed.
  - For `v2.4`: before it can retire, `acme-reports/v1.2` must either update its `routing_rule.adapter_chain` to point at a different adapter chain (or a surviving adapter) or itself be retired / superseded. Chapter 5's lineage discipline — `supersedes` and `superseded_by` maintain the DAG of releases — is what makes this detectable and what makes the fix concrete rather than hand-waved.
  - For `acme-billing-v1`: `status: staged` with no `production_at` date means the artifact was staged and never promoted. Chapter 5's promotion rule requires the captain sign + governance sign + verdict-document status before `status` moves to `production`; if the staging artifact is abandoned, the correct state is `retired` with `production_at = null` retained for audit, not forced-retire without resolving the status.
- **Deltas:** **ADR delta** on the chapter-5 cross-release discipline if the stuck references pattern is systemic (name the mechanism in the ADR chain that should prevent the next occurrence — e.g., require `routing_rule` references to specify a *registered artifact ID*, which the registry can traverse for live references before any retire); no rollback / incident report / gate delta — this is a pre-production hygiene case the retirement pass is designed to surface.

### Case 7 — cadence mismatch

- **Category:** chapter 7's **cadence** (and underlying **maturity**). Chapter 7: "Iteration cadence is a platform property, not a per-project one. Attempting weekly cadence on a platform that requires a two-week release-review meeting will collapse; attempting quarterly cadence on a product that expects weekly changes will lose to competitors."
- **Response:** chapter 7's cadence vocabulary names three bands: quarterly (slow, safe, low-throughput); monthly (steady-state); weekly / on-demand (requires chapter-5 automation live). The specific numbers in the excerpt — bi-weekly review meeting, 20 hours of judge API per release, 8 hours of human review per release — are a *monthly* cadence operationally. The correct response is to decide whether the platform moves to weekly (which requires investing in the automation chapter 5 calls out — gate-as-CI, PR-driven promotion, dry-run rollback — plus either a faster release-review meeting or a leaner pre-authorized rail for low-risk releases) OR to negotiate the product cadence to monthly. "Match the competitor" is not a reason on its own; chapter 7 explicitly names the trap.
- **Deltas:** no immediate deltas (no incident, no rollback). The conversation is a **cadence-decision ADR** at the platform level (a chapter-4 shape of ADR, with the alternatives "move to weekly by investing in chapter-5 automation" vs. "stay at monthly and negotiate scope with product" named and defended). The decision should document the escape hatch — chapter 7's rung-3 → rung-4 move-up signal is "supporting more than 10 products, or you have both self-hosted and managed fine-tunes, or governance / regulatory obligations require formal audit trails" — if none of those apply, rung 3 at monthly is a defensible answer.

### Case 8 — over-platforming warning

- **Category:** chapter 7's **maturity**, in its "over-platforming" warning form. Chapter 7: "When rung 4 is fine: large orgs with 20+ fine-tunes in flight; regulated environments; multi-region deployments. Signal that rung 4 is over-engineered: if the platform's overhead exceeds the value it provides for the number of models in flight, drop back to rung 3. Platforms are appropriate to scale; over-platforming a small operation is a form of waste." The excerpt — 2 fine-tunes, 60% of platform engineer time on maintenance, 1 release last quarter — is the chapter-7 over-platforming signal.
- **Response:** drop back to chapter-7 rung 3 (or even rung 2, depending on whether the per-release volume justifies the pipeline). Chapter 7 is explicit: "Not every organization needs the top rung; many are fine at rung 2." The specific trims: the quarterly rollback dry-run is retained (chapter 5 verification discipline is cheap and valuable); the weekly drift re-eval could drop to monthly for low-traffic products; the weekly retirement pass could drop to monthly or on-demand; the release-review meeting stays per-release but the governance package can be lightened (chapter 6's "60-minute meeting, package well-prepared" rule). The release gate remains full.
- **Deltas:** no rollback / incident report / gate delta. **ADR delta** on the platform-level maturity ladder — version the decision to drop back to rung 3 with the trigger (2 fine-tunes, 60% platform maintenance) named and the move-up signal (chapter 7 rung-3 signal: "supporting more than 10 products, or you have both self-hosted and managed fine-tunes, or governance / regulatory obligations require formal audit trails") recorded so the next capacity review can reconsider.

### Case 9 — maturity ladder placement

- **Current rung:** chapter 7's **rung 2 — "We have a repeatable fine-tuning workflow."** Chapter 7 rung 2: "Proposal (chapter 1) written for each project. Base-model rubric (chapter 2) run per project. Dataset-budget document (chapter 3) written. Release-gate report (mod-108 ch6) produced per release. Model card (chapter 6) authored per release. Rollback runbook (chapter 5) exists per release. The workflow is documented, not necessarily automated." The team has all six named artifacts in place — that is rung 2 by chapter-7 definition. They are NOT at rung 3: no registry YAML (artifact URIs in a spreadsheet, chapter 5 rejects this — "Spreadsheets get edited in place without a diff"); gate not a CI job (manually run from a notebook); rollback not dry-run (chapter 7 rung-3 requires "quarterly dry-runs"); post-launch monitoring quarterly by hand (chapter 7 rung-3 requires "on a schedule").
- **Move-up signal:** chapter 7 rung-2 signal to move up: "you're running the same manual steps for the fifth time and the cost of manual is exceeding the cost of automation." With 3 products × releases-per-year, this almost certainly fires inside one year. The move to rung 3 is not conditional on headcount; it is conditional on repeatability friction.
- **Deltas (what needs to be in place to move to rung 3):** (i) registry YAML in Git (chapter 5 schema — self-hosted and managed both registered on the same shape); (ii) release gate as a CI job (chapter 5 "promotion transitions are PR-driven"); (iii) rollback dry-run on a quarterly schedule (chapter 5 "Verified quarterly"); (iv) post-launch monitoring on a schedule (chapter 7 "weekly is a starting point, nightly is better"); (v) ADR chain version-controlled and searchable (chapter 7 rung-3 bullet). None of these are new artifacts — they are *moving* the artifacts the team already produces into *required systems* with *required cadences*. That is the nature of the move between rungs 2 and 3.

---

## Checkpoint

You are done with this lab when you can, without rechecking the answer key:

- Name chapter 7's three drift kinds and the signal that distinguishes each: *traffic drift* (prompt distribution shifts — longer prompts, new tool-call shapes, topic-mix shift); *artifact drift* (silent quality change with no traffic shift — infrastructure cause via mod-109 ch7 change log); *vendor / dependency drift* (managed base silently updates, or vendor deprecates a base).
- Name chapter 7's five incident-delta artifacts: rollback, incident report, gate delta, card delta, ADR delta. Not every incident produces all five; naming the ones that apply is the chapter-7 "an incident that changes nothing is going to happen again" discipline.
- State chapter 7's four maturity-ladder rungs and the move-up signal for each: rung 1 → 2 (a second product wants a fine-tune, or the model gets traffic, or someone asks "what data was this trained on?"); rung 2 → 3 (running the same manual steps for the fifth time); rung 3 → 4 (supporting 10+ products, mixing self-hosted + managed, or regulatory audit trails required). State the inverse warning: rung 4 is wrong if platform overhead exceeds the value it provides.
- State chapter 7's cadence vocabulary (quarterly / monthly / weekly-or-on-demand) and the chapter-7 rule that cadence is a *platform* property, not a per-project one.
- State the chapter-5 + chapter-7 retirement discipline: no silent retirements (retirement-pass refuses when references exist); managed fine-tunes are actively deleted after the rollback window (mod-110 ch5 cost rule); retired artifacts remain in the registry for audit, with the artifact URI possibly moved to cold storage per the dataset card's retention policy.

## Hand-off

The reflex you built here is the running-system discipline chapter 7 calls "post-training as a platform property." Chapter 1's proposal template ([`lab-01`](lab-01-proposal-intake-sharpening-drill.md)) and chapter 6's model card ([`lab-02`](lab-02-model-card-red-pen-drill.md)) are the *pre-launch* artifacts; the chapter-5 release verdict and registry ([`exercise-03`](../exercises/exercise-03-release-gates-and-rollback-design.md)) are the *promotion* artifacts; this lab's reflexes are what runs *after* promotion for the life of the model. Each case here is the shape of an incident that drives the next release — chapter 7's rule "the incident is the platform's most valuable teacher" is exactly this loop: a 3 AM signal hits, the on-call classifies it against the chapter-7 drift kinds, the deltas produce an incident report and a gate / card / ADR update, and the next release (chapter 1's proposal → chapter 5's verdict → chapter 6's card) is shaped by what was learned. Nine cases here are the starting kit; add to it as real incidents accumulate in your org and version the drill alongside the operational runbook.
